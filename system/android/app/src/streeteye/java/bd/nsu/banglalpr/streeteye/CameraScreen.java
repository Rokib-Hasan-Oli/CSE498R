package bd.nsu.banglalpr.streeteye;

import android.annotation.SuppressLint;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Matrix;
import android.os.SystemClock;
import android.util.Log;
import android.util.Size;
import android.view.LayoutInflater;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.widget.ImageView;
import android.widget.TextView;

import androidx.annotation.NonNull;
import androidx.annotation.OptIn;
import androidx.camera.camera2.interop.Camera2CameraControl;
import androidx.camera.camera2.interop.Camera2CameraInfo;
import androidx.camera.camera2.interop.CaptureRequestOptions;
import androidx.camera.camera2.interop.ExperimentalCamera2Interop;
import androidx.camera.core.Camera;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageCapture;
import androidx.camera.core.ImageCaptureException;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.core.resolutionselector.AspectRatioStrategy;
import androidx.camera.core.resolutionselector.ResolutionSelector;
import androidx.camera.core.resolutionselector.ResolutionStrategy;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.content.ContextCompat;

import com.google.common.util.concurrent.ListenableFuture;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import bd.nsu.banglalpr.R;
import bd.nsu.banglalpr.core.FrameVote;
import bd.nsu.banglalpr.core.Img;
import bd.nsu.banglalpr.core.Pipeline;
import bd.nsu.banglalpr.core.Vocab;

/**
 * The camera page: Live scan (each frame read, a plate saved once 2 Verified frames or 3 frames of the same box read the
 * same text, at most once per 10 s) and Photo (one picture, then the Result page). Live also has a side button that
 * takes a photo while Live goes on (10 Dec 2026).
 *
 * Smoothness on small phones:
 *  - frames are analysed on the engine thread, never the UI thread; CameraX keeps only the latest frame
 *    (back-pressure), so frames that arrive while one is being read are dropped (frame skipping), plus a short gap
 *    after each frame so the phone is not at 100 % all the time;
 *  - 1280x720 analysis frames (the V5 size), the camera preview itself is drawn by the GPU (PreviewView);
 *  - the frame bitmaps and the pixel buffer are allocated once and reused.
 * Low light, as in the V5 app, all automatic: the phone light goes on after about 1 s of dark frames (or at the start
 * between 18:00 and 06:00), exposure up, the phone's night / long-exposure setting where offered, focus and exposure
 * on the found plate, auto zoom on a far plate; blurry frames are shown but do not vote.
 */
final class CameraScreen extends Screen implements Engine.Listener {
    static final int LIVE = 0, PHOTO = 1;
    static final long GAP_MS = 20;
    /** Live frames read faster (9 Dec 2026; the V5 app read every Live frame like a photo): the day reading rule (the
     *  two V5 night-trained char readers, the three helpers only when the two disagree) also at night, instead of the
     *  night vote10 (every reader on the crop and a CLAHE copy), and no second, bigger detector on a frame with no plate
     *  (the next frame comes a moment later). Photos, gallery pictures and videos keep the V5 engine as it was.
     *  PC timing on the 98 teammate night photos at 1280 px: desktop-test/src/LiveBench.java, livebench_teammate.txt. */
    static final boolean LIVE_NIGHT_READING = false, LIVE_RETRY = false;
    /** the three helper readers only when one of the two V5 readers sees a valid plate: a box that is not a plate (a
     *  light, a sign) costs 2 small readers, not 5 (USB camera test in BlueStacks, 9 Dec 2026 evening: frames with 2-3
     *  such boxes took up to 958 ms) */
    static final boolean LIVE_HELPERS_ONLY_FOR_PLATES = true;
    /** the Live save checks: a plate is saved after 2 frames that each read it as Verified (the two readers agree), or
     *  after 3 sharp frames with the same text (the V5 rule). User, 10 Dec 2026: "verified image check will be 2 time
     *  instead of 3 times", so Verified readings in blurry frames also need 2 now (were 3). A test with 2 for every
     *  reading saved a wrong Check-manually text after 2 frames, so readings that are not Verified keep 3. */
    static final int TEXT_FRAMES = 3, VERIFIED_FRAMES = 2;
    /** blurry frames (user, 9 Dec 2026): 2 Verified readings of the same text in blurry frames (3 until 10 Dec) save the
     *  plate marked blurry; a sharp Verified save of the same plate within 2 minutes deletes that blurry
     *  record and its pictures */
    static final long BLURRY_REPLACE_MS = 120_000;

    private int mode;
    private PreviewView preview;
    private PlateOverlay overlay;
    private TextView title, tip, stat, lastText, lastSub, count, modeLive, modePhoto, busyText;
    private ImageView torchBtn, lastImg, shutterIcon;
    private View lastBox, busy, flash, shutter, gallery, side, snap, snapBusy;
    /** the side photo in Live: being taken or read; grabNext = use the next Live frame (no photo stream on this camera) */
    private volatile boolean snapping, grabNext;

    private ProcessCameraProvider provider;
    private volatile Camera camera;
    private ImageCapture capture;
    private volatile boolean live;          // reading frames now (Live mode, page shown, not paused)
    private boolean paused, starting, askedPerm, torchOn, torchUserOff, expBoosted, sceneNightOK;
    private android.util.Range<Integer> slowFps;
    private String phoneNight;
    private volatile float lux = -1;
    private int darkFrames, brightFrames, emptyFrames, smallFrames, sessionSaved;
    /** when each streak began (uptime ms, 0 = none). The assist rules below were set in frames when a V5 Live frame took
     *  ~0.35 s; Live frames are now ~6x faster, so each rule also needs the time it took in V5 (9 Dec 2026), or the
     *  light, zoom and tips would change ~6x sooner (the zoom went in and out in the USB camera test) */
    private long darkSince, brightSince, emptySince, smallSince;

    private static long streak(boolean on, long since, long now) { return on ? (since == 0 ? now : since) : 0; }
    private static boolean held(int frames, int n, long since, long ms) { return frames >= n && since != 0 && SystemClock.uptimeMillis() - since >= ms; }
    private long lastZoom, lastMeter, lastFrameEnd;
    private final FrameVote<Pipeline.Plate> vote = new FrameVote<>(TEXT_FRAMES, 8, 2000, 0.3f);
    private final FrameVote<Pipeline.Plate> blurVote = new FrameVote<>(VERIFIED_FRAMES, 8, 2000, 0.3f);   // Verified readings, blurry or not
    private final Map<String, Integer> verifiedSeen = new HashMap<>();        // "track|text" -> sharp Verified frames
    private final java.util.Set<String> doneTracks = new java.util.HashSet<>();  // "track|text" already saved (or skipped)
    private final Map<String, Saved> recent = new HashMap<>();                // text -> last save of it on this page

    /** one save of a text: when, blurry or not, and its record (set on the io thread) */
    static final class Saved {
        final long at; final boolean blurry; volatile long rowId = -1;
        Saved(long at, boolean blurry) { this.at = at; this.blurry = blurry; }
    }

    /** a plate to save from this frame */
    static final class Hit {
        final String key, track; final Pipeline.Plate p; final boolean blurry;
        Hit(String key, String track, Pipeline.Plate p, boolean blurry) { this.key = key; this.track = track; this.p = p; this.blurry = blurry; }
    }

    private void clearVotes() { vote.clear(); blurVote.clear(); verifiedSeen.clear(); doneTracks.clear(); }
    // reused frame memory (engine thread only)
    private Bitmap src, upright;
    private Canvas uprightCanvas;
    private int[] px;

    CameraScreen(StreetEyeActivity a, int mode) { super(a); this.mode = mode; }

    @Override String guideKey() { return mode == LIVE ? "camera_live" : "camera_photo"; }

    @SuppressLint("ClickableViewAccessibility")
    @Override View create(LayoutInflater inf, ViewGroup parent) {
        root = inf.inflate(R.layout.screen_camera, parent, false);
        preview = find(R.id.cam_preview); overlay = find(R.id.cam_overlay); title = find(R.id.cam_title); tip = find(R.id.cam_tip);
        stat = find(R.id.cam_stat); lastText = find(R.id.cam_last_text); lastSub = find(R.id.cam_last_sub); count = find(R.id.cam_count);
        modeLive = find(R.id.cam_mode_live); modePhoto = find(R.id.cam_mode_photo); busyText = find(R.id.cam_busy_text);
        torchBtn = find(R.id.cam_torch); lastImg = find(R.id.cam_last_img); shutterIcon = find(R.id.cam_shutter_icon);
        lastBox = find(R.id.cam_last); busy = find(R.id.cam_busy); flash = find(R.id.cam_flash); shutter = find(R.id.cam_shutter);
        gallery = find(R.id.cam_gallery); side = find(R.id.cam_side); snap = find(R.id.cam_snap); snapBusy = find(R.id.cam_snap_busy);
        snap.setOnClickListener(v -> snapInLive());
        root.addOnLayoutChangeListener((v, l, t, r, b, ol, ot, or, ob) -> placeSide());
        preview.setScaleType(PreviewView.ScaleType.FILL_CENTER);
        preview.setImplementationMode(PreviewView.ImplementationMode.PERFORMANCE);
        find(R.id.cam_back).setOnClickListener(v -> a.back());
        find(R.id.cam_info).setOnClickListener(v -> a.showGuide(this));
        find(R.id.cam_records).setOnClickListener(v -> a.tab(2));
        gallery.setOnClickListener(v -> a.openGallery());
        torchBtn.setOnClickListener(v -> { torchUserOff = torchOn; setTorch(!torchOn); });
        modeLive.setOnClickListener(v -> setMode(LIVE));
        modePhoto.setOnClickListener(v -> setMode(PHOTO));
        shutter.setOnClickListener(v -> { if (mode == PHOTO) takePhoto(); else setPaused(!paused); });
        lastBox.setOnClickListener(v -> { Object id = lastBox.getTag(); if (id instanceof Long) a.push(new RecordScreen(a, (Long) id)); });
        overlay.setOnTouchListener((v, e) -> {                   // tap to focus + meter on that spot
            if (e.getAction() == MotionEvent.ACTION_UP && camera != null) {
                meterAt(e.getX(), e.getY());
                lastMeter = System.currentTimeMillis() + 3000;     // keep the user's spot for ~5 s
            }
            return true;
        });
        showMode();
        return root;
    }

    // ------------------------------------------------------------------------------------------ page life
    @Override void onShow() {
        Engine.get().listen(this);
        listenOrientation(true);
        if (!askedPerm) { askedPerm = true; a.needCamera(this::startCamera, this::showNoPermission); }
        else if (ContextCompat.checkSelfPermission(a, android.Manifest.permission.CAMERA) == android.content.pm.PackageManager.PERMISSION_GRANTED) startCamera();
        else showNoPermission();
    }

    @Override void onHide() {
        Engine.get().unlisten(this);
        listenOrientation(false);
        stopCamera();
    }

    @Override public void onEngine(Engine e) { showTip(null); }

    void setMode(int m) {
        if (m == mode) return;
        mode = m;
        showMode();
        if (provider != null && visible) bind();
        if (visible && !a.prefs.getBoolean("guide_" + guideKey(), false)) root.postDelayed(() -> { if (a.current() == this && visible) a.showGuide(this); }, 500);
    }

    private void showMode() {
        boolean lv = mode == LIVE;
        title.setText(lv ? R.string.se_live_camera : R.string.se_take_photo);
        modeLive.setBackground(lv ? a.getDrawable(R.drawable.mode_on) : null);
        modePhoto.setBackground(lv ? null : a.getDrawable(R.drawable.mode_on));
        modeLive.setTextColor(a.getColor(lv ? R.color.se_navy_950 : android.R.color.white));
        modePhoto.setTextColor(a.getColor(lv ? android.R.color.white : R.color.se_navy_950));
        lastBox.setVisibility(lv ? View.VISIBLE : View.INVISIBLE);
        side.setVisibility(lv ? View.VISIBLE : View.GONE);
        shutterIcon.setImageResource(lv ? (paused ? R.drawable.ic_play : R.drawable.ic_pause) : R.drawable.ic_camera);
        shutter.setContentDescription(str(lv ? (paused ? R.string.se_cam_resume : R.string.se_cam_pause) : R.string.se_take_photo));
        overlay.clear();
        overlay.setAim(true);
        stat.setText("");
        showTip(null);
    }

    private void setPaused(boolean p) {
        paused = p;
        live = mode == LIVE && !paused && camera != null;
        if (p) { overlay.clear(); clearVotes(); }
        showMode();
    }

    private void showNoPermission() {
        tip.setText(R.string.se_cam_no_perm);
        tip.setVisibility(View.VISIBLE);
    }

    /** one tip at a time over the camera; null = the default tip for the mode */
    private void showTip(String t) {
        if (tip == null) return;
        if (t == null) {
            Engine e = Engine.get();
            if (cameraError != null) t = cameraError;          // stays until the camera starts
            else if (e.state == Engine.LOADING) t = str(R.string.se_cam_tip_loading);
            else if (e.state == Engine.FAILED) t = str(R.string.se_engine_failed, e.error);
            else if (mode == PHOTO) t = str(R.string.se_cam_tip_photo);
            else if (paused) t = str(R.string.se_cam_tip_paused);
            else t = str(R.string.se_cam_tip_point);
        }
        tip.setText(t);
        tip.setVisibility(View.VISIBLE);
    }

    // ------------------------------------------------------------------------------------------ camera
    private void startCamera() {
        if (!visible || starting) return;
        starting = true;
        ListenableFuture<ProcessCameraProvider> f = ProcessCameraProvider.getInstance(a);
        f.addListener(() -> {
            starting = false;
            try {
                provider = f.get();
                if (visible) bind();
            } catch (Exception e) { cameraFailed(e); }
        }, ContextCompat.getMainExecutor(a));
    }

    @Override boolean rotates() { return true; }

    /** the display rotation (0, 90, 180, 270 as Surface.ROTATION_*): CameraX turns each frame upright with it */
    private int displayRotation() {
        android.view.Display d = a.getWindowManager().getDefaultDisplay();
        return d == null ? android.view.Surface.ROTATION_0 : d.getRotation();
    }

    /** how the phone is held (orientation sensor), as a Surface rotation; -1 = unknown (flat, or no sensor) */
    private volatile int heldRot = -1;
    private android.view.OrientationEventListener orient;

    /** frames for the engine (Live) and photos are turned upright for the way the phone is held, so plates stay
     *  upright for the unchanged models even when the screen does not turn (auto-rotate off) */
    private int analysisRotation() { return heldRot >= 0 ? heldRot : displayRotation(); }

    private void applyAnalysisRotation() {
        int r = analysisRotation();
        if (anUse != null) anUse.setTargetRotation(r);
        if (capture != null) capture.setTargetRotation(r);
        overlay.clear();
        Engine.get().worker.execute(this::clearVotes);     // box positions change; the votes belong to the engine thread
    }

    /** the screen turned: the preview follows it, without restarting the camera. Saved plates, the counter and the
     *  10 s repeat rule are kept; only the plate votes start again. */
    @Override void onRotate() {
        if (pvUse != null) pvUse.setTargetRotation(displayRotation());
        applyAnalysisRotation();
    }

    private void listenOrientation(boolean on) {
        if (on && orient == null) {
            orient = new android.view.OrientationEventListener(a) {
                @Override public void onOrientationChanged(int degrees) {
                    int r = Rot.fromOrientation(degrees);
                    if (r < 0 || r == heldRot) return;
                    heldRot = r;
                    applyAnalysisRotation();
                }
            };
        }
        if (orient == null) return;
        if (on && orient.canDetectOrientation()) orient.enable();
        else orient.disable();
    }

    /** clockwise turn from the frame the engine read to the preview on the screen (0 when the screen turns with the phone) */
    private int screenTurn(int frameRotationDegrees) {
        Camera c = camera;
        if (c == null) return 0;
        return Rot.frameToScreen(frameRotationDegrees, c.getCameraInfo().getSensorRotationDegrees(displayRotation()));
    }
    private volatile int lastTurn;
    private Preview pvUse;
    private ImageAnalysis anUse;

    private void bind() {
        try {
            provider.unbindAll();
            live = false;
            camera = null; capture = null;
            if (mode == LIVE) {
                ResolutionSelector rs = new ResolutionSelector.Builder()          // the V5 Live scan size
                        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                        .setResolutionStrategy(new ResolutionStrategy(new Size(1280, 720), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
                        .build();
                Preview pv = new Preview.Builder().setResolutionSelector(rs).setTargetRotation(displayRotation()).build();
                pv.setSurfaceProvider(preview.getSurfaceProvider());
                ImageAnalysis an = new ImageAnalysis.Builder().setResolutionSelector(rs).setTargetRotation(analysisRotation())
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888).build();
                an.setAnalyzer(Engine.get().worker, this::analyze);
                ImageCapture ic = new ImageCapture.Builder().setResolutionSelector(photoSize()).setTargetRotation(analysisRotation())
                        .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                        .setFlashMode(ImageCapture.FLASH_MODE_OFF).build();                // the side photo (the light stays as Live set it)
                try {
                    camera = provider.bindToLifecycle(a, CameraSelector.DEFAULT_BACK_CAMERA, pv, an, ic);
                    capture = ic;
                } catch (IllegalArgumentException e) {                                 // 3 streams too many for this camera:
                    Log.w("StreetEye", "Live without a photo stream", e);              // the side photo uses a Live frame
                    provider.unbindAll();
                    camera = provider.bindToLifecycle(a, CameraSelector.DEFAULT_BACK_CAMERA, pv, an);
                }
                pvUse = pv; anUse = an;
            } else {
                ResolutionSelector rs = photoSize();
                Preview pv = new Preview.Builder().setResolutionSelector(rs).setTargetRotation(displayRotation()).build();
                pv.setSurfaceProvider(preview.getSurfaceProvider());
                capture = new ImageCapture.Builder().setResolutionSelector(rs).setTargetRotation(analysisRotation())
                        .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                        .setFlashMode(ImageCapture.FLASH_MODE_AUTO).build();
                camera = provider.bindToLifecycle(a, CameraSelector.DEFAULT_BACK_CAMERA, pv, capture);
                pvUse = pv; anUse = null;
            }
            darkFrames = brightFrames = emptyFrames = smallFrames = 0; expBoosted = false; lux = -1; phoneNight = null;
            darkSince = brightSince = emptySince = smallSince = 0;
            clearVotes();
            readNightCaps();
            boolean flashUnit = camera.getCameraInfo().hasFlashUnit();
            torchBtn.setVisibility(flashUnit ? View.VISIBLE : View.GONE);
            if (mode == LIVE && flashUnit && !torchUserOff && Engine.nightNow()) setTorch(true);   // V5 Light: Auto at night
            else if (torchOn) setTorch(true);
            live = mode == LIVE && !paused;
            cameraError = null;
            showTip(null);
        } catch (Exception e) { cameraFailed(e); }
    }

    /** ~3 MP photos: enough for the 1600 px photo cap */
    private static ResolutionSelector photoSize() {
        return new ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(new ResolutionStrategy(new Size(2048, 1536), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER))
                .build();
    }

    /** A plain message for the user; the exception goes to the log (seen in BlueStacks, 9 Dec 2026: its fake camera
     *  reports an image format CameraX does not know, so the camera cannot start there). */
    private void cameraFailed(Exception e) {
        Log.e("StreetEye", "camera", e);
        cameraError = str(R.string.se_cam_error);
        showTip(null);
    }
    private String cameraError;

    private void stopCamera() {
        live = false;
        if (grabNext) { grabNext = false; snapDone(null, null); }
        clearVotes();
        if (provider != null) provider.unbindAll();
        camera = null; capture = null; torchOn = false; expBoosted = false; phoneNight = null;
        overlay.clear();
        torchBtn.setImageTintList(android.content.res.ColorStateList.valueOf(0xFFFFFFFF));
    }

    private void setTorch(boolean on) {
        Camera c = camera;
        if (c == null || !c.getCameraInfo().hasFlashUnit()) return;
        c.getCameraControl().enableTorch(on);
        torchOn = on;
        torchBtn.setImageTintList(android.content.res.ColorStateList.valueOf(on ? a.getColor(R.color.se_gold) : 0xFFFFFFFF));
        torchBtn.setBackground(on ? a.getDrawable(R.drawable.soft_circle) : a.getDrawable(R.drawable.ripple_round));
    }

    private void setExposure(boolean boost) {
        Camera c = camera;
        if (c == null || expBoosted == boost) return;
        try {
            androidx.camera.core.ExposureState es = c.getCameraInfo().getExposureState();
            if (!es.isExposureCompensationSupported()) return;
            c.getCameraControl().setExposureCompensationIndex(boost ? es.getExposureCompensationRange().getUpper() : 0);
            expBoosted = boost;
        } catch (Throwable e) { Log.e("StreetEye", "exposure", e); }
    }

    /** what the phone offers for night (V4): Camera2 scene NIGHT, and the AE fps range with the lowest minimum */
    @OptIn(markerClass = ExperimentalCamera2Interop.class)
    private void readNightCaps() {
        sceneNightOK = false; slowFps = null;
        try {
            Camera2CameraInfo ci = Camera2CameraInfo.from(camera.getCameraInfo());
            int[] modes = ci.getCameraCharacteristic(android.hardware.camera2.CameraCharacteristics.CONTROL_AVAILABLE_SCENE_MODES);
            if (modes != null) for (int m : modes) if (m == android.hardware.camera2.CameraMetadata.CONTROL_SCENE_MODE_NIGHT) sceneNightOK = true;
            android.util.Range<Integer>[] rs = ci.getCameraCharacteristic(android.hardware.camera2.CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
            if (rs != null) for (android.util.Range<Integer> r : rs)
                if (r.getUpper() >= 15 && (slowFps == null || r.getLower() < slowFps.getLower())) slowFps = r;
        } catch (Throwable e) { Log.e("StreetEye", "night caps", e); }
    }

    /** V4 phone night mode on a dark scene: scene NIGHT when the light is off, else only the slow auto-exposure range */
    @OptIn(markerClass = ExperimentalCamera2Interop.class)
    private void setPhoneNight(boolean on) {
        Camera c = camera;
        if (c == null) return;
        String want = !on ? null : (sceneNightOK && !torchOn) ? "night scene" : slowFps != null && slowFps.getLower() < 15 ? "long exposure" : null;
        if (java.util.Objects.equals(want, phoneNight)) return;
        try {
            Camera2CameraControl cc = Camera2CameraControl.from(c.getCameraControl());
            if (want == null) cc.clearCaptureRequestOptions();
            else {
                CaptureRequestOptions.Builder b = new CaptureRequestOptions.Builder();
                if (want.equals("night scene")) {
                    b.setCaptureRequestOption(android.hardware.camera2.CaptureRequest.CONTROL_MODE, android.hardware.camera2.CameraMetadata.CONTROL_MODE_USE_SCENE_MODE);
                    b.setCaptureRequestOption(android.hardware.camera2.CaptureRequest.CONTROL_SCENE_MODE, android.hardware.camera2.CameraMetadata.CONTROL_SCENE_MODE_NIGHT);
                }
                if (slowFps != null) b.setCaptureRequestOption(android.hardware.camera2.CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, slowFps);
                cc.setCaptureRequestOptions(b.build());
            }
            phoneNight = want;
        } catch (Throwable e) { Log.e("StreetEye", "phone night", e); }
    }

    private void meterAt(float vx, float vy) {
        Camera c = camera;
        if (c == null) return;
        try {
            androidx.camera.core.MeteringPoint pt = preview.getMeteringPointFactory().createPoint(vx, vy);
            c.getCameraControl().startFocusAndMetering(new androidx.camera.core.FocusMeteringAction.Builder(pt,
                    androidx.camera.core.FocusMeteringAction.FLAG_AF | androidx.camera.core.FocusMeteringAction.FLAG_AE)
                    .setAutoCancelDuration(3, java.util.concurrent.TimeUnit.SECONDS).build());
        } catch (Throwable e) { Log.e("StreetEye", "metering", e); }
    }

    private void meterOnPlate(Pipeline.Plate p, int w, int h) {
        if (preview.getWidth() == 0) return;
        float[] b = Rot.box(p.x1, p.y1, p.x2, p.y2, w, h, lastTurn);              // to the screen's view
        Pipeline.Plate q = new Pipeline.Plate();
        q.x1 = b[0]; q.y1 = b[1]; q.x2 = b[2]; q.y2 = b[3];
        p = q; w = (int) b[4]; h = (int) b[5];
        float vw = preview.getWidth(), vh = preview.getHeight(), s = Math.max(vw / w, vh / h);
        meterAt(((p.x1 + p.x2) / 2f - w / 2f) * s + vw / 2f, ((p.y1 + p.y2) / 2f - h / 2f) * s + vh / 2f);
    }

    /** V4 auto zoom: a small plate for ~1 s -> zoom so it is ~12 % of the frame width (x4 at most); none for ~4 s -> out */
    private void autoZoom(Pipeline.Plate small, int w) {
        smallFrames = small != null ? smallFrames + 1 : 0;
        smallSince = streak(small != null, smallSince, SystemClock.uptimeMillis());
        Camera c = camera;
        if (c == null || System.currentTimeMillis() - lastZoom < 1500) return;
        androidx.camera.core.ZoomState zs = c.getCameraInfo().getZoomState().getValue();
        if (zs == null) return;
        float z = zs.getZoomRatio(), zmax = Math.min(zs.getMaxZoomRatio(), 4f);
        if (held(smallFrames, 3, smallSince, 1000) && small != null && z < zmax) {
            float f = (small.x2 - small.x1) / w;
            c.getCameraControl().setZoomRatio(Math.min(zmax, z * Math.max(1.25f, Math.min(2f, 0.12f / Math.max(f, 0.01f)))));
            lastZoom = System.currentTimeMillis(); smallFrames = 0; smallSince = 0;
        } else if (held(emptyFrames, 12, emptySince, 4000) && z > zs.getMinZoomRatio() + 0.01f) {
            c.getCameraControl().setZoomRatio(Math.max(1f, zs.getMinZoomRatio()));
            lastZoom = System.currentTimeMillis();
        }
    }

    // ------------------------------------------------------------------------------------------ Live scan (engine thread)
    private void analyze(ImageProxy proxy) {
        try {
            if (grabNext && Engine.get().ready()) {                                   // the side photo, from this frame
                grabNext = false;
                readSnap(upright(proxy).copy(Bitmap.Config.ARGB_8888, true));
                return;
            }
            if (!live || !Engine.get().ready()) return;
            if (SystemClock.uptimeMillis() - lastFrameEnd < GAP_MS) return;          // frame skipping
            Bitmap frame = upright(proxy);
            int w = frame.getWidth(), h = frame.getHeight();
            int turn = screenTurn(proxy.getImageInfo().getRotationDegrees());
            lastTurn = turn;
            if (px == null || px.length != w * h) px = new int[w * h];
            frame.getPixels(px, 0, w, 0, 0, w, h);
            lux = Engine.frameLight(px, w, h);
            Pipeline.Result r = Engine.get().lpr.process(Img.fromArgb(px, w, h), LIVE_NIGHT_READING && Engine.nightNow(), LIVE_RETRY,
                    LIVE_HELPERS_ONLY_FOR_PLATES);
            if (!live) return;
            long now = System.currentTimeMillis();
            if (verifiedSeen.size() > 500 || doneTracks.size() > 500) { verifiedSeen.clear(); doneTracks.clear(); }
            List<FrameVote.Obs<Pipeline.Plate>> obs = new ArrayList<>(), bobs = new ArrayList<>();
            for (Pipeline.Plate p : r.plates) {
                String k = Vocab.normText(p.text);
                obs.add(new FrameVote.Obs<>(p.x1, p.y1, p.x2, p.y2, p.valid && !Engine.blurry(p), k, p.text, p));   // a blurry frame is no vote
                bobs.add(new FrameVote.Obs<>(p.x1, p.y1, p.x2, p.y2, p.valid && "verified".equals(p.status), k, p.text, p));
            }
            List<FrameVote.Done<Pipeline.Plate>> done = vote.update(obs, now), bdone = blurVote.update(bobs, now);
            List<Hit> hits = new ArrayList<>();
            for (FrameVote.Done<Pipeline.Plate> d : done) {                            // 3 sharp frames agree (V5 rule)
                Pipeline.Plate p = d.best; String tr = null;
                for (FrameVote.Obs<Pipeline.Plate> o : obs) if (o.confirmed && o.key.equals(d.key)) { p = o.payload; tr = o.track + "|" + o.key; }
                hits.add(new Hit(d.key, tr, p, false));
            }
            for (FrameVote.Obs<Pipeline.Plate> o : obs) {                               // or 2 sharp Verified frames
                if (!o.valid || o.confirmed || !"verified".equals(o.payload.status)) continue;
                String tr = o.track + "|" + o.key;
                if (verifiedSeen.merge(tr, 1, Integer::sum) >= VERIFIED_FRAMES) hits.add(new Hit(o.key, tr, o.payload, false));
            }
            for (FrameVote.Done<Pipeline.Plate> d : bdone) {                           // 2 Verified readings, blurry frames too
                Pipeline.Plate p = d.best;
                for (FrameVote.Obs<Pipeline.Plate> o : bobs) if (o.confirmed && o.key.equals(d.key)) p = o.payload;
                hits.add(new Hit(d.key, null, p, Engine.blurry(p)));
            }
            if (!hits.isEmpty()) save(hits, frame, r.night, now);
            List<PlateOverlay.Item> items = new ArrayList<>();
            for (int i = 0; i < obs.size(); i++) {
                FrameVote.Obs<Pipeline.Plate> o = obs.get(i), bo = bobs.get(i);
                Pipeline.Plate p = o.payload;
                PlateOverlay.Item it = new PlateOverlay.Item();
                float[] b = Rot.box(p.x1, p.y1, p.x2, p.y2, w, h, turn);       // to the screen's view
                it.x1 = b[0]; it.y1 = b[1]; it.x2 = b[2]; it.y2 = b[3]; it.status = p.status;
                String tr = o.track + "|" + o.key, tail;
                if (Engine.blurry(p)) tail = "  · " + str(R.string.se_cam_blurry)
                        + (bo.confirmed ? "  ✓" : bo.valid ? "  " + Ui.num(Math.min(bo.agree, bo.needed)) + "/" + Ui.num(bo.needed) : "");
                else if (o.confirmed || doneTracks.contains(tr)) tail = "  ✓";
                else if (o.valid && "verified".equals(p.status))
                    tail = "  " + Ui.num(Math.min(verifiedSeen.getOrDefault(tr, 0), VERIFIED_FRAMES)) + "/" + Ui.num(VERIFIED_FRAMES);
                else tail = p.valid ? "  " + Ui.num(Math.min(o.agree, o.needed)) + "/" + Ui.num(o.needed) : "";
                it.label = (p.text.isEmpty() ? "?" : p.text) + tail;
                items.add(it);
            }
            overlay.show(items, turn % 180 == 0 ? w : h, turn % 180 == 0 ? h : w);
            final double ms = r.msTotal;
            a.runOnUiThread(() -> { try { assist(r, w, h, ms); } catch (Throwable e) { Log.e("StreetEye", "assist", e); } });
        } catch (Throwable e) {
            Log.e("StreetEye", "frame", e);
            a.runOnUiThread(() -> stat.setText(Ui.err(e)));
        } finally {
            lastFrameEnd = SystemClock.uptimeMillis();
            proxy.close();
        }
    }

    /** the camera frame upright, in reused bitmaps (no new 3.7 MB bitmap per frame) */
    private Bitmap upright(ImageProxy proxy) {
        int w = proxy.getWidth(), h = proxy.getHeight(), rot = proxy.getImageInfo().getRotationDegrees();
        ImageProxy.PlaneProxy pl = proxy.getPlanes()[0];
        Bitmap in;
        if (pl.getPixelStride() == 4 && pl.getRowStride() == w * 4) {
            if (src == null || src.getWidth() != w || src.getHeight() != h) src = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
            ByteBuffer b = pl.getBuffer();
            b.rewind();
            src.copyPixelsFromBuffer(b);
            in = src;
        } else in = proxy.toBitmap();                                                 // padded rows: CameraX converts
        if (rot == 0) return in;
        int uw = rot % 180 == 0 ? w : h, uh = rot % 180 == 0 ? h : w;
        if (upright == null || upright.getWidth() != uw || upright.getHeight() != uh) {
            upright = Bitmap.createBitmap(uw, uh, Bitmap.Config.ARGB_8888);
            uprightCanvas = new Canvas(upright);
        }
        Matrix m = new Matrix();
        m.postRotate(rot);
        if (rot == 90) m.postTranslate(h, 0);
        else if (rot == 180) m.postTranslate(w, h);
        else if (rot == 270) m.postTranslate(0, w);
        uprightCanvas.drawBitmap(in, m, null);
        return upright;
    }

    /** engine thread: the plates to save from this frame. The same text is saved at most once per 10 s (a blurry one once
     *  per 30 s), except that a sharp Verified reading replaces a blurry record of the same plate from the last 2 minutes.
     *  The frame is copied once and saved on the io thread. */
    private void save(List<Hit> hits, Bitmap frame, boolean night, long now) {
        List<Hit> keep = new ArrayList<>();
        List<Saved> prevs = new ArrayList<>(), mine = new ArrayList<>();
        for (Hit h : hits) {
            if (h.track != null && doneTracks.contains(h.track)) continue;            // this text is done for this plate
            boolean twice = false;
            for (Hit k : keep) if (k.key.equals(h.key)) twice = true;
            if (twice) continue;
            if (h.track != null) doneTracks.add(h.track);
            Saved prev = recent.get(h.key);
            boolean upgrade = !h.blurry && prev != null && prev.blurry && "verified".equals(h.p.status) && now - prev.at < BLURRY_REPLACE_MS;
            if (!upgrade && prev != null && now - prev.at < (h.blurry ? 30_000 : 10_000)) continue;
            Saved s = new Saved(now, h.blurry);
            recent.put(h.key, s);
            keep.add(h); prevs.add(upgrade ? prev : null); mine.add(s);
        }
        if (keep.isEmpty()) return;
        final Bitmap original = frame.copy(Bitmap.Config.ARGB_8888, false);
        Ui.vibrate(a, 60);
        PlateStore st = PlateStore.get(a);
        Engine.get().io.execute(() -> {
            String rel = st.saveOriginal(original, now);
            try { saveRows(keep, prevs, mine, rel, night, now); }
            catch (PlateStore.SaveFailed e) { a.runOnUiThread(() -> Ui.toast(a, Ui.err(e))); }
        });
    }

    /** io thread: the database rows of one save (a full phone stops here with SaveFailed) */
    private void saveRows(List<Hit> keep, List<Saved> prevs, List<Saved> mine, String rel, boolean night, long now) {
        PlateStore st = PlateStore.get(a);
        for (int i = 0; i < keep.size(); i++) {
            Hit h = keep.get(i);
            Saved prev = prevs.get(i);
            boolean replaced = prev != null && prev.rowId > 0;
            Bitmap crop = Engine.toBitmap(h.p.crop);
            PlateStore.Row row = replaced ? st.replaceBlurry(prev.rowId, h.p, crop, rel, "live", "live camera", night, now)
                    : st.add(h.p, crop, rel, "live", "live camera", night, now, h.blurry);
            mine.get(i).rowId = row.id;
            a.runOnUiThread(() -> showLast(row, crop, replaced));
        }
    }

    private void showLast(PlateStore.Row r, Bitmap crop, boolean replaced) {
        if (!replaced) sessionSaved++;
        lastText.setText(r.text);
        lastSub.setText(Ui.time(r.ts) + "  ·  " + Ui.statusName(a, r.status) + (r.blurry ? "  ·  " + str(R.string.se_cam_blurry) : "")
                + "  ·  " + str(replaced ? R.string.se_cam_replaced : R.string.se_cam_tap_open));
        lastImg.setImageBitmap(crop);
        lastBox.setTag(r.id);
        count.setText(a.getResources().getQuantityString(R.plurals.se_cam_saved, sessionSaved, sessionSaved));
        lastBox.animate().scaleX(1.03f).scaleY(1.03f).setDuration(110).withEndAction(() -> lastBox.animate().scaleX(1f).scaleY(1f).setDuration(110).start()).start();
    }

    /** UI thread after each frame: light, exposure, zoom, metering, one tip (V4 low-light assist, all automatic) */
    private void assist(Pipeline.Result r, int w, int h, double ms) {
        if (!live) return;
        boolean dark = lux >= 0 && lux < Engine.DARK_LUX;
        darkFrames = dark ? darkFrames + 1 : 0;
        brightFrames = dark ? 0 : brightFrames + 1;
        emptyFrames = r.plates.isEmpty() ? emptyFrames + 1 : 0;
        long up = SystemClock.uptimeMillis();
        darkSince = streak(dark, darkSince, up); brightSince = streak(!dark, brightSince, up);
        emptySince = streak(r.plates.isEmpty(), emptySince, up);
        boolean darkHeld = held(darkFrames, 3, darkSince, 1000);
        Camera c = camera;
        boolean hasFlash = c != null && c.getCameraInfo().hasFlashUnit();
        if (hasFlash && !torchOn && !torchUserOff && darkHeld) { setTorch(true); Ui.toast(a, str(R.string.se_cam_dark_toast)); }
        if (darkHeld) { setExposure(true); setPhoneNight(true); }
        else if (held(brightFrames, 15, brightSince, 5000) && !torchOn) { setExposure(false); setPhoneNight(false); }
        Pipeline.Plate small = null, review = null, blur = null;
        for (Pipeline.Plate p : r.plates) {
            if (p.x2 - p.x1 < 0.06f * w) small = p;
            if ("review".equals(p.status)) review = p;
            if (Engine.blurry(p)) blur = p;
        }
        autoZoom(small, w);
        overlay.setAim(r.plates.isEmpty());
        String t = null;
        if (dark && !hasFlash && held(emptyFrames, 6, emptySince, 2000)) t = str(R.string.se_cam_tip_dark_nolight);
        else if (dark && held(emptyFrames, 9, emptySince, 3000)) t = str(R.string.se_cam_tip_dark);
        else if (small != null) t = str(R.string.se_cam_tip_far);
        else if (blur != null) t = str(R.string.se_cam_tip_blur);
        else if (review != null) t = str(R.string.se_cam_tip_review);
        else if (!r.plates.isEmpty()) t = str(R.string.se_cam_tip_found);
        showTip(t);
        androidx.camera.core.ZoomState zs = c == null ? null : c.getCameraInfo().getZoomState().getValue();
        stat.setText(str(R.string.se_cam_ms, ms) + (r.night ? " · " + str(R.string.se_night_reading) : "") + (r.darkZoom ? " · " + str(R.string.se_cam_dark_zoom) : "")
                + (zs != null && zs.getZoomRatio() > 1.01f ? " · " + str(R.string.se_cam_zoom, zs.getZoomRatio()) : ""));
        long now = System.currentTimeMillis();
        if (!r.plates.isEmpty() && now - lastMeter > 2000) { lastMeter = now; meterOnPlate(r.plates.get(0), w, h); }
    }

    // ------------------------------------------------------------------------------------------ Photo
    private void takePhoto() {
        ImageCapture ic = capture;
        if (ic == null) return;
        if (!Engine.get().ready()) { Ui.toast(a, str(R.string.se_cam_wait_engine)); return; }
        flash.setAlpha(0.8f);
        flash.animate().alpha(0f).setDuration(260).start();
        busyText.setText(R.string.se_cam_taking);
        busy.setVisibility(View.VISIBLE);
        ic.takePicture(Engine.get().io, new ImageCapture.OnImageCapturedCallback() {
            @Override public void onCaptureSuccess(@NonNull ImageProxy img) {
                Bitmap bm;
                try { bm = photoBitmap(img); }
                catch (Throwable e) {
                    a.runOnUiThread(() -> { busy.setVisibility(View.GONE); Ui.toast(a, str(R.string.se_cam_photo_failed, Ui.err(e))); });
                    return;
                } finally { img.close(); }
                final Bitmap photo = bm;
                a.runOnUiThread(() -> { busy.setVisibility(View.GONE); a.push(new ResultScreen(a, null, photo, "photo", "camera photo")); });
            }
            @Override public void onError(@NonNull ImageCaptureException e) {
                a.runOnUiThread(() -> { busy.setVisibility(View.GONE); Ui.toast(a, str(R.string.se_cam_photo_failed, e.getMessage())); });
            }
        });
    }

    /** a taken photo, upright, at most Ui.MAX_PHOTO px, mutable ARGB (the caller closes img) */
    private static Bitmap photoBitmap(ImageProxy img) {
        Bitmap bm = Ui.fit(Ui.rotate(img.toBitmap(), img.getImageInfo().getRotationDegrees()), Ui.MAX_PHOTO);
        if (!bm.isMutable() || bm.getConfig() != Bitmap.Config.ARGB_8888) bm = bm.copy(Bitmap.Config.ARGB_8888, true);
        return bm;
    }

    // ------------------------------------------------------------------------------------------ side photo in Live
    /** the side button sits on the right, in the middle of the free space between the top texts and the bottom panel
     *  (portrait and landscape) */
    private void placeSide() {
        View top = (View) stat.getParent(), bottom = find(R.id.cam_bottom);
        float from = top.getTop() + stat.getBottom(), to = bottom.getTop() + lastBox.getTop();
        float y = Math.max(from, (from + to - side.getHeight()) / 2f);
        if (Math.abs(side.getTranslationY() - y) > 0.5f) side.setTranslationY(y);
    }

    /** Live: take a photo without leaving Live (user, 10 Dec 2026). The photo is read like Take photo (the full reading)
     *  on the engine thread between Live frames, and each plate in it is saved with the photo; Live goes on. A camera
     *  that cannot give Live and photos together gives the next Live frame instead. */
    private void snapInLive() {
        if (snapping || camera == null) return;
        if (!Engine.get().ready()) { Ui.toast(a, str(R.string.se_cam_wait_engine)); return; }
        snapping = true;
        snapBusy.setVisibility(View.VISIBLE);
        flash.setAlpha(0.6f);
        flash.animate().alpha(0f).setDuration(220).start();
        Ui.vibrate(a, 30);
        ImageCapture ic = capture;
        if (ic == null) { grabSoon(); return; }
        ic.takePicture(Engine.get().io, new ImageCapture.OnImageCapturedCallback() {
            @Override public void onCaptureSuccess(@NonNull ImageProxy img) {
                Bitmap bm;
                try { bm = photoBitmap(img); }
                catch (Throwable e) { a.runOnUiThread(() -> snapFailed(e)); return; }
                finally { img.close(); }
                final Bitmap photo = bm;
                Engine.get().worker.execute(() -> readSnap(photo));
            }
            @Override public void onError(@NonNull ImageCaptureException e) {
                Log.w("StreetEye", "side photo: a Live frame instead", e);
                a.runOnUiThread(() -> { if (camera == null) snapDone(null, null); else grabSoon(); });
            }
        });
    }

    /** the next Live frame becomes the photo; if none comes in 5 s (the camera stopped) the button is freed */
    private void grabSoon() {
        grabNext = true;
        root.postDelayed(() -> {
            if (!grabNext) return;
            grabNext = false;
            if (visible) snapFailed(new IllegalStateException(str(R.string.se_cam_error)));
            else snapDone(null, null);
        }, 5000);
    }

    /** engine thread: read the side photo, mark its texts as just saved (Live does not save them again for 10 s), save
     *  each plate with the photo on the io thread */
    private void readSnap(Bitmap bm) {
        try {
            int w = bm.getWidth(), h = bm.getHeight();
            int[] p = new int[w * h];
            bm.getPixels(p, 0, w, 0, 0, w, h);
            Pipeline.Result r = Engine.get().lpr.process(Img.fromArgb(p, w, h), Engine.nightNow());
            long now = System.currentTimeMillis();
            if (r.plates.isEmpty()) { a.runOnUiThread(() -> snapDone(new ArrayList<>(), null)); return; }
            for (Pipeline.Plate pl : r.plates) recent.put(Vocab.normText(pl.text), new Saved(now, false));
            PlateStore st = PlateStore.get(a);
            Engine.get().io.execute(() -> {
                try {
                    String orig = st.saveOriginal(bm, now);
                    List<PlateStore.Row> rows = new ArrayList<>();
                    Bitmap crop = null;
                    for (Pipeline.Plate pl : r.plates) {
                        crop = Engine.toBitmap(pl.crop);
                        rows.add(st.add(pl, crop, orig, "photo", "camera photo", r.night, now));
                    }
                    final Bitmap last = crop;
                    a.runOnUiThread(() -> snapDone(rows, last));
                } catch (Throwable e) { Log.e("StreetEye", "side photo save", e); a.runOnUiThread(() -> snapFailed(e)); }
            });
        } catch (Throwable e) {
            Log.e("StreetEye", "side photo", e);
            a.runOnUiThread(() -> snapFailed(e));
        }
    }

    /** UI thread: the side photo is done; rows null = given up (camera stopped) */
    private void snapDone(List<PlateStore.Row> rows, Bitmap lastCrop) {
        snapping = false;
        snapBusy.setVisibility(View.GONE);
        if (rows == null) return;
        if (rows.isEmpty()) { Ui.toast(a, str(R.string.se_cam_snap_none)); return; }
        sessionSaved += rows.size() - 1;
        showLast(rows.get(rows.size() - 1), lastCrop, false);
        Ui.toast(a, a.getResources().getQuantityString(R.plurals.se_cam_snap_saved, rows.size(), rows.size()));
    }

    private void snapFailed(Throwable e) {
        snapping = false;
        snapBusy.setVisibility(View.GONE);
        Ui.toast(a, str(R.string.se_cam_photo_failed, Ui.err(e)));
    }

    @Override void onDestroy() {
        src = null; upright = null; uprightCanvas = null; px = null;
    }

    @Override List<CoachMarks.Step> guide() {
        List<CoachMarks.Step> s = new ArrayList<>();
        if (mode == LIVE) {
            s.add(step(tip, R.drawable.ic_info, str(R.string.se_g_cam_tips_t),
                    str(R.string.se_g_cam_tips)));
            s.add(step(overlay, R.drawable.ic_live, str(R.string.se_g_cam_point_t),
                    str(R.string.se_g_cam_point)));
            s.add(step(lastBox, R.drawable.ic_plate, str(R.string.se_g_cam_last_t),
                    str(R.string.se_g_cam_last)));
            s.add(step(shutter, R.drawable.ic_pause, str(R.string.se_g_cam_pause_t),
                    str(R.string.se_g_cam_pause)));
            s.add(step(snap, R.drawable.ic_camera, str(R.string.se_g_cam_snap_t), str(R.string.se_g_cam_snap)));
            s.add(step(find(R.id.cam_modes), R.drawable.ic_camera, str(R.string.se_g_cam_modes_t),
                    str(R.string.se_g_cam_modes_live)));
            s.add(step(torchBtn, R.drawable.ic_torch, str(R.string.se_cam_light_desc), str(R.string.se_g_cam_light)));
        } else {
            s.add(step(shutter, R.drawable.ic_camera, str(R.string.se_g_cam_shoot_t),
                    str(R.string.se_g_cam_shoot)));
            s.add(step(gallery, R.drawable.ic_gallery, str(R.string.se_from_gallery), str(R.string.se_g_cam_gallery)));
            s.add(step(find(R.id.cam_modes), R.drawable.ic_live, str(R.string.se_g_cam_modes_t),
                    str(R.string.se_g_cam_modes_photo)));
        }
        return s;
    }
}
