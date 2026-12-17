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

import bd.nsu.banglalpr.BuildConfig;
import bd.nsu.banglalpr.R;
import bd.nsu.banglalpr.core.FrameVote;
import bd.nsu.banglalpr.core.Img;
import bd.nsu.banglalpr.core.Pipeline;
import bd.nsu.banglalpr.core.Vocab;

/**
 * The camera page: Live scan (each frame read; every Verified reading saved at once as check 1, 2, 3 of its plate,
 * other readings once 3 frames of the same box read the same text) and Photo (one picture, then the Result page). Live also has a side button that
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
 * on the found plate; blurry frames are shown but do not vote.
 * Zoom and frame rate by hand (user, 10 Dec 2026, after a street video where the auto zoom went to 4x and lost the
 * passing car): + and − buttons and two fingers ({@link LiveZoom}), and an FPS button for Live: Auto, or 10, 15, 30,
 * 45, 60 ({@link LiveFps}: the camera runs the nearest rate it offers, Live reads at most that many frames a second).
 * The app no longer zooms by itself.
 * Street Eye Auto only (BuildConfig.AUTO_PHOTO, 10 Dec 2026): when Live sees a plate it cannot verify, a full photo is
 * taken by itself and read like Take photo ({@link AutoPhoto}); the switch under the side photo button turns it off.
 * Street Eye only (BuildConfig.LIVE_V2, 11 Dec 2026; Street Eye Auto keeps the rules above): one record per plate
 * number per 45 s (20 s until 1.3), the best reading kept ({@link LiveBest}); "Moving cars": a 1/500 s shutter with a higher ISO where
 * the camera allows it ({@link Shutter}); Live frames of 1920x1080 (1280x720 on low-memory phones), so the plate is
 * found on the detector's small copy and read from the full-size frame.
 * Street Eye 1.2 (BuildConfig.LOCATION_NOTES, 16 Dec 2026): while this page is open the phone's location is followed
 * ({@link Where}); every plate saved here (Live, the side photo, Take photo) keeps the newest fix of the last 2 min. The
 * location chip in the top bar shows its accuracy, or Off (tap: allow it / switch it on).
 * Street Eye 1.4 (BuildConfig.VIDEO_MODE, COUNT_ON_RECORDS, 16 Dec 2026, user): a third tab, Video: the shutter starts
 * and stops a video with sound ({@link VideoRec}, saved in the phone gallery, Movies/Street Eye) while the frames are
 * read and plates saved as in Live; a camera that cannot do both records only (a tip says so). The plates saved since
 * the camera opened show under the Records button instead of in the Live card.
 * Street Eye 1.5 (BuildConfig.PHONE_CAMERA_UI, 17 Dec 2026, user): laid out like a phone camera: no aim corners; a
 * small button by the shutter takes a plain photo into the phone gallery (Pictures/Street Eye, {@link GalleryShots}),
 * which is not read; the gallery button shows the newest photo or video Street Eye saved there and opens it; the zoom
 * is a slider above the tabs ({@link ZoomBar}); "Moving cars" is a chip in the top bar.
 */
final class CameraScreen extends Screen implements Engine.Listener {
    static final int LIVE = 0, PHOTO = 1, VIDEO = 2;    // VIDEO: Street Eye 1.4 only (BuildConfig.VIDEO_MODE)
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
    /** the Live save rules (10 Dec 2026, user):
     *  - a Verified reading (the two V5 readers agree), sharp or blurry, is saved at once with its own picture, as
     *    check 1, 2, 3 of its plate number ({@link LiveChecks}); blurry ones are marked blurry and kept;
     *  - a Likely or Check-manually reading is saved after 3 sharp frames with the same text (the V5 rule; the user
     *    chose to keep 3 for these after a test with 2 saved a wrong text), at most once per 10 s. */
    static final int TEXT_FRAMES = 3;

    private int mode;
    private PreviewView preview;
    private PlateOverlay overlay;
    private TextView title, tip, stat, lastText, lastSub, count, modeLive, modePhoto, busyText, zoomText, fpsBtn;
    private ImageView torchBtn, lastImg, shutterIcon;
    private View lastBox, busy, flash, shutter, gallery, side, snap, snapBusy, zoomCol, zoomIn, zoomOut;
    /** the side photo in Live: being taken or read; grabNext = use the next Live frame (no photo stream on this camera) */
    private volatile boolean snapping, grabNext;

    private ProcessCameraProvider provider;
    private volatile Camera camera;
    private volatile ImageCapture capture;
    private volatile boolean live;          // reading frames now (Live mode, page shown, not paused)
    private boolean paused, starting, askedPerm, torchOn, torchUserOff, expBoosted, sceneNightOK;
    private android.util.Range<Integer> slowFps;
    private String phoneNight;
    private volatile float lux = -1;
    private int darkFrames, brightFrames, emptyFrames, sessionSaved;
    /** when each streak began (uptime ms, 0 = none). The assist rules below were set in frames when a V5 Live frame took
     *  ~0.35 s; Live frames are now ~6x faster, so each rule also needs the time it took in V5 (9 Dec 2026), or the
     *  light, zoom and tips would change ~6x sooner (the zoom went in and out in the USB camera test) */
    private long darkSince, brightSince, emptySince;

    private static long streak(boolean on, long since, long now) { return on ? (since == 0 ? now : since) : 0; }
    private static boolean held(int frames, int n, long since, long ms) { return frames >= n && since != 0 && SystemClock.uptimeMillis() - since >= ms; }
    private long lastMeter, lastFrameEnd, lastReadAt, lastReadStart;
    /** time between two read Live frames (smoothed, engine thread), shown as frames read a second */
    private volatile float readMs;
    /** the zoom the user chose (kept while the page is open; set again when the camera starts) */
    private float zoomWant = 1f;
    private boolean pinched;
    /** Street Eye Auto: the auto photo is on (kept in "auto_photo"), one is being taken or read, when the last one ended */
    private volatile boolean autoOn, autoBusy;
    private volatile long autoEnd;
    private TextView autoBtn;
    /** Street Eye (LIVE_V2): one record per plate per 45 s (1.3; was 20 s) */
    private final LiveBest best = new LiveBest();
    /** Street Eye (LIVE_V2), "Moving cars": the switch (kept in "moving_cars", On at first), whether this camera takes
     *  a manual shutter and its ranges, the auto exposure's last choice and the last frame's values (camera thread),
     *  the manual exposure now {ns, ISO} (null = the phone's auto exposure) and its feedback state (UI thread) */
    private volatile boolean movingOn;
    private boolean manualOK;
    private long expMin, expMax;
    private int isoMin, isoMax;
    private volatile long aeNs, shotNs;
    private volatile int aeIso, shotIso;
    private volatile long[] manual;
    private double manualLight;
    private float manualWant;
    private long shutterAt, manualOffUntil;
    private TextView movingBtn;
    /** Street Eye 1.2: the location chip; it is refreshed with each fix and every 5 s (a fix gets too old) */
    private TextView locChip;
    /** Street Eye 1.4: the Video tab, the REC time chip, the saved count under Records; the recorder (null in Street
     *  Eye Auto); videoOnly = this camera could not bind the frame reader next to the video (no reading in Video) */
    private TextView modeVideo, recChip, recordsCount;
    private final VideoRec video = BuildConfig.VIDEO_MODE ? new VideoRec() : null;
    private boolean videoOnly;
    private android.content.res.ColorStateList shutterTint;
    /** a record tap that asked for a permission first (the dialog pauses the app and stops the camera): when, so the
     *  camera starts the video once it is bound again (within 15 s) */
    private long recordAskedAt;
    /** Street Eye 1.5 (PHONE_CAMERA_UI): the plain photo button by the shutter, its busy ring and its twin space left of
     *  the shutter (so the shutter stays in the middle); the zoom bar; the newest gallery photo or video (null = none);
     *  a photo being saved; grabPlain = save the next Live frame (no photo stream on this camera); shotAskedAt = a photo
     *  tap that asked for the storage permission first, so the photo is taken once the camera is back (within 15 s) */
    private View shot, shotBusy, shotSpace;
    private ZoomBar zoomBar;
    private GalleryShots.Item lastMedia;
    private volatile boolean shooting, grabPlain;
    private long shotAskedAt;
    private final Runnable locTick = new Runnable() {
        @Override public void run() { showLoc(); if (visible && root != null) root.postDelayed(this, 5000); }
    };
    private android.view.ScaleGestureDetector pinch;
    /** the Live FPS the user chose (0 = Auto, the phone decides), the camera range used for it (null = none), the
     *  ranges this camera offers, and the shortest time between two read frames for it */
    private int userFps;
    private android.util.Range<Integer> userRange;
    private final List<android.util.Range<Integer>> camRanges = new ArrayList<>();
    private volatile int readGapMs;
    private final FrameVote<Pipeline.Plate> vote = new FrameVote<>(TEXT_FRAMES, 8, 2000, 0.3f);   // other readings, sharp frames
    private final LiveChecks checks = new LiveChecks();                         // Verified readings: check 1, 2, 3
    private final Map<String, Long> recent = new HashMap<>();                   // text -> last 3-frame save of it

    /** a plate to save from this frame; check = its Verified check number (0 = saved by the 3-frame rule). Street Eye
     *  (LIVE_V2): rec = its 45 s record, better = replace that record, from = the record's grade before (Live card) */
    static final class Hit {
        final Pipeline.Plate p; final boolean blurry; final int check;
        LiveBest.Rec rec; boolean better; String from;
        Hit(Pipeline.Plate p, boolean blurry, int check) { this.p = p; this.blurry = blurry; this.check = check; }
        Hit(Pipeline.Plate p, boolean blurry, int check, LiveBest.Rec rec, boolean better, String from) {
            this(p, blurry, check); this.rec = rec; this.better = better; this.from = from;
        }
    }

    /** the box votes start again (turn, pause, camera bound); the Verified checks of each number run on by time */
    private void clearVotes() { vote.clear(); }
    // reused frame memory (engine thread only)
    private Bitmap src, upright;
    private Canvas uprightCanvas;
    private int[] px;

    CameraScreen(StreetEyeActivity a, int mode) { super(a); this.mode = mode; }

    @Override String guideKey() {
        String k = mode == LIVE ? "camera_live" : mode == VIDEO ? "camera_video" : "camera_photo";
        return BuildConfig.PHONE_CAMERA_UI ? k + "_15" : k;            // 1.5: the new layout's guide runs once more
    }

    /** frames are read in this mode: Live, and Video where the camera gives frames next to the video (1.4) */
    private boolean reads() { return mode == LIVE || (mode == VIDEO && !videoOnly); }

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
        zoomCol = find(R.id.cam_zoom); zoomIn = find(R.id.cam_zoom_in); zoomOut = find(R.id.cam_zoom_out);
        zoomText = find(R.id.cam_zoom_text); fpsBtn = find(R.id.cam_fps);
        zoomIn.setOnClickListener(v -> setZoom(LiveZoom.next(zoomWant, +1)));
        zoomOut.setOnClickListener(v -> setZoom(LiveZoom.next(zoomWant, -1)));
        zoomText.setOnClickListener(v -> setZoom(1f));
        zoomBar = find(R.id.cam_zoombar);
        shot = find(R.id.cam_shot); shotBusy = find(R.id.cam_shot_busy); shotSpace = find(R.id.cam_shot_space);
        if (BuildConfig.PHONE_CAMERA_UI) {                             // Street Eye 1.5: the phone-camera layout
            zoomBar.setListener(this::setZoom);
            shot.setOnClickListener(v -> shotTap());
            shotSpace.setVisibility(View.INVISIBLE);                   // keeps the shutter in the middle
        }
        fpsBtn.setOnClickListener(v -> chooseFps());
        autoBtn = find(R.id.cam_auto);
        autoOn = BuildConfig.AUTO_PHOTO && a.prefs.getBoolean("auto_photo", true);
        autoBtn.setOnClickListener(v -> {
            autoOn = !autoOn;
            a.prefs.edit().putBoolean("auto_photo", autoOn).apply();
            showAuto();
            Ui.toast(a, str(autoOn ? R.string.se_cam_auto_toast_on : R.string.se_cam_auto_toast_off));
        });
        movingBtn = find(BuildConfig.PHONE_CAMERA_UI ? R.id.cam_moving_top : R.id.cam_moving);   // 1.5: in the top bar
        movingOn = BuildConfig.LIVE_V2 && a.prefs.getBoolean("moving_cars", true);
        movingBtn.setOnClickListener(v -> {
            if (camera != null && !manualOK) { Ui.toast(a, str(R.string.se_cam_moving_none)); return; }
            movingOn = !movingOn;
            a.prefs.edit().putBoolean("moving_cars", movingOn).apply();
            showMoving();
            Ui.toast(a, str(movingOn ? R.string.se_cam_moving_toast_on : R.string.se_cam_moving_toast_off));
            shutterAt = 0;
        });
        if (BuildConfig.LIVE_V2) lastSub.setText(R.string.se_cam_rule_v2);
        locChip = find(R.id.cam_loc);
        if (BuildConfig.LOCATION_NOTES) {
            locChip.setVisibility(View.VISIBLE);
            locChip.setOnClickListener(v -> locTap());
        }
        pinch = new android.view.ScaleGestureDetector(a, new android.view.ScaleGestureDetector.SimpleOnScaleGestureListener() {
            @Override public boolean onScale(android.view.ScaleGestureDetector d) { pinched = true; setZoom(zoomWant * d.getScaleFactor()); return true; }
        });
        setZoom(zoomWant);
        root.addOnLayoutChangeListener((v, l, t, r, b, ol, ot, or, ob) -> placeSide());
        preview.setScaleType(PreviewView.ScaleType.FILL_CENTER);
        preview.setImplementationMode(PreviewView.ImplementationMode.PERFORMANCE);
        find(R.id.cam_back).setOnClickListener(v -> a.back());
        find(R.id.cam_info).setOnClickListener(v -> a.showGuide(this));
        find(R.id.cam_records).setOnClickListener(v -> a.tab(2));
        modeVideo = find(R.id.cam_mode_video); recChip = find(R.id.cam_rec); recordsCount = find(R.id.cam_records_count);
        shutterTint = shutterIcon.getImageTintList();
        if (BuildConfig.VIDEO_MODE) {                                  // Street Eye 1.4: the Video tab
            modeVideo.setVisibility(View.VISIBLE);
            modeVideo.setOnClickListener(v -> setMode(VIDEO));
        }
        if (BuildConfig.COUNT_ON_RECORDS) {                            // Street Eye 1.4: the count under Records only
            count.setVisibility(View.GONE);
            recordsCount.setVisibility(View.VISIBLE);
            recordsCount.setOnClickListener(v -> a.tab(2));
            recordsCount.setContentDescription(str(R.string.se_cam_records_count_desc));
            showCount();
        }
        gallery.setOnClickListener(v -> galleryTap());
        torchBtn.setOnClickListener(v -> { torchUserOff = torchOn; setTorch(!torchOn); });
        modeLive.setOnClickListener(v -> setMode(LIVE));
        modePhoto.setOnClickListener(v -> setMode(PHOTO));
        shutter.setOnClickListener(v -> { if (mode == PHOTO) takePhoto(); else if (mode == VIDEO) recordTap(); else setPaused(!paused); });
        lastBox.setOnClickListener(v -> { Object id = lastBox.getTag(); if (id instanceof Long) a.push(new RecordScreen(a, (Long) id)); });
        overlay.setOnTouchListener((v, e) -> {                   // two fingers zoom; a tap focuses + meters on that spot
            pinch.onTouchEvent(e);
            if (e.getActionMasked() == MotionEvent.ACTION_DOWN) pinched = false;
            if (e.getActionMasked() == MotionEvent.ACTION_UP && !pinched && camera != null) {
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
        if (BuildConfig.LOCATION_NOTES) {
            Where w = Where.get(a);
            w.onChange = this::showLoc;
            w.start();
            root.removeCallbacks(locTick);
            locTick.run();
        }
        refreshThumb();
        if (!askedPerm) { askedPerm = true; a.needCamera(() -> { startCamera(); askLocationOnce(); }, this::showNoPermission); }
        else if (ContextCompat.checkSelfPermission(a, android.Manifest.permission.CAMERA) == android.content.pm.PackageManager.PERMISSION_GRANTED) startCamera();
        else showNoPermission();
    }

    @Override void onHide() {
        Engine.get().unlisten(this);
        listenOrientation(false);
        stopCamera();
        if (BuildConfig.LOCATION_NOTES) {
            root.removeCallbacks(locTick);
            Where w = Where.get(a);
            if (w.onChange != null) w.onChange = null;
            w.stop();
        }
    }

    // ------------------------------------------------------------------------------------------ location (1.2)
    /** the place for a plate saved now (any thread): the newest fix of the last 2 min, or null */
    private Where.Fix place() { return BuildConfig.LOCATION_NOTES ? Where.get(a).now() : null; }

    /** the first time the camera opens (after the camera permission): ask for the location once; later only the chip asks */
    private void askLocationOnce() {
        if (!BuildConfig.LOCATION_NOTES || Where.allowed(a) || a.prefs.getBoolean("loc_asked", false)) return;
        a.needLocation(() -> { Where.get(a).retry(); showLoc(); });
    }

    /** the chip: Off (no permission or location off), … (looking for a fix), or the fix's accuracy */
    private void showLoc() {
        if (!BuildConfig.LOCATION_NOTES || locChip == null) return;
        Where w = Where.get(a);
        Where.Fix f = w.now();
        boolean on = Where.allowed(a) && w.enabled();
        String t = !on ? str(R.string.se_loc_chip_off) : f == null ? str(R.string.se_loc_chip_wait)
                : f.acc >= 0 ? str(R.string.se_loc_chip_acc, Ui.num(Math.max(1, Math.round(f.acc)))) : str(R.string.se_loc_chip_on);
        locChip.setText(t);
        locChip.setAlpha(on && f != null ? 1f : 0.7f);
        locChip.setContentDescription(str(R.string.se_loc_chip_desc) + ": " + t);
    }

    private void locTap() {
        Where w = Where.get(a);
        if (!Where.allowed(a)) {
            boolean ask = a.canAskLocation();
            new android.app.AlertDialog.Builder(a).setTitle(R.string.se_loc_ask_t)
                    .setMessage(ask ? R.string.se_loc_ask_msg : R.string.se_loc_denied_msg)
                    .setPositiveButton(ask ? R.string.se_loc_allow : R.string.se_loc_open_settings, (d, x) -> {
                        if (ask) a.needLocation(() -> { w.retry(); showLoc(); }); else a.openAppSettings();
                    })
                    .setNegativeButton(R.string.se_loc_not_now, null).show();
        } else if (!w.enabled()) {
            new android.app.AlertDialog.Builder(a).setTitle(R.string.se_loc_off_t).setMessage(R.string.se_loc_off_msg)
                    .setPositiveButton(R.string.se_loc_open_settings, (d, x) -> {
                        try { a.startActivity(new android.content.Intent(android.provider.Settings.ACTION_LOCATION_SOURCE_SETTINGS)); }
                        catch (Exception e) { Ui.toast(a, str(R.string.se_loc_off_msg)); }
                    })
                    .setNegativeButton(R.string.se_loc_not_now, null).show();
        } else {
            Where.Fix f = w.now();
            Ui.toast(a, f == null ? str(R.string.se_loc_wait_toast)
                    : str(R.string.se_loc_on_toast, f.acc >= 0 ? Ui.num(Math.max(1, Math.round(f.acc))) : "?"));
        }
    }

    @Override public void onEngine(Engine e) { showTip(null); }

    void setMode(int m) {
        if (m == mode) return;
        if (m == VIDEO && !BuildConfig.VIDEO_MODE) return;
        if (video != null) video.stop();                               // a video being recorded is saved first
        recordAskedAt = 0;
        mode = m;
        if (m == VIDEO) paused = false;                                // Video reads all the time (the shutter records)
        showMode();
        if (provider != null && visible) bind();
        if (visible && !a.prefs.getBoolean("guide_" + guideKey(), false)) root.postDelayed(() -> { if (a.current() == this && visible) a.showGuide(this); }, 500);
    }

    private void showMode() {
        boolean lv = mode == LIVE, vd = mode == VIDEO;
        title.setText(lv ? R.string.se_live_camera : vd ? R.string.se_record_video : R.string.se_take_photo);
        modeTab(modeLive, lv);
        modeTab(modePhoto, mode == PHOTO);
        modeTab(modeVideo, vd);
        lastBox.setVisibility(lv || vd ? View.VISIBLE : View.INVISIBLE);
        side.setVisibility(lv && !BuildConfig.PHONE_CAMERA_UI ? View.VISIBLE : View.GONE);
        if (BuildConfig.PHONE_CAMERA_UI) shot.setVisibility(lv ? View.VISIBLE : View.INVISIBLE);   // 1.5: Live only
        showFps();
        showAuto();
        showMoving();
        boolean rec = vd && video != null && video.recording();
        shutterIcon.setImageResource(lv ? (paused ? R.drawable.ic_play : R.drawable.ic_pause) : vd ? (rec ? R.drawable.ic_stop : R.drawable.ic_rec) : R.drawable.ic_camera);
        shutterIcon.setImageTintList(vd ? null : shutterTint);        // the record dot and stop square stay red
        shutter.setContentDescription(str(lv ? (paused ? R.string.se_cam_resume : R.string.se_cam_pause)
                : vd ? (rec ? R.string.se_cam_rec_stop : R.string.se_cam_rec_start) : R.string.se_take_photo));
        if (!rec && recChip != null) recChip.setVisibility(View.GONE);
        overlay.clear();
        overlay.setAim(true);
        stat.setText("");
        showTip(null);
    }

    /** a mode tab: gold when chosen */
    private void modeTab(TextView t, boolean on) {
        t.setBackground(on ? a.getDrawable(R.drawable.mode_on) : null);
        t.setTextColor(a.getColor(on ? R.color.se_navy_950 : android.R.color.white));
    }

    private void setPaused(boolean p) {
        paused = p;
        live = reads() && !paused && camera != null;
        if (p) { overlay.clear(); clearVotes(); }
        lastReadAt = 0; readMs = 0;
        showMode();
    }

    private void showNoPermission() {
        tip.setText(str(R.string.se_cam_no_perm, str(R.string.app_name)));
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
            else if (mode == VIDEO) t = str(video != null && video.recording()
                    ? (videoOnly ? R.string.se_cam_tip_recording_only : R.string.se_cam_tip_recording)
                    : (videoOnly ? R.string.se_cam_tip_video_only : R.string.se_cam_tip_video));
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
        if (video != null) video.rotate(r);                            // the next video (a running one keeps its turn)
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

    /** the V5 Live scan size; Street Eye: the full-size 1920x1080 frame (full) */
    private static ResolutionSelector liveSize(boolean full) {
        return new ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(full ? new ResolutionStrategy(new Size(1920, 1080), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)
                        : new ResolutionStrategy(new Size(1280, 720), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
                .build();
    }

    private Preview livePreview(ResolutionSelector rs) {
        Preview pv = new Preview.Builder().setResolutionSelector(rs).setTargetRotation(displayRotation()).build();
        pv.setSurfaceProvider(preview.getSurfaceProvider());
        return pv;
    }

    /** the Live frame reader (the engine thread reads each frame it keeps) */
    private ImageAnalysis liveAnalysis(ResolutionSelector rs) {
        ImageAnalysis.Builder ab = new ImageAnalysis.Builder().setResolutionSelector(rs).setTargetRotation(analysisRotation())
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888);
        if (BuildConfig.LIVE_V2) watchExposure(ab);
        ImageAnalysis an = ab.build();
        an.setAnalyzer(Engine.get().worker, this::analyze);
        return an;
    }

    /** Street Eye 1.4, Video: the preview, the frame reader and the video together (Live's frame size, else 1280x720);
     *  a camera that cannot give all three records only (videoOnly) */
    private void bindVideo() {
        boolean full = BuildConfig.LIVE_V2 && !lowMemory();
        videoOnly = false;
        for (boolean big : full ? new boolean[]{true, false} : new boolean[]{false}) {
            ResolutionSelector rs = liveSize(big);
            Preview pv = livePreview(rs);
            ImageAnalysis an = liveAnalysis(rs);
            try {
                camera = provider.bindToLifecycle(a, CameraSelector.DEFAULT_BACK_CAMERA, pv, an, video.newUse(analysisRotation()));
                pvUse = pv; anUse = an;
                return;
            } catch (IllegalArgumentException e) {
                Log.w("StreetEye", "Video + reading at " + (big ? "1080p" : "720p") + ": too many streams", e);
                provider.unbindAll();
            }
        }
        videoOnly = true;                                              // record only
        Preview pv = livePreview(liveSize(false));
        camera = provider.bindToLifecycle(a, CameraSelector.DEFAULT_BACK_CAMERA, pv, video.newUse(analysisRotation()));
        pvUse = pv; anUse = null;
    }

    private void bind() {
        try {
            if (video != null) video.drop();                           // unbinding ends a video: it is saved first
            provider.unbindAll();
            live = false;
            camera = null; capture = null;
            if (mode == VIDEO && video != null) bindVideo();
            else if (mode == LIVE) {
                boolean full = BuildConfig.LIVE_V2 && !lowMemory();                  // Street Eye: the full-size frame
                ResolutionSelector rs = liveSize(full);                             // the V5 Live scan size
                Preview pv = livePreview(rs);
                ImageAnalysis an = liveAnalysis(rs);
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
            darkFrames = brightFrames = emptyFrames = 0; expBoosted = false; lux = -1; phoneNight = null;
            darkSince = brightSince = emptySince = 0; lastReadAt = 0; readMs = 0; autoBusy = false;
            manual = null; aeNs = shotNs = 0; shutterAt = manualOffUntil = 0;
            clearVotes();
            readNightCaps();
            showMoving();
            applyCaptureOptions();                    // the user's Live FPS; clears what Live set when Photo starts
            showFps();
            root.post(() -> setZoom(zoomWant));        // the chosen zoom, within what this camera offers
            boolean flashUnit = camera.getCameraInfo().hasFlashUnit();
            torchBtn.setVisibility(flashUnit ? View.VISIBLE : View.GONE);
            if (reads() && flashUnit && !torchUserOff && Engine.nightNow()) setTorch(true);   // V5 Light: Auto at night
            else if (torchOn) setTorch(true);
            live = reads() && !paused;
            cameraError = null;
            showTip(null);
            if (mode == VIDEO && recordAskedAt > 0 && SystemClock.uptimeMillis() - recordAskedAt < 15_000) root.post(this::startRecording);
            recordAskedAt = 0;
            if (mode == LIVE && shotAskedAt > 0 && SystemClock.uptimeMillis() - shotAskedAt < 15_000) root.post(this::shoot);
            shotAskedAt = 0;
        } catch (Exception e) { cameraFailed(e); }
    }

    /** a phone with little memory (Android's low-RAM flag, or less than 192 MB for an app) keeps 1280x720 Live frames */
    private boolean lowMemory() {
        android.app.ActivityManager am = (android.app.ActivityManager) a.getSystemService(android.content.Context.ACTIVITY_SERVICE);
        return am == null || am.isLowRamDevice() || am.getMemoryClass() < 192;
    }

    /** Street Eye "Moving cars": the exposure time and ISO of every camera frame (camera thread). While the phone's
     *  auto exposure runs, its choice is kept as the brightness to match by hand. */
    @OptIn(markerClass = ExperimentalCamera2Interop.class)
    private void watchExposure(ImageAnalysis.Builder ab) {
        new androidx.camera.camera2.interop.Camera2Interop.Extender<>(ab).setSessionCaptureCallback(new android.hardware.camera2.CameraCaptureSession.CaptureCallback() {
            @Override public void onCaptureCompleted(@NonNull android.hardware.camera2.CameraCaptureSession s, @NonNull android.hardware.camera2.CaptureRequest q,
                                                     @NonNull android.hardware.camera2.TotalCaptureResult r) {
                Long e = r.get(android.hardware.camera2.CaptureResult.SENSOR_EXPOSURE_TIME);
                Integer iso = r.get(android.hardware.camera2.CaptureResult.SENSOR_SENSITIVITY);
                Integer ae = r.get(android.hardware.camera2.CaptureResult.CONTROL_AE_MODE);
                if (e == null || iso == null) return;
                shotNs = e; shotIso = iso;
                if (ae == null || ae != android.hardware.camera2.CameraMetadata.CONTROL_AE_MODE_OFF) { aeNs = e; aeIso = iso; }
            }
        });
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
        if (video != null) video.drop();                               // leaving the camera stops and saves a video
        if (grabNext) { grabNext = false; snapDone(null, null); }
        if (grabPlain) { grabPlain = false; shotDone(false, null); }
        clearVotes();
        if (provider != null) provider.unbindAll();
        camera = null; capture = null; torchOn = false; expBoosted = false; phoneNight = null; manual = null;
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
        sceneNightOK = false; slowFps = null; camRanges.clear(); manualOK = false;
        try {
            Camera2CameraInfo ci = Camera2CameraInfo.from(camera.getCameraInfo());
            if (BuildConfig.LIVE_V2) {                                       // "Moving cars": a manual shutter?
                int[] caps = ci.getCameraCharacteristic(android.hardware.camera2.CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES);
                android.util.Range<Long> er = ci.getCameraCharacteristic(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
                android.util.Range<Integer> ir = ci.getCameraCharacteristic(android.hardware.camera2.CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
                if (caps != null && er != null && ir != null)
                    for (int c : caps) if (c == android.hardware.camera2.CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR) manualOK = true;
                if (manualOK) { expMin = er.getLower(); expMax = er.getUpper(); isoMin = ir.getLower(); isoMax = ir.getUpper(); }
            }
            int[] modes = ci.getCameraCharacteristic(android.hardware.camera2.CameraCharacteristics.CONTROL_AVAILABLE_SCENE_MODES);
            if (modes != null) for (int m : modes) if (m == android.hardware.camera2.CameraMetadata.CONTROL_SCENE_MODE_NIGHT) sceneNightOK = true;
            android.util.Range<Integer>[] rs = ci.getCameraCharacteristic(android.hardware.camera2.CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
            if (rs != null) for (android.util.Range<Integer> r : rs)
                if (r.getUpper() >= 15 && (slowFps == null || r.getLower() < slowFps.getLower())) slowFps = r;
            if (rs != null) for (android.util.Range<Integer> r : rs)                                    // for the Live FPS
                if (r.getUpper() >= LiveFps.MIN && r.getUpper() <= LiveFps.MAX && r.getLower() <= r.getUpper()) camRanges.add(r);
        } catch (Throwable e) { Log.e("StreetEye", "night caps", e); }
        setFps(LiveFps.parse(a.prefs.getString("live_fps", "")));
    }

    /** V4 phone night mode on a dark scene: scene NIGHT when the light is off, else only the slow auto-exposure range
     *  (not when the user fixed the Live FPS: their rate wins) */
    private void setPhoneNight(boolean on) {
        if (camera == null) return;
        String want = !on ? null : (sceneNightOK && !torchOn) ? "night scene"
                : mode != VIDEO && userRange == null && slowFps != null && slowFps.getLower() < 15 ? "long exposure" : null;   // 1.4: a smooth video
        if (java.util.Objects.equals(want, phoneNight)) return;
        phoneNight = want;
        applyCaptureOptions();
    }

    /** the Camera2 options: the phone's night scene (V4) and the frame rate, which is the user's Live FPS if set, else
     *  the slow night range while the phone night mode is on, else the phone's own choice */
    @OptIn(markerClass = ExperimentalCamera2Interop.class)
    private void applyCaptureOptions() {
        Camera c = camera;
        if (c == null) return;
        try {
            Camera2CameraControl cc = Camera2CameraControl.from(c.getCameraControl());
            long[] m = manual;
            if (BuildConfig.LIVE_V2 && mode == LIVE && m != null && phoneNight == null && !torchOn) {   // "Moving cars"
                CaptureRequestOptions.Builder b = new CaptureRequestOptions.Builder();
                b.setCaptureRequestOption(android.hardware.camera2.CaptureRequest.CONTROL_AE_MODE, android.hardware.camera2.CameraMetadata.CONTROL_AE_MODE_OFF);
                b.setCaptureRequestOption(android.hardware.camera2.CaptureRequest.SENSOR_EXPOSURE_TIME, m[0]);
                b.setCaptureRequestOption(android.hardware.camera2.CaptureRequest.SENSOR_SENSITIVITY, (int) m[1]);
                long frameNs = 1_000_000_000L / (userFps > 0 ? userFps : 30);      // the user's Live FPS, else 30
                b.setCaptureRequestOption(android.hardware.camera2.CaptureRequest.SENSOR_FRAME_DURATION, Math.max(frameNs, m[0]));
                cc.setCaptureRequestOptions(b.build());
                return;
            }
            boolean scene = "night scene".equals(phoneNight);
            android.util.Range<Integer> fps = mode == LIVE && userRange != null ? userRange : phoneNight != null ? slowFps : null;
            if (!scene && fps == null) { cc.clearCaptureRequestOptions(); return; }
            CaptureRequestOptions.Builder b = new CaptureRequestOptions.Builder();
            if (scene) {
                b.setCaptureRequestOption(android.hardware.camera2.CaptureRequest.CONTROL_MODE, android.hardware.camera2.CameraMetadata.CONTROL_MODE_USE_SCENE_MODE);
                b.setCaptureRequestOption(android.hardware.camera2.CaptureRequest.CONTROL_SCENE_MODE, android.hardware.camera2.CameraMetadata.CONTROL_SCENE_MODE_NIGHT);
            }
            if (fps != null) b.setCaptureRequestOption(android.hardware.camera2.CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fps);
            cc.setCaptureRequestOptions(b.build());
        } catch (Throwable e) { Log.e("StreetEye", "capture options", e); }
    }

    private static String fpsName(android.util.Range<Integer> r) {
        return r.getLower().equals(r.getUpper()) ? Ui.num(r.getUpper()) : Ui.num(r.getLower()) + "–" + Ui.num(r.getUpper());
    }

    /** the camera range for n FPS ({@link LiveFps#pick}); null for Auto or a camera that lists none */
    private android.util.Range<Integer> rangeFor(int n) {
        if (n <= 0 || camRanges.isEmpty()) return null;
        int[] lo = new int[camRanges.size()], hi = new int[camRanges.size()];
        for (int i = 0; i < lo.length; i++) { lo[i] = camRanges.get(i).getLower(); hi[i] = camRanges.get(i).getUpper(); }
        int i = LiveFps.pick(lo, hi, n);
        return i < 0 ? null : camRanges.get(i);
    }

    /** n FPS (0 = Auto): the camera range and the read limit for it */
    private void setFps(int n) {
        userFps = n;
        userRange = rangeFor(n);
        readGapMs = LiveFps.gapMs(n);
    }

    /** the FPS button (Live): Auto, or the chosen rate */
    private void showFps() {
        if (fpsBtn == null) return;
        fpsBtn.setVisibility(mode == LIVE ? View.VISIBLE : View.GONE);
        fpsBtn.setText(userFps == 0 ? str(R.string.se_cam_fps_chip_auto) : str(R.string.se_cam_fps_chip, Ui.num(userFps)));
    }

    /** choose the Live FPS: Auto, 10, 15, 30, 45, 60 and the other rates this phone's camera lists (where the camera
     *  cannot run a rate, the list says what it runs); kept for next time */
    private void chooseFps() {
        int[] tops = new int[camRanges.size()];
        for (int i = 0; i < tops.length; i++) tops[i] = camRanges.get(i).getUpper();
        final int[] steps = LiveFps.steps(tops);
        String[] items = new String[steps.length + 1];
        items[0] = str(R.string.se_cam_fps_auto_item);
        int sel = 0;
        for (int i = 0; i < steps.length; i++) {
            int n = steps[i];
            String t = str(n >= 30 ? R.string.se_cam_fps_fast : R.string.se_cam_fps_slow, Ui.num(n));
            android.util.Range<Integer> r = rangeFor(n);
            if (r != null && !(r.getLower() == n && r.getUpper() == n)) t += " " + str(R.string.se_cam_fps_cam, fpsName(r));
            items[i + 1] = t;
            if (n == userFps) sel = i + 1;
        }
        new android.app.AlertDialog.Builder(a).setTitle(R.string.se_cam_fps_t).setSingleChoiceItems(items, sel, (d, which) -> {
            setFps(which == 0 ? 0 : steps[which - 1]);
            a.prefs.edit().putString("live_fps", userFps == 0 ? "" : String.valueOf(userFps)).apply();
            if (userRange != null && "long exposure".equals(phoneNight)) phoneNight = null;
            applyCaptureOptions();
            showFps();
            lastReadAt = 0; readMs = 0;
            d.dismiss();
        }).setNegativeButton(android.R.string.cancel, null).show();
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

    /** zoom by hand (+ / −, two fingers, the number = 1x): z kept within 1x and what this camera offers ({@link LiveZoom}) */
    private void setZoom(float z) {
        Camera c = camera;
        androidx.camera.core.ZoomState zs = c == null ? null : c.getCameraInfo().getZoomState().getValue();
        float lo = zs == null ? 1f : LiveZoom.lowest(zs.getMinZoomRatio());
        float hi = zs == null ? LiveZoom.MAX : LiveZoom.highest(zs.getMinZoomRatio(), zs.getMaxZoomRatio());
        zoomWant = Math.max(lo, Math.min(hi, z));
        if (c != null) c.getCameraControl().setZoomRatio(zoomWant);
        boolean none = zs != null && hi <= lo + 0.01f;                                       // a camera without zoom
        zoomCol.setVisibility(none || BuildConfig.PHONE_CAMERA_UI ? View.GONE : View.VISIBLE);
        if (BuildConfig.PHONE_CAMERA_UI) {                                                   // 1.5: the zoom bar
            String lab = str(R.string.se_cam_zoom_x, zoomWant);
            zoomBar.setVisibility(none ? View.GONE : View.VISIBLE);
            zoomBar.set(lo, hi, zoomWant, lab);
            zoomBar.setContentDescription(str(R.string.se_cam_zoom_bar_desc, lab));
        }
        zoomText.setText(str(R.string.se_cam_zoom_x, zoomWant));
        zoomIn.setEnabled(zoomWant < hi - 0.01f);
        zoomIn.setAlpha(zoomIn.isEnabled() ? 1f : 0.35f);
        zoomOut.setEnabled(zoomWant > lo + 0.01f);
        zoomOut.setAlpha(zoomOut.isEnabled() ? 1f : 0.35f);
    }

    // ------------------------------------------------------------------------------------------ Live scan (engine thread)
    private void analyze(ImageProxy proxy) {
        try {
            if (grabPlain) {                                                          // 1.5: the gallery photo, from this frame
                grabPlain = false;
                Bitmap fr = upright(proxy).copy(Bitmap.Config.ARGB_8888, false);
                Engine.get().io.execute(() -> {
                    try { GalleryShots.saveJpeg(a, fr, () -> a.runOnUiThread(() -> shotDone(true, null))); }
                    catch (Throwable e) { a.runOnUiThread(() -> shotDone(false, e)); }
                });
                return;
            }
            if (grabNext && Engine.get().ready()) {                                   // the side photo, from this frame
                grabNext = false;
                readSnap(upright(proxy).copy(Bitmap.Config.ARGB_8888, true), false);
                return;
            }
            if (!live || !Engine.get().ready()) return;
            if (SystemClock.uptimeMillis() - lastFrameEnd < GAP_MS) return;          // frame skipping
            int gap = readGapMs;                                                       // the user's FPS: at most
            if (gap > 0 && SystemClock.uptimeMillis() - lastReadStart < gap) return;  // that many frames a second
            lastReadStart = SystemClock.uptimeMillis();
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
            long t1 = SystemClock.uptimeMillis();                                      // frames read a second
            if (lastReadAt > 0) { float dt = t1 - lastReadAt; readMs = readMs == 0 ? dt : readMs * 0.7f + dt * 0.3f; }
            lastReadAt = t1;
            long now = System.currentTimeMillis();
            List<FrameVote.Obs<Pipeline.Plate>> obs = new ArrayList<>();
            for (Pipeline.Plate p : r.plates)                                           // a blurry frame is no vote
                obs.add(new FrameVote.Obs<>(p.x1, p.y1, p.x2, p.y2, p.valid && !Engine.blurry(p), Vocab.normText(p.text), p.text, p));
            List<FrameVote.Done<Pipeline.Plate>> done = vote.update(obs, now);
            List<Hit> hits = new ArrayList<>();
            java.util.Set<String> thisFrame = new java.util.HashSet<>();
            if (BuildConfig.LIVE_V2) bestHits(obs, done, hits, now);                     // Street Eye: one record per 45 s
            else for (FrameVote.Obs<Pipeline.Plate> o : obs) {                          // every Verified reading: check 1, 2, 3
                Pipeline.Plate p = o.payload;
                if (!verified(p) || !thisFrame.add(o.key)) continue;
                int c = checks.next(o.key, now);
                if (c > 0) hits.add(new Hit(p, Engine.blurry(p), c));
            }
            if (!BuildConfig.LIVE_V2) for (FrameVote.Done<Pipeline.Plate> d : done) {  // other readings: 3 sharp frames agree
                if (checks.saved(d.key, now) > 0 || thisFrame.contains(d.key)) continue;   // saved as Verified already
                Long prev = recent.get(d.key);
                if (prev != null && now - prev < 10_000) continue;
                Pipeline.Plate p = d.best;
                for (FrameVote.Obs<Pipeline.Plate> o : obs) if (o.confirmed && o.key.equals(d.key)) p = o.payload;
                recent.put(d.key, now);
                hits.add(new Hit(p, false, 0));
            }
            if (recent.size() > 500) recent.clear();
            if (!hits.isEmpty()) save(hits, frame, r.night, now);
            if (BuildConfig.AUTO_PHOTO) {                                               // Street Eye Auto
                boolean want = false;
                for (FrameVote.Obs<Pipeline.Plate> o : obs)
                    if (AutoPhoto.wants(verified(o.payload), o.payload.detConf, checks.saved(o.key, now))) want = true;
                if (AutoPhoto.due(autoOn, want, snapping || autoBusy, capture != null, now, autoEnd)) {
                    autoBusy = true;
                    a.runOnUiThread(this::autoSnap);
                }
            }
            List<PlateOverlay.Item> items = new ArrayList<>();
            for (FrameVote.Obs<Pipeline.Plate> o : obs) {
                Pipeline.Plate p = o.payload;
                PlateOverlay.Item it = new PlateOverlay.Item();
                float[] b = Rot.box(p.x1, p.y1, p.x2, p.y2, w, h, turn);       // to the screen's view
                it.x1 = b[0]; it.y1 = b[1]; it.x2 = b[2]; it.y2 = b[3]; it.status = p.status;
                String tail = Engine.blurry(p) ? "  · " + str(R.string.se_cam_blurry) : "";
                if (verified(p)) tail += "  ✓ " + Ui.num(BuildConfig.LIVE_V2 ? best.verified(o.key, now) : checks.saved(o.key, now))
                        + "/" + Ui.num(LiveChecks.MAX);                                // saved, check n of 3
                else if (o.confirmed) tail += "  ✓";
                else if (o.valid) tail += "  " + Ui.num(Math.min(o.agree, o.needed)) + "/" + Ui.num(o.needed);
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

    static boolean verified(Pipeline.Plate p) { return p.valid && "verified".equals(p.status); }

    /** Street Eye (LIVE_V2), engine thread: the plates of this frame to save as a new record, or to put in place of
     *  their record's reading, by the 45 s rule ({@link LiveBest}): Verified readings, then other readings that 3
     *  sharp frames agreed on */
    private void bestHits(List<FrameVote.Obs<Pipeline.Plate>> obs, List<FrameVote.Done<Pipeline.Plate>> done, List<Hit> hits, long now) {
        java.util.Set<String> seen = new java.util.HashSet<>();
        for (FrameVote.Obs<Pipeline.Plate> o : obs) {
            Pipeline.Plate p = o.payload;
            if (!verified(p) || !seen.add(o.key)) continue;
            boolean bl = Engine.blurry(p);
            int d = best.offer(o.key, true, bl, p.conf, p.sharpness, p.status, now);
            if (d == LiveBest.NONE) continue;
            LiveBest.Rec r = best.rec(o.key, now);
            hits.add(new Hit(p, bl, LiveBest.checks(r.grade), r, d == LiveBest.BETTER, d == LiveBest.BETTER ? gradeName(r.prevGrade, r.prevStatus) : null));
        }
        for (FrameVote.Done<Pipeline.Plate> dn : done) {
            if (seen.contains(dn.key)) continue;
            Pipeline.Plate p = dn.best;
            for (FrameVote.Obs<Pipeline.Plate> o : obs) if (o.confirmed && o.key.equals(dn.key)) p = o.payload;
            int d = best.offer(dn.key, false, false, p.conf, p.sharpness, p.status, now);
            if (d == LiveBest.NONE) continue;
            LiveBest.Rec r = best.rec(dn.key, now);
            hits.add(new Hit(p, false, 0, r, d == LiveBest.BETTER, d == LiveBest.BETTER ? gradeName(r.prevGrade, r.prevStatus) : null));
        }
    }

    /** a record's grade for the Live card: Verified 1-3, Verified blurry, or the status of another reading */
    private String gradeName(int grade, String status) {
        if (grade > 0) return str(R.string.se_grade_n, Ui.num(grade));
        if (grade == LiveBest.BLURRY) return str(R.string.se_grade_blurry);
        return Ui.statusName(a, status);
    }

    /** engine thread: save the plates of this frame. The frame is copied once and saved (one original picture for the
     *  plates of the frame) on the io thread, then one row and plate picture per plate. */
    private void save(List<Hit> hits, Bitmap frame, boolean night, long now) {
        final Bitmap original = frame.copy(Bitmap.Config.ARGB_8888, false);
        final Where.Fix fix = place();
        Ui.vibrate(a, 40);
        PlateStore st = PlateStore.get(a);
        Engine.get().io.execute(() -> {
            try {
                String rel = st.saveOriginal(original, now);
                for (Hit h : hits) {
                    Bitmap crop = Engine.toBitmap(h.p.crop);
                    PlateStore.Row prev = h.rec == null ? null : h.rec.row;
                    boolean up = h.better && prev != null;                          // Street Eye: a better reading of
                    PlateStore.Row row = up ? st.replace(prev.id, h.p, crop, rel, night, now, h.blurry, h.check, fix)   // the same plate
                            : st.add(h.p, crop, rel, "live", "live camera", night, now, h.blurry, h.check, fix);
                    if (row == null) continue;                                       // edited or deleted meanwhile
                    if (h.rec != null) h.rec.row = row;
                    final String from = up ? h.from : null;
                    a.runOnUiThread(() -> showLast(row, crop, from));
                }
            } catch (PlateStore.SaveFailed e) { a.runOnUiThread(() -> Ui.toast(a, Ui.err(e))); }
        });
    }

    private void showLast(PlateStore.Row r, Bitmap crop) { showLast(r, crop, null); }

    /** from: the record's grade before a better reading took its place (Street Eye, e.g. "Verified 1 → Verified 3"; the
     *  saved count stays), null for a new record */
    private void showLast(PlateStore.Row r, Bitmap crop, String from) {
        if (from == null) sessionSaved++;
        lastText.setText(r.text);
        String to = from == null ? null : gradeName(r.blurry ? LiveBest.BLURRY : r.checks > 0 ? r.checks : LiveBest.NOT_VERIFIED, r.status);
        String kind = from == null ? Ui.kind(a, r) : from.equals(to) ? str(R.string.se_cam_sharper, to)   // same grade, sharper frame
                : str(R.string.se_cam_upgrade, from, to);
        lastSub.setText(Ui.time(r.ts) + "  ·  " + kind + "  ·  " + str(R.string.se_cam_tap_open));
        lastImg.setImageBitmap(crop);
        lastBox.setTag(r.id);
        count.setText(a.getResources().getQuantityString(R.plurals.se_cam_saved, sessionSaved, sessionSaved));
        showCount();
        lastBox.animate().scaleX(1.03f).scaleY(1.03f).setDuration(110).withEndAction(() -> lastBox.animate().scaleX(1f).scaleY(1f).setDuration(110).start()).start();
    }

    /** UI thread after each frame: light, exposure, metering, one tip (V4 low-light assist, all automatic; no zoom) */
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
        shutterStep();
        Pipeline.Plate small = null, review = null, blur = null;
        for (Pipeline.Plate p : r.plates) {
            if (p.x2 - p.x1 < 0.06f * w) small = p;
            if ("review".equals(p.status)) review = p;
            if (Engine.blurry(p)) blur = p;
        }
        overlay.setAim(r.plates.isEmpty());
        String t = null;
        if (dark && !hasFlash && held(emptyFrames, 6, emptySince, 2000)) t = str(R.string.se_cam_tip_dark_nolight);
        else if (dark && held(emptyFrames, 9, emptySince, 3000)) t = str(R.string.se_cam_tip_dark);
        else if (small != null) t = str(R.string.se_cam_tip_far);
        else if (blur != null) t = str(R.string.se_cam_tip_blur);
        else if (review != null) t = str(R.string.se_cam_tip_review);
        else if (!r.plates.isEmpty()) t = str(R.string.se_cam_tip_found);
        showTip(t);
        float rm = readMs;
        stat.setText(str(R.string.se_cam_rate, ms, rm > 0 ? 1000f / rm : 0f) + (r.night ? " · " + str(R.string.se_night_reading) : "")
                + (r.darkZoom ? " · " + str(R.string.se_cam_dark_zoom) : "")
                + (manual != null && shotNs > 0 ? " · " + str(R.string.se_cam_shutter, Ui.num(Shutter.oneOver(shotNs)), Ui.num(shotIso)) : ""));
        long now = System.currentTimeMillis();
        if (!r.plates.isEmpty() && now - lastMeter > 2000) { lastMeter = now; meterOnPlate(r.plates.get(0), w, h); }
    }

    /** Street Eye "Moving cars" (UI thread, after each Live frame, at most every 0.4 s): switch to a 1/500 s shutter
     *  with the auto exposure's brightness ({@link Shutter#pick}), keep the frame's grey while it is set by hand
     *  ({@link Shutter#adjust}), and give the camera back to the auto exposure when it is too dark for 1/125 s at the
     *  highest ISO, when the light or the night mode is on, or when the switch is off */
    private void shutterStep() {
        if (!BuildConfig.LIVE_V2 || mode != LIVE || camera == null) return;
        long up = SystemClock.uptimeMillis();
        if (up - shutterAt < Shutter.STEP_MS) return;
        boolean allowed = movingOn && manualOK && !torchOn && phoneNight == null && up >= manualOffUntil;
        if (manual == null) {
            if (!allowed || aeNs <= 0 || aeIso <= 0 || !Shutter.worth(aeNs) || (lux >= 0 && lux < Engine.DARK_LUX)) return;
            double light = (double) aeNs * aeIso;
            long[] m = Shutter.pick(light, expMin, expMax, isoMin, isoMax);
            shutterAt = up;
            if (m == null) { manualOffUntil = up + 5000; return; }          // too dark: auto, ask again in 5 s
            manualLight = light; manualWant = Shutter.want(lux); manual = m;
            applyCaptureOptions();
            return;
        }
        if (!allowed) { manual = null; shutterAt = up; applyCaptureOptions(); return; }
        if (up - shutterAt < 700 || lux < 0) return;                         // frames from before the last change
        double light = Shutter.adjust(manualLight, lux, manualWant);
        if (light == manualLight) return;
        long[] m = Shutter.pick(light, expMin, expMax, isoMin, isoMax);
        shutterAt = up;
        if (m == null) { manual = null; manualOffUntil = up + 5000; applyCaptureOptions(); return; }
        manualLight = light; manual = m;
        applyCaptureOptions();
    }

    /** Street Eye: the "Moving cars" switch under the side photo button (Live only) */
    private void showMoving() {
        if (movingBtn == null) return;
        movingBtn.setVisibility(BuildConfig.LIVE_V2 && mode == LIVE ? View.VISIBLE : View.GONE);
        boolean on = movingOn && (camera == null || manualOK);
        if (BuildConfig.PHONE_CAMERA_UI) {                             // 1.5: a car and On / Off in the top bar
            movingBtn.setText(on ? R.string.se_cam_moving_chip_on : R.string.se_cam_moving_chip_off);
            movingBtn.setContentDescription(str(on ? R.string.se_cam_moving_on : R.string.se_cam_moving_off));
        } else movingBtn.setText(on ? R.string.se_cam_moving_on : R.string.se_cam_moving_off);
        movingBtn.setAlpha(on ? 1f : 0.6f);
    }

    // ------------------------------------------------------------------------------------------ Video (1.4)
    /** Street Eye 1.4: the plates saved since the camera opened, under the Records button */
    private void showCount() {
        if (!BuildConfig.COUNT_ON_RECORDS || recordsCount == null) return;
        recordsCount.setText(sessionSaved == 0 ? str(R.string.se_cam_zero)
                : a.getResources().getQuantityString(R.plurals.se_cam_saved, sessionSaved, sessionSaved));
    }

    /** the shutter in Video: stop and save the video, or start one. The first time Android asks for the microphone
     *  (no microphone: the video has no sound) and, on Android 9 and older, the storage (none: no video). */
    private void recordTap() {
        if (video == null || camera == null) return;
        if (video.recording()) { video.stop(); return; }
        String[] need = VideoRec.missing(a);
        if (need.length == 0) { startRecording(); return; }
        a.needPermissions(need, res -> {
            if (mode != VIDEO) return;
            if (!VideoRec.canSave(a)) { Ui.toast(a, str(R.string.se_cam_storage_denied)); return; }
            if (!Boolean.TRUE.equals(res.get(android.Manifest.permission.RECORD_AUDIO))) Ui.toast(a, str(R.string.se_cam_mic_denied));
            if (visible && camera != null && video.bound()) startRecording();
            else recordAskedAt = SystemClock.uptimeMillis();          // the camera is starting again after the dialog
        });
    }

    private void startRecording() {
        if (video == null || mode != VIDEO || !visible || !video.bound() || video.recording()) return;
        if (!video.start(a, recEvents)) return;
        recChip.setText(str(R.string.se_cam_rec_chip, VideoRec.clock(0)));
        recChip.setVisibility(View.VISIBLE);
        root.setKeepScreenOn(true);                                    // the screen stays on while it records
        showMode();
    }

    /** the recorder's news (UI thread) */
    private final VideoRec.Events recEvents = new VideoRec.Events() {
        @Override public void started() {
            Ui.vibrate(a, 30);
            if (mode == VIDEO) showTip(null);
        }
        @Override public void tick(long ns) {
            if (recChip == null || !video.recording()) return;
            String t = str(R.string.se_cam_rec_chip, VideoRec.clock(ns));
            if (!t.contentEquals(recChip.getText())) recChip.setText(t);
        }
        @Override public void saved(long ns, boolean sound) {
            recDone();
            refreshThumb();                                            // 1.5: the gallery button shows the new video
            if (root != null) root.postDelayed(CameraScreen.this::refreshThumb, 1500);   // Android 9-: after the scanner
            Ui.toast(a, str(sound ? R.string.se_cam_video_saved : R.string.se_cam_video_saved_mute, VideoRec.clock(ns)));
        }
        @Override public void tooShort() { recDone(); Ui.toast(a, str(R.string.se_cam_video_short)); }
        @Override public void failed(String why) { recDone(); Ui.toast(a, str(R.string.se_cam_video_failed, why)); }
    };

    /** a video ended (saved or not): the chip goes, the screen may sleep again, the shutter shows record */
    private void recDone() {
        if (recChip != null) recChip.setVisibility(View.GONE);
        if (root != null) root.setKeepScreenOn(false);
        if (mode == VIDEO && root != null) showMode();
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
                byte[] jpeg = null;
                int turn = 0;
                try {
                    if (BuildConfig.PHONE_CAMERA_UI) {       // 1.5: the full-size photo, for the gallery if no plate is found
                        try { jpeg = GalleryShots.jpegBytes(img); } catch (Throwable e) { jpeg = null; }
                        turn = img.getImageInfo().getRotationDegrees();
                    }
                    bm = photoBitmap(img);
                }
                catch (Throwable e) {
                    a.runOnUiThread(() -> { busy.setVisibility(View.GONE); Ui.toast(a, str(R.string.se_cam_photo_failed, Ui.err(e))); });
                    return;
                } finally { img.close(); }
                final Bitmap photo = bm;
                final byte[] full = jpeg;
                final int fullTurn = turn;
                final Where.Fix fix = place();                 // where the phone was when the photo was taken
                a.runOnUiThread(() -> { busy.setVisibility(View.GONE);
                    a.push(new ResultScreen(a, null, photo, "photo", "camera photo", fix).keepForGallery(full, fullTurn)); });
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

    // ------------------------------------------------------------------------------------------ gallery photo (1.5)
    /** the gallery button: the newest Street Eye photo or video opens in the phone's viewer (1.5); with none, it opens
     *  From gallery as before */
    private void galleryTap() {
        if (BuildConfig.PHONE_CAMERA_UI && lastMedia != null) {
            if (!GalleryShots.open(a, lastMedia)) Ui.toast(a, str(R.string.se_cam_open_none));
            return;
        }
        a.openGallery();
    }

    /** Street Eye 1.5: look up the newest photo or video Street Eye saved in the gallery (io thread) and show it on the
     *  gallery button, round, like a phone camera; with none (or none this app may read) the button keeps its icon */
    private void refreshThumb() {
        if (!BuildConfig.PHONE_CAMERA_UI) return;
        final int px = Ui.dp(a, 96);
        Engine.get().io.execute(() -> {
            GalleryShots.Item it = GalleryShots.newest(a);
            Bitmap bm = it == null ? null : GalleryShots.thumb(a, it, px);
            a.runOnUiThread(() -> showThumb(bm == null ? null : it, bm));
        });
    }

    private void showThumb(GalleryShots.Item it, Bitmap bm) {
        if (root == null) return;
        ImageView g = (ImageView) gallery;
        lastMedia = it;
        if (it == null || bm == null) {
            int p = Ui.dp(a, 14);
            g.setPadding(p, p, p, p);
            g.setImageResource(R.drawable.ic_gallery);
            g.setImageTintList(android.content.res.ColorStateList.valueOf(0xFFFFFFFF));
            g.setContentDescription(str(R.string.se_from_gallery));
            return;
        }
        int side = Math.min(bm.getWidth(), bm.getHeight());
        Bitmap sq = Bitmap.createBitmap(bm, (bm.getWidth() - side) / 2, (bm.getHeight() - side) / 2, side, side);
        androidx.core.graphics.drawable.RoundedBitmapDrawable r =
                androidx.core.graphics.drawable.RoundedBitmapDrawableFactory.create(a.getResources(), sq);
        r.setCircular(true);
        int p = Ui.dp(a, 2.5f);                                        // a thin ring of the button around the picture
        g.setPadding(p, p, p, p);
        g.setImageTintList(null);
        g.setImageDrawable(r);
        g.setContentDescription(str(it.video ? R.string.se_cam_thumb_video_desc : R.string.se_cam_thumb_desc));
    }

    /** Street Eye 1.5 (user, 17 Dec 2026): the button by the shutter takes a plain photo, saved in the phone gallery
     *  (Pictures/Street Eye) and not read; Live goes on. Android 9 and older ask for storage the first time. */
    private void shotTap() {
        if (shooting || camera == null) return;
        String[] need = GalleryShots.missing(a);
        if (need.length == 0) { shoot(); return; }
        a.needPermissions(need, res -> {
            if (!GalleryShots.canSave(a)) { Ui.toast(a, str(R.string.se_cam_shot_storage)); return; }
            if (visible && camera != null && mode == LIVE) shoot();
            else shotAskedAt = SystemClock.uptimeMillis();             // the camera is starting again after the dialog
        });
    }

    /** take it: the photo stream writes the JPEG straight into the gallery; a camera that gives Live no photo stream (or
     *  a photo that fails) saves the next Live frame instead */
    private void shoot() {
        if (shooting || camera == null || mode != LIVE || !GalleryShots.canSave(a)) return;
        shooting = true;
        shotBusy.setVisibility(View.VISIBLE);
        flash.setAlpha(0.6f);
        flash.animate().alpha(0f).setDuration(220).start();
        Ui.vibrate(a, 30);
        ImageCapture ic = capture;
        if (ic == null) { grabPlainSoon(); return; }
        final GalleryShots.Target t;
        try { t = GalleryShots.photoTarget(a); }
        catch (Exception e) { shotDone(false, e); return; }
        ic.takePicture(t.options, Engine.get().io, new ImageCapture.OnImageSavedCallback() {
            @Override public void onImageSaved(@NonNull ImageCapture.OutputFileResults r) {
                if (t.file != null) GalleryShots.scan(a, t.file, () -> a.runOnUiThread(() -> shotDone(true, null)));
                else a.runOnUiThread(() -> shotDone(true, null));
            }
            @Override public void onError(@NonNull ImageCaptureException e) {
                Log.w("StreetEye", "gallery photo: a Live frame instead", e);
                a.runOnUiThread(() -> { if (camera == null) shotDone(false, null); else grabPlainSoon(); });
            }
        });
    }

    /** the next Live frame becomes the photo; if none comes in 5 s (the camera stopped) the button is freed */
    private void grabPlainSoon() {
        grabPlain = true;
        root.postDelayed(() -> {
            if (!grabPlain) return;
            grabPlain = false;
            shotDone(false, visible ? new IllegalStateException(str(R.string.se_cam_error)) : null);
        }, 5000);
    }

    /** UI thread: the photo is saved (saved), failed (err) or given up (neither: the camera stopped) */
    private void shotDone(boolean saved, Throwable err) {
        shooting = false;
        if (shotBusy != null) shotBusy.setVisibility(View.GONE);
        if (err != null) {
            Log.e("StreetEye", "gallery photo", err);
            Ui.toast(a, str(R.string.se_cam_photo_failed, Ui.err(err)));
            return;
        }
        if (!saved) return;
        Ui.toast(a, str(R.string.se_cam_shot_saved));
        refreshThumb();
    }

    // ------------------------------------------------------------------------------------------ side photo in Live
    /** the side button sits on the right, in the middle of the free space between the top texts and the bottom panel
     *  (portrait and landscape) */
    private void placeSide() {
        View top = (View) stat.getParent(), bottom = find(R.id.cam_bottom);
        float from = top.getTop() + stat.getBottom(), to = bottom.getTop() + lastBox.getTop();
        float y = Math.max(from, (from + to - side.getHeight()) / 2f);
        if (Math.abs(side.getTranslationY() - y) > 0.5f) side.setTranslationY(y);
        float zy = Math.max(from, (from + to - zoomCol.getHeight()) / 2f);              // the zoom buttons, left
        if (Math.abs(zoomCol.getTranslationY() - zy) > 0.5f) zoomCol.setTranslationY(zy);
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
                Engine.get().worker.execute(() -> readSnap(photo, false));
            }
            @Override public void onError(@NonNull ImageCaptureException e) {
                Log.w("StreetEye", "side photo: a Live frame instead", e);
                a.runOnUiThread(() -> { if (camera == null) snapDone(null, null); else grabSoon(); });
            }
        });
    }

    /** Street Eye Auto: the auto photo switch under the side photo button (Live only) */
    private void showAuto() {
        if (autoBtn == null) return;
        autoBtn.setVisibility(BuildConfig.AUTO_PHOTO && mode == LIVE ? View.VISIBLE : View.GONE);
        autoBtn.setText(autoOn ? R.string.se_cam_auto_on : R.string.se_cam_auto_off);
        autoBtn.setAlpha(autoOn ? 1f : 0.6f);
    }

    /** Street Eye Auto (UI thread): Live saw a plate it cannot verify, so take a full photo by itself (no flash, no
     *  sound) and read it like Take photo on the engine thread; Live waits while it is read */
    private void autoSnap() {
        ImageCapture ic = capture;
        if (ic == null || camera == null || !live || snapping) { autoBusy = false; return; }
        snapBusy.setVisibility(View.VISIBLE);
        ic.takePicture(Engine.get().io, new ImageCapture.OnImageCapturedCallback() {
            @Override public void onCaptureSuccess(@NonNull ImageProxy img) {
                Bitmap bm;
                try { bm = photoBitmap(img); }
                catch (Throwable e) { Log.w("StreetEye", "auto photo", e); a.runOnUiThread(() -> autoDone(null, null)); return; }
                finally { img.close(); }
                final Bitmap photo = bm;
                Engine.get().worker.execute(() -> readSnap(photo, true));
            }
            @Override public void onError(@NonNull ImageCaptureException e) {
                Log.w("StreetEye", "auto photo", e);
                a.runOnUiThread(() -> autoDone(null, null));
            }
        });
    }

    /** UI thread: the auto photo is read; its saved plates (none = nothing new) */
    private void autoDone(List<PlateStore.Row> rows, Bitmap lastCrop) {
        autoBusy = false;
        autoEnd = System.currentTimeMillis();
        if (!snapping) snapBusy.setVisibility(View.GONE);
        if (rows == null || rows.isEmpty()) return;
        Ui.vibrate(a, 40);
        sessionSaved += rows.size() - 1;
        showLast(rows.get(rows.size() - 1), lastCrop);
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

    /** engine thread: read the side photo (or the auto photo), save each plate with the photo on the io thread. The
     *  side photo saves every plate in it; the auto photo only valid readings whose number was not saved in the last
     *  10 s ({@link AutoPhoto#keep}), marked Auto photo. */
    private void readSnap(Bitmap bm, boolean auto) {
        try {
            int w = bm.getWidth(), h = bm.getHeight();
            int[] p = new int[w * h];
            bm.getPixels(p, 0, w, 0, 0, w, h);
            Where.Fix fix = place();
            Pipeline.Result r = Engine.get().lpr.process(Img.fromArgb(p, w, h), Engine.nightNow());
            long now = System.currentTimeMillis();
            List<Pipeline.Plate> keep = new ArrayList<>();
            for (Pipeline.Plate pl : r.plates) {
                if (!auto) { keep.add(pl); continue; }
                String key = Vocab.normText(pl.text);
                if (AutoPhoto.keep(pl.valid, checks.saved(key, now), recent.get(key), now)) { keep.add(pl); recent.put(key, now); }
            }
            if (keep.isEmpty()) { a.runOnUiThread(() -> { if (auto) autoDone(null, null); else snapDone(new ArrayList<>(), null); }); return; }
            PlateStore st = PlateStore.get(a);
            Engine.get().io.execute(() -> {
                try {
                    String orig = st.saveOriginal(bm, now);
                    List<PlateStore.Row> rows = new ArrayList<>();
                    Bitmap crop = null;
                    for (Pipeline.Plate pl : keep) {
                        crop = Engine.toBitmap(pl.crop);
                        rows.add(st.add(pl, crop, orig, auto ? "auto" : "photo", auto ? "auto photo" : "camera photo", r.night, now, fix));
                    }
                    final Bitmap last = crop;
                    a.runOnUiThread(() -> { if (auto) autoDone(rows, last); else snapDone(rows, last); });
                } catch (Throwable e) {
                    Log.e("StreetEye", "side photo save", e);
                    a.runOnUiThread(() -> { if (auto) autoDone(null, null); else snapFailed(e); });
                }
            });
        } catch (Throwable e) {
            Log.e("StreetEye", "side photo", e);
            a.runOnUiThread(() -> { if (auto) autoDone(null, null); else snapFailed(e); });
        }
    }

    /** UI thread: the side photo is done; rows null = given up (camera stopped) */
    private void snapDone(List<PlateStore.Row> rows, Bitmap lastCrop) {
        snapping = false;
        snapBusy.setVisibility(View.GONE);
        if (rows == null) return;
        if (rows.isEmpty()) { Ui.toast(a, str(R.string.se_cam_snap_none)); return; }
        sessionSaved += rows.size() - 1;
        showLast(rows.get(rows.size() - 1), lastCrop);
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

    /** the zoom control the page shows (1.5: the bar) and its guide text */
    private View zoomView() { return BuildConfig.PHONE_CAMERA_UI ? zoomBar : zoomCol; }
    private String zoomGuide() { return str(BuildConfig.PHONE_CAMERA_UI ? R.string.se_g_cam_zoom_bar : R.string.se_g_cam_zoom); }

    @Override List<CoachMarks.Step> guide() {
        List<CoachMarks.Step> s = new ArrayList<>();
        if (mode == LIVE) {
            s.add(step(tip, R.drawable.ic_info, str(R.string.se_g_cam_tips_t),
                    str(R.string.se_g_cam_tips)));
            s.add(step(overlay, R.drawable.ic_live, str(R.string.se_g_cam_point_t),
                    str(BuildConfig.LIVE_V2 ? R.string.se_g_cam_point_v2 : R.string.se_g_cam_point)));
            s.add(step(lastBox, R.drawable.ic_plate, str(R.string.se_g_cam_last_t),
                    str(R.string.se_g_cam_last)));
            if (BuildConfig.COUNT_ON_RECORDS)
                s.add(step(find(R.id.cam_records), R.drawable.ic_records, str(R.string.se_g_cam_count_t), str(R.string.se_g_cam_count)));
            s.add(step(shutter, R.drawable.ic_pause, str(R.string.se_g_cam_pause_t),
                    str(R.string.se_g_cam_pause)));
            if (BuildConfig.PHONE_CAMERA_UI) s.add(step(shot, R.drawable.ic_camera, str(R.string.se_g_cam_shot_t), str(R.string.se_g_cam_shot)));
            else s.add(step(snap, R.drawable.ic_camera, str(R.string.se_g_cam_snap_t), str(R.string.se_g_cam_snap)));
            if (autoBtn.getVisibility() == View.VISIBLE)
                s.add(step(autoBtn, R.drawable.ic_camera, str(R.string.se_g_cam_auto_t), str(R.string.se_g_cam_auto)));
            if (movingBtn.getVisibility() == View.VISIBLE)
                s.add(step(movingBtn, R.drawable.ic_live, str(R.string.se_g_cam_moving_t), str(R.string.se_g_cam_moving)));
            if (zoomView().getVisibility() == View.VISIBLE)
                s.add(step(zoomView(), R.drawable.ic_search, str(R.string.se_g_cam_zoom_t), zoomGuide()));
            if (fpsBtn.getVisibility() == View.VISIBLE)
                s.add(step(fpsBtn, R.drawable.ic_clock, str(R.string.se_g_cam_fps_t), str(R.string.se_g_cam_fps)));
            if (BuildConfig.PHONE_CAMERA_UI)
                s.add(step(gallery, R.drawable.ic_gallery, str(R.string.se_g_cam_thumb_t), str(R.string.se_g_cam_thumb)));
            if (BuildConfig.LOCATION_NOTES)
                s.add(step(locChip, R.drawable.ic_place, str(R.string.se_g_cam_loc_t), str(R.string.se_g_cam_loc)));
            s.add(step(find(R.id.cam_modes), R.drawable.ic_camera, str(BuildConfig.VIDEO_MODE ? R.string.se_g_cam_modes_t3 : R.string.se_g_cam_modes_t),
                    str(BuildConfig.VIDEO_MODE ? R.string.se_g_cam_modes_live_v : R.string.se_g_cam_modes_live)));
            s.add(step(torchBtn, R.drawable.ic_torch, str(R.string.se_cam_light_desc), str(R.string.se_g_cam_light)));
        } else if (mode == VIDEO) {                                    // Street Eye 1.4
            s.add(step(shutter, R.drawable.ic_video, str(R.string.se_g_cam_video_t), str(R.string.se_g_cam_video)));
            s.add(step(lastBox, R.drawable.ic_plate, str(R.string.se_g_cam_last_t), str(R.string.se_g_cam_last)));
            if (BuildConfig.COUNT_ON_RECORDS)
                s.add(step(find(R.id.cam_records), R.drawable.ic_records, str(R.string.se_g_cam_count_t), str(R.string.se_g_cam_count)));
            if (BuildConfig.LOCATION_NOTES)
                s.add(step(locChip, R.drawable.ic_place, str(R.string.se_g_cam_loc_t), str(R.string.se_g_cam_loc)));
            if (zoomView().getVisibility() == View.VISIBLE)
                s.add(step(zoomView(), R.drawable.ic_search, str(R.string.se_g_cam_zoom_t), zoomGuide()));
            s.add(step(find(R.id.cam_modes), R.drawable.ic_live, str(R.string.se_g_cam_modes_t3), str(R.string.se_g_cam_modes_video)));
            s.add(step(torchBtn, R.drawable.ic_torch, str(R.string.se_cam_light_desc), str(R.string.se_g_cam_light)));
        } else {
            s.add(step(shutter, R.drawable.ic_camera, str(R.string.se_g_cam_shoot_t),
                    str(BuildConfig.PHONE_CAMERA_UI ? R.string.se_g_cam_shoot_v15 : R.string.se_g_cam_shoot)));
            if (BuildConfig.PHONE_CAMERA_UI) s.add(step(gallery, R.drawable.ic_gallery, str(R.string.se_g_cam_thumb_t), str(R.string.se_g_cam_thumb)));
            else s.add(step(gallery, R.drawable.ic_gallery, str(R.string.se_from_gallery), str(R.string.se_g_cam_gallery)));
            if (BuildConfig.LOCATION_NOTES)
                s.add(step(locChip, R.drawable.ic_place, str(R.string.se_g_cam_loc_t), str(R.string.se_g_cam_loc)));
            if (zoomView().getVisibility() == View.VISIBLE)
                s.add(step(zoomView(), R.drawable.ic_search, str(R.string.se_g_cam_zoom_t), zoomGuide()));
            s.add(step(find(R.id.cam_modes), R.drawable.ic_live, str(BuildConfig.VIDEO_MODE ? R.string.se_g_cam_modes_t3 : R.string.se_g_cam_modes_t),
                    str(BuildConfig.VIDEO_MODE ? R.string.se_g_cam_modes_photo_v : R.string.se_g_cam_modes_photo)));
        }
        return s;
    }
}
