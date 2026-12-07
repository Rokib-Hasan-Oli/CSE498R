package bd.nsu.banglalpr.app;

import bd.nsu.banglalpr.BuildConfig;
import android.Manifest;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.ImageDecoder;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.text.Editable;
import android.text.TextUtils;
import android.text.TextWatcher;
import android.util.Log;
import android.util.Size;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.ComponentActivity;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.OptIn;
import androidx.camera.camera2.interop.Camera2CameraControl;
import androidx.camera.camera2.interop.Camera2CameraInfo;
import androidx.camera.camera2.interop.CaptureRequestOptions;
import androidx.camera.camera2.interop.ExperimentalCamera2Interop;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.core.resolutionselector.AspectRatioStrategy;
import androidx.camera.core.resolutionselector.ResolutionSelector;
import androidx.camera.core.resolutionselector.ResolutionStrategy;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.content.ContextCompat;
import androidx.core.content.FileProvider;

import com.google.common.util.concurrent.ListenableFuture;

import java.io.File;
import java.io.InputStream;
import java.text.DateFormat;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import bd.nsu.banglalpr.core.FrameVote;
import bd.nsu.banglalpr.core.Img;
import bd.nsu.banglalpr.core.Net;
import bd.nsu.banglalpr.core.Pipeline;
import bd.nsu.banglalpr.core.Vehicles;
import bd.nsu.banglalpr.core.Vocab;

/**
 * BanglaLPR V4 on the phone, fully offline. V3 (V2 reading engine, records with plate pictures, export) plus a
 * low-light assist for Live scan (30 Nov 2026): the app measures how bright each camera frame is; in a dark scene it
 * switches the phone light on by itself (Light: Auto / On / Off), raises the camera exposure, shows a brightened
 * preview so the user can aim (Bright view), meters focus + exposure on a found plate (and on a tap), and gives one tip
 * at a time ("move closer", "hold still"). Measured on the PC (V4/results/LOWLIGHT_RESULTS.md): brightening the
 * picture in software does not help the model find plates, so the model is not given a brightened picture; on a dark
 * picture the engine looks again at input size 960 (dark zoom, Pipeline.enableDarkZoom), which found more far plates.
 */
public class V4Activity extends ComponentActivity {
    static final int GREEN = Color.rgb(0, 106, 78), GREEN_SOFT = Color.rgb(226, 242, 234), DARK = Color.rgb(13, 59, 44),
            BG = Color.rgb(243, 246, 244), INK = Color.rgb(20, 32, 25), MUTED = Color.rgb(91, 106, 98),
            LINE = Color.rgb(225, 231, 227), RED = Color.rgb(211, 36, 58), RED_SOFT = Color.rgb(253, 232, 235),
            AMBER = Color.rgb(154, 91, 0), AMBER_SOFT = Color.rgb(255, 242, 217), WHITE = Color.WHITE;
    // V5 (6 Dec 2026): the same app as V4, built as flavor v5, with the night-trained readers and dark-zoom detector
    static final boolean V5 = "v5".equals(BuildConfig.MODEL);
    static final String NAME = V5 ? "V5" : "V4";
    static final String ENGINE = V5 ? "v5" : "v2";  // V3/V4 = the V2 engine (no new training); V5 = V2 engine + V5 readers

    final ExecutorService worker = Executors.newSingleThreadExecutor();
    volatile Pipeline lpr;
    volatile Vehicles vehicles;              // vehicle of each saved plate (27 Nov 2026); null if the model failed to load
    Records rec;
    FrameLayout content;
    final Map<String, View> panels = new LinkedHashMap<>();
    final Map<String, LinearLayout> navItems = new HashMap<>();
    TextView engineState;
    // night mode (22 Nov 2026): Auto = 18:00-06:00 by the phone clock, or On / Off; the photo alone cannot tell reliably
    TextView nightBtn; String nightPref = "auto";
    volatile androidx.camera.core.Camera camera; Button torchBtn; boolean torchOn;
    // V4 low-light assist (30 Nov 2026). DARK_LUX = the dataset's night rule (mean grey < 60).
    static final float DARK_LUX = 60f;
    // dark zoom = V4/models/config.json "dark_zoom" (picked on val by V4/tools/lowlight_eval.py); 0 = off
    // V5: V5/models/config.json "dark_zoom" (picked on val by V5/tools/v5_val_check.py): the V5 detector at 576, conf 0.5
    static final String DARK_ZOOM_FILE = V5 ? "v5_det60_v8n_576_s1.onnx" : "p18_v8n_576.onnx";   // V5: 60-epoch detector (7 Dec 2026)
    static final int DARK_ZOOM_SIZE = V5 ? 576 : 960;
    static final float DARK_ZOOM_CONF = V5 ? 0.5f : 0.25f;
    String lightPref = "auto", brightPref = "auto";
    TextView lightBtn, brightBtn, luxText, camTip;
    volatile float lux = -1;
    int darkFrames, brightFrames, emptyFrames;
    boolean autoLit, expBoosted, brightShown;
    long lastMeter;
    // V4 options (1 Dec 2026): auto zoom on far plates, skip blurry frames, let the user correct "Check manually" plates
    String zoomPref = "on", blurPref = "on", correctPref = "on";
    TextView zoomBtn, blurBtn;
    Button nightShotBtn;
    int smallFrames;
    long lastZoom;
    // skip blurry = V4/models/config.json "skip_blurry" (chosen on val by V4/tools/sharpness_eval.py)
    static final double MIN_SHARP = 641.7;
    // phone night mode (Camera2 scene NIGHT where the phone offers it, else the longest auto-exposure the phone allows)
    boolean sceneNightOK; android.util.Range<Integer> slowFps; String phoneNight = null;
    // Night shot: average NIGHT_SHOT_N camera frames (less noise), then read like a photo
    static final int NIGHT_SHOT_N = 8;
    volatile boolean shooting; long[] shotAcc; int shotN, shotW, shotH;
    androidx.camera.extensions.ExtensionsManager extMgr; volatile boolean extNightOK; boolean extChecked;

    // photo
    ImageView photoView; LinearLayout photoPlates; TextView photoInfo; Uri photoUri; View photoCard;
    // scan
    PreviewView preview; Overlay overlay; TextView camStat, lastText, lastEn, sessionCount; ImageView lastCrop; LinearLayout lastChips;
    Button scanBtn; View camHint;
    ProcessCameraProvider camProvider; volatile boolean scanning;
    final Map<String, Long> recent = new HashMap<>();
    // Live scan saves a plate only when 3 frames of the same plate box read the same text (multi-frame vote; one
    // noisy night frame can give a wrong but valid-looking plate). Tested on the PC: desktop-test/src/FrameVoteTest.java
    final FrameVote<Pipeline.Plate> vote = new FrameVote<>(3, 8, 2000, 0.3f);
    int sessionSaved = 0;
    // V5 (7 Dec 2026): YouTube / screen video mode. ScreenCaptureService holds the screen capture; each frame is read
    // with readFrame + saveConfirmed, the same code as Live scan (own frame vote; Source "screen" in the records)
    volatile boolean screenOn, screenBusy, appShown;
    final FrameVote<Pipeline.Plate> screenVote = new FrameVote<>(3, 8, 2000, 0.3f);
    final android.os.Handler ui = new android.os.Handler(android.os.Looper.getMainLooper());
    String boxesPref = "on";
    volatile int screenSaved; volatile String lastScreenPlate;
    boolean askedNotif, wantBoxes;
    TextView scrState, scrStat, scrBoxesBtn, scrBlurBtn, scrLastText, scrLastEn, scrCount;
    ImageView scrFrame, scrLastCrop; LinearLayout scrLastChips; Button scrBtn;
    android.app.Dialog fsDialog; ImageView fsImage; TextView fsStat;
    volatile Bitmap scrShown;
    ActivityResultLauncher<Intent> projLauncher, overlayLauncher;
    ActivityResultLauncher<String> notifPerm;
    final ScreenCaptureService.Listener screenListener = new ScreenCaptureService.Listener() {
        @Override public void onScreenStarted() {
            runOnUiThread(() -> {
                screenOn = true; screenBusy = false; screenSaved = 0; lastScreenPlate = null;
                screenVote.clear();
                showScreenState();
                ui.removeCallbacks(screenTick);
                ui.post(screenTick);
                openVideoApp();
            });
        }
        @Override public void onScreenStopped(String why) {
            runOnUiThread(() -> {
                screenOn = false;
                screenVote.clear();
                ui.removeCallbacks(screenTick);
                showScreenState();
                toast(why + (screenSaved > 0 ? " · " + screenSaved + " plate(s) saved" : ""));
            });
        }
    };
    // records
    LinearLayout recList, watchListView, statsRow, filterRow, exportBox; EditText recQ; String recStatus = "";

    ActivityResultLauncher<String> camPerm, pickImage;
    ActivityResultLauncher<Uri> takePicture;
    Uri pendingShare;

    int dp(float v) { return Math.round(v * getResources().getDisplayMetrics().density); }

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        if (Build.VERSION.SDK_INT >= 21) { getWindow().setStatusBarColor(DARK); getWindow().setNavigationBarColor(WHITE); }
        rec = new Records(this);
        nightPref = getSharedPreferences("lpr", MODE_PRIVATE).getString("night", "auto");
        lightPref = getSharedPreferences("lpr", MODE_PRIVATE).getString("light", "auto");
        brightPref = getSharedPreferences("lpr", MODE_PRIVATE).getString("bright", "auto");
        zoomPref = getSharedPreferences("lpr", MODE_PRIVATE).getString("zoom", "on");
        blurPref = getSharedPreferences("lpr", MODE_PRIVATE).getString("blur", "on");
        correctPref = getSharedPreferences("lpr", MODE_PRIVATE).getString("correct", "on");
        camPerm = registerForActivityResult(new ActivityResultContracts.RequestPermission(), ok -> {
            if (ok) startCamera(); else toast("Allow the camera to use live scanning");
        });
        pickImage = registerForActivityResult(new ActivityResultContracts.GetContent(), uri -> { if (uri != null) runPhoto(uri, "gallery", "gallery photo"); });
        takePicture = registerForActivityResult(new ActivityResultContracts.TakePicture(), ok -> { if (ok && photoUri != null) runPhoto(photoUri, "photo", "camera photo"); });
        if (V5) {                                                         // YouTube / screen video mode (7 Dec 2026)
            boxesPref = getSharedPreferences("lpr", MODE_PRIVATE).getString("boxes", "on");
            notifPerm = registerForActivityResult(new ActivityResultContracts.RequestPermission(), ok -> startScreenFlow());
            overlayLauncher = registerForActivityResult(new ActivityResultContracts.StartActivityForResult(), res -> {
                boolean ok = Build.VERSION.SDK_INT < 23 || android.provider.Settings.canDrawOverlays(this);
                if (!ok) toast("Display over other apps is off: plates are read and saved, the boxes show only in this app");
                askProjection(ok);
            });
            projLauncher = registerForActivityResult(new ActivityResultContracts.StartActivityForResult(), res -> {
                if (res.getResultCode() == RESULT_OK && res.getData() != null) {
                    ScreenCaptureService.listener = screenListener;
                    try { ScreenCaptureService.start(this, res.getResultCode(), res.getData(), wantBoxes); }
                    catch (Throwable e) { Log.e("BanglaLPR", "screen service", e); toast("Screen capture: " + MainActivity.err(e)); }
                } else toast("Screen sharing was not allowed");
            });
            ScreenCaptureService.listener = screenListener;
        }
        setContentView(buildUi());
        showTab("photo");
        handleShare(getIntent());
        worker.execute(() -> {
            try {
                Net.threads = Math.max(2, Math.min(4, Runtime.getRuntime().availableProcessors()));
                Net.xnnpack = false;     // plain CPU = the engine checked on the PC (XNNPACK broke dynamic batches on a test device)
                long t0 = System.nanoTime();
                Pipeline p = new Pipeline(ENGINE, name -> { try (InputStream in = getAssets().open(name)) { return MainActivity.readAll(in); } });
                if (DARK_ZOOM_SIZE > 0) p.enableDarkZoom(DARK_ZOOM_FILE, DARK_ZOOM_SIZE, DARK_ZOOM_CONF, DARK_LUX);   // V4 / V5 dark zoom
                lpr = p;
                try { vehicles = new Vehicles(name -> { try (InputStream in = getAssets().open(name)) { return MainActivity.readAll(in); } }); }
                catch (Throwable e) { Log.e("BanglaLPR", "vehicle model", e); vehicles = null; }   // plates still work without it
                double s = (System.nanoTime() - t0) / 1e9;
                runOnUiThread(() -> {
                    setEngine(true, String.format(Locale.US, "Ready (%.1f s)", s));
                    if (pendingShare != null) { Uri u = pendingShare; pendingShare = null; showTab("photo"); runPhoto(u, "shared", "shared photo"); }
                });
            } catch (Throwable e) {
                Log.e("BanglaLPR", "model load", e);
                runOnUiThread(() -> { setEngine(false, "Model error"); photoInfo.setText("The model failed to load: " + MainActivity.err(e)); });
            }
        });
    }

    boolean nightOn() {
        if (nightPref.equals("on")) return true;
        if (nightPref.equals("off")) return false;
        int h = java.util.Calendar.getInstance().get(java.util.Calendar.HOUR_OF_DAY);
        return h >= 18 || h < 6;
    }

    void showNight() {
        if (nightBtn == null) return;
        boolean on = nightOn();
        String mode = nightPref.equals("auto") ? "Auto" : nightPref.equals("on") ? "On" : "Off";
        nightBtn.setText("☾ Night: " + mode + (nightPref.equals("auto") ? (on ? " (on)" : " (off)") : ""));
        nightBtn.setTextColor(on ? Color.rgb(207, 224, 255) : Color.rgb(167, 196, 182));
        nightBtn.setBackground(round(on ? Color.rgb(31, 42, 68) : Color.argb(30, 255, 255, 255), 0, 99));
        if (torchBtn != null) torchBtn.setVisibility(scanning && camera != null && camera.getCameraInfo().hasFlashUnit() ? View.VISIBLE : View.GONE);
    }

    void cycleNight() {
        nightPref = nightPref.equals("auto") ? "on" : nightPref.equals("on") ? "off" : "auto";
        getSharedPreferences("lpr", MODE_PRIVATE).edit().putString("night", nightPref).apply();
        showNight();
        toast(nightOn() ? "Night mode on: plates are read with the night settings" : "Night mode off");
    }

    void setTorch(boolean on) {
        if (camera == null || !camera.getCameraInfo().hasFlashUnit()) return;
        camera.getCameraControl().enableTorch(on);
        torchOn = on;
        if (torchBtn != null) torchBtn.setText(on ? "Light off" : "Light on");
        showAssist();
    }

    // ------------------------------------------------------------------------------------------ V4 low-light assist
    static String prefLabel(String p) { return p.equals("auto") ? "Auto" : p.equals("on") ? "On" : "Off"; }
    static String nextPref(String p) { return p.equals("auto") ? "on" : p.equals("on") ? "off" : "auto"; }

    void showAssist() {
        if (lightBtn == null) return;
        lightBtn.setText("💡 Light: " + prefLabel(lightPref) + (torchOn ? " (on)" : ""));
        brightBtn.setText("◐ Bright view: " + prefLabel(brightPref) + (brightShown ? " (on)" : ""));
        lightBtn.setBackground(round(torchOn ? AMBER_SOFT : GREEN_SOFT, 0, 99));
        brightBtn.setBackground(round(brightShown ? AMBER_SOFT : GREEN_SOFT, 0, 99));
        luxText.setText(lux < 0 ? "Scene light –" : String.format(Locale.US, "Scene light %.0f%s", lux, lux < DARK_LUX ? " (dark)" : ""));
        luxText.setTextColor(lux >= 0 && lux < DARK_LUX ? AMBER : MUTED);
        if (zoomBtn != null) {
            zoomBtn.setText("🔍 Auto zoom: " + (zoomPref.equals("on") ? "On" : "Off"));
            blurBtn.setText("≋ Skip blurry: " + (blurPref.equals("on") ? "On" : "Off"));
            zoomBtn.setBackground(round(GREEN_SOFT, 0, 99));
            blurBtn.setBackground(round(GREEN_SOFT, 0, 99));
        }
        if (nightShotBtn != null) {
            nightShotBtn.setVisibility(scanning ? View.VISIBLE : View.GONE);
            nightShotBtn.setEnabled(!shooting);
            nightShotBtn.setText(shooting ? "Hold still…" : extNightOK ? "☾ Night photo" : "☾ Night shot");
        }
    }

    void togglePref(String key) {
        android.content.SharedPreferences.Editor e = getSharedPreferences("lpr", MODE_PRIVATE).edit();
        if (key.equals("zoom")) {
            zoomPref = zoomPref.equals("on") ? "off" : "on"; e.putString("zoom", zoomPref);
            if (zoomPref.equals("off") && camera != null) camera.getCameraControl().setZoomRatio(1f);
            toast(zoomPref.equals("on") ? "Auto zoom on: the camera zooms in on far plates" : "Auto zoom off");
        } else if (key.equals("blur")) {
            blurPref = blurPref.equals("on") ? "off" : "on"; e.putString("blur", blurPref);
            toast(blurPref.equals("on") ? "Blurry plates are shown but not saved" : "Every readable plate is saved, blurry or not");
        } else {
            correctPref = correctPref.equals("on") ? "off" : "on"; e.putString("correct", correctPref);
            toast(correctPref.equals("on") ? "Check manually plates now show a Correct button" : "Correct buttons hidden");
        }
        e.apply();
        showAssist();
    }

    boolean blurry(Pipeline.Plate p) { return blurPref.equals("on") && p.sharpness < MIN_SHARP; }

    /** auto zoom: a small plate for ~1 s -> zoom in so it is about 12 % of the frame width (x2 per step at most, x4 in
     *  all); no plate for ~4 s -> zoom back out. Camera zoom gives real pixels (the sensor is bigger than the frame). */
    void autoZoom(Pipeline.Plate small, int w) {
        smallFrames = small != null ? smallFrames + 1 : 0;
        if (!zoomPref.equals("on") || camera == null || System.currentTimeMillis() - lastZoom < 1500) return;
        androidx.camera.core.ZoomState zs = camera.getCameraInfo().getZoomState().getValue();
        if (zs == null) return;
        float z = zs.getZoomRatio(), zmax = Math.min(zs.getMaxZoomRatio(), 4f);
        if (smallFrames >= 3 && small != null && z < zmax) {
            float f = (small.x2 - small.x1) / w;
            camera.getCameraControl().setZoomRatio(Math.min(zmax, z * Math.max(1.25f, Math.min(2f, 0.12f / Math.max(f, 0.01f)))));
            lastZoom = System.currentTimeMillis(); smallFrames = 0;
        } else if (emptyFrames >= 12 && z > zs.getMinZoomRatio() + 0.01f) {
            camera.getCameraControl().setZoomRatio(Math.max(1f, zs.getMinZoomRatio()));
            lastZoom = System.currentTimeMillis();
        }
    }

    /** what the phone offers for night: Camera2 scene mode NIGHT, and the auto-exposure fps range with the lowest
     *  minimum (a lower frame rate lets auto exposure keep the shutter open longer in the dark) */
    @OptIn(markerClass = ExperimentalCamera2Interop.class)
    void readNightCaps() {
        sceneNightOK = false; slowFps = null; phoneNight = null;
        try {
            Camera2CameraInfo ci = Camera2CameraInfo.from(camera.getCameraInfo());
            int[] modes = ci.getCameraCharacteristic(android.hardware.camera2.CameraCharacteristics.CONTROL_AVAILABLE_SCENE_MODES);
            if (modes != null) for (int m : modes) if (m == android.hardware.camera2.CameraMetadata.CONTROL_SCENE_MODE_NIGHT) sceneNightOK = true;
            android.util.Range<Integer>[] rs = ci.getCameraCharacteristic(android.hardware.camera2.CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
            if (rs != null) for (android.util.Range<Integer> r : rs)
                if (r.getUpper() >= 15 && (slowFps == null || r.getLower() < slowFps.getLower())) slowFps = r;
        } catch (Throwable e) { Log.e("BanglaLPR", "night caps", e); }
    }

    /** phone night mode on a dark scene: scene NIGHT when the light is off (a scene mode may switch the torch off on
     *  some phones), otherwise only the slow auto-exposure range. null = back to normal. */
    @OptIn(markerClass = ExperimentalCamera2Interop.class)
    void setPhoneNight(boolean on) {
        if (camera == null) return;
        String want = !on ? null : (sceneNightOK && !torchOn) ? "night scene" : slowFps != null && slowFps.getLower() < 15 ? "long exposure" : null;
        if (java.util.Objects.equals(want, phoneNight)) return;
        try {
            Camera2CameraControl cc = Camera2CameraControl.from(camera.getCameraControl());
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
        } catch (Throwable e) { Log.e("BanglaLPR", "phone night", e); }
    }

    /** Night shot. If the phone offers CameraX's NIGHT extension (the phone maker's own night mode: several exposures
     *  merged on the phone), one photo is taken with it; otherwise the next NIGHT_SHOT_N camera frames are added up in
     *  analyze(). Either way the result is read as one photo and its plates are saved. */
    void startNightShot() {
        if (!scanning || shooting) return;
        shotAcc = null; shotN = 0;
        shooting = true;
        camTip.setVisibility(View.VISIBLE);
        camTip.setText(extNightOK ? "Phone Night mode: hold still for a few seconds…" : "Night shot: hold still for about one second…");
        camTip.setBackground(round(Color.argb(200, 0, 106, 78), 0, 10));
        showAssist();
        if (extNightOK) nightShotExtension();
    }

    /** ask CameraX once whether this phone's back camera offers the NIGHT extension */
    void checkNightExtension() {
        if (extChecked || camProvider == null) return;
        extChecked = true;
        ListenableFuture<androidx.camera.extensions.ExtensionsManager> f = androidx.camera.extensions.ExtensionsManager.getInstanceAsync(this, camProvider);
        f.addListener(() -> {
            try {
                extMgr = f.get();
                extNightOK = extMgr.isExtensionAvailable(CameraSelector.DEFAULT_BACK_CAMERA, androidx.camera.extensions.ExtensionMode.NIGHT);
                if (extNightOK) toast("This phone has a Night mode: Night shot will use it");
                showAssist();
            } catch (Throwable e) { Log.e("BanglaLPR", "extensions", e); extNightOK = false; }
        }, ContextCompat.getMainExecutor(this));
    }

    /** one photo with the phone's Night mode: live scan is paused, Preview + ImageCapture are bound with the NIGHT
     *  extension, the photo is read on the worker thread, then live scan is bound again */
    void nightShotExtension() {
        try {
            CameraSelector sel = extMgr.getExtensionEnabledCameraSelector(CameraSelector.DEFAULT_BACK_CAMERA, androidx.camera.extensions.ExtensionMode.NIGHT);
            boolean light = torchOn;
            Preview pv = new Preview.Builder().build();
            pv.setSurfaceProvider(preview.getSurfaceProvider());
            androidx.camera.core.ImageCapture ic = new androidx.camera.core.ImageCapture.Builder().build();
            camProvider.unbindAll();
            camera = camProvider.bindToLifecycle(this, sel, pv, ic);
            if (light) camera.getCameraControl().enableTorch(true);
            ic.takePicture(worker, new androidx.camera.core.ImageCapture.OnImageCapturedCallback() {
                @Override public void onCaptureSuccess(ImageProxy img) {
                    try {
                        Bitmap bm = img.toBitmap();
                        int rot = img.getImageInfo().getRotationDegrees();
                        float s = Math.min(1f, 2560f / Math.max(bm.getWidth(), bm.getHeight()));   // keep memory sane
                        Matrix m = new Matrix();
                        if (s < 1f) m.postScale(s, s);
                        if (rot != 0) m.postRotate(rot);
                        if (s < 1f || rot != 0) bm = Bitmap.createBitmap(bm, 0, 0, bm.getWidth(), bm.getHeight(), m, true);
                        int w = bm.getWidth(), h = bm.getHeight();
                        int[] px = new int[w * h];
                        bm.getPixels(px, 0, w, 0, 0, w, h);
                        readShot(px, w, h, "phone Night mode photo");
                    } catch (Throwable e) {
                        Log.e("BanglaLPR", "night photo", e);
                        toast("Night shot: " + MainActivity.err(e));
                        shooting = false;
                    } finally {
                        img.close();
                        runOnUiThread(() -> { if (scanning) startCamera(); });
                    }
                }
                @Override public void onError(androidx.camera.core.ImageCaptureException e) {
                    Log.e("BanglaLPR", "night photo", e);
                    toast("Phone Night mode failed (" + e.getMessage() + "); the next Night shot adds up frames instead");
                    extNightOK = false;
                    shooting = false;
                    runOnUiThread(() -> { if (scanning) startCamera(); });
                }
            });
        } catch (Throwable e) {
            Log.e("BanglaLPR", "night photo bind", e);
            extNightOK = false;                                   // from now on Night shot adds up frames
            shooting = false;
            toast("Phone Night mode is not available here: tap Night shot again to add up frames instead");
            if (scanning) startCamera();
        }
    }

    /** runs on the worker thread: one more frame for the night shot; after the last one, read it and save */
    void addShotFrame(int[] px, int w, int h) {
        if (shotAcc == null || shotW != w || shotH != h) { shotAcc = new long[w * h * 3]; shotN = 0; shotW = w; shotH = h; }
        for (int i = 0; i < w * h; i++) {
            int c = px[i];
            shotAcc[3 * i] += (c >> 16) & 255; shotAcc[3 * i + 1] += (c >> 8) & 255; shotAcc[3 * i + 2] += c & 255;
        }
        if (++shotN < NIGHT_SHOT_N) return;
        int[] avg = new int[w * h];
        for (int i = 0; i < w * h; i++)
            avg[i] = 0xFF000000 | (int) (shotAcc[3 * i] / shotN) << 16 | (int) (shotAcc[3 * i + 1] / shotN) << 8 | (int) (shotAcc[3 * i + 2] / shotN);
        shotAcc = null;
        readShot(avg, w, h, NIGHT_SHOT_N + " frames averaged");
    }

    /** worker thread: read a night shot as one photo and save its plates */
    void readShot(int[] argb, int w, int h, String how) {
        try {
            Img img = Img.fromArgb(argb, w, h);
            Pipeline.Result r = lpr.process(img, nightOn());
            if (vehicles != null) { try { vehicles.fill(img, r.plates); } catch (Throwable e) { Log.e("BanglaLPR", "vehicles", e); } }
            int saved = 0;
            for (Pipeline.Plate p : r.plates) {
                Bitmap crop = MainActivity.toBitmap(p.crop);
                Records.Row row = rec.add(p.text, Vocab.normText(p.text), p.english, p.status, p.valid, p.conf, p.detConf, "night shot",
                        how, crop, r.night, p.vehicleType, p.vehicleConf,
                        p.vehicleCrop == null ? null : MainActivity.toBitmap(p.vehicleCrop));
                saved++;
                sessionSaved++;
                runOnUiThread(() -> showLast(p, crop, row));
            }
            final int n = saved;
            toast(n == 0 ? "Night shot: no plate found. Move closer and keep the light on the plate." : "Night shot: " + n + " plate(s) read and saved");
            if (n > 0) vibrate(60);
        } catch (Throwable e) {
            Log.e("BanglaLPR", "night shot", e);
            toast("Night shot: " + MainActivity.err(e));
        } finally {
            shooting = false;
            runOnUiThread(this::showAssist);
        }
    }

    /** V4: type the right text for a plate; saved in the record + corrections/corrections.csv (training data later) */
    void showFix(long id, String current, String model, Bitmap crop, java.util.function.Consumer<Records.Row> done) {
        LinearLayout l = vertical();
        l.setPadding(dp(20), dp(8), dp(20), 0);
        if (crop != null) {
            ImageView iv = new ImageView(this);
            iv.setImageBitmap(crop);
            iv.setAdjustViewBounds(true);
            iv.setMaxHeight(dp(110));
            l.addView(iv, new LinearLayout.LayoutParams(-1, -2));
        }
        l.addView(text("The model read: " + (model == null || model.isEmpty() ? "(nothing)" : model) + "\nType the plate as it is written (Bangla).", 13.5f, MUTED, false), lp(-1, -2, 0, 8));
        EditText et = new EditText(this);
        et.setText(current == null ? "" : current);
        et.setTextSize(22);
        et.setSelection(et.getText().length());
        l.addView(et, lp(-1, -2, 0, 6));
        String[] keys = {"০", "১", "২", "৩", "৪", "৫", "৬", "৭", "৮", "৯", "-", "মেট্রো", "ঢাকা", "গ", "খ", "ক", "ঘ", "চ", "ভ", "হ", "ল", "ম", "ন", "ব", "ঠ", "ড", "ট", "য", "অ"};
        LinearLayout kr = row();
        for (String k : keys) {
            TextView b = text(k, 17, INK, true);
            b.setPadding(dp(10), dp(5), dp(10), dp(6));
            b.setBackground(round(GREEN_SOFT, 0, 8));
            b.setOnClickListener(v -> {
                int s = Math.max(0, et.getSelectionStart()), en = Math.max(0, et.getSelectionEnd());
                et.getText().replace(Math.min(s, en), Math.max(s, en), k);
            });
            LinearLayout.LayoutParams kp = new LinearLayout.LayoutParams(-2, -2);
            kp.rightMargin = dp(5);
            kr.addView(b, kp);
        }
        HorizontalScrollView ks = new HorizontalScrollView(this);
        ks.addView(kr);
        l.addView(ks, lp(-1, -2, 0, 8));
        new AlertDialog.Builder(this).setTitle("Correct plate #" + id).setView(l)
                .setPositiveButton("Save correction", (d, w) -> {
                    String s = et.getText().toString().trim();
                    if (s.isEmpty()) { toast("Type the plate text first"); return; }
                    Records.Row r = rec.correct(id, s);
                    if (r == null) return;
                    toast("Record #" + id + " corrected: " + r.english + (r.valid ? "" : " (not a valid BRTA layout: check it)"));
                    if (done != null) done.accept(r);
                })
                .setNegativeButton("Cancel", null).show();
    }

    void cycleLight() {
        lightPref = nextPref(lightPref);
        getSharedPreferences("lpr", MODE_PRIVATE).edit().putString("light", lightPref).apply();
        if (scanning) setTorch(lightPref.equals("on") || (lightPref.equals("auto") && autoLit));
        toast(lightPref.equals("auto") ? "Light: on by itself in a dark scene" : lightPref.equals("on") ? "Light: always on while scanning" : "Light: off");
        showAssist();
    }

    void cycleBright() {
        brightPref = nextPref(brightPref);
        getSharedPreferences("lpr", MODE_PRIVATE).edit().putString("bright", brightPref).apply();
        applyBright();
    }

    /** Bright view: the preview on screen only (a colour-matrix gain on the TextureView layer); the model is not changed */
    void applyBright() {
        boolean on = scanning && (brightPref.equals("on") || (brightPref.equals("auto") && lux >= 0 && lux < DARK_LUX));
        if (preview != null) {
            try {
                if (on) {
                    float k = Math.max(1.3f, Math.min(3f, 110f / Math.max(lux < 0 ? 40f : lux, 10f)));
                    android.graphics.ColorMatrix cm = new android.graphics.ColorMatrix(new float[]{
                            k, 0, 0, 0, 0, 0, k, 0, 0, 0, 0, 0, k, 0, 0, 0, 0, 0, 1, 0});
                    Paint lp = new Paint();
                    lp.setColorFilter(new android.graphics.ColorMatrixColorFilter(cm));
                    preview.setLayerType(View.LAYER_TYPE_HARDWARE, lp);
                } else if (brightShown) {
                    preview.setLayerType(View.LAYER_TYPE_NONE, null);
                }
            } catch (Throwable e) { Log.e("BanglaLPR", "bright view", e); on = false; }
        }
        brightShown = on;
        showAssist();
    }

    void setExposure(boolean boost) {
        if (camera == null || expBoosted == boost) return;
        try {
            androidx.camera.core.ExposureState es = camera.getCameraInfo().getExposureState();
            if (!es.isExposureCompensationSupported()) return;
            camera.getCameraControl().setExposureCompensationIndex(boost ? es.getExposureCompensationRange().getUpper() : 0);
            expBoosted = boost;
        } catch (Throwable e) { Log.e("BanglaLPR", "exposure", e); }
    }

    /** focus + exposure on a point of the preview (view pixels); auto-cancel after 3 s, then the camera meters as usual */
    void meterAt(float vx, float vy) {
        if (camera == null || preview == null) return;
        try {
            androidx.camera.core.MeteringPoint pt = preview.getMeteringPointFactory().createPoint(vx, vy);
            camera.getCameraControl().startFocusAndMetering(new androidx.camera.core.FocusMeteringAction.Builder(pt,
                    androidx.camera.core.FocusMeteringAction.FLAG_AF | androidx.camera.core.FocusMeteringAction.FLAG_AE)
                    .setAutoCancelDuration(3, java.util.concurrent.TimeUnit.SECONDS).build());
        } catch (Throwable e) { Log.e("BanglaLPR", "metering", e); }
    }

    /** a plate box in frame pixels -> preview view pixels (PreviewView FILL_CENTER) -> meter on its centre */
    void meterOnPlate(Pipeline.Plate p, int w, int h) {
        if (preview == null || preview.getWidth() == 0) return;
        float vw = preview.getWidth(), vh = preview.getHeight(), s = Math.max(vw / w, vh / h);
        float cx = (p.x1 + p.x2) / 2f, cy = (p.y1 + p.y2) / 2f;
        meterAt((cx - w / 2f) * s + vw / 2f, (cy - h / 2f) * s + vh / 2f);
    }

    /** mean grey (0-255) of a frame, every 8th pixel in both directions */
    static float frameLight(int[] px, int w, int h) {
        long s = 0; int n = 0;
        for (int y = 0; y < h; y += 8)
            for (int x = 0; x < w; x += 8) {
                int c = px[y * w + x];
                s += (299 * ((c >> 16) & 255) + 587 * ((c >> 8) & 255) + 114 * (c & 255)) / 1000;
                n++;
            }
        return n == 0 ? -1 : (float) s / n;
    }

    /** runs on the UI thread after each analysed frame: light, exposure, bright view, tip, metering on the plate */
    void assist(Pipeline.Result r, int w, int h) {
        if (!scanning) return;
        boolean dark = lux >= 0 && lux < DARK_LUX;
        darkFrames = dark ? darkFrames + 1 : 0;
        brightFrames = dark ? 0 : brightFrames + 1;
        emptyFrames = r.plates.isEmpty() ? emptyFrames + 1 : 0;
        boolean hasFlash = camera != null && camera.getCameraInfo().hasFlashUnit();
        if (lightPref.equals("auto") && hasFlash && !torchOn && darkFrames >= 3) {   // ~1 s of dark frames
            setTorch(true);
            autoLit = true;
            toast("Dark scene: phone light switched on");
        }
        if (darkFrames >= 3) { setExposure(true); setPhoneNight(true); }
        else if (brightFrames >= 15 && !torchOn) { setExposure(false); setPhoneNight(false); }
        applyBright();
        Pipeline.Plate small = null, review = null, blur = null;
        for (Pipeline.Plate p : r.plates) {
            if (p.x2 - p.x1 < 0.06f * w) small = p;
            if (p.status.equals("review")) review = p;
            if (blurry(p)) blur = p;
        }
        autoZoom(small, w);
        if (shooting) return;
        String tip = null; boolean good = false;
        if (dark && !hasFlash && emptyFrames >= 6) tip = "Dark scene and this phone has no light: move closer or use a street light.";
        else if (dark && emptyFrames >= 9) tip = "Still too dark to find a plate: move closer (2 to 4 m) and keep the light on the plate.";
        else if (small != null) tip = zoomPref.equals("on") ? "The plate is far away: zooming in. Hold still." : "The plate is far away (small in the picture): move closer, then hold still.";
        else if (blur != null) tip = "The picture is blurry: hold the phone still (the plate is not saved until it is sharp).";
        else if (review != null) tip = "Hold still for a moment: the readers do not agree yet.";
        else if (!r.plates.isEmpty()) { tip = "Plate found. Hold still."; good = true; }
        camTip.setVisibility(tip == null ? View.GONE : View.VISIBLE);
        if (tip != null) {
            camTip.setText(tip);
            camTip.setBackground(round(good ? Color.argb(200, 0, 106, 78) : Color.argb(210, 154, 91, 0), 0, 10));
        }
        long now = System.currentTimeMillis();
        if (!r.plates.isEmpty() && now - lastMeter > 2000) { lastMeter = now; meterOnPlate(r.plates.get(0), w, h); }
    }

    TextView nightChip() { return chip("☾ Night mode", Color.rgb(207, 224, 255), Color.rgb(31, 42, 68)); }

    void handleShare(Intent i) {
        if (i == null || !Intent.ACTION_SEND.equals(i.getAction())) return;
        Uri u = i.getParcelableExtra(Intent.EXTRA_STREAM);
        if (u == null) return;
        if (lpr == null) { pendingShare = u; return; }
        showTab("photo");
        runPhoto(u, "shared", "shared photo");
    }

    @Override protected void onNewIntent(Intent i) { super.onNewIntent(i); handleShare(i); }

    // ------------------------------------------------------------------------------------------ UI helpers
    TextView text(String s, float sp, int color, boolean bold) {
        TextView t = new TextView(this);
        t.setText(s); t.setTextSize(sp); t.setTextColor(color);
        if (bold) t.setTypeface(Typeface.DEFAULT_BOLD);
        return t;
    }

    GradientDrawable round(int fill, int stroke, float r) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(fill); g.setCornerRadius(dp(r));
        if (stroke != 0) g.setStroke(dp(1), stroke);
        return g;
    }

    Button button(String s, int style) {          // 0 primary, 1 outline, 2 text, 3 danger outline
        Button bt = new Button(this);
        bt.setText(s); bt.setAllCaps(false); bt.setTextSize(15); bt.setTypeface(Typeface.DEFAULT_BOLD);
        bt.setStateListAnimator(null);
        bt.setMinHeight(dp(48)); bt.setMinimumHeight(dp(48));
        if (style == 0) { bt.setTextColor(WHITE); bt.setBackground(round(GREEN, 0, 12)); }
        else if (style == 1) { bt.setTextColor(GREEN); bt.setBackground(round(WHITE, Color.rgb(196, 210, 202), 12)); }
        else if (style == 3) { bt.setTextColor(RED); bt.setBackground(round(WHITE, Color.rgb(240, 196, 202), 12)); }
        else { bt.setTextColor(MUTED); bt.setBackground(null); }
        bt.setPadding(dp(14), dp(10), dp(14), dp(10));
        return bt;
    }

    LinearLayout card() {
        LinearLayout l = new LinearLayout(this);
        l.setOrientation(LinearLayout.VERTICAL);
        l.setBackground(round(WHITE, LINE, 16));
        l.setPadding(dp(16), dp(14), dp(16), dp(14));
        return l;
    }

    LinearLayout row() {
        LinearLayout r = new LinearLayout(this);
        r.setOrientation(LinearLayout.HORIZONTAL);
        r.setGravity(Gravity.CENTER_VERTICAL);
        return r;
    }

    LinearLayout.LayoutParams lp(int w, int h, float weight, int top) {
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(w, h, weight);
        p.topMargin = dp(top);
        return p;
    }

    LinearLayout.LayoutParams side(int left) {
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(0, -2, 1);
        p.leftMargin = dp(left);
        return p;
    }

    void toast(String s) { runOnUiThread(() -> Toast.makeText(this, s, Toast.LENGTH_LONG).show()); }

    static String statusName(String s) {
        return "verified".equals(s) ? "Verified" : "likely".equals(s) ? "Likely" : "review".equals(s) ? "Check manually"
                : "corrected".equals(s) ? "Corrected by user" : (s == null ? "" : s);
    }

    TextView chip(String label, int fg, int bg) {
        TextView t = text(label, 12, fg, true);
        t.setBackground(round(bg, 0, 99));
        t.setPadding(dp(10), dp(3), dp(10), dp(4));
        return t;
    }

    TextView statusChip(String s) {
        if ("verified".equals(s)) return chip("✓ Verified", GREEN, GREEN_SOFT);
        if ("likely".equals(s)) return chip("Likely", AMBER, AMBER_SOFT);
        if ("corrected".equals(s)) return chip("✎ Corrected", Color.rgb(75, 58, 168), Color.rgb(231, 227, 255));
        return chip("Check manually", RED, RED_SOFT);
    }

    LinearLayout chips(View... vs) {
        LinearLayout r = row();
        for (View v : vs) {
            if (v == null) continue;
            LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(-2, -2);
            p.rightMargin = dp(6);
            r.addView(v, p);
        }
        return r;
    }

    TextView sectionTitle(String s) {
        TextView t = text(s, 17, INK, true);
        t.setPadding(0, 0, 0, dp(2));
        return t;
    }

    void copy(String s) {
        ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
        if (cm != null) { cm.setPrimaryClip(ClipData.newPlainText("plate", s)); toast("Copied: " + s); }
    }

    void setEngine(boolean ok, String s) {
        engineState.setText("● " + s);
        engineState.setTextColor(ok ? Color.rgb(60, 207, 145) : Color.rgb(255, 191, 77));
    }

    /** simple line icons drawn in code (no image files needed) */
    final class Icon extends View {
        final String kind; int color = MUTED;
        final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
        Icon(String kind) { super(V4Activity.this); this.kind = kind; p.setStyle(Paint.Style.STROKE); p.setStrokeCap(Paint.Cap.ROUND); p.setStrokeJoin(Paint.Join.ROUND); }
        void setColor(int c) { color = c; invalidate(); }
        @Override protected void onDraw(Canvas c) {
            float s = Math.min(getWidth(), getHeight()) / 24f, ox = (getWidth() - 24 * s) / 2, oy = (getHeight() - 24 * s) / 2;
            c.save(); c.translate(ox, oy); c.scale(s, s);
            p.setColor(color); p.setStrokeWidth(1.9f); p.setStyle(Paint.Style.STROKE);
            Path path = new Path();
            switch (kind) {
                case "photo":
                    path.moveTo(4, 7); path.lineTo(7, 7); path.lineTo(9, 4.5f); path.lineTo(15, 4.5f); path.lineTo(17, 7); path.lineTo(20, 7);
                    path.lineTo(20, 19); path.lineTo(4, 19); path.close();
                    c.drawPath(path, p); c.drawCircle(12, 13, 3.6f, p); break;
                case "scan":
                    float[][] cs = {{4, 8, 4, 4, 8, 4}, {16, 4, 20, 4, 20, 8}, {20, 16, 20, 20, 16, 20}, {8, 20, 4, 20, 4, 16}};
                    for (float[] k : cs) { Path q = new Path(); q.moveTo(k[0], k[1]); q.lineTo(k[2], k[3]); q.lineTo(k[4], k[5]); c.drawPath(q, p); }
                    c.drawRect(7.5f, 9.5f, 16.5f, 14.5f, p); break;
                case "screen":                                                 // V5: a screen with a play mark
                    c.drawRoundRect(new RectF(3, 4.5f, 21, 16.5f), 2, 2, p);
                    c.drawLine(9, 20, 15, 20, p); c.drawLine(12, 16.5f, 12, 20, p);
                    Path tri = new Path(); tri.moveTo(10.3f, 7.8f); tri.lineTo(10.3f, 13.2f); tri.lineTo(14.8f, 10.5f); tri.close();
                    p.setStyle(Paint.Style.FILL); c.drawPath(tri, p); break;
                case "records":
                    c.drawRoundRect(new RectF(4, 4, 20, 20), 2.5f, 2.5f, p);
                    c.drawLine(8, 9, 16, 9, p); c.drawLine(8, 12.5f, 16, 12.5f, p); c.drawLine(8, 16, 13, 16, p); break;
                default:
                    c.drawCircle(12, 12, 8.5f, p); c.drawLine(12, 11, 12, 16.5f, p);
                    p.setStyle(Paint.Style.FILL); c.drawCircle(12, 7.8f, 1.2f, p); break;
            }
            c.restore();
        }
    }

    // ------------------------------------------------------------------------------------------ layout
    View buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(BG);
        // header
        LinearLayout bar = row();
        bar.setBackgroundColor(DARK);
        bar.setPadding(dp(18), dp(14), dp(14), dp(14));
        LinearLayout titles = new LinearLayout(this);
        titles.setOrientation(LinearLayout.VERTICAL);
        LinearLayout tr = row();
        tr.addView(text("BanglaLPR", 21, WHITE, true));
        TextView v3 = chip(NAME, Color.rgb(6, 33, 24), Color.rgb(60, 207, 145));
        LinearLayout.LayoutParams vp = new LinearLayout.LayoutParams(-2, -2);
        vp.leftMargin = dp(8);
        tr.addView(v3, vp);
        titles.addView(tr);
        titles.addView(text("Bangla number plate reader · offline", 12.5f, Color.rgb(167, 196, 182), false));
        bar.addView(titles, new LinearLayout.LayoutParams(0, -2, 1));
        engineState = text("● Loading model…", 12.5f, Color.rgb(255, 191, 77), true);
        engineState.setBackground(round(Color.argb(30, 255, 255, 255), 0, 99));
        engineState.setPadding(dp(10), dp(5), dp(10), dp(5));
        nightBtn = text("", 12.5f, WHITE, true);
        nightBtn.setPadding(dp(10), dp(5), dp(10), dp(5));
        nightBtn.setOnClickListener(v -> cycleNight());
        LinearLayout.LayoutParams np = new LinearLayout.LayoutParams(-2, -2);
        np.rightMargin = dp(6);
        bar.addView(nightBtn, np);
        showNight();
        bar.addView(engineState);
        root.addView(bar);

        content = new FrameLayout(this);
        root.addView(content, new LinearLayout.LayoutParams(-1, 0, 1));
        panels.put("photo", buildPhoto()); panels.put("scan", buildScan()); panels.put("records", buildRecords()); panels.put("help", buildHelp());
        if (V5) panels.put("screen", buildScreen());                        // V5: YouTube / screen video
        for (View v : panels.values()) content.addView(v, new FrameLayout.LayoutParams(-1, -1));

        // bottom navigation
        View divider = new View(this);
        divider.setBackgroundColor(LINE);
        root.addView(divider, new LinearLayout.LayoutParams(-1, dp(1)));
        LinearLayout nav = row();
        nav.setBackgroundColor(WHITE);
        String[][] items = V5 ? new String[][]{{"photo", "Photo"}, {"scan", "Live scan"}, {"screen", "Screen"}, {"records", "Records"}, {"help", "Help"}}
                : new String[][]{{"photo", "Photo"}, {"scan", "Live scan"}, {"records", "Records"}, {"help", "Help"}};
        for (String[] it : items) {
            LinearLayout b = new LinearLayout(this);
            b.setOrientation(LinearLayout.VERTICAL);
            b.setGravity(Gravity.CENTER);
            b.setPadding(0, dp(6), 0, dp(6));
            Icon ic = new Icon(it[0]);
            b.addView(ic, new LinearLayout.LayoutParams(dp(26), dp(26)));
            TextView lab = text(it[1], 12, MUTED, false);
            lab.setGravity(Gravity.CENTER);
            b.addView(lab);
            b.setTag(it[0]);
            b.setOnClickListener(v -> showTab((String) v.getTag()));
            navItems.put(it[0], b);
            nav.addView(b, new LinearLayout.LayoutParams(0, dp(62), 1));
        }
        root.addView(nav);
        return root;
    }

    void showTab(String key) {
        for (Map.Entry<String, View> e : panels.entrySet()) e.getValue().setVisibility(e.getKey().equals(key) ? View.VISIBLE : View.GONE);
        for (Map.Entry<String, LinearLayout> e : navItems.entrySet()) {
            boolean on = e.getKey().equals(key);
            LinearLayout b = e.getValue();
            ((Icon) b.getChildAt(0)).setColor(on ? GREEN : MUTED);
            TextView t = (TextView) b.getChildAt(1);
            t.setTextColor(on ? GREEN : MUTED);
            t.setTypeface(on ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
            b.setBackground(on ? round(GREEN_SOFT, 0, 14) : null);
        }
        if (key.equals("records")) loadRecords();
        if (!key.equals("scan") && scanning) stopCamera();
    }

    ScrollView scroller(LinearLayout l) {
        ScrollView sv = new ScrollView(this);
        sv.setFillViewport(true);
        l.setPadding(dp(14), dp(14), dp(14), dp(24));
        sv.addView(l);
        return sv;
    }

    LinearLayout vertical() {
        LinearLayout l = new LinearLayout(this);
        l.setOrientation(LinearLayout.VERTICAL);
        return l;
    }

    // ------------------------------------------------------------------------------------------ photo
    View buildPhoto() {
        LinearLayout l = vertical();
        LinearLayout hero = card();
        hero.setGravity(Gravity.CENTER_HORIZONTAL);
        hero.setPadding(dp(18), dp(22), dp(18), dp(18));
        Icon ic = new Icon("photo");
        ic.setColor(GREEN);
        ic.setBackground(round(GREEN_SOFT, 0, 16));
        hero.addView(ic, new LinearLayout.LayoutParams(dp(58), dp(58)));
        TextView h = text("Read a number plate", 20, INK, true);
        h.setGravity(Gravity.CENTER);
        hero.addView(h, lp(-2, -2, 0, 12));
        TextView sub = text("Take a photo of a vehicle or pick one from your gallery. The plate is read on this phone.", 14, MUTED, false);
        sub.setGravity(Gravity.CENTER);
        hero.addView(sub, lp(-1, -2, 0, 4));
        Button take = button("Take a photo", 0), gal = button("Choose from gallery", 1);
        take.setOnClickListener(v -> {
            try {
                File dir = new File(getCacheDir(), "photos");
                dir.mkdirs();
                photoUri = FileProvider.getUriForFile(this, getPackageName() + ".files", new File(dir, "shot.jpg"));
                takePicture.launch(photoUri);
            } catch (Exception e) { toast("Camera app: " + e.getMessage()); }
        });
        gal.setOnClickListener(v -> pickImage.launch("image/*"));
        hero.addView(take, lp(-1, -2, 0, 16));
        hero.addView(gal, lp(-1, -2, 0, 8));
        TextView note = text("Each plate found is saved: plate picture + one row in plates.csv (see Records).", 12.5f, GREEN, false);
        note.setGravity(Gravity.CENTER);
        hero.addView(note, lp(-1, -2, 0, 12));
        l.addView(hero);

        photoInfo = text("", 13, MUTED, false);
        photoInfo.setVisibility(View.GONE);
        l.addView(photoInfo, lp(-1, -2, 0, 12));
        LinearLayout pc = card();
        pc.setPadding(dp(6), dp(6), dp(6), dp(6));
        photoView = new ImageView(this);
        photoView.setAdjustViewBounds(true);
        photoView.setClipToOutline(true);
        photoView.setBackground(round(Color.rgb(11, 21, 16), 0, 12));
        pc.addView(photoView, new LinearLayout.LayoutParams(-1, -2));
        pc.setVisibility(View.GONE);
        photoCard = pc;
        l.addView(pc, lp(-1, -2, 0, 10));
        photoPlates = vertical();
        l.addView(photoPlates, lp(-1, -2, 0, 4));
        return scroller(l);
    }

    Bitmap decode(Uri uri) throws Exception {
        Bitmap bm;
        if (Build.VERSION.SDK_INT >= 28) {
            bm = ImageDecoder.decodeBitmap(ImageDecoder.createSource(getContentResolver(), uri), (d, info, src) -> {
                d.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
                int big = Math.max(info.getSize().getWidth(), info.getSize().getHeight());
                if (big > 1600) { float s = 1600f / big; d.setTargetSize(Math.round(info.getSize().getWidth() * s), Math.round(info.getSize().getHeight() * s)); }
            });
        } else {
            try (InputStream in = getContentResolver().openInputStream(uri)) { bm = BitmapFactory.decodeStream(in); }
            int big = Math.max(bm.getWidth(), bm.getHeight());
            if (big > 1600) bm = Bitmap.createScaledBitmap(bm, bm.getWidth() * 1600 / big, bm.getHeight() * 1600 / big, true);
        }
        return bm.copy(Bitmap.Config.ARGB_8888, true);
    }

    void runPhoto(Uri uri, String source, String filename) {
        if (lpr == null) { toast("The model is still loading, try again in a few seconds"); return; }
        photoInfo.setVisibility(View.VISIBLE);
        photoInfo.setText("Reading the photo on this phone…");
        photoPlates.removeAllViews();
        final boolean night = nightOn();
        worker.execute(() -> {
            try {
                Bitmap bm = decode(uri);
                int w = bm.getWidth(), h = bm.getHeight();
                int[] px = new int[w * h];
                bm.getPixels(px, 0, w, 0, 0, w, h);
                Img full = Img.fromArgb(px, w, h);
                final float photoLux = frameLight(px, w, h);
                Pipeline.Result r = lpr.process(full, night);
                if (vehicles != null) { try { vehicles.fill(full, r.plates); } catch (Throwable e) { Log.e("BanglaLPR", "vehicles", e); } }
                Canvas c = new Canvas(bm);
                Paint box = new Paint(Paint.ANTI_ALIAS_FLAG), txt = new Paint(Paint.ANTI_ALIAS_FLAG), bg = new Paint();
                box.setStyle(Paint.Style.STROKE);
                box.setStrokeWidth(Math.max(3, w / 300f));
                txt.setColor(WHITE); txt.setTextSize(Math.max(24, w / 28f)); txt.setFakeBoldText(true);
                List<Records.Row> saved = new ArrayList<>();
                for (Pipeline.Plate p : r.plates) {
                    int col = Overlay.color(p.status);
                    box.setColor(col); bg.setColor(col);
                    c.drawRect(p.x1, p.y1, p.x2, p.y2, box);
                    String lab = p.text.isEmpty() ? "?" : p.text;
                    float ty = Math.max(txt.getTextSize(), p.y1 - 8);
                    c.drawRect(p.x1, ty - txt.getTextSize(), p.x1 + txt.measureText(lab) + 12, ty + 8, bg);
                    c.drawText(lab, p.x1 + 6, ty, txt);
                    saved.add(rec.add(p.text, Vocab.normText(p.text), p.english, p.status, p.valid, p.conf, p.detConf, source, filename,
                            MainActivity.toBitmap(p.crop), r.night, p.vehicleType, p.vehicleConf,
                            p.vehicleCrop == null ? null : MainActivity.toBitmap(p.vehicleCrop)));
                }
                runOnUiThread(() -> {
                    photoCard.setVisibility(View.VISIBLE);
                    photoView.setImageBitmap(bm);
                    photoInfo.setText(r.plates.isEmpty() ? String.format(Locale.US, "Read in %.0f ms", r.msTotal)
                            : String.format(Locale.US, "%d plate%s found in %.0f ms · saved to Records", r.plates.size(), r.plates.size() == 1 ? "" : "s", r.msTotal)
                            + (r.night ? " · night mode" : ""));
                    if (r.plates.isEmpty()) {
                        LinearLayout c2 = card();
                        c2.addView(text("No plate found", 17, INK, true));
                        c2.addView(text(photoLux < DARK_LUX
                                ? String.format(Locale.US, "This photo is dark (scene light %.0f of 255). Take it again with the flash on, 2 to 4 m from the plate, or use Live scan: it switches the phone light on by itself.", photoLux)
                                : "Move closer so the plate fills more of the photo, and keep it in focus.", 14, MUTED, false));
                        photoPlates.addView(c2, lp(-1, -2, 0, 10));
                    }
                    boolean anyHit = false;
                    for (int i = 0; i < r.plates.size(); i++) {
                        photoPlates.addView(plateCard(r.plates.get(i), saved.get(i)), lp(-1, -2, 0, 10));
                        anyHit |= saved.get(i).watch > 0;
                    }
                    if (anyHit) { vibrate(600); toast("WATCHLIST MATCH"); }
                });
            } catch (Throwable e) {
                Log.e("BanglaLPR", "photo", e);
                runOnUiThread(() -> photoInfo.setText("Error: " + MainActivity.err(e)));
            }
        });
    }

    View plateCard(Pipeline.Plate p, Records.Row saved) {
        boolean hit = saved != null && saved.watch > 0;
        LinearLayout c = card();
        if (hit) c.setBackground(round(RED_SOFT, RED, 16));
        if (p.vehicleCrop != null) {
            ImageView vv = new ImageView(this);
            vv.setImageBitmap(MainActivity.toBitmap(p.vehicleCrop));
            vv.setScaleType(ImageView.ScaleType.FIT_CENTER);
            vv.setBackground(round(Color.rgb(17, 17, 17), 0, 10));
            vv.setClipToOutline(true);
            c.addView(vv, new LinearLayout.LayoutParams(-1, dp(170)));
        }
        ImageView iv = new ImageView(this);
        iv.setImageBitmap(MainActivity.toBitmap(p.crop));
        iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
        iv.setBackground(round(Color.rgb(17, 17, 17), 0, 10));
        iv.setClipToOutline(true);
        c.addView(iv, lp(-1, dp(104), 0, p.vehicleCrop != null ? 8 : 0));
        LinearLayout tr = row();
        LinearLayout tt = vertical();
        tt.addView(text(p.text.isEmpty() ? "(could not read)" : p.text, 25, INK, true));
        TextView en = text(p.english, 13, MUTED, false);
        en.setTypeface(Typeface.MONOSPACE);
        tt.addView(en);
        tr.addView(tt, new LinearLayout.LayoutParams(0, -2, 1));
        if (!p.text.isEmpty()) {
            Button cp = button("Copy", 1);
            cp.setTextSize(13); cp.setMinHeight(dp(38)); cp.setMinimumHeight(dp(38));
            cp.setOnClickListener(v -> copy(p.text));
            tr.addView(cp);
        }
        c.addView(tr, lp(-1, -2, 0, 10));
        c.addView(chips(statusChip(p.status), p.valid ? chip("BRTA layout ✓", MUTED, BG) : chip("layout not valid", RED, RED_SOFT),
                hit ? chip("WATCHLIST", WHITE, RED) : null, p.night ? nightChip() : null,
                p.vehicleType != null ? chip("not found".equals(p.vehicleType) ? "vehicle: not found" : p.vehicleType, MUTED, BG) : null), lp(-1, -2, 0, 8));
        if (saved != null) {
            TextView sv = text("✓ Saved as record #" + saved.id + (saved.crop != null ? "  ·  " + new File(saved.crop).getName() : ""), 12, GREEN, true);
            sv.setSingleLine(true); sv.setEllipsize(TextUtils.TruncateAt.END);
            c.addView(sv, lp(-1, -2, 0, 10));
        }
        if (saved != null && correctPref.equals("on") && "review".equals(p.status)) {     // V4: ask the user
            LinearLayout fx = row();
            fx.setGravity(Gravity.CENTER_VERTICAL);
            fx.setPadding(dp(10), dp(8), dp(8), dp(8));
            fx.setBackground(round(AMBER_SOFT, 0, 10));
            TextView q = text("The readers do not agree. Is this right? If not, type the right text: it is kept for training.", 13, INK, false);
            fx.addView(q, new LinearLayout.LayoutParams(0, -2, 1));
            Button fb = button("Correct it", 1);
            fb.setTextSize(13); fb.setMinHeight(dp(38)); fb.setMinimumHeight(dp(38));
            fx.addView(fb);
            c.addView(fx, lp(-1, -2, 0, 10));
            TextView big = (TextView) tt.getChildAt(0);
            fb.setOnClickListener(v -> showFix(saved.id, p.text, p.text, MainActivity.toBitmap(p.crop), r -> {
                big.setText(r.text); en.setText(r.english);
                q.setText("Corrected by you. The model read: " + (p.text.isEmpty() ? "(nothing)" : p.text));
                fb.setText("Edit");
            }));
        }
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, String> e : p.readers.entrySet()) sb.append(sb.length() == 0 ? "" : "\n").append(e.getKey()).append(":  ").append(e.getValue().isEmpty() ? "—" : e.getValue());
        if (sb.length() > 0) {
            TextView more = text("What each reader saw  ▾", 13, MUTED, false);
            TextView det = text(sb.toString(), 13, MUTED, false);
            det.setVisibility(View.GONE);
            det.setPadding(dp(10), dp(6), 0, 0);
            more.setPadding(0, dp(8), 0, dp(2));
            more.setOnClickListener(v -> {
                boolean open = det.getVisibility() == View.VISIBLE;
                det.setVisibility(open ? View.GONE : View.VISIBLE);
                more.setText(open ? "What each reader saw  ▾" : "What each reader saw  ▴");
            });
            c.addView(more); c.addView(det);
        }
        return c;
    }

    // ------------------------------------------------------------------------------------------ live scan
    View buildScan() {
        LinearLayout l = vertical();
        l.setPadding(dp(14), dp(14), dp(14), dp(14));
        FrameLayout cam = new FrameLayout(this);
        cam.setBackground(round(Color.rgb(11, 21, 16), 0, 16));
        cam.setClipToOutline(true);
        preview = new PreviewView(this);
        preview.setScaleType(PreviewView.ScaleType.FILL_CENTER);
        // TextureView mode: the Bright view colour filter needs a view layer (a SurfaceView would ignore it)
        preview.setImplementationMode(PreviewView.ImplementationMode.COMPATIBLE);
        overlay = new Overlay(this);
        cam.addView(preview, new FrameLayout.LayoutParams(-1, -1));
        cam.addView(overlay, new FrameLayout.LayoutParams(-1, -1));
        overlay.setOnTouchListener((v, ev) -> {                              // tap to focus + meter on that spot
            if (scanning && ev.getAction() == android.view.MotionEvent.ACTION_UP) {
                meterAt(ev.getX(), ev.getY());
                lastMeter = System.currentTimeMillis() + 3000;                // keep the user's spot for ~5 s
                toast("Focus and exposure set on that spot");
            }
            return scanning;
        });
        camTip = text("", 13, WHITE, true);
        camTip.setPadding(dp(10), dp(6), dp(10), dp(6));
        camTip.setVisibility(View.GONE);
        FrameLayout.LayoutParams tipLp = new FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        tipLp.setMargins(dp(12), dp(12), dp(12), dp(12));
        cam.addView(camTip, tipLp);
        LinearLayout hint = vertical();
        hint.setGravity(Gravity.CENTER);
        Icon hi = new Icon("scan");
        hi.setColor(Color.rgb(127, 153, 140));
        hint.addView(hi, new LinearLayout.LayoutParams(dp(54), dp(54)));
        TextView ht = text("Tap Start, then point the back camera at a number plate", 14, Color.rgb(160, 184, 172), false);
        ht.setGravity(Gravity.CENTER);
        ht.setPadding(dp(24), dp(8), dp(24), 0);
        hint.addView(ht);
        camHint = hint;
        cam.addView(hint, new FrameLayout.LayoutParams(-1, -1));
        camStat = text("", 12, WHITE, false);
        camStat.setBackground(round(Color.argb(150, 0, 0, 0), 0, 8));
        camStat.setPadding(dp(8), dp(4), dp(8), dp(4));
        camStat.setVisibility(View.GONE);
        FrameLayout.LayoutParams sp = new FrameLayout.LayoutParams(-2, -2, Gravity.TOP | Gravity.START);
        sp.setMargins(dp(10), dp(10), dp(10), dp(10));
        cam.addView(camStat, sp);
        l.addView(cam, new LinearLayout.LayoutParams(-1, 0, 1));
        scanBtn = button("Start scanning", 0);
        scanBtn.setOnClickListener(v -> {
            if (scanning) stopCamera();
            else if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCamera();
            else camPerm.launch(Manifest.permission.CAMERA);
        });
        LinearLayout btns = row();
        btns.addView(scanBtn, new LinearLayout.LayoutParams(0, -2, 1));
        torchBtn = button("Light on", 1);
        torchBtn.setVisibility(View.GONE);
        torchBtn.setOnClickListener(v -> setTorch(!torchOn));
        LinearLayout.LayoutParams tp = new LinearLayout.LayoutParams(-2, -2);
        tp.leftMargin = dp(8);
        btns.addView(torchBtn, tp);
        nightShotBtn = button("☾ Night shot", 1);
        nightShotBtn.setVisibility(View.GONE);
        nightShotBtn.setOnClickListener(v -> startNightShot());
        LinearLayout.LayoutParams np2 = new LinearLayout.LayoutParams(-2, -2);
        np2.leftMargin = dp(8);
        btns.addView(nightShotBtn, np2);
        l.addView(btns, lp(-1, -2, 0, 12));
        LinearLayout assistRow = row();                                     // V4 low-light assist switches
        assistRow.setGravity(Gravity.CENTER_VERTICAL);
        lightBtn = text("", 12.5f, INK, true);
        brightBtn = text("", 12.5f, INK, true);
        for (TextView t2 : new TextView[]{lightBtn, brightBtn}) t2.setPadding(dp(10), dp(6), dp(10), dp(6));
        lightBtn.setOnClickListener(v -> cycleLight());
        brightBtn.setOnClickListener(v -> cycleBright());
        assistRow.addView(lightBtn);
        LinearLayout.LayoutParams bp = new LinearLayout.LayoutParams(-2, -2);
        bp.leftMargin = dp(8);
        assistRow.addView(brightBtn, bp);
        zoomBtn = text("", 12.5f, INK, true);
        blurBtn = text("", 12.5f, INK, true);
        for (TextView t2 : new TextView[]{zoomBtn, blurBtn}) {
            t2.setPadding(dp(10), dp(6), dp(10), dp(6));
            LinearLayout.LayoutParams zp = new LinearLayout.LayoutParams(-2, -2);
            zp.leftMargin = dp(8);
            assistRow.addView(t2, zp);
        }
        zoomBtn.setOnClickListener(v -> togglePref("zoom"));
        blurBtn.setOnClickListener(v -> togglePref("blur"));
        luxText = text("", 12, MUTED, false);
        luxText.setGravity(Gravity.END);
        luxText.setPadding(dp(10), 0, dp(4), 0);
        assistRow.addView(luxText, new LinearLayout.LayoutParams(-2, -2));
        HorizontalScrollView hs = new HorizontalScrollView(this);
        hs.setHorizontalScrollBarEnabled(false);
        hs.setFillViewport(true);
        hs.addView(assistRow, new FrameLayout.LayoutParams(-1, -2));
        l.addView(hs, lp(-1, -2, 0, 10));
        showAssist();
        LinearLayout c = card();
        LinearLayout top = row();
        top.addView(text("Last saved plate", 12.5f, MUTED, true), new LinearLayout.LayoutParams(0, -2, 1));
        sessionCount = text("", 12.5f, MUTED, false);
        top.addView(sessionCount);
        c.addView(top);
        LinearLayout r = row();
        lastCrop = new ImageView(this);
        lastCrop.setAdjustViewBounds(true);
        lastCrop.setVisibility(View.GONE);
        r.addView(lastCrop, new LinearLayout.LayoutParams(dp(110), -2));
        LinearLayout t = vertical();
        t.setPadding(dp(12), 0, 0, 0);
        lastText = text("—", 22, INK, true);
        lastEn = text("A plate is saved when 3 frames read the same text (the label shows 1/3, 2/3, then ✓); then once per 10 seconds. The phone vibrates.", 12.5f, MUTED, false);
        lastChips = row();
        t.addView(lastText); t.addView(lastEn); t.addView(lastChips, lp(-2, -2, 0, 4));
        r.addView(t, new LinearLayout.LayoutParams(0, -2, 1));
        c.addView(r, lp(-1, -2, 0, 6));
        l.addView(c, lp(-1, -2, 0, 12));
        return l;
    }

    void startCamera() {
        if (lpr == null) { toast("The model is still loading…"); return; }
        ListenableFuture<ProcessCameraProvider> f = ProcessCameraProvider.getInstance(this);
        f.addListener(() -> {
            try {
                camProvider = f.get();
                checkNightExtension();
                ResolutionSelector rs = new ResolutionSelector.Builder()
                        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                        .setResolutionStrategy(new ResolutionStrategy(new Size(1280, 720), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
                        .build();
                Preview pv = new Preview.Builder().setResolutionSelector(rs).build();
                pv.setSurfaceProvider(preview.getSurfaceProvider());
                ImageAnalysis an = new ImageAnalysis.Builder().setResolutionSelector(rs)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888).build();
                an.setAnalyzer(worker, this::analyze);
                camProvider.unbindAll();
                camera = camProvider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, pv, an);
                scanning = true;
                darkFrames = brightFrames = emptyFrames = smallFrames = 0; autoLit = expBoosted = false; lux = -1;
                shooting = false;
                readNightCaps();
                showNight();
                showAssist();
                // light: On = always; Auto = on now if the clock says night, otherwise as soon as the frames are dark
                if (lightPref.equals("on") || (lightPref.equals("auto") && nightOn())) { setTorch(true); autoLit = lightPref.equals("auto"); }
                camHint.setVisibility(View.GONE);
                camStat.setVisibility(View.VISIBLE);
                scanBtn.setText("Stop");
                scanBtn.setBackground(round(RED, 0, 12));
            } catch (Exception e) { toast("Camera: " + e.getMessage()); }
        }, ContextCompat.getMainExecutor(this));
    }

    void stopCamera() {
        scanning = false;
        vote.clear();
        if (camProvider != null) camProvider.unbindAll();
        camera = null; torchOn = false; expBoosted = false; lux = -1; phoneNight = null; shooting = false;
        if (torchBtn != null) torchBtn.setText("Light on");
        applyBright();
        if (camTip != null) camTip.setVisibility(View.GONE);
        showNight();
        showAssist();
        overlay.show(new ArrayList<>(), 1, 1);
        camHint.setVisibility(View.VISIBLE);
        camStat.setVisibility(View.GONE);
        scanBtn.setText("Start scanning");
        scanBtn.setBackground(round(GREEN, 0, 12));
    }

    void analyze(ImageProxy proxy) {
        try {
            if (!scanning || lpr == null) return;
            Bitmap bm = proxy.toBitmap();
            int rot = proxy.getImageInfo().getRotationDegrees();
            if (rot != 0) {
                Matrix m = new Matrix();
                m.postRotate(rot);
                bm = Bitmap.createBitmap(bm, 0, 0, bm.getWidth(), bm.getHeight(), m, true);
            }
            int w = bm.getWidth(), h = bm.getHeight();
            int[] px = new int[w * h];
            bm.getPixels(px, 0, w, 0, 0, w, h);
            lux = frameLight(px, w, h);
            if (shooting) { addShotFrame(px, w, h); return; }
            LiveFrame f = readFrame(px, w, h, vote);
            Pipeline.Result r = f.r;
            runOnUiThread(() -> { try { assist(r, w, h); } catch (Throwable e) { Log.e("BanglaLPR", "assist", e); } });
            overlay.show(f.items, w, h);
            final double ms = r.msTotal;
            runOnUiThread(() -> camStat.setText(String.format(Locale.US, "%.0f ms per frame · %d plate(s)", ms, r.plates.size())
                    + (r.night ? " · night mode" : "") + (torchOn ? " · light on" : "") + (expBoosted ? " · exposure +" : "")
                    + (r.darkZoom ? " · dark zoom" : "") + (phoneNight != null ? " · " + phoneNight : "")
                    + (camera != null && camera.getCameraInfo().getZoomState().getValue() != null && camera.getCameraInfo().getZoomState().getValue().getZoomRatio() > 1.01f
                       ? String.format(Locale.US, " · zoom %.1fx", camera.getCameraInfo().getZoomState().getValue().getZoomRatio()) : "")
                    + (r.plates.isEmpty() ? "" : " · hold still: 3 frames must agree")));
            saveConfirmed(f, px, w, h, false);
        } catch (Throwable e) {
            Log.e("BanglaLPR", "frame", e);
            runOnUiThread(() -> camStat.setText("error: " + MainActivity.err(e)));
        } finally {
            proxy.close();
        }
    }

    /** one live frame read (Live scan, and V5's screen video mode): the plates, the frame vote, the boxes to draw */
    static final class LiveFrame {
        Pipeline.Result r; long now;
        final List<FrameVote.Obs<Pipeline.Plate>> obs = new ArrayList<>();
        List<FrameVote.Done<Pipeline.Plate>> confirmed;
        final List<Overlay.Item> items = new ArrayList<>();
    }

    /** worker thread: read a frame and vote: a plate counts once 3 frames of the same box read the same text */
    LiveFrame readFrame(int[] px, int w, int h, FrameVote<Pipeline.Plate> vote) throws Exception {
        LiveFrame f = new LiveFrame();
        Pipeline.Result r = f.r = lpr.process(Img.fromArgb(px, w, h), nightOn());
        f.now = System.currentTimeMillis();
        for (Pipeline.Plate p : r.plates)
            f.obs.add(new FrameVote.Obs<>(p.x1, p.y1, p.x2, p.y2, p.valid && !blurry(p), Vocab.normText(p.text), p.text, p));   // a blurry frame is no vote
        f.confirmed = vote.update(f.obs, f.now);
        for (FrameVote.Obs<Pipeline.Plate> o : f.obs) {
            Pipeline.Plate p = o.payload;
            Overlay.Item it = new Overlay.Item();
            it.x1 = p.x1; it.y1 = p.y1; it.x2 = p.x2; it.y2 = p.y2; it.status = p.status;
            it.label = (p.text.isEmpty() ? "?" : p.text) + (blurry(p) ? "  (blurry)" : o.confirmed ? "  ✓" : p.valid ? "  " + Math.min(o.agree, o.needed) + "/" + o.needed : "");
            f.items.add(it);
        }
        return f;
    }

    /** worker thread: save each plate the vote confirmed (the same plate at most once per 10 s), with its vehicle */
    void saveConfirmed(LiveFrame f, int[] px, int w, int h, boolean screen) {
        for (FrameVote.Done<Pipeline.Plate> d : f.confirmed) {
            Pipeline.Plate p = d.best;                                     // the newest frame with the agreed text
            String n = d.key;
            Long last = recent.get(n);
            if (last != null && f.now - last < 10_000) continue;          // same plate: save once per 10 s
            recent.put(n, f.now);
            Bitmap crop = MainActivity.toBitmap(p.crop);
            Bitmap vbm = null;
            if (vehicles != null) {                                        // vehicle: only for a plate being saved
                try {
                    Img frameImg = Img.fromArgb(px, w, h);
                    Pipeline.Plate here = p;                               // this frame's box of the same track
                    for (FrameVote.Obs<Pipeline.Plate> o : f.obs) if (o.confirmed && o.key.equals(n)) here = o.payload;
                    List<Pipeline.Plate> one = new ArrayList<>();
                    one.add(here);
                    vehicles.fill(frameImg, one);
                    p.vehicleType = here.vehicleType; p.vehicleConf = here.vehicleConf; p.vehicleCrop = here.vehicleCrop;
                    if (p.vehicleCrop != null) vbm = MainActivity.toBitmap(p.vehicleCrop);
                } catch (Throwable e) { Log.e("BanglaLPR", "vehicles", e); }
            }
            Records.Row saved = rec.add(p.text, n, p.english, p.status, true, p.conf, p.detConf, screen ? "screen" : "camera",
                    screen ? "screen video" : "live scan", crop, f.r.night, p.vehicleType, p.vehicleConf, vbm);
            if (screen) {
                screenSaved++;
                lastScreenPlate = p.text;
                runOnUiThread(() -> showScreenLast(p, crop, saved));
            } else {
                sessionSaved++;
                runOnUiThread(() -> showLast(p, crop, saved));
            }
            vibrate(saved.watch > 0 ? 600 : 60);
            if (saved.watch > 0) toast("WATCHLIST MATCH: " + p.text);
        }
    }

    void showLast(Pipeline.Plate p, Bitmap crop, Records.Row saved) {
        lastText.setText(p.text);
        lastEn.setText(p.english + "  ·  record #" + saved.id);
        lastCrop.setImageBitmap(crop);
        lastCrop.setVisibility(crop == null ? View.GONE : View.VISIBLE);
        lastChips.removeAllViews();
        lastChips.addView(statusChip(p.status));
        if (saved.watch > 0) { TextView w = chip("WATCHLIST", WHITE, RED); LinearLayout.LayoutParams q = new LinearLayout.LayoutParams(-2, -2); q.leftMargin = dp(6); lastChips.addView(w, q); }
        sessionCount.setText(sessionSaved + " saved this session");
    }

    // ------------------------------------------------------------------------------------------ V5: YouTube / screen video
    View buildScreen() {
        LinearLayout l = vertical();
        LinearLayout c = card();
        c.addView(sectionTitle("YouTube / screen video"));
        c.addView(text("Read the plates in a video that plays on this phone (YouTube or any other app), the same way as Live "
                + "scan: boxes and readings over the video, and a plate is saved when 3 frames read the same text, then once "
                + "per 10 seconds. Nothing is downloaded: only the picture on the screen is read, on this phone.", 13.5f, MUTED, false), lp(-1, -2, 0, 4));
        String[] steps = {
                "Tap Start. Android asks to share the screen: on Android 14 or newer choose \"A single app\" and then YouTube (or \"Entire screen\"), then Start.",
                "YouTube opens. Play the video full screen (turn the phone sideways). Boxes and readings appear over the video.",
                "Stop with the ■ Stop chip at the top (drag it out of the way), with Stop in the notification, or here."};
        for (int i = 0; i < steps.length; i++) {
            LinearLayout r = row();
            r.setGravity(Gravity.TOP);
            TextView n = text(String.valueOf(i + 1), 13, GREEN, true);
            n.setGravity(Gravity.CENTER);
            n.setBackground(round(GREEN_SOFT, 0, 99));
            r.addView(n, new LinearLayout.LayoutParams(dp(24), dp(24)));
            TextView t = text(steps[i], 13.5f, INK, false);
            t.setPadding(dp(10), dp(1), 0, 0);
            r.addView(t, new LinearLayout.LayoutParams(0, -2, 1));
            c.addView(r, lp(-1, -2, 0, 10));
        }
        scrBtn = button("Start reading the screen", 0);
        scrBtn.setOnClickListener(v -> { if (screenOn) ScreenCaptureService.stop(); else startScreenFlow(); });
        c.addView(scrBtn, lp(-1, -2, 0, 14));
        Button yt = button("Open YouTube", 1);
        yt.setOnClickListener(v -> openVideoApp());
        c.addView(yt, lp(-1, -2, 0, 8));
        LinearLayout sw = row();
        scrBoxesBtn = text("", 12.5f, INK, true);
        scrBlurBtn = text("", 12.5f, INK, true);
        for (TextView t2 : new TextView[]{scrBoxesBtn, scrBlurBtn}) {
            t2.setPadding(dp(10), dp(6), dp(10), dp(6));
            LinearLayout.LayoutParams zp = new LinearLayout.LayoutParams(-2, -2);
            zp.rightMargin = dp(8);
            sw.addView(t2, zp);
        }
        scrBoxesBtn.setOnClickListener(v -> {
            boxesPref = boxesPref.equals("on") ? "off" : "on";
            getSharedPreferences("lpr", MODE_PRIVATE).edit().putString("boxes", boxesPref).apply();
            toast(boxesPref.equals("on") ? "Boxes over the video: on (from the next Start)" : "Boxes over the video: off (no blinking; boxes only in this app)");
            showScreenState();
        });
        scrBlurBtn.setOnClickListener(v -> { togglePref("blur"); showScreenState(); });
        HorizontalScrollView hs = new HorizontalScrollView(this);
        hs.setHorizontalScrollBarEnabled(false);
        hs.addView(sw);
        c.addView(hs, lp(-1, -2, 0, 12));
        scrState = text("", 12.5f, MUTED, false);
        c.addView(scrState, lp(-1, -2, 0, 8));
        l.addView(c);

        LinearLayout fc = card();
        fc.setPadding(dp(8), dp(10), dp(8), dp(10));
        TextView fh = text("Last frame read (tap for full screen)", 12.5f, MUTED, true);
        fh.setPadding(dp(6), 0, 0, dp(6));
        fc.addView(fh);
        scrFrame = new ImageView(this);
        scrFrame.setAdjustViewBounds(true);
        scrFrame.setScaleType(ImageView.ScaleType.FIT_CENTER);
        scrFrame.setMinimumHeight(dp(150));
        scrFrame.setBackground(round(Color.rgb(11, 21, 16), 0, 12));
        scrFrame.setClipToOutline(true);
        scrFrame.setOnClickListener(v -> showFullFrame());
        fc.addView(scrFrame, new LinearLayout.LayoutParams(-1, -2));
        scrStat = text("Reading pauses while this app fills the screen (it would read itself). In split screen it goes on.", 12, MUTED, false);
        scrStat.setPadding(dp(6), dp(6), dp(6), 0);
        fc.addView(scrStat);
        l.addView(fc, lp(-1, -2, 0, 12));

        LinearLayout lc = card();
        LinearLayout top = row();
        top.addView(text("Last saved plate", 12.5f, MUTED, true), new LinearLayout.LayoutParams(0, -2, 1));
        scrCount = text("", 12.5f, MUTED, false);
        top.addView(scrCount);
        lc.addView(top);
        LinearLayout r = row();
        scrLastCrop = new ImageView(this);
        scrLastCrop.setAdjustViewBounds(true);
        scrLastCrop.setVisibility(View.GONE);
        r.addView(scrLastCrop, new LinearLayout.LayoutParams(dp(110), -2));
        LinearLayout t = vertical();
        t.setPadding(dp(12), 0, 0, 0);
        scrLastText = text("—", 22, INK, true);
        scrLastEn = text("Saved plates go to Records with Source \"screen\" (the same CSV and export as Live scan).", 12.5f, MUTED, false);
        scrLastChips = row();
        t.addView(scrLastText); t.addView(scrLastEn); t.addView(scrLastChips, lp(-2, -2, 0, 4));
        r.addView(t, new LinearLayout.LayoutParams(0, -2, 1));
        lc.addView(r, lp(-1, -2, 0, 6));
        l.addView(lc, lp(-1, -2, 0, 12));
        showScreenState();
        return scroller(l);
    }

    boolean canDrawOver() { return Build.VERSION.SDK_INT < 23 || android.provider.Settings.canDrawOverlays(this); }

    void showScreenState() {
        if (scrBtn == null) return;
        scrBtn.setText(screenOn ? "Stop" : "Start reading the screen");
        scrBtn.setBackground(round(screenOn ? RED : GREEN, 0, 12));
        boolean boxes = boxesPref.equals("on");
        scrBoxesBtn.setText("▣ Boxes over the video: " + (boxes ? "On" : "Off") + (boxes && !canDrawOver() ? " (asks permission)" : ""));
        scrBlurBtn.setText("≋ Skip blurry: " + (blurPref.equals("on") ? "On" : "Off"));
        scrBoxesBtn.setBackground(round(GREEN_SOFT, 0, 99));
        scrBlurBtn.setBackground(round(GREEN_SOFT, 0, 99));
        scrState.setText(screenOn ? "Running: open the video. " + screenSaved + " plate(s) saved so far." + (nightOn() ? " Night mode on." : "")
                : "Not running. Night mode (top) and Skip blurry work here as in Live scan.");
    }

    /** Start: notification permission (Android 13+, once), "Display over other apps" for the boxes, then Android's
     *  own screen-share dialog; ScreenCaptureService starts when the user allows it */
    void startScreenFlow() {
        if (lpr == null) { toast("The model is still loading, try again in a few seconds"); return; }
        if (screenOn) return;
        if (scanning) stopCamera();
        if (Build.VERSION.SDK_INT >= 33 && !askedNotif
                && ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            askedNotif = true;                                             // the Stop button lives in the notification
            notifPerm.launch(Manifest.permission.POST_NOTIFICATIONS);       // its answer calls this again
            return;
        }
        if (boxesPref.equals("on") && !canDrawOver()) {
            new AlertDialog.Builder(this).setTitle("Show the boxes over YouTube?")
                    .setMessage("To draw the plate boxes and readings over the video, Android needs \"Display over other apps\" "
                            + "for " + getString(bd.nsu.banglalpr.R.string.app_name) + ". The settings page opens: switch it on, "
                            + "then press Back. Without it the plates are still read and saved, and the last frame read shows in this tab.")
                    .setPositiveButton("Open settings", (d, w) -> {
                        try { overlayLauncher.launch(new Intent(android.provider.Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:" + getPackageName()))); }
                        catch (Throwable e) { askProjection(false); }
                    })
                    .setNegativeButton("Without boxes", (d, w) -> askProjection(false))
                    .show();
            return;
        }
        askProjection(boxesPref.equals("on"));
    }

    void askProjection(boolean boxes) {
        wantBoxes = boxes && canDrawOver();
        try {
            android.media.projection.MediaProjectionManager mpm =
                    (android.media.projection.MediaProjectionManager) getSystemService(MEDIA_PROJECTION_SERVICE);
            projLauncher.launch(mpm.createScreenCaptureIntent());
        } catch (Throwable e) { toast("Screen capture: " + MainActivity.err(e)); }
    }

    void openVideoApp() {
        try {
            Intent yt = getPackageManager().getLaunchIntentForPackage("com.google.android.youtube");
            if (yt != null) {
                startActivity(yt);
                if (screenOn) toast("Play the video full screen: the boxes appear over it");
                return;
            }
        } catch (Throwable e) { Log.e("BanglaLPR", "open YouTube", e); }
        if (screenOn) { moveTaskToBack(true); toast("Now open the app that plays the video"); }
        else toast("YouTube is not installed: open the app that plays the video");
    }

    /** main thread, about 10 times a second while the screen is shared: ask for the next frame when the last one is read */
    final Runnable screenTick = new Runnable() {
        @Override public void run() {
            if (!screenOn) return;
            ScreenCaptureService s = ScreenCaptureService.instance;
            boolean here = appShown && !(Build.VERSION.SDK_INT >= 24 && isInMultiWindowMode());   // this app fills the screen
            if (s != null && !screenBusy && lpr != null && !here) {
                screenBusy = true;
                s.grab((px, w, h) -> {
                    try { worker.execute(() -> screenFrame(px, w, h)); } catch (Throwable e) { screenBusy = false; }
                }, () -> screenBusy = false);
            }
            ui.postDelayed(this, here ? 500 : 100);
        }
    };

    /** worker thread: one screen frame, read exactly like a Live scan frame (readFrame + saveConfirmed) */
    void screenFrame(int[] px, int w, int h) {
        try {
            if (!screenOn || lpr == null) return;
            LiveFrame f = readFrame(px, w, h, screenVote);
            ScreenCaptureService s = ScreenCaptureService.instance;
            String st = String.format(Locale.US, "%.0f ms per frame · %d plate(s) · %d×%d", f.r.msTotal, f.r.plates.size(), w, h)
                    + (f.r.night ? " · night mode" : "") + (f.r.darkZoom ? " · dark zoom" : "")
                    + (f.r.plates.isEmpty() ? "" : " · 3 frames must agree");
            if (s != null) s.show(f.items, w, h, screenSaved + " saved" + (lastScreenPlate != null ? " · last " + lastScreenPlate : ""));
            Bitmap ann = annotate(px, w, h, f.items);
            scrShown = ann;
            runOnUiThread(() -> {
                scrFrame.setImageBitmap(ann);
                scrStat.setText(st);
                if (fsDialog != null && fsDialog.isShowing()) { fsImage.setImageBitmap(ann); fsStat.setText(st); }
            });
            int before = screenSaved;
            saveConfirmed(f, px, w, h, true);
            if (screenSaved != before && s != null) {
                String last = screenSaved + " saved · last " + lastScreenPlate;
                s.show(f.items, w, h, last);
                s.note(screenSaved + " plate(s) saved · last " + lastScreenPlate);
                runOnUiThread(this::showScreenState);
            }
        } catch (Throwable e) {
            Log.e("BanglaLPR", "screen frame", e);
            runOnUiThread(() -> scrStat.setText("error: " + MainActivity.err(e)));
        } finally {
            screenBusy = false;
        }
    }

    /** the frame with its boxes and readings, for this tab and its full-screen view */
    Bitmap annotate(int[] px, int w, int h, List<Overlay.Item> items) {
        Bitmap bm = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        bm.setPixels(px, 0, w, 0, 0, w, h);
        Canvas c = new Canvas(bm);
        Paint box = new Paint(Paint.ANTI_ALIAS_FLAG), txt = new Paint(Paint.ANTI_ALIAS_FLAG), bg = new Paint();
        box.setStyle(Paint.Style.STROKE);
        box.setStrokeWidth(Math.max(3, w / 300f));
        txt.setTextSize(Math.max(22, w / 36f));
        txt.setFakeBoldText(true);
        for (Overlay.Item it : items) {
            int col = Overlay.color(it.status);
            box.setColor(col); bg.setColor(col);
            c.drawRect(it.x1, it.y1, it.x2, it.y2, box);
            String lab = it.label == null || it.label.isEmpty() ? "?" : it.label;
            float ty = Math.max(txt.getTextSize(), it.y1 - 8);
            c.drawRect(it.x1, ty - txt.getTextSize(), it.x1 + txt.measureText(lab) + 12, ty + 8, bg);
            txt.setColor("likely".equals(it.status) ? Color.rgb(29, 20, 0) : WHITE);
            c.drawText(lab, it.x1 + 6, ty, txt);
        }
        return bm;
    }

    /** the last frame read, full screen (live in split screen; tap to close) */
    void showFullFrame() {
        if (fsDialog == null) {
            fsDialog = new android.app.Dialog(this, android.R.style.Theme_Black_NoTitleBar_Fullscreen);
            FrameLayout fl = new FrameLayout(this);
            fl.setBackgroundColor(Color.BLACK);
            fsImage = new ImageView(this);
            fsImage.setScaleType(ImageView.ScaleType.FIT_CENTER);
            fl.addView(fsImage, new FrameLayout.LayoutParams(-1, -1));
            fsStat = text("", 12, WHITE, false);
            fsStat.setBackground(round(Color.argb(150, 0, 0, 0), 0, 8));
            fsStat.setPadding(dp(8), dp(4), dp(8), dp(4));
            FrameLayout.LayoutParams sp = new FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM | Gravity.START);
            sp.setMargins(dp(12), dp(12), dp(12), dp(12));
            fl.addView(fsStat, sp);
            TextView close = text("✕  Close", 14, WHITE, true);
            close.setBackground(round(Color.argb(150, 0, 0, 0), 0, 99));
            close.setPadding(dp(12), dp(6), dp(12), dp(7));
            FrameLayout.LayoutParams cp = new FrameLayout.LayoutParams(-2, -2, Gravity.TOP | Gravity.END);
            cp.setMargins(dp(12), dp(12), dp(12), dp(12));
            fl.addView(close, cp);
            fl.setOnClickListener(v -> fsDialog.dismiss());
            close.setOnClickListener(v -> fsDialog.dismiss());
            fsDialog.setContentView(fl);
        }
        Bitmap b = scrShown;
        if (b == null) { toast("No frame read yet: tap Start and play a video"); return; }
        fsImage.setImageBitmap(b);
        fsStat.setText(scrStat.getText());
        fsDialog.show();
    }

    void showScreenLast(Pipeline.Plate p, Bitmap crop, Records.Row saved) {
        if (scrLastText == null) return;
        scrLastText.setText(p.text);
        scrLastEn.setText(p.english + "  ·  record #" + saved.id);
        scrLastCrop.setImageBitmap(crop);
        scrLastCrop.setVisibility(crop == null ? View.GONE : View.VISIBLE);
        scrLastChips.removeAllViews();
        scrLastChips.addView(statusChip(p.status));
        if (saved.watch > 0) { TextView w = chip("WATCHLIST", WHITE, RED); LinearLayout.LayoutParams q = new LinearLayout.LayoutParams(-2, -2); q.leftMargin = dp(6); scrLastChips.addView(w, q); }
        scrCount.setText(screenSaved + " saved this session");
    }

    @Override protected void onResume() {
        super.onResume();
        appShown = true;
        ScreenCaptureService s = ScreenCaptureService.instance;
        if (s != null) s.setSuppressed(!(Build.VERSION.SDK_INT >= 24 && isInMultiWindowMode()));
        if (V5) showScreenState();
    }

    @Override protected void onPause() {
        super.onPause();
        appShown = false;
        ScreenCaptureService s = ScreenCaptureService.instance;
        if (s != null) s.setSuppressed(false);
    }

    void vibrate(long ms) {
        try {
            Vibrator v = (Vibrator) getSystemService(VIBRATOR_SERVICE);
            if (v == null) return;
            if (Build.VERSION.SDK_INT >= 26) v.vibrate(VibrationEffect.createOneShot(ms, VibrationEffect.DEFAULT_AMPLITUDE));
            else v.vibrate(ms);
        } catch (Throwable ignored) { }
    }

    // ------------------------------------------------------------------------------------------ records
    View buildRecords() {
        LinearLayout l = vertical();
        statsRow = row();
        l.addView(statsRow);

        LinearLayout files = card();
        files.addView(sectionTitle("Your files"));
        TextView where = text("Plate pictures and plates.csv are saved on this phone in:\n" + rec.folder.getAbsolutePath()
                + "\n(Connect the phone to a PC by USB to copy them, or use Export.)", 12.5f, MUTED, false);
        where.setTextIsSelectable(true);
        files.addView(where, lp(-1, -2, 0, 4));
        Button exp = button("Export CSV + pictures", 0);
        exp.setOnClickListener(v -> doExport());
        files.addView(exp, lp(-1, -2, 0, 12));
        LinearLayout br = row();
        Button share = button("Share CSV", 1), shareZip = button("Share zip", 1);
        share.setOnClickListener(v -> shareFile(rec.csv, "text/csv", "Share plates.csv"));
        shareZip.setOnClickListener(v -> doExportAndShare());
        br.addView(share, new LinearLayout.LayoutParams(0, -2, 1));
        br.addView(shareZip, side(8));
        files.addView(br, lp(-1, -2, 0, 8));
        exportBox = vertical();
        exportBox.setVisibility(View.GONE);
        exportBox.setBackground(round(GREEN_SOFT, 0, 12));
        exportBox.setPadding(dp(12), dp(10), dp(12), dp(10));
        files.addView(exportBox, lp(-1, -2, 0, 10));
        l.addView(files, lp(-1, -2, 0, 12));

        recQ = new EditText(this);
        recQ.setHint("Search a plate (Bangla or English)");
        recQ.setSingleLine(true);
        recQ.setTextSize(15);
        recQ.setBackground(round(WHITE, Color.rgb(207, 217, 211), 12));
        recQ.setPadding(dp(14), dp(12), dp(14), dp(12));
        recQ.addTextChangedListener(new TextWatcher() {
            public void beforeTextChanged(CharSequence s, int a, int b, int c) { }
            public void onTextChanged(CharSequence s, int a, int b, int c) { }
            public void afterTextChanged(Editable s) { loadRecords(); }
        });
        l.addView(recQ, lp(-1, -2, 0, 16));
        HorizontalScrollView hs = new HorizontalScrollView(this);
        hs.setHorizontalScrollBarEnabled(false);
        filterRow = row();
        hs.addView(filterRow);
        l.addView(hs, lp(-1, -2, 0, 10));
        recList = vertical();
        l.addView(recList, lp(-1, -2, 0, 4));

        LinearLayout wc = card();
        wc.addView(sectionTitle("Watchlist"));
        wc.addView(text("Plates to look out for (e.g. a stolen car). A match vibrates, shows in red and is marked in the CSV.", 13, MUTED, false));
        EditText wt = new EditText(this);
        wt.setHint("e.g. ঢাকা মেট্রো-গ ১২-৩৪৫৬");
        wt.setSingleLine(true);
        wt.setBackground(round(WHITE, Color.rgb(207, 217, 211), 12));
        wt.setPadding(dp(14), dp(12), dp(14), dp(12));
        wc.addView(wt, lp(-1, -2, 0, 10));
        Button add = button("Add to watchlist", 1);
        add.setOnClickListener(v -> {
            String s = wt.getText().toString().trim();
            if (Vocab.normText(s).isEmpty()) { toast("Type the plate text first"); return; }
            rec.watchAdd(Vocab.normText(s), s, "");
            wt.setText("");
            loadRecords();
            toast("Added to the watchlist");
        });
        wc.addView(add, lp(-1, -2, 0, 8));
        watchListView = vertical();
        wc.addView(watchListView, lp(-1, -2, 0, 6));
        l.addView(wc, lp(-1, -2, 0, 18));

        Button clr = button("Delete all records", 3);
        clr.setOnClickListener(v -> new AlertDialog.Builder(this).setTitle("Delete all records?")
                .setMessage("All saved plates, plate pictures and the CSV rows on this phone are deleted. Exports already made are kept.")
                .setPositiveButton("Delete", (d, w) -> { rec.clear(); loadRecords(); toast("All records deleted"); })
                .setNegativeButton("Cancel", null).show());
        l.addView(clr, lp(-1, -2, 0, 18));
        return scroller(l);
    }

    View stat(String big, String label, int color) {
        LinearLayout s = vertical();
        s.setBackground(round(WHITE, LINE, 14));
        s.setPadding(dp(10), dp(10), dp(8), dp(10));
        s.addView(text(big, 21, color, true));
        TextView t = text(label, 11.5f, MUTED, false);
        t.setMaxLines(2);
        s.addView(t);
        return s;
    }

    void loadRecords() {
        if (recList == null) return;
        statsRow.removeAllViews();
        String[][] st = {{String.valueOf(rec.count(null)), "saved"}, {String.valueOf(rec.countToday()), "today"},
                {String.valueOf(rec.count("status = 'verified'")), "verified"}, {String.valueOf(rec.count("status = 'review'")), "to check"}};
        int[] cols = {INK, INK, GREEN, AMBER};
        for (int i = 0; i < st.length; i++) statsRow.addView(stat(st[i][0], st[i][1], cols[i]), i == 0 ? new LinearLayout.LayoutParams(0, -2, 1) : side(8));

        filterRow.removeAllViews();
        String[][] fl = {{"", "All"}, {"verified", "Verified"}, {"likely", "Likely"}, {"review", "Check manually"}, {"corrected", "Corrected"}};
        for (String[] f : fl) {
            boolean on = f[0].equals(recStatus);
            TextView t = text(f[1], 13.5f, on ? WHITE : INK, true);
            t.setBackground(on ? round(GREEN, 0, 99) : round(WHITE, Color.rgb(207, 217, 211), 99));
            t.setPadding(dp(14), dp(7), dp(14), dp(8));
            t.setOnClickListener(v -> { recStatus = f[0]; loadRecords(); });
            LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(-2, -2);
            p.rightMargin = dp(8);
            filterRow.addView(t, p);
        }
        TextView opt = text("✎ Corrections: " + (correctPref.equals("on") ? "On" : "Off"), 13.5f, INK, true);
        opt.setBackground(round(AMBER_SOFT, 0, 99));
        opt.setPadding(dp(14), dp(7), dp(14), dp(8));
        opt.setOnClickListener(v -> { togglePref("correct"); loadRecords(); });
        filterRow.addView(opt);

        recList.removeAllViews();
        List<Records.Row> rows = rec.list(recQ.getText().toString().trim(), recStatus, 200);
        if (rows.isEmpty()) {
            LinearLayout e = card();
            e.setGravity(Gravity.CENTER_HORIZONTAL);
            boolean filtered = !recStatus.isEmpty() || recQ.getText().length() > 0;
            TextView a = text(filtered ? "No records match" : "No records yet", 16, INK, true);
            TextView b = text(filtered ? "Clear the search or pick another filter." : "Read a photo or use Live scan: every plate found is saved here with its picture.", 13.5f, MUTED, false);
            a.setGravity(Gravity.CENTER); b.setGravity(Gravity.CENTER);
            e.addView(a); e.addView(b);
            recList.addView(e, lp(-1, -2, 0, 8));
        }
        DateFormat fmt = DateFormat.getDateTimeInstance(DateFormat.SHORT, DateFormat.SHORT);
        BitmapFactory.Options o = new BitmapFactory.Options();
        o.inSampleSize = 1;
        for (Records.Row r : rows) {
            LinearLayout c = card();
            c.setPadding(dp(10), dp(10), dp(6), dp(10));
            if (r.watch > 0) c.setBackground(round(RED_SOFT, RED, 16));
            LinearLayout rr = row();
            ImageView iv = new ImageView(this);
            iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
            iv.setBackground(round(Color.rgb(17, 17, 17), 0, 8));
            iv.setClipToOutline(true);
            if (r.crop != null) iv.setImageBitmap(BitmapFactory.decodeFile(rec.file(r.crop).getAbsolutePath(), o));
            if (r.vehicleCrop != null) {
                LinearLayout pics = vertical();
                ImageView vv = new ImageView(this);
                vv.setScaleType(ImageView.ScaleType.FIT_CENTER);
                vv.setBackground(round(Color.rgb(17, 17, 17), 0, 8));
                vv.setClipToOutline(true);
                BitmapFactory.Options ov = new BitmapFactory.Options();
                ov.inSampleSize = 4;                                           // thumbnail: vehicle pictures are up to 960 px
                vv.setImageBitmap(BitmapFactory.decodeFile(rec.file(r.vehicleCrop).getAbsolutePath(), ov));
                pics.addView(vv, new LinearLayout.LayoutParams(dp(104), dp(78)));
                pics.addView(iv, lp(dp(104), dp(48), 0, 4));
                rr.addView(pics);
            } else rr.addView(iv, new LinearLayout.LayoutParams(dp(104), dp(56)));
            LinearLayout t = vertical();
            t.setPadding(dp(12), 0, dp(4), 0);
            TextView big = text(r.text == null || r.text.isEmpty() ? "—" : r.text, 18, INK, true);
            big.setSingleLine(true); big.setEllipsize(TextUtils.TruncateAt.END);
            t.addView(big);
            TextView en = text(r.english, 12, MUTED, false);
            en.setSingleLine(true);
            t.addView(en);
            t.addView(chips(statusChip(r.status), r.watch > 0 ? chip("WATCHLIST", WHITE, RED) : null, r.night ? nightChip() : null,
                    r.vehicleType != null ? chip("not found".equals(r.vehicleType) ? "vehicle: not found" : r.vehicleType, MUTED, BG) : null), lp(-2, -2, 0, 4));
            if (r.corrected) t.addView(text("model read: " + (r.modelText == null ? "" : r.modelText), 11.5f, MUTED, false), lp(-2, -2, 0, 2));
            TextView meta = text("#" + r.id + " · " + fmt.format(new java.util.Date(r.ts)) + " · " + r.source, 11.5f, MUTED, false);
            t.addView(meta, lp(-2, -2, 0, 4));
            rr.addView(t, new LinearLayout.LayoutParams(0, -2, 1));
            TextView del = text("✕", 18, MUTED, false);
            del.setPadding(dp(10), dp(6), dp(10), dp(6));
            del.setOnClickListener(v -> new AlertDialog.Builder(this).setMessage("Delete record #" + r.id + " and its pictures?")
                    .setPositiveButton("Delete", (d, w) -> { rec.delete(r.id); loadRecords(); }).setNegativeButton("Cancel", null).show());
            if (correctPref.equals("on") && ("review".equals(r.status) || "corrected".equals(r.status))) {
                TextView ed = text("✎", 18, AMBER, true);
                ed.setPadding(dp(10), dp(6), dp(6), dp(6));
                ed.setOnClickListener(v -> showFix(r.id, r.text, r.corrected ? r.modelText : r.text,
                        r.crop == null ? null : BitmapFactory.decodeFile(rec.file(r.crop).getAbsolutePath()), x -> loadRecords()));
                rr.addView(ed);
            }
            rr.addView(del);
            c.addView(rr);
            c.setOnLongClickListener(v -> { if (r.text != null && !r.text.isEmpty()) copy(r.text); return true; });
            recList.addView(c, lp(-1, -2, 0, 8));
        }
        if (rows.size() == 200) recList.addView(text("Showing the newest 200. Search to find older plates; Export includes all of them.", 12, MUTED, false), lp(-1, -2, 0, 8));

        watchListView.removeAllViews();
        for (String[] wl : rec.watchList()) {
            LinearLayout r = row();
            r.setPadding(0, dp(4), 0, dp(4));
            r.addView(text(wl[1], 17, RED, true), new LinearLayout.LayoutParams(0, -2, 1));
            Button del = button("Remove", 2);
            del.setTextSize(13);
            del.setOnClickListener(v -> { rec.watchDel(wl[0]); loadRecords(); });
            r.addView(del);
            watchListView.addView(r);
        }
    }

    Records.Export lastExport;

    void doExport() { exportThen(false); }
    void doExportAndShare() { exportThen(true); }

    void exportThen(boolean share) {
        toast("Exporting…");
        String q = recQ.getText().toString().trim(), st = recStatus;
        worker.execute(() -> {
            try {
                Records.Export ex = rec.export(this, q, st);
                lastExport = ex;
                runOnUiThread(() -> {
                    exportBox.removeAllViews();
                    exportBox.setVisibility(View.VISIBLE);
                    exportBox.addView(text("✓ " + ex.plates + " plates exported with " + ex.images + " pictures", 14, GREEN, true));
                    String where = ex.publicPath != null ? "Saved in the Files app: " + ex.publicPath : "Saved in the app folder: " + ex.zip.getAbsolutePath();
                    TextView w = text(where + "\nInside: results.csv, plate_images/ and results.html (open in a browser to see each plate with its picture).", 12.5f, INK, false);
                    w.setTextIsSelectable(true);
                    exportBox.addView(w, lp(-1, -2, 0, 4));
                    Button s = button("Share this zip", 1);
                    s.setOnClickListener(v -> shareFile(ex.zip, "application/zip", "Share the export"));
                    exportBox.addView(s, lp(-1, -2, 0, 8));
                    if (share) shareFile(ex.zip, "application/zip", "Share the export");
                });
            } catch (Throwable e) {
                Log.e("BanglaLPR", "export", e);
                toast("Export failed: " + e.getMessage());
            }
        });
    }

    void shareFile(File f, String mime, String title) {
        try {
            Uri u = FileProvider.getUriForFile(this, getPackageName() + ".files", f);
            Intent i = new Intent(Intent.ACTION_SEND).setType(mime).putExtra(Intent.EXTRA_STREAM, u).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivity(Intent.createChooser(i, title));
        } catch (Exception e) { toast("Share failed: " + e.getMessage()); }
    }

    // ------------------------------------------------------------------------------------------ help
    View buildHelp() {
        LinearLayout l = vertical();
        LinearLayout how = card();
        how.addView(sectionTitle("How to use"));
        String[] steps = {"Photo: take a photo of a vehicle or pick one. The plate is found, cut out and read.",
                "Check the result: the Bangla text is shown big, with its English form and a status.",
                "It is saved by itself: the plate picture and one row in plates.csv.",
                "Live scan: point the camera at a plate and hold still. A plate is saved only when 3 camera frames read the same text (shown as 1/3, 2/3, ✓; at night this takes a few seconds), then at most once per 10 seconds.",
                "Dark scene (new in V4): 💡 Light: Auto switches the phone light on by itself after about one second of dark frames and raises the camera exposure. ◐ Bright view shows the picture brighter so you can aim (the model is not changed by it). The app focuses on a found plate; tap the screen to focus on a spot. Best at night: 2 to 4 m from the plate, light on the plate, hold still.",
                "Options (V4): ☾ Night photo uses this phone's own Night mode where the phone offers it (hold still a few seconds); otherwise ☾ Night shot adds up 8 camera frames and reads them as one photo; in a dark scene the app also asks the camera for its night mode or a longer exposure. 🔍 Auto zoom zooms in on a far plate. ≋ Skip blurry: a blurry frame is shown but not saved. ✎ Corrections (Records tab): plates marked Check manually get a Correct button; your text is saved and kept for training.",
                "Vehicle: each saved plate also keeps a picture of its vehicle and its type (car, motorcycle, bus, truck, bicycle). There is no CNG or rickshaw class, so the type is rough; if no vehicle is found, the picture shows the area around the plate.",
                "Records: search and filter, then Export to get a zip with the CSV, the plate and vehicle pictures and a printable page."};
        if (V5) {                                                        // 7 Dec 2026
            String[] s5 = java.util.Arrays.copyOf(steps, steps.length + 1);
            s5[steps.length] = "Screen (new in V5): read the plates in a video that plays on this phone (YouTube or any app). Tap Start, "
                    + "allow the screen share (Android 14+: \"A single app\" → YouTube), play the video full screen. The boxes and readings "
                    + "are drawn over the video (allow \"Display over other apps\"; the boxes blink off for a moment each time a frame is "
                    + "taken, so the app never reads its own boxes). Same reading, vote and records as Live scan; Source \"screen\". "
                    + "Nothing is downloaded. Reading pauses while this app fills the screen.";
            steps = s5;
        }
        for (int i = 0; i < steps.length; i++) {
            LinearLayout r = row();
            r.setGravity(Gravity.TOP);
            TextView n = text(String.valueOf(i + 1), 13, GREEN, true);
            n.setGravity(Gravity.CENTER);
            n.setBackground(round(GREEN_SOFT, 0, 99));
            r.addView(n, new LinearLayout.LayoutParams(dp(24), dp(24)));
            TextView t = text(steps[i], 14, INK, false);
            t.setPadding(dp(10), dp(1), 0, 0);
            r.addView(t, new LinearLayout.LayoutParams(0, -2, 1));
            how.addView(r, lp(-1, -2, 0, 10));
        }
        l.addView(how);

        LinearLayout st = card();
        st.addView(sectionTitle("What the status means"));
        Object[][] items = {{"verified", "the readers agree and the plate has a valid BRTA layout."},
                {"likely", "a valid layout, but the readers did not fully agree."},
                {"review", "the text may be wrong: look at the plate picture."}};
        for (Object[] it : items) {
            LinearLayout r = vertical();
            r.addView(chips(statusChip((String) it[0])));
            r.addView(text((String) it[1], 13.5f, MUTED, false), lp(-1, -2, 0, 3));
            st.addView(r, lp(-1, -2, 0, 10));
        }
        l.addView(st, lp(-1, -2, 0, 12));

        LinearLayout f = card();
        f.addView(sectionTitle("The CSV in Excel"));
        f.addView(text("The \"Plate image\" column gives the picture file of each row, relative to the CSV, so an unzipped export keeps "
                + "its links. results.html in each export shows every row with its picture and can be printed.", 13.5f, MUTED, false), lp(-1, -2, 0, 4));
        l.addView(f, lp(-1, -2, 0, 12));

        LinearLayout m = card();
        m.addView(sectionTitle("The model"));
        if (V5) m.addView(text("V5 = V4 with night-trained models (Kaggle, 6-7 Dec 2026): the two always-on character-YOLOv8n "
                + "readers were trained again with night plates (YouTube night videos, NightLPD-BD, synthetic night), and on dark "
                + "pictures a night-trained plate detector (60 epochs) takes a second look. Day pictures find plates exactly as V4. The "
                + "settings were chosen on validation only; V5 has not been measured on the test sets yet, so no V5 test number "
                + "is shown here. The V4 numbers below are for the V2 / V4 engine.", 13.5f, INK, false), lp(-1, -2, 0, 4));
        m.addView(text("V3 uses the V2 reading engine and the same models unchanged (no new training): YOLOv8n-576 detector with a "
                + "YOLOv8s retry (+ CLAHE), two character-YOLOv8n readers, and LPNR YOLO12n + SVTRv2-S/T when they disagree.\n\n"
                + "Measured on the team PC (dataset v1.1 test): 92.65 % of 204 whole test photos read exactly (character accuracy 96.79 %), "
                + "91.71 % of 651 test plate crops. This Java engine gave the same text as the Python system on every one of those test "
                + "photos and crops when run on the PC.\n\n"
                + "Speed on a phone was not measured; it depends on the phone's processor (Live scan shows the time per frame).\n\n"
                + "Everything runs on this phone. The app has no internet permission: photos, plates and records never leave the phone "
                + "unless you share an export.", 13.5f, MUTED, false), lp(-1, -2, 0, 4));
        m.addView(text("NSU CSE 498R · Md. Yousuf · MD. Rokib Hasan Oli · Tashfia Adiba Zaman Nizhum · Md Rakibul Hasan", 12, MUTED, false), lp(-1, -2, 0, 10));
        l.addView(m, lp(-1, -2, 0, 12));
        return scroller(l);
    }

    @Override protected void onDestroy() {
        super.onDestroy();
        scanning = false;
        if (V5) {                                                        // the engine goes with this screen: end the capture
            ScreenCaptureService.listener = null;
            screenOn = false;
            ui.removeCallbacks(screenTick);
            ScreenCaptureService.stop();
            if (fsDialog != null) fsDialog.dismiss();
        }
        worker.shutdown();
    }
}
