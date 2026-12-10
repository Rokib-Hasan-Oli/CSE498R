package bd.nsu.banglalpr.streeteye;

import android.content.Context;
import android.graphics.Bitmap;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;

import java.io.InputStream;
import java.util.Arrays;
import java.util.Calendar;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import bd.nsu.banglalpr.core.Img;
import bd.nsu.banglalpr.core.Net;
import bd.nsu.banglalpr.core.Pipeline;

/**
 * The BanglaLPR V5 reading engine, loaded once per app process and kept warm.
 *
 * Same engine and settings as the V5 app (src/v4/.../V4Activity with BuildConfig.MODEL "v5"): Pipeline("v5") = the V2
 * engine with the night-trained char-YOLO readers v5_chars_v8n_s1 / s2, plus the V5 dark zoom (night-trained detector
 * v5_det60_v8n_576_s1 at 576, conf 0.5, on pictures with mean grey < 60). Plain CPU ONNX Runtime, no XNNPACK: the engine
 * that was checked against the PC (desktop-test/parity_v5_*.txt). The models are not changed.
 *
 * All model work runs on one background thread ({@link #worker}), never on the UI thread. Live camera frames, photos and
 * video frames queue there, so only one picture is read at a time (no CPU fight on a small phone).
 */
final class Engine {
    interface Listener { void onEngine(Engine e); }

    static final int LOADING = 0, READY = 1, FAILED = 2;
    // V5/models/config.json "dark_zoom" (chosen on val by V5/tools/v5_val_check.py), the same as the V5 app
    static final String DARK_ZOOM_FILE = "v5_det60_v8n_576_s1.onnx";
    static final int DARK_ZOOM_SIZE = 576;
    static final float DARK_ZOOM_CONF = 0.5f;
    /** the dataset's night rule (mean grey < 60), also the V4/V5 dark-scene rule */
    static final float DARK_LUX = 60f;
    /** V4/models/config.json "skip_blurry" (chosen on val by V4/tools/sharpness_eval.py): a blurry live frame is no vote */
    static final double MIN_SHARP = 641.7;

    private static final Engine INSTANCE = new Engine();
    static Engine get() { return INSTANCE; }

    /** the one engine thread: every reading (Live frames, photos, video frames) runs here, one at a time */
    final java.util.concurrent.Executor worker = safe(Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "streeteye-engine");
        t.setPriority(Thread.NORM_PRIORITY - 1);      // the UI thread stays smooth while a picture is read
        return t;
    }), "engine");
    /** saving pictures, CSV and exports: off the UI thread and off the engine thread */
    final java.util.concurrent.Executor io = safe(Executors.newSingleThreadExecutor(r -> new Thread(r, "streeteye-io")), "io");

    /** an error in a background task is logged instead of closing the app (on Android an uncaught error on any
     *  thread ends the process); each screen still reports its own errors to the user */
    static java.util.concurrent.Executor safe(ExecutorService ex, String name) {
        return r -> ex.execute(() -> {
            try { r.run(); } catch (Throwable e) { Log.e("StreetEye", name + " task", e); }
        });
    }
    final Handler main = new Handler(Looper.getMainLooper());
    private final List<Listener> listeners = new CopyOnWriteArrayList<>();

    volatile Pipeline lpr;
    volatile int state = LOADING;
    volatile String message = "Preparing the reading engine…";
    volatile String error = "";              // the load error, shown in the app's language by the pages
    volatile double loadSeconds;
    private boolean started;

    boolean ready() { return state == READY && lpr != null; }

    void listen(Listener l) { listeners.add(l); l.onEngine(this); }
    void unlisten(Listener l) { listeners.remove(l); }

    private void set(int s, String m) {
        state = s; message = m;
        main.post(() -> { for (Listener l : listeners) l.onEngine(this); });
    }

    /** start loading on the engine thread (called by StreetEyeApp at process start, before the first screen draws) */
    synchronized void load(Context c) {
        if (started) return;
        started = true;
        Context app = c.getApplicationContext();
        worker.execute(() -> {
            try {
                Net.threads = Math.max(2, Math.min(4, Runtime.getRuntime().availableProcessors()));
                Net.xnnpack = false;
                long t0 = System.nanoTime();
                Pipeline p = new Pipeline("v5", name -> { try (InputStream in = app.getAssets().open(name)) { return readAll(in); } });
                p.enableDarkZoom(DARK_ZOOM_FILE, DARK_ZOOM_SIZE, DARK_ZOOM_CONF, DARK_LUX);
                warmUp(p);
                loadSeconds = (System.nanoTime() - t0) / 1e9;
                lpr = p;
                set(READY, String.format(Locale.US, "Ready in %.1f s", loadSeconds));
            } catch (Throwable e) {
                Log.e("StreetEye", "engine load", e);
                error = String.valueOf(e.getMessage());
                set(FAILED, "The reading engine failed to load: " + error);
            }
        });
    }

    /** one dark grey frame and one grey plate-sized crop: every model runs once, so the first real picture is not slow.
     *  Plain grey pictures only (no test or user photo is touched). The results are thrown away. */
    static void warmUp(Pipeline p) throws Exception {
        byte[] dark = new byte[640 * 360 * 3];
        Arrays.fill(dark, (byte) 30);                 // < 60: the dark zoom detector runs too
        p.process(new Img(640, 360, dark), false);
        byte[] grey = new byte[160 * 48 * 3];
        Arrays.fill(grey, (byte) 128);
        p.readCrop(new Img(160, 48, grey), false);    // not a valid plate: all five readers run
    }

    /** V5 night mode "Auto": 18:00-06:00 by the phone clock (V3 night mode; the picture alone cannot tell reliably) */
    static boolean nightNow() {
        int h = Calendar.getInstance().get(Calendar.HOUR_OF_DAY);
        return h >= 18 || h < 6;
    }

    static boolean blurry(Pipeline.Plate p) { return p.sharpness < MIN_SHARP; }

    /** mean grey (0-255) of a frame, every 8th pixel in both directions (V4Activity.frameLight) */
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

    static byte[] readAll(InputStream in) throws java.io.IOException {
        java.io.ByteArrayOutputStream o = new java.io.ByteArrayOutputStream(Math.max(1 << 16, in.available()));
        byte[] buf = new byte[1 << 16];
        int n;
        while ((n = in.read(buf)) > 0) o.write(buf, 0, n);
        return o.toByteArray();
    }

    static Bitmap toBitmap(Img im) {
        if (im == null || im.w == 0 || im.h == 0) return null;
        return Bitmap.createBitmap(im.toArgb(), im.w, im.h, Bitmap.Config.ARGB_8888);
    }
}
