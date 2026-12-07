package bd.nsu.banglalpr.app;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.PixelFormat;
import android.graphics.drawable.GradientDrawable;
import android.hardware.display.DisplayManager;
import android.hardware.display.VirtualDisplay;
import android.media.Image;
import android.media.ImageReader;
import android.media.projection.MediaProjection;
import android.media.projection.MediaProjectionManager;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.IBinder;
import android.os.Looper;
import android.os.SystemClock;
import android.provider.Settings;
import android.util.DisplayMetrics;
import android.util.Log;
import android.view.Display;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.WindowManager;
import android.widget.TextView;

import androidx.core.content.ContextCompat;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;

import bd.nsu.banglalpr.R;

/**
 * V5 (7 Dec 2026): the "YouTube / screen video" mode. This foreground service (type mediaProjection) holds the screen
 * capture the user allowed in Android's own dialog, while YouTube (or any app) plays the video. V4Activity asks it for
 * one frame at a time and reads it with the same frame reading as Live scan (V4Activity.readFrame + saveConfirmed: the
 * same engine, 3-frame vote, once-per-10-s rule and records; Source "screen").
 *
 * The boxes and readings are drawn in a see-through window over the other app (needs "Display over other apps"). That
 * window is hidden for the moment a frame is taken (about 70 ms), so the app never reads its own boxes and labels.
 * Nothing is downloaded or sent anywhere: the app still has no INTERNET permission. Only in the V5 flavor's manifest.
 */
public class ScreenCaptureService extends Service {
    static final String ACTION_STOP = "bd.nsu.banglalpr.SCREEN_STOP";
    static final String EXTRA_CODE = "code", EXTRA_DATA = "data", EXTRA_BOXES = "boxes";
    /** long side of the captured frames: the size of Live scan's 1280 x 720 camera frames, so the same cost per frame */
    static final int MAX_SIDE = 1280;
    static final long HIDE_MS = 70;                    // boxes hidden this long before a frame is taken (> 2 screen frames)
    static final int NOTE_ID = 4498;
    static final String CHANNEL = "screen";
    static final String TAG = "BanglaLPR";

    interface Listener { void onScreenStarted(); void onScreenStopped(String why); }
    interface FrameSink { void frame(int[] argb, int w, int h); }

    static volatile ScreenCaptureService instance;
    static volatile Listener listener;

    final Handler main = new Handler(Looper.getMainLooper());
    HandlerThread thread; Handler bg;
    MediaProjection projection; VirtualDisplay display; ImageReader reader;
    DisplayManager dm; DisplayManager.DisplayListener displayListener;
    volatile int capW, capH, screenW = 1, screenH = 1;
    boolean finished;
    // the window over the other app: boxes (not touchable) + a small Stop chip (touchable, can be dragged)
    WindowManager wm; BoxView boxes; TextView chip; WindowManager.LayoutParams chipLp;
    boolean boxesWanted, suppressed, grabbing;
    // one frame at a time. The newest screen picture is kept (not copied) in `held`; when a frame is asked for, the boxes
    // are hidden and the newest picture that arrived after the hide is copied. A still (paused) video still gives frames:
    // hiding the boxes makes the screen compose one more picture, without them.
    final Object lock = new Object();
    Image held; long heldAt;
    volatile long hideAt; volatile boolean hidOnGrab;
    FrameSink want; Runnable wantNone;

    static void start(Context c, int code, Intent data, boolean boxes) {
        Intent i = new Intent(c, ScreenCaptureService.class).putExtra(EXTRA_CODE, code).putExtra(EXTRA_DATA, data).putExtra(EXTRA_BOXES, boxes);
        ContextCompat.startForegroundService(c, i);
    }

    static void stop() {
        ScreenCaptureService s = instance;
        if (s != null) s.main.post(() -> s.finish("Stopped"));
    }

    @Override public IBinder onBind(Intent i) { return null; }

    @Override public int onStartCommand(Intent i, int flags, int startId) {
        if (i == null || ACTION_STOP.equals(i.getAction())) {            // the notification's Stop
            if (projection == null) stopSelf(); else finish("Stopped");
            return START_NOT_STICKY;
        }
        if (projection != null) return START_NOT_STICKY;                        // already capturing
        // Android 14: the service must be in the foreground (type mediaProjection) before getMediaProjection()
        startInForeground("Starting…");
        try {
            MediaProjectionManager mpm = (MediaProjectionManager) getSystemService(MEDIA_PROJECTION_SERVICE);
            Intent data = i.getParcelableExtra(EXTRA_DATA);
            projection = data == null ? null : mpm.getMediaProjection(i.getIntExtra(EXTRA_CODE, 0), data);
            if (projection == null) throw new IllegalStateException("screen capture was not allowed");
            thread = new HandlerThread("lpr-screen");
            thread.start();
            bg = new Handler(thread.getLooper());
            projection.registerCallback(new MediaProjection.Callback() {         // Android 14: before createVirtualDisplay
                @Override public void onStop() { main.post(() -> finish("Screen sharing stopped")); }
            }, bg);
            dm = (DisplayManager) getSystemService(DISPLAY_SERVICE);
            configure();
            displayListener = new DisplayManager.DisplayListener() {             // the phone turned: capture the new shape
                @Override public void onDisplayAdded(int id) { }
                @Override public void onDisplayRemoved(int id) { }
                @Override public void onDisplayChanged(int id) {
                    if (id != Display.DEFAULT_DISPLAY || finished) return;
                    try { configure(); } catch (Throwable e) { Log.e(TAG, "screen resize", e); }
                }
            };
            dm.registerDisplayListener(displayListener, main);
            boxesWanted = i.getBooleanExtra(EXTRA_BOXES, true) && (Build.VERSION.SDK_INT < 23 || Settings.canDrawOverlays(this));
            if (boxesWanted) addOverlays();
            instance = this;
            note("Reading plates on the screen. Tap Stop here or on the ■ chip to end.");
            Listener l = listener;
            if (l != null) l.onScreenStarted();
        } catch (Throwable e) {
            Log.e(TAG, "screen start", e);
            finish("Screen capture failed: " + MainActivity.err(e));
        }
        return START_NOT_STICKY;
    }

    /** (re)create the frame buffer for the screen's current size; one virtual display per capture (Android 14 rule),
     *  so a turn of the phone resizes it and gives it a new buffer */
    void configure() {
        Display d = dm.getDisplay(Display.DEFAULT_DISPLAY);
        DisplayMetrics m = new DisplayMetrics();
        d.getRealMetrics(m);
        int W = m.widthPixels, H = m.heightPixels;
        float s = Math.min(1f, (float) MAX_SIDE / Math.max(W, H));
        int w = Math.max(2, Math.round(W * s) & ~1), h = Math.max(2, Math.round(H * s) & ~1);
        if (display != null && w == capW && h == capH) return;
        ImageReader old = reader;
        ImageReader r = ImageReader.newInstance(w, h, PixelFormat.RGBA_8888, 3);
        r.setOnImageAvailableListener(this::onImage, bg);
        synchronized (lock) { reader = r; capW = w; capH = h; screenW = W; screenH = H; }
        if (display == null)
            display = projection.createVirtualDisplay("BanglaLPR screen", w, h, m.densityDpi,
                    DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR, r.getSurface(), null, bg);
        else { display.resize(w, h, m.densityDpi); display.setSurface(r.getSurface()); }
        if (old != null) bg.post(() -> {                                        // on the thread of its listener
            synchronized (lock) { if (held != null) { held.close(); held = null; } }
            old.close();
        });
    }

    /** main thread: ask for the next frame. The boxes are hidden first, so the frame shows the video only. */
    void grab(FrameSink sink, Runnable none) {
        boolean hide = boxes != null && boxes.getVisibility() == View.VISIBLE;
        grabbing = true;
        applyOverlays();
        hidOnGrab = hide;
        hideAt = SystemClock.uptimeMillis();
        synchronized (lock) { want = sink; wantNone = none; }
        bg.postDelayed(this::deliver, hide ? HIDE_MS : 0);
    }

    /** capture thread: every new screen picture arrives here; only the newest one is kept */
    void onImage(ImageReader r) {
        Image im;
        try { im = r.acquireLatestImage(); } catch (Throwable e) { return; }
        if (im == null) return;
        synchronized (lock) {
            if (r != reader) { im.close(); return; }
            if (held != null) held.close();
            held = im;
            heldAt = SystemClock.uptimeMillis();
        }
    }

    /** capture thread: copy the newest picture for the frame asked for; with the boxes hidden, only a picture that
     *  arrived after the hide (waits up to 1.5 s, e.g. a still screen that has not composed again yet) */
    void deliver() {
        FrameSink sink; Runnable none; int[] px = null; int w = 0, h = 0;
        synchronized (lock) {
            sink = want; none = wantNone;
            if (sink == null) return;
            boolean ok = held != null && (!hidOnGrab || heldAt > hideAt);
            if (!ok && SystemClock.uptimeMillis() - hideAt < 1500) { bg.postDelayed(this::deliver, 40); return; }
            want = null;
            if (ok) {
                try {
                    Image im = held;                                            // kept: a still screen is read again
                    w = im.getWidth(); h = im.getHeight();
                    Image.Plane pl = im.getPlanes()[0];
                    int ps = pl.getPixelStride(), rs = pl.getRowStride();
                    ByteBuffer buf = pl.getBuffer();
                    px = new int[w * h];
                    byte[] row = new byte[w * ps];
                    for (int y = 0; y < h; y++) {                               // rows may be padded (row stride)
                        buf.position(y * rs);
                        buf.get(row, 0, w * ps);
                        for (int x = 0, o = 0; x < w; x++, o += ps)
                            px[y * w + x] = 0xFF000000 | (row[o] & 255) << 16 | (row[o + 1] & 255) << 8 | (row[o + 2] & 255);
                    }
                } catch (Throwable e) { Log.e(TAG, "screen frame", e); px = null; }
            }
        }
        main.post(() -> { grabbing = false; applyOverlays(); });
        if (px != null) sink.frame(px, w, h);
        else if (none != null) none.run();
    }

    /** the boxes to draw (frame pixels of the last frame read) and the chip text; any thread */
    void show(List<Overlay.Item> items, int w, int h, String chipText) {
        main.post(() -> {
            if (boxes != null) boxes.show(items, w, h);
            if (chip != null && chipText != null) chip.setText("■  Stop   ·   " + chipText);
        });
    }

    /** this app is on screen: hide the window over it (and V4Activity pauses reading, it would read itself) */
    void setSuppressed(boolean s) { main.post(() -> { suppressed = s; applyOverlays(); }); }

    void applyOverlays() {
        int v = boxesWanted && !suppressed && !grabbing ? View.VISIBLE : View.INVISIBLE;
        if (boxes != null) boxes.setVisibility(v);
        if (chip != null) chip.setVisibility(v);
    }

    void addOverlays() {
        try {
            wm = (WindowManager) getSystemService(WINDOW_SERVICE);
            int type = Build.VERSION.SDK_INT >= 26 ? WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY : WindowManager.LayoutParams.TYPE_PHONE;
            WindowManager.LayoutParams lp = new WindowManager.LayoutParams(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.MATCH_PARENT, type,
                    WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE | WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                            | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                    PixelFormat.TRANSLUCENT);
            lp.gravity = Gravity.TOP | Gravity.START;
            lp.alpha = 0.8f;              // Android 12+: touches pass through to YouTube only under a window of alpha <= 0.8
            if (Build.VERSION.SDK_INT >= 28) lp.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
            boxes = new BoxView(this);
            wm.addView(boxes, lp);

            float dens = getResources().getDisplayMetrics().density;
            chip = new TextView(this);
            chip.setText("■  Stop   ·   BanglaLPR V5 reading the screen");
            chip.setTextColor(Color.WHITE);
            chip.setTextSize(13);
            chip.setPadding(Math.round(12 * dens), Math.round(7 * dens), Math.round(14 * dens), Math.round(8 * dens));
            GradientDrawable g = new GradientDrawable();
            g.setColor(Color.argb(215, 13, 59, 44));
            g.setCornerRadius(99 * dens);
            chip.setBackground(g);
            chipLp = new WindowManager.LayoutParams(WindowManager.LayoutParams.WRAP_CONTENT, WindowManager.LayoutParams.WRAP_CONTENT, type,
                    WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN, PixelFormat.TRANSLUCENT);
            chipLp.gravity = Gravity.TOP | Gravity.CENTER_HORIZONTAL;
            chipLp.y = Math.round(28 * dens);
            chip.setOnTouchListener(new View.OnTouchListener() {                 // tap = Stop; drag = move it away
                float sy, startY; boolean moved;
                @Override public boolean onTouch(View v, MotionEvent e) {
                    if (e.getAction() == MotionEvent.ACTION_DOWN) { sy = e.getRawY(); startY = chipLp.y; moved = false; }
                    else if (e.getAction() == MotionEvent.ACTION_MOVE) {
                        float dy = e.getRawY() - sy;
                        if (Math.abs(dy) > 12 * dens) moved = true;
                        if (moved) { chipLp.y = Math.max(0, Math.round(startY + dy)); try { wm.updateViewLayout(chip, chipLp); } catch (Throwable ignored) { } }
                    } else if (e.getAction() == MotionEvent.ACTION_UP && !moved) finish("Stopped");
                    return true;
                }
            });
            wm.addView(chip, chipLp);
            applyOverlays();
        } catch (Throwable e) {
            Log.e(TAG, "overlay", e);
            removeOverlays();
            boxesWanted = false;                                                // reading goes on, boxes only in the app
        }
    }

    void removeOverlays() {
        try { if (boxes != null && wm != null) wm.removeView(boxes); } catch (Throwable ignored) { }
        try { if (chip != null && wm != null) wm.removeView(chip); } catch (Throwable ignored) { }
        boxes = null; chip = null;
    }

    void startInForeground(String text) {
        NotificationManager nm = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
        if (Build.VERSION.SDK_INT >= 26 && nm.getNotificationChannel(CHANNEL) == null)
            nm.createNotificationChannel(new NotificationChannel(CHANNEL, "Screen video reading", NotificationManager.IMPORTANCE_LOW));
        Notification n = notification(text);
        if (Build.VERSION.SDK_INT >= 29) startForeground(NOTE_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION);
        else startForeground(NOTE_ID, n);
    }

    Notification notification(String text) {
        Notification.Builder b = Build.VERSION.SDK_INT >= 26 ? new Notification.Builder(this, CHANNEL) : new Notification.Builder(this);
        int fl = PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE;
        Intent open = new Intent(this, V4Activity.class).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP);
        PendingIntent stop = PendingIntent.getService(this, 1, new Intent(this, ScreenCaptureService.class).setAction(ACTION_STOP), fl);
        b.setSmallIcon(android.R.drawable.ic_menu_view)
                .setContentTitle(getString(R.string.app_name) + ": YouTube / screen video")
                .setContentText(text)
                .setStyle(new Notification.BigTextStyle().bigText(text))
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setContentIntent(PendingIntent.getActivity(this, 0, open, fl))
                .addAction(android.R.drawable.ic_media_pause, "Stop", stop);
        return b.build();
    }

    /** update the notification text (e.g. "3 plates saved · last ঢাকা মেট্রো-গ ...") */
    void note(String text) {
        try { ((NotificationManager) getSystemService(NOTIFICATION_SERVICE)).notify(NOTE_ID, notification(text)); }
        catch (Throwable e) { Log.e(TAG, "notification", e); }
    }

    /** main thread: end the capture, remove the window over the other app, tell V4Activity */
    void finish(String why) {
        if (finished) return;
        finished = true;
        synchronized (lock) { want = null; }
        removeOverlays();
        try { if (displayListener != null) dm.unregisterDisplayListener(displayListener); } catch (Throwable ignored) { }
        try { if (display != null) display.release(); } catch (Throwable ignored) { }
        try { if (projection != null) projection.stop(); } catch (Throwable ignored) { }
        ImageReader r = reader;
        if (r != null && bg != null) bg.post(() -> {
            synchronized (lock) { if (held != null) { held.close(); held = null; } }
            r.close();
        });
        if (thread != null) thread.quitSafely();
        instance = null;
        Listener l = listener;
        if (l != null) l.onScreenStopped(why);
        stopSelfNow();
    }

    void stopSelfNow() {
        if (Build.VERSION.SDK_INT >= 24) stopForeground(STOP_FOREGROUND_REMOVE); else stopForeground(true);
        stopSelf();
    }

    @Override public void onTaskRemoved(Intent rootIntent) { finish("Stopped (the app was closed)"); super.onTaskRemoved(rootIntent); }

    @Override public void onDestroy() { finish("Stopped"); super.onDestroy(); }

    /** boxes and Bangla readings over the other app; the frame mirrors the whole screen, so frame -> screen is a scale */
    final class BoxView extends View {
        List<Overlay.Item> items = new ArrayList<>();
        int fw = 1, fh = 1;
        final Paint box = new Paint(Paint.ANTI_ALIAS_FLAG), text = new Paint(Paint.ANTI_ALIAS_FLAG), bg = new Paint();
        final int[] loc = new int[2];

        BoxView(Context c) {
            super(c);
            float dens = getResources().getDisplayMetrics().density;
            box.setStyle(Paint.Style.STROKE);
            box.setStrokeWidth(2.5f * dens);
            text.setTextSize(17 * dens);
            text.setFakeBoldText(true);
        }

        void show(List<Overlay.Item> it, int w, int h) { items = it; fw = w; fh = h; invalidate(); }

        @Override protected void onDraw(Canvas c) {
            getLocationOnScreen(loc);
            float sx = (float) screenW / fw, sy = (float) screenH / fh, pad = text.getTextSize() * 0.3f;
            for (Overlay.Item i : items) {
                int col = Overlay.color(i.status);
                box.setColor(col);
                float x1 = i.x1 * sx - loc[0], y1 = i.y1 * sy - loc[1], x2 = i.x2 * sx - loc[0], y2 = i.y2 * sy - loc[1];
                c.drawRect(x1, y1, x2, y2, box);
                if (i.label == null || i.label.isEmpty()) continue;
                float tw = text.measureText(i.label), th = text.getTextSize();
                float top = y1 - th - 2 * pad - 4 >= 0 ? y1 - th - 2 * pad - 4 : y2 + 4;   // above the box, else under it
                bg.setColor(col);
                c.drawRect(x1, top, x1 + tw + 2 * pad, top + th + 2 * pad, bg);
                text.setColor("likely".equals(i.status) ? Color.rgb(29, 20, 0) : Color.WHITE);
                c.drawText(i.label, x1 + pad, top + pad + th * 0.85f, text);
            }
        }
    }
}
