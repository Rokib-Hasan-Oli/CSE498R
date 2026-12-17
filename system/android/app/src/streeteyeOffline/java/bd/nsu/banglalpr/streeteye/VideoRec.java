package bd.nsu.banglalpr.streeteye;

import android.content.Context;

import androidx.camera.core.UseCase;

/**
 * Street Eye Auto (Street Eye 1.4, 16 Dec 2026): no Video tab (BuildConfig.VIDEO_MODE = false), so the camera page
 * never calls this. It only lets the shared camera code compile without the CameraX video library, which Street Eye
 * Auto does not carry (no microphone or storage permission either). Street Eye's real recorder is in src/streeteyeOnline.
 */
final class VideoRec {
    interface Events {
        void started();
        void tick(long ns);
        void saved(long ns, boolean sound);
        void tooShort();
        void failed(String why);
    }

    UseCase newUse(int rotation) { throw new UnsupportedOperationException("no video in Street Eye Auto"); }
    void rotate(int rotation) { }
    void drop() { }
    boolean bound() { return false; }
    boolean recording() { return false; }
    static String[] missing(Context c) { return new String[0]; }
    static boolean canSave(Context c) { return false; }
    static String clock(long ns) { return ""; }
    boolean start(Context c, Events ev) { return false; }
    void stop() { }
}
