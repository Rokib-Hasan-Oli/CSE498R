package bd.nsu.banglalpr.streeteye;

import android.content.Context;

/**
 * Street Eye Auto (Street Eye 1.3, 16 Dec 2026): no online trial control. Every call does nothing, so Street Eye Auto
 * stays exactly as it was: fully offline (no Firebase, no INTERNET permission) and never locked. Street Eye's real
 * Online is in src/streeteyeOnline.
 */
final class Online {
    private Online() { }

    static void start(Context c) { }
    static void attach(StreetEyeActivity a) { }
    static void afterStart(StreetEyeActivity a) { }
    static boolean blocked(StreetEyeActivity a, Screen page) { return false; }
}
