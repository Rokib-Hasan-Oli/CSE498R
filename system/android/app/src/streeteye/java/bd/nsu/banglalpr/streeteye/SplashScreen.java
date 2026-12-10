package bd.nsu.banglalpr.streeteye;

import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;

import bd.nsu.banglalpr.R;

/** A short splash (about 0.9 s) on the same navy and logo as the launch screen. It does not wait for the engine: the
 *  engine keeps loading in the background and the camera pages say when it is ready. */
final class SplashScreen extends Screen {
    static final long SHOW_MS = 900;
    private final Runnable next = () -> { if (a.current() == this) a.splashDone(); };

    SplashScreen(StreetEyeActivity a) { super(a); }

    @Override View create(LayoutInflater inf, ViewGroup parent) {
        View v = inf.inflate(R.layout.screen_splash, parent, false);
        View tag = v.findViewById(R.id.splash_tag), bar = v.findViewById(R.id.splash_progress);
        tag.setAlpha(0f); bar.setAlpha(0f);
        tag.animate().alpha(1f).setStartDelay(120).setDuration(300).start();
        bar.animate().alpha(1f).setStartDelay(220).setDuration(300).start();
        return v;
    }

    @Override void onShow() { root.postDelayed(next, SHOW_MS); }

    @Override void onHide() { root.removeCallbacks(next); }

    @Override boolean onBack() { return true; }
}
