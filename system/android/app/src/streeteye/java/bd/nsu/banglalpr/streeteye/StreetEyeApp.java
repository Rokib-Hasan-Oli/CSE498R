package bd.nsu.banglalpr.streeteye;

import android.app.Application;

/** Starts loading the reading engine as soon as the process starts, so it is (nearly) ready when the splash ends. */
public final class StreetEyeApp extends Application {
    @Override public void onCreate() {
        super.onCreate();
        Engine.get().load(this);
        Online.start(this);          // 1.3 (16 Dec 2026): the online trial check (Street Eye; does nothing in Street Eye Auto)
    }
}
