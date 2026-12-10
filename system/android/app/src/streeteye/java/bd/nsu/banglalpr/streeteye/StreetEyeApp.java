package bd.nsu.banglalpr.streeteye;

import android.app.Application;

/** Starts loading the reading engine as soon as the process starts, so it is (nearly) ready when the splash ends. */
public final class StreetEyeApp extends Application {
    @Override public void onCreate() {
        super.onCreate();
        Engine.get().load(this);
    }
}
