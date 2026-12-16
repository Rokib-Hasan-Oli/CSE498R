package bd.nsu.banglalpr.streeteye;

import android.content.Context;
import android.os.Build;
import android.provider.Settings;

import bd.nsu.banglalpr.BuildConfig;

/**
 * Street Eye 1.3 (16 Dec 2026): this phone's ANDROID_ID (on Android 8+ one per app signing key, phone and user; it stays
 * the same after the app is installed again), its model and the app version. The device_id column of each record
 * ({@link SyncColumns}) and, in Street Eye only, the trial check use them: with the check times they are the only
 * things that go online.
 */
final class DeviceInfo {
    private DeviceInfo() { }

    private static volatile String id;

    static String androidId(Context c) {
        String s = id;
        if (s != null) return s;
        try { s = Settings.Secure.getString(c.getApplicationContext().getContentResolver(), Settings.Secure.ANDROID_ID); }
        catch (Exception e) { s = null; }
        if (s == null || s.trim().isEmpty()) s = "unknown";
        s = cut(s.trim(), 64);
        id = s;
        return s;
    }

    static String model() {
        String m = ((Build.MANUFACTURER == null ? "" : Build.MANUFACTURER) + " " + (Build.MODEL == null ? "" : Build.MODEL)).trim();
        return cut(m.isEmpty() ? "Android" : m, 100);
    }

    static String appVersion() { return cut(BuildConfig.VERSION_NAME, 40); }

    static String cut(String s, int max) { return s.length() > max ? s.substring(0, max) : s; }
}
