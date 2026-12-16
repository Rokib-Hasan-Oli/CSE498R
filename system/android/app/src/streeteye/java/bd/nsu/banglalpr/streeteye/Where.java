package bd.nsu.banglalpr.streeteye;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.location.Address;
import android.location.Geocoder;
import android.location.Location;
import android.location.LocationListener;
import android.location.LocationManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.util.Log;
import android.util.LruCache;

import java.util.List;
import java.util.Locale;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;

/**
 * Street Eye 1.2 (16 Dec 2026, user: save the current location with each plate, beside its date and time).
 *
 * While a camera page is open, the phone's GPS and network location are followed (a fix every 2 s at most), and each
 * plate the camera saves (Live, the side photo, Take photo) gets the newest fix that is at most {@link #MAX_AGE_MS}
 * old: latitude, longitude, accuracy in metres and the fix's own time. Gallery pictures, shared pictures and videos
 * get no place: where the phone is now is not where they were taken.
 *
 * The street address is looked up afterwards with Android's own Geocoder (it needs the internet, but no Maps key), one
 * at a time on its own thread, so a save never waits for the network; with no internet the record keeps only the
 * coordinates, and the record page asks again when it is opened. Addresses are always in English, like the CSV.
 * Plain Android LocationManager (no Google Play services needed for the location itself).
 */
final class Where implements LocationListener {
    /** a fix older than this is not saved with a plate (the phone may have moved) */
    static final long MAX_AGE_MS = 120_000;
    /** at most one fix every 2 s from each of GPS and network */
    static final long MIN_TIME_MS = 2000;

    /** one location fix: degrees, accuracy in metres (-1 = unknown), the fix's time (ms since 1970) */
    static final class Fix {
        final double lat, lon;
        final float acc;
        final long time;
        Fix(double lat, double lon, float acc, long time) { this.lat = lat; this.lon = lon; this.acc = acc; this.time = time; }
    }

    private static Where instance;
    static synchronized Where get(Context c) {
        if (instance == null) instance = new Where(c.getApplicationContext());
        return instance;
    }

    private final Context app;
    private final LocationManager lm;
    private final Handler main = new Handler(Looper.getMainLooper());
    private volatile Location best;
    private int users;
    private boolean listening;
    /** told (UI thread) when a new fix comes in or the state changes: the camera page's location chip */
    volatile Runnable onChange;

    private Where(Context app) {
        this.app = app;
        this.lm = (LocationManager) app.getSystemService(Context.LOCATION_SERVICE);
    }

    static boolean allowed(Context c) {
        return c.checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
                || c.checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED;
    }

    /** location is switched on in the phone's settings */
    boolean enabled() {
        if (lm == null) return false;
        try {
            if (Build.VERSION.SDK_INT >= 28) return lm.isLocationEnabled();
            return lm.isProviderEnabled(LocationManager.GPS_PROVIDER) || lm.isProviderEnabled(LocationManager.NETWORK_PROVIDER);
        } catch (Exception e) { return false; }
    }

    /** a camera page opened (UI thread) */
    synchronized void start() {
        users++;
        listen();
    }

    /** a camera page closed (UI thread); the last fix is kept, so Take photo's result page can still use it */
    synchronized void stop() {
        users = Math.max(0, users - 1);
        if (users == 0 && listening) {
            try { lm.removeUpdates(this); } catch (Exception ignored) { }
            listening = false;
        }
    }

    /** the permission was just given, or location was switched on, while a camera page is open */
    synchronized void retry() {
        if (users == 0) return;
        if (listening) { try { lm.removeUpdates(this); } catch (Exception ignored) { } listening = false; }
        listen();
    }

    private void listen() {
        if (listening || lm == null || !allowed(app)) return;
        List<String> have;
        try { have = lm.getAllProviders(); } catch (Exception e) { return; }
        boolean fine = app.checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED;
        for (String p : new String[]{LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER}) {
            if (!have.contains(p) || (LocationManager.GPS_PROVIDER.equals(p) && !fine)) continue;   // GPS needs the precise permission
            try {
                lm.requestLocationUpdates(p, MIN_TIME_MS, 0f, this, Looper.getMainLooper());
                Location l = lm.getLastKnownLocation(p);
                if (l != null) offer(l);
                listening = true;
            } catch (SecurityException | IllegalArgumentException e) { Log.w("StreetEye", "location provider"); }
        }
        changed();
    }

    /** the newest fix at most MAX_AGE_MS old, or null (no permission, location off, no fix yet, or too old) */
    Fix now() {
        Location l = best;
        if (l == null || ageMs(l) > MAX_AGE_MS) return null;
        return new Fix(l.getLatitude(), l.getLongitude(), l.hasAccuracy() ? l.getAccuracy() : -1f, l.getTime());
    }

    static long ageMs(Location l) { return (SystemClock.elapsedRealtimeNanos() - l.getElapsedRealtimeNanos()) / 1_000_000L; }

    @Override public void onLocationChanged(Location l) { offer(l); }
    // Android 10 and older call these (they have no default body there): an empty body each, or the app would crash
    @Override public void onStatusChanged(String provider, int status, Bundle extras) { }
    @Override public void onProviderEnabled(String provider) { changed(); }
    @Override public void onProviderDisabled(String provider) { changed(); }

    private void offer(Location l) {
        Location b = best;
        if (b == null || better((l.getElapsedRealtimeNanos() - b.getElapsedRealtimeNanos()) / 1_000_000L,
                l.hasAccuracy() ? l.getAccuracy() : 9999f, b.hasAccuracy() ? b.getAccuracy() : 9999f)) best = l;
        changed();
    }

    private void changed() {
        Runnable r = onChange;
        if (r != null) main.post(r);
    }

    /** should a new fix replace the kept one? newerMs = how much newer it is (negative = older), acc = accuracy in
     *  metres (smaller is better). 10 s newer always wins (the phone may have moved); else the more accurate one; a
     *  newer fix also wins when it is at most 15 m less accurate (GPS every 2 s beats an older network fix). Unit-tested. */
    static boolean better(long newerMs, float accNew, float accOld) {
        if (newerMs > 10_000) return true;
        if (newerMs < -10_000) return false;
        if (accNew < accOld) return true;
        return newerMs > 0 && accNew <= accOld + 15f;
    }

    // ------------------------------------------------------------------------------------------ street address
    private final ThreadPoolExecutor geo = new ThreadPoolExecutor(1, 1, 30, TimeUnit.SECONDS, new LinkedBlockingQueue<>(),
            r -> { Thread t = new Thread(r, "streeteye-place"); t.setDaemon(true); return t; });
    /** about 11 m squares: Live saves many plates at one spot, the address is looked up once */
    private final LruCache<String, String> addresses = new LruCache<>(300);

    /** look up the address of a saved record in the background and store it (best effort); done (UI thread, may be
     *  null) is told when the record got its address */
    void addressLater(long id, double lat, double lon, Runnable done) {
        if (!Geocoder.isPresent()) return;
        geo.execute(() -> {
            try {
                String a = address(lat, lon);
                PlateStore st = PlateStore.get(app);
                if (a != null) {
                    st.setAddress(id, a);
                    if (done != null) main.post(done);
                }
                if (geo.getQueue().isEmpty()) st.rewriteCsv();       // one CSV write after a batch of Live plates
            } catch (Throwable e) { Log.w("StreetEye", "address"); }
        });
    }

    /** the street address of a place (network; blocking), or null */
    @SuppressWarnings("deprecation")
    String address(double lat, double lon) {
        String key = String.format(Locale.US, "%.4f,%.4f", lat, lon);
        String hit = addresses.get(key);
        if (hit != null) return hit;
        try {
            List<Address> l = new Geocoder(app, Locale.US).getFromLocation(lat, lon, 1);
            if (l == null || l.isEmpty()) return null;
            String a = line(l.get(0));
            if (a != null) addresses.put(key, a);
            return a;
        } catch (Exception e) { return null; }       // no internet, no Geocoder service, or a busy server
    }

    private static String line(Address ad) {
        if (ad.getMaxAddressLineIndex() >= 0 && ad.getAddressLine(0) != null) return ad.getAddressLine(0).trim();
        StringBuilder b = new StringBuilder();
        for (String s : new String[]{ad.getThoroughfare(), ad.getSubLocality(), ad.getLocality(), ad.getAdminArea()})
            if (s != null && !s.isEmpty()) b.append(b.length() == 0 ? "" : ", ").append(s);
        return b.length() == 0 ? null : b.toString();
    }

    // ------------------------------------------------------------------------------------------ texts and links
    /** "23.815100, 90.425500" (6 decimals = about 0.1 m; always with a dot) */
    static String coords(double lat, double lon) { return String.format(Locale.US, "%.6f, %.6f", lat, lon); }

    /** a Google Maps link that opens on any phone or PC, no key needed */
    static String mapsUrl(double lat, double lon) {
        return String.format(Locale.US, "https://www.google.com/maps/search/?api=1&query=%.6f,%.6f", lat, lon);
    }
}
