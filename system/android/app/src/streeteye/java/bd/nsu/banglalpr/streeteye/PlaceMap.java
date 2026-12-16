package bd.nsu.banglalpr.streeteye;

import android.content.Context;
import android.view.ViewGroup;
import android.widget.FrameLayout;

import com.google.android.gms.common.ConnectionResult;
import com.google.android.gms.common.GoogleApiAvailability;
import com.google.android.gms.maps.GoogleMapOptions;
import com.google.android.gms.maps.MapView;
import com.google.android.gms.maps.MapsInitializer;
import com.google.android.gms.maps.model.CameraPosition;
import com.google.android.gms.maps.model.LatLng;
import com.google.android.gms.maps.model.MarkerOptions;

import bd.nsu.banglalpr.BuildConfig;

/**
 * Street Eye 1.2 (16 Dec 2026): the small Google map of a record's place on the record page. The only class that uses
 * the Maps library (Street Eye Auto compiles it but never runs it, and does not carry the library).
 *
 * Lite mode: one still map picture with a marker, drawn by Google Play services from the internet with the app's Maps
 * key (manifest, from local.properties). A tap opens the place in the phone's map app. If the map has not loaded after
 * 10 s (no internet, no key, the key's project not set up for the Maps SDK for Android, or no Play services), the page
 * shows a short message under it; the place itself is saved and shown either way.
 */
final class PlaceMap {
    static final long LOAD_WAIT_MS = 10_000;

    /** a map can be shown: the build has a Maps key and the phone has Google Play services */
    static boolean available(Context c) {
        if (!BuildConfig.HAS_MAPS_KEY) return false;
        try { return GoogleApiAvailability.getInstance().isGooglePlayServicesAvailable(c) == ConnectionResult.SUCCESS; }
        catch (Throwable e) { return false; }
    }

    private final MapView view;
    private volatile boolean loaded, destroyed;
    final double lat, lon;

    /** a map in box (the first child; the box's other views stay on top); onTap / onFail run on the UI thread */
    PlaceMap(Context c, FrameLayout box, double lat, double lon, String title, Runnable onTap, Runnable onFail) {
        this.lat = lat; this.lon = lon;
        try { MapsInitializer.initialize(c.getApplicationContext()); } catch (Throwable ignored) { }
        LatLng at = new LatLng(lat, lon);
        GoogleMapOptions o = new GoogleMapOptions().liteMode(true).mapToolbarEnabled(false)
                .camera(CameraPosition.fromLatLngZoom(at, 16f));
        view = new MapView(c, o);
        view.setClickable(true);
        view.setImportantForAccessibility(android.view.View.IMPORTANT_FOR_ACCESSIBILITY_NO);    // the texts above say the place
        box.addView(view, 0, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        view.onCreate(null);
        view.getMapAsync(m -> {
            m.addMarker(new MarkerOptions().position(at).title(title));
            m.setOnMapClickListener(x -> onTap.run());
            m.setOnMarkerClickListener(x -> { onTap.run(); return true; });
            m.setOnMapLoadedCallback(() -> loaded = true);
        });
        box.postDelayed(() -> { if (!loaded && !destroyed) onFail.run(); }, LOAD_WAIT_MS);
        view.onResume();
    }

    boolean loaded() { return loaded; }

    void resume() { try { view.onResume(); } catch (Throwable ignored) { } }
    void pause() { try { view.onPause(); } catch (Throwable ignored) { } }

    void destroy() {
        destroyed = true;
        try {
            view.onPause();
            view.onDestroy();
        } catch (Throwable ignored) { }
        if (view.getParent() instanceof ViewGroup) ((ViewGroup) view.getParent()).removeView(view);
    }
}
