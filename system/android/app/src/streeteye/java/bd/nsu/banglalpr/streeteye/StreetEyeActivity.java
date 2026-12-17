package bd.nsu.banglalpr.streeteye;

import android.Manifest;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.view.LayoutInflater;
import android.view.View;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.TextView;

import androidx.activity.ComponentActivity;
import androidx.activity.OnBackPressedCallback;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.PickVisualMediaRequest;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.core.content.ContextCompat;

import java.util.ArrayDeque;
import java.util.Locale;

import bd.nsu.banglalpr.R;

/**
 * Street Eye: one activity, pages swapped inside it (fast, and the camera and engine are never set up twice).
 * Splash -> (first start) welcome guide -> Home. Home, Records and About are the bottom-bar pages; Camera (Live scan /
 * Photo), Result, Video and Record open over them and go back with the back button.
 */
public final class StreetEyeActivity extends ComponentActivity {
    final ArrayDeque<Screen> stack = new ArrayDeque<>();
    FrameLayout container;
    View nav;
    SharedPreferences prefs;
    HomeScreen home;
    RecordsScreen records;
    AboutScreen about;
    private ActivityResultLauncher<String> camPerm;
    private ActivityResultLauncher<String[]> locPerm;          // Street Eye 1.2: precise + approximate location
    private Runnable afterLocPerm;
    private ActivityResultLauncher<String[]> morePerm;         // Street Eye 1.4: the microphone (+ storage on Android 9-)
    private java.util.function.Consumer<java.util.Map<String, Boolean>> afterMorePerm;
    private ActivityResultLauncher<PickVisualMediaRequest> pickMedia;
    private Runnable afterCamPerm, onCamDenied;
    private Intent pendingShare;
    boolean started;            // splash and welcome guide done

    @Override protected void onCreate(Bundle b) {
        setTheme(R.style.StreetEye);                 // the launch theme (navy + logo) was shown while the app started
        super.onCreate(b);
        prefs = getSharedPreferences("streeteye", MODE_PRIVATE);
        Engine.get().load(this);
        Online.attach(this);                         // 1.3: the trial lock page shows here when a check locks the app
        setContentView(R.layout.activity_main);
        container = findViewById(R.id.container);
        nav = findViewById(R.id.nav);
        findViewById(R.id.nav_home).setOnClickListener(v -> tab(1));
        findViewById(R.id.nav_records).setOnClickListener(v -> tab(2));
        findViewById(R.id.nav_about).setOnClickListener(v -> tab(3));
        camPerm = registerForActivityResult(new ActivityResultContracts.RequestPermission(), ok -> {
            Runnable r = ok ? afterCamPerm : onCamDenied;
            afterCamPerm = null; onCamDenied = null;
            if (r != null) r.run();
            if (!ok) Ui.toast(this, getString(R.string.se_cam_perm_toast));
        });
        morePerm = registerForActivityResult(new ActivityResultContracts.RequestMultiplePermissions(), res -> {
            java.util.function.Consumer<java.util.Map<String, Boolean>> r = afterMorePerm;
            afterMorePerm = null;
            if (r != null) r.accept(res);
        });
        locPerm = registerForActivityResult(new ActivityResultContracts.RequestMultiplePermissions(), res -> {
            prefs.edit().putBoolean("loc_asked", true).apply();
            Runnable r = afterLocPerm;
            afterLocPerm = null;
            if (r != null) r.run();
        });
        pickMedia = registerForActivityResult(new ActivityResultContracts.PickVisualMedia(), uri -> { if (uri != null) openMedia(uri, null, "gallery"); });
        getOnBackPressedDispatcher().addCallback(this, new OnBackPressedCallback(true) {
            @Override public void handleOnBackPressed() { back(); }
        });
        pendingShare = isShare(getIntent()) ? getIntent() : null;
        String re = b == null ? null : b.getString("reopen");      // after a language change: the page it was made on
        if ("about".equals(re)) { pendingShare = null; started = true; tab(3); }
        else if ("welcome".equals(re)) { pendingShare = null; show(new OnboardingScreen(this), true); }
        else show(new SplashScreen(this), true);
    }

    // ------------------------------------------------------------------------------------------ language
    /** English (the default) or Bangla, from the "lang" setting: every text comes from res/values or res/values-bn.
     *  Plate numbers, file names and the CSV are the same in both. */
    static volatile Context texts;

    @Override protected void attachBaseContext(Context base) {
        boolean bn = "bn".equals(base.getSharedPreferences("streeteye", MODE_PRIVATE).getString("lang", "en"));
        Locale l = bn ? new Locale("bn", "BD") : Locale.US;
        Ui.loc = l;
        Configuration conf = new Configuration(base.getResources().getConfiguration());
        conf.setLocale(l);
        Context lc = base.createConfigurationContext(conf);
        texts = lc;                       // texts in the chosen language for helpers without a screen (not the activity)
        super.attachBaseContext(lc);
    }

    boolean bangla() { return Ui.bangla(); }

    private String reopen;

    /** keep the new language and open the same page again in it ("about" or "welcome") */
    void setLanguage(String lang, String page) {
        if (lang.equals(prefs.getString("lang", "en"))) return;
        prefs.edit().putString("lang", lang).commit();         // read again at once by attachBaseContext
        reopen = page;
        recreate();
    }

    @Override protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        if (reopen != null) out.putString("reopen", reopen);
    }

    @Override protected void onNewIntent(Intent i) {
        super.onNewIntent(i);
        if (!isShare(i)) return;
        if (started) handleShare(i); else pendingShare = i;
    }

    /** landscape (10 Dec 2026): the activity is kept (configChanges), so the camera, votes and results survive a turn */
    @Override public void onConfigurationChanged(@androidx.annotation.NonNull android.content.res.Configuration c) {
        super.onConfigurationChanged(c);
        CoachMarks.dismissIfShown(this);
        Screen s = stack.peek();
        if (s != null) s.onRotate();
    }

    @Override protected void onDestroy() {
        for (Screen s : stack) s.onDestroy();
        super.onDestroy();
    }

    @Override protected void onPause() {
        super.onPause();
        Screen s = stack.peek();
        if (s != null) leave(s);                 // the camera stops while the app is not on screen
    }

    @Override protected void onResume() {
        super.onResume();
        Screen s = stack.peek();
        if (s != null && s.root != null && s.root.getParent() != null) enter(s);
    }

    private static void enter(Screen s) { if (!s.visible) { s.visible = true; s.onShow(); } }
    private static void leave(Screen s) { if (s.visible) { s.visible = false; s.onHide(); } }

    // ------------------------------------------------------------------------------------------ navigation
    Screen current() { return stack.peek(); }

    /** show a screen; root = forget the back stack (the bottom-bar pages and the splash) */
    void show(Screen s, boolean root) {
        if (Online.blocked(this, s)) return;         // 1.3: trial locked: no Live / photo / video page opens, the lock page does
        Screen old = stack.peek();
        if (old != null) leave(old);
        if (root) {
            for (Screen x : stack) if (x != s && x != home && x != records && x != about) x.onDestroy();
            stack.clear();
        }
        stack.push(s);
        attach(s);
    }

    void push(Screen s) { show(s, false); }

    private void attach(Screen s) {
        CoachMarks.dismissIfShown(this);
        container.removeAllViews();
        if (s.root == null) s.root = s.create(LayoutInflater.from(this), container);
        if (s.root.getParent() != null) ((android.view.ViewGroup) s.root.getParent()).removeView(s.root);
        container.addView(s.root);
        nav.setVisibility(s.tab() == 0 ? View.GONE : View.VISIBLE);
        setRequestedOrientation(s.rotates() ? android.content.pm.ActivityInfo.SCREEN_ORIENTATION_FULL_USER
                : android.content.pm.ActivityInfo.SCREEN_ORIENTATION_PORTRAIT);
        lightTab(s.tab());
        s.guideAsked = false;
        enter(s);
        if (s.guideOnOpen()) autoGuide(s);
    }

    /** the page guide on a page's first visit (each page once, until About -> Show guides again) */
    void autoGuide(Screen s) {
        if (s.guideAsked) return;
        s.guideAsked = true;
        String key = s.guideKey();
        if (started && key != null && !prefs.getBoolean("guide_" + key, false))
            container.postDelayed(() -> { if (current() == s && s.visible) showGuide(s); }, 450);
    }

    void pop() {
        if (stack.size() <= 1) { tab(1); return; }
        Screen s = stack.pop();
        leave(s);
        s.onDestroy();
        attach(stack.peek());
    }

    void back() {
        if (CoachMarks.dismissIfShown(this)) return;
        Screen s = stack.peek();
        if (s != null && s.onBack()) return;
        if (stack.size() > 1) pop();
        else if (s != home && started) tab(1);
        else finish();                               // the engine stays loaded while Android keeps the app process
    }

    void tab(int t) {
        if (t == 1) { if (home == null) home = new HomeScreen(this); show(home, true); }
        else if (t == 2) { if (records == null) records = new RecordsScreen(this); show(records, true); }
        else { if (about == null) about = new AboutScreen(this); show(about, true); }
    }

    private void lightTab(int t) {
        int[][] ids = {{R.id.nav_home_icon, R.id.nav_home_text}, {R.id.nav_records_icon, R.id.nav_records_text}, {R.id.nav_about_icon, R.id.nav_about_text}};
        for (int i = 0; i < 3; i++) {
            boolean on = t == i + 1;
            ImageView ic = findViewById(ids[i][0]);
            TextView tx = findViewById(ids[i][1]);
            ic.setImageTintList(android.content.res.ColorStateList.valueOf(getColor(on ? R.color.se_navy_900 : R.color.se_muted)));
            ic.setBackground(on ? getDrawable(R.drawable.nav_on) : null);
            tx.setTextColor(getColor(on ? R.color.se_navy_900 : R.color.se_muted));
            tx.setTypeface(null, on ? android.graphics.Typeface.BOLD : android.graphics.Typeface.NORMAL);
        }
    }

    View navItem(int t) { return findViewById(t == 1 ? R.id.nav_home : t == 2 ? R.id.nav_records : R.id.nav_about); }

    /** the splash is over: first start -> welcome guide, else Home (and a picture shared to the app, if any) */
    void splashDone() {
        if (!prefs.getBoolean("onboarded", false)) show(new OnboardingScreen(this), true);
        else startApp();
    }

    void onboardingDone() {
        prefs.edit().putBoolean("onboarded", true).apply();
        startApp();
    }

    private void startApp() {
        started = true;
        tab(1);
        Online.afterStart(this);                     // 1.3: trial locked = the lock page instead of Home
        if (pendingShare != null) { Intent i = pendingShare; pendingShare = null; handleShare(i); }
    }

    void showGuide(Screen s) {
        java.util.List<CoachMarks.Step> steps = s.guide();
        if (steps.isEmpty()) return;
        String key = s.guideKey();
        CoachMarks.show(this, steps, () -> { if (key != null) prefs.edit().putBoolean("guide_" + key, true).apply(); });
    }

    /** About: show the welcome pages again, and every page guide once more */
    void replayGuides() {
        SharedPreferences.Editor e = prefs.edit();
        for (String k : prefs.getAll().keySet()) if (k.startsWith("guide_")) e.remove(k);
        e.apply();
        started = false;
        show(new OnboardingScreen(this), true);
    }

    // ------------------------------------------------------------------------------------------ camera, gallery, share
    void needCamera(Runnable ok, Runnable denied) {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) { ok.run(); return; }
        afterCamPerm = ok; onCamDenied = denied;
        camPerm.launch(Manifest.permission.CAMERA);
    }

    /** Street Eye 1.2: ask Android for the location (precise or approximate), then run after (given or not) */
    void needLocation(Runnable after) {
        if (Where.allowed(this)) { after.run(); return; }
        afterLocPerm = after;
        try { locPerm.launch(new String[]{Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION}); }
        catch (Exception e) { afterLocPerm = null; after.run(); }
    }

    /** Street Eye 1.4: ask Android for these permissions, then run after with the answers (a permission already
     *  given, or one Android did not ask about, counts as its present state) */
    void needPermissions(String[] perms, java.util.function.Consumer<java.util.Map<String, Boolean>> after) {
        java.util.Map<String, Boolean> now = new java.util.HashMap<>();
        for (String p : perms) now.put(p, ContextCompat.checkSelfPermission(this, p) == PackageManager.PERMISSION_GRANTED);
        if (!now.containsValue(false)) { after.accept(now); return; }
        afterMorePerm = res -> {                       // Android's map can be read-only: a copy
            java.util.Map<String, Boolean> m = new java.util.HashMap<>(now);
            if (res != null) m.putAll(res);
            after.accept(m);
        };
        try { morePerm.launch(perms); }
        catch (Exception e) { afterMorePerm = null; after.accept(now); }
    }

    /** Android would show the location question again (false after "Don't allow" twice: then only Settings helps) */
    boolean canAskLocation() {
        return !prefs.getBoolean("loc_asked", false) || shouldShowRequestPermissionRationale(Manifest.permission.ACCESS_FINE_LOCATION)
                || shouldShowRequestPermissionRationale(Manifest.permission.ACCESS_COARSE_LOCATION);
    }

    /** this app's page in Android settings (permissions) */
    void openAppSettings() {
        try { startActivity(new Intent(android.provider.Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", getPackageName(), null))); }
        catch (Exception e) { Ui.toast(this, getString(R.string.se_loc_denied_msg)); }
    }

    void openCamera(int mode) {
        Screen s = current();
        if (s instanceof CameraScreen) { ((CameraScreen) s).setMode(mode); return; }
        push(new CameraScreen(this, mode));
    }

    void openGallery() {
        if (Online.blocked(this, null)) return;      // 1.3: trial locked: the picker does not open
        try {
            pickMedia.launch(new PickVisualMediaRequest.Builder()
                    .setMediaType(ActivityResultContracts.PickVisualMedia.ImageAndVideo.INSTANCE).build());
        } catch (Exception e) { Ui.toast(this, getString(R.string.se_no_gallery, e.getMessage())); }
    }

    void openMedia(Uri uri, String mime, String source) {
        // only content:// pictures and videos (a file:// URI could point at the app's own private files)
        if (uri == null || !android.content.ContentResolver.SCHEME_CONTENT.equals(uri.getScheme())) { Ui.toast(this, getString(R.string.se_not_media)); return; }
        String real = null;
        try { real = getContentResolver().getType(uri); } catch (Exception ignored) { }
        if (real != null) mime = real;
        if (mime == null || !(mime.startsWith("image/") || mime.startsWith("video/"))) { Ui.toast(this, getString(R.string.se_not_media)); return; }
        String name = displayName(uri);
        if (mime != null && mime.startsWith("video/")) push(new VideoScreen(this, uri, name));
        else push(new ResultScreen(this, uri, null, source, name));
    }

    String displayName(Uri uri) {
        try (Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst() && !c.isNull(0)) return c.getString(0);
        } catch (Exception ignored) { }
        String p = uri.getLastPathSegment();
        return p == null ? "picture" : p;
    }

    static boolean isShare(Intent i) {
        try { return i != null && Intent.ACTION_SEND.equals(i.getAction()) && i.getParcelableExtra(Intent.EXTRA_STREAM) != null; }
        catch (Exception e) { return false; }          // a broken extra from another app must not crash the start
    }

    private void handleShare(Intent i) {
        Object o;
        try { o = i.getParcelableExtra(Intent.EXTRA_STREAM); } catch (Exception e) { o = null; }
        if (o instanceof Uri) openMedia((Uri) o, i.getType(), "shared");
        else Ui.toast(this, getString(R.string.se_not_media));
    }
}
