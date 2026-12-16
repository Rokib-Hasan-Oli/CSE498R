package bd.nsu.banglalpr.streeteye;

import android.content.Context;
import android.net.ConnectivityManager;
import android.net.Network;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.util.Log;

import java.lang.ref.WeakReference;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

import bd.nsu.banglalpr.BuildConfig;
import bd.nsu.banglalpr.R;

/**
 * Street Eye 1.3 (16 Dec 2026): online trial control (Firebase Spark plan, Firestore + Authentication). This and the
 * other Trial / LockScreen / FirestoreServer files are in src/streeteyeOnline (Street Eye only). Street Eye Auto gets
 * a do-nothing Online from src/streeteyeOffline: no Firebase, no INTERNET, never locks.
 * <ul>
 * <li>No login screen, no key: the app signs in anonymously; the phone's document id is that user id.</li>
 * <li>The app works fully offline, with no limit. A check runs on launch, every 60 min while the app runs and when the
 *     network comes back; only a check the server fully answered changes anything. Errors (no network, quota, timeout,
 *     bad data) never lock.</li>
 * <li>It locks only when the server says: this phone blocked, the trial switched off, expired (server time, not the
 *     phone clock) or the device limit full (a phone not yet registered). Locked: Live, Take photo, gallery, video and
 *     shared pictures stop and the lock page shows; Records and their export still work. The lock is kept
 *     ({@link TrialStore}) offline and after a restart, until a check finds the trial renewed.</li>
 * <li>Only device status goes online: ANDROID_ID, model, app version and the times. Plates, photos and places stay on
 *     the phone.</li>
 * <li>Without the Firebase settings in local.properties (FIREBASE_API_KEY, FIREBASE_APP_ID, FIREBASE_PROJECT_ID) the
 *     check is off and the app never locks.</li>
 * </ul>
 * The calls from the shared Street Eye code: {@link #start}, {@link #attach}, {@link #afterStart}, {@link #blocked}.
 */
final class Online {
    private Online() { }

    static final String TAG = "StreetEye";
    private static final TrialPacer pacer = new TrialPacer(BuildConfig.TRIAL_EVERY_MIN * 60_000L, 30_000L);
    private static final ExecutorService exec = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "streeteye-online");
        t.setDaemon(true);
        return t;
    });
    private static final Handler main = new Handler(Looper.getMainLooper());
    private static final CountDownLatch loaded = new CountDownLatch(1);
    private static final Runnable TICK = () -> check(TrialPacer.TIMER);
    private static volatile TrialState state = TrialState.NEW;
    private static volatile boolean checking;
    private static TrialStore store;
    private static TrialFlow.Server server;
    private static Context app;
    private static WeakReference<StreetEyeActivity> act = new WeakReference<>(null);
    private static boolean started;

    /** the Firebase settings were given at build time (local.properties); without them the check is off */
    static boolean configured() {
        return !BuildConfig.FB_PROJECT_ID.isEmpty() && !BuildConfig.FB_API_KEY.isEmpty() && !BuildConfig.FB_APP_ID.isEmpty();
    }

    // ------------------------------------------------------------------------------------------ the four hooks
    /** StreetEyeApp.onCreate: read the kept state, check now, then every 60 min and when the network comes back */
    static synchronized void start(Context c) {
        if (started || !configured()) return;
        started = true;
        app = c.getApplicationContext();
        exec.execute(() -> {
            try { store = new TrialStore(app); state = store.load(); }
            catch (Throwable e) { Log.w(TAG, "trial store not opened"); }
            finally { loaded.countDown(); }
        });
        check(TrialPacer.LAUNCH);
        try {
            app.getSystemService(ConnectivityManager.class).registerDefaultNetworkCallback(new ConnectivityManager.NetworkCallback() {
                @Override public void onAvailable(Network n) { check(TrialPacer.NETWORK); }
            });
        } catch (Exception e) { Log.w(TAG, "trial: no network callback"); }
    }

    /** StreetEyeActivity.onCreate: the activity that shows the lock page when a check locks the app */
    static void attach(StreetEyeActivity a) { if (configured()) act = new WeakReference<>(a); }

    /** StreetEyeActivity.startApp (splash and welcome guide done): locked = the lock page instead of Home */
    static void afterStart(StreetEyeActivity a) { if (configured() && locked()) showLock(a); }

    /** StreetEyeActivity.show (page = the page about to open) and openGallery (page = null): true = locked and the page
     *  reads plates (Home with its Live / photo / gallery buttons, Live / Take photo, a photo's result, a video) or the
     *  gallery picker would open; the lock page is shown instead and the caller opens nothing. Records, a record and
     *  About still open, so old records can be opened and exported. */
    static boolean blocked(StreetEyeActivity a, Screen page) {
        if (!configured() || !readsPlates(page) || !locked()) return false;
        showLock(a);
        return true;
    }

    /** null = the gallery picker (it leads to a reading page). Home counts as a reading page: the Home tab shows the
     *  lock page while locked (BlueStacks test 16 Dec: before this, the Home tab brought the reading buttons back). */
    static boolean readsPlates(Screen page) {
        return page == null || page instanceof HomeScreen || page instanceof CameraScreen || page instanceof ResultScreen
                || page instanceof VideoScreen;
    }

    // ------------------------------------------------------------------------------------------ state
    static boolean locked() { awaitLoaded(); return state.locked; }
    static TrialState state() { return state; }
    static boolean checking() { return checking; }

    private static void awaitLoaded() {
        try { loaded.await(2, TimeUnit.SECONDS); } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
    }

    /** the lock page's "Check again" */
    static void checkNow() { if (configured()) check(TrialPacer.MANUAL); }

    static void check(String why) { exec.execute(() -> runCheck(why)); }

    /** online thread */
    private static void runCheck(String why) {
        if (!pacer.begin(why, SystemClock.elapsedRealtime())) return;
        checking = true;
        main.post(Online::refreshPage);
        TrialFlow.Outcome o = null;
        try {
            if (server == null) server = new FirestoreServer(app);
            o = TrialFlow.run(server, DeviceInfo.androidId(app), DeviceInfo.model(), DeviceInfo.appVersion());
        } catch (Throwable e) {
            Log.w(TAG, "trial check: " + e.getClass().getSimpleName());            // e.g. Firebase not set up: no answer
        }
        awaitLoaded();
        TrialState before = state, next = before.after(o, System.currentTimeMillis());
        if (next != before) {
            state = next;
            if (store != null) store.save(next);
        }
        checking = false;
        pacer.end();
        Log.i(TAG, "trial check (" + why + "): " + (o != null && o.answered ? o.decision : "no answer" + (o == null ? "" : " (" + o.error + ")")));
        final boolean changed = next.locked != before.locked, manual = TrialPacer.MANUAL.equals(why);
        final boolean answered = o != null && o.answered;
        main.post(() -> {
            main.removeCallbacks(TICK);
            main.postDelayed(TICK, Math.max(1000, pacer.untilNext(SystemClock.elapsedRealtime())));
            if (changed) lockChanged();
            refreshPage();
            if (manual && !changed) {
                StreetEyeActivity a = act.get();
                if (a != null) Ui.toast(a, a.getString(!answered ? R.string.se_trial_no_answer
                        : state.locked ? R.string.se_trial_still : R.string.se_trial_open));
            }
        });
    }

    // ------------------------------------------------------------------------------------------ pages (main thread)
    private static StreetEyeActivity activity() {
        StreetEyeActivity a = act.get();
        return a == null || a.isFinishing() || a.isDestroyed() ? null : a;
    }

    private static void lockChanged() {
        StreetEyeActivity a = activity();
        if (a == null) return;
        if (state.locked) { if (a.started) showLock(a); }
        else if (a.current() instanceof LockScreen) {
            a.tab(1);
            Ui.toast(a, a.getString(R.string.se_trial_renewed));
        }
    }

    /** the lock page as the only page: Live, photo, result and video pages are closed (their camera and reading stop) */
    private static void showLock(StreetEyeActivity a) {
        Screen s = a.current();
        if (s instanceof LockScreen) { ((LockScreen) s).refresh(); return; }
        a.show(new LockScreen(a), true);
    }

    private static void refreshPage() {
        StreetEyeActivity a = activity();
        if (a != null && a.current() instanceof LockScreen) ((LockScreen) a.current()).refresh();
    }
}
