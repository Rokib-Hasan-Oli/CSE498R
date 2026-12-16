package bd.nsu.banglalpr.streeteye;

import android.content.Context;

import com.google.android.gms.tasks.Task;
import com.google.android.gms.tasks.Tasks;
import com.google.firebase.FirebaseApp;
import com.google.firebase.FirebaseOptions;
import com.google.firebase.Timestamp;
import com.google.firebase.auth.FirebaseAuth;
import com.google.firebase.auth.FirebaseUser;
import com.google.firebase.firestore.DocumentSnapshot;
import com.google.firebase.firestore.FieldValue;
import com.google.firebase.firestore.FirebaseFirestore;
import com.google.firebase.firestore.FirebaseFirestoreSettings;
import com.google.firebase.firestore.MemoryCacheSettings;
import com.google.firebase.firestore.Source;
import com.google.firebase.firestore.WriteBatch;

import java.util.Date;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.TimeUnit;

import bd.nsu.banglalpr.BuildConfig;

/**
 * Street Eye 1.3 (16 Dec 2026): {@link TrialFlow.Server} on Firebase (Spark plan: Authentication + Firestore). Firebase is
 * set up in code with FirebaseOptions (no google-services.json), as its own named app. Anonymous sign-in only. Reads
 * always come from the server (Source.SERVER) and Firestore keeps no disk cache. Each step waits at most 20 s. The
 * emulator test build (build type emutest) talks to the Firebase emulators on the PC instead.
 * Off the main thread only (Tasks.await).
 */
final class FirestoreServer implements TrialFlow.Server {
    static final String APP_NAME = "streeteye-trial";
    static final long WAIT_S = 20;
    private final FirebaseAuth auth;
    private final FirebaseFirestore db;

    FirestoreServer(Context c) {
        FirebaseApp fa;
        try { fa = FirebaseApp.getInstance(APP_NAME); }
        catch (IllegalStateException none) {
            FirebaseOptions o = new FirebaseOptions.Builder().setApiKey(BuildConfig.FB_API_KEY)
                    .setApplicationId(BuildConfig.FB_APP_ID).setProjectId(BuildConfig.FB_PROJECT_ID).build();
            fa = FirebaseApp.initializeApp(c.getApplicationContext(), o, APP_NAME);
        }
        auth = FirebaseAuth.getInstance(fa);
        db = FirebaseFirestore.getInstance(fa);
        if (!BuildConfig.FB_EMULATOR_HOST.isEmpty()) {           // emulator test build only
            auth.useEmulator(BuildConfig.FB_EMULATOR_HOST, 9099);
            db.useEmulator(BuildConfig.FB_EMULATOR_HOST, 8080);
        }
        db.setFirestoreSettings(new FirebaseFirestoreSettings.Builder()
                .setLocalCacheSettings(MemoryCacheSettings.newBuilder().build()).build());
    }

    private static <T> T await(Task<T> t) throws Exception { return Tasks.await(t, WAIT_S, TimeUnit.SECONDS); }

    @Override public String signIn() throws Exception {
        FirebaseUser u = auth.getCurrentUser();
        if (u == null) u = await(auth.signInAnonymously()).getUser();
        return u == null ? null : u.getUid();
    }

    @Override public Map<String, Object> config() throws Exception { return get("config/app"); }
    @Override public Map<String, Object> device(String uid) throws Exception { return get("devices/" + uid); }
    @Override public Map<String, Object> stats() throws Exception { return get("stats/devices"); }

    private Map<String, Object> get(String path) throws Exception {
        DocumentSnapshot s = await(db.document(path).get(Source.SERVER));
        return s.exists() ? plain(s.getData()) : null;
    }

    @Override public void register(String uid, Map<String, Object> fields) throws Exception {
        Map<String, Object> m = new HashMap<>(fields);
        m.put("first_seen", FieldValue.serverTimestamp());
        m.put("last_seen", FieldValue.serverTimestamp());
        WriteBatch b = db.batch();
        b.set(db.document("devices/" + uid), m);
        b.update(db.document("stats/devices"), "count", FieldValue.increment(1));
        await(b.commit());
    }

    @Override public void touch(String uid, Map<String, Object> fields) throws Exception {
        Map<String, Object> m = new HashMap<>(fields);
        m.put("last_seen", FieldValue.serverTimestamp());
        await(db.document("devices/" + uid).update(m));
    }

    /** Firestore values as TrialFlow wants them: times as ms (Long); Long, Boolean, String as they are */
    static Map<String, Object> plain(Map<String, Object> in) {
        Map<String, Object> out = new HashMap<>();
        if (in == null) return out;
        for (Map.Entry<String, Object> e : in.entrySet()) {
            Object v = e.getValue();
            if (v instanceof Timestamp) v = ((Timestamp) v).getSeconds() * 1000L + ((Timestamp) v).getNanoseconds() / 1_000_000;
            else if (v instanceof Date) v = ((Date) v).getTime();
            out.put(e.getKey(), v);
        }
        return out;
    }
}
