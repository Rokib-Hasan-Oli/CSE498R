package bd.nsu.banglalpr.streeteye;

import android.content.Context;
import android.content.SharedPreferences;
import android.util.Log;

import androidx.security.crypto.EncryptedSharedPreferences;
import androidx.security.crypto.MasterKeys;

import java.util.Map;

/**
 * Street Eye 1.3 (16 Dec 2026): the trial state on the phone, in EncryptedSharedPreferences (the key is in the Android
 * Keystore), so a lock stays after a restart and while offline, and the file cannot simply be edited. Backup is off for
 * the app (allowBackup=false). If the phone's keystore fails, private preferences are used instead (the next answered
 * check corrects the state).
 */
final class TrialStore {
    static final String FILE = "streeteye_trial";
    private final SharedPreferences p;

    TrialStore(Context c) { p = open(c.getApplicationContext()); }

    private static SharedPreferences open(Context c) {
        try {
            String key = MasterKeys.getOrCreate(MasterKeys.AES256_GCM_SPEC);
            return EncryptedSharedPreferences.create(FILE, key, c, EncryptedSharedPreferences.PrefKeyEncryptionScheme.AES256_SIV,
                    EncryptedSharedPreferences.PrefValueEncryptionScheme.AES256_GCM);
        } catch (Exception | Error e) {
            Log.w("StreetEye", "trial store: encrypted preferences not available, private preferences used");
            return c.getSharedPreferences(FILE + "_plain", Context.MODE_PRIVATE);
        }
    }

    TrialState load() {
        try { return TrialState.fromMap(p.getAll()); }
        catch (Exception e) { Log.w("StreetEye", "trial store: not readable"); return TrialState.NEW; }
    }

    void save(TrialState s) {
        try {
            SharedPreferences.Editor e = p.edit();
            for (Map.Entry<String, Object> x : s.toMap().entrySet()) {
                Object v = x.getValue();
                if (v instanceof Boolean) e.putBoolean(x.getKey(), (Boolean) v);
                else if (v instanceof Long) e.putLong(x.getKey(), (Long) v);
                else e.putString(x.getKey(), String.valueOf(v));
            }
            e.commit();
        } catch (Exception e) { Log.w("StreetEye", "trial store: not saved"); }
    }
}
