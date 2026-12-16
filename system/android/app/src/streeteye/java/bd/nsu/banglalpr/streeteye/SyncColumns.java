package bd.nsu.banglalpr.streeteye;

import android.content.ContentValues;
import android.content.Context;
import android.database.sqlite.SQLiteDatabase;

import java.util.UUID;

import bd.nsu.banglalpr.BuildConfig;

/**
 * Street Eye 1.3 (16 Dec 2026): database version 5, ready for a later upload feature (there is no upload now; nothing
 * here leaves the phone). Four columns are added with ALTER TABLE (no table is rebuilt, every old record stays):
 * <ul>
 * <li>uuid: a random id per record (old records get one on the upgrade; a better Live reading keeps the record's);</li>
 * <li>captured_at: when the plate was read, ms since 1970 UTC (= ts; old records: their ts);</li>
 * <li>device_id: this phone's ANDROID_ID ({@link DeviceInfo});</li>
 * <li>sync_status: 'PENDING' (nothing is sent yet).</li>
 * </ul>
 * The place is already in the 1.2 columns lat and lon, so no second copy (lat / lng) is added. The CSV and results.html
 * do not get these columns (unchanged). Street Eye only (BuildConfig.SYNC_COLUMNS): Street Eye Auto stays at version 4.
 */
final class SyncColumns {
    private SyncColumns() { }

    static final boolean ON = BuildConfig.SYNC_COLUMNS;
    static final int VERSION = ON ? 5 : 4;
    static final String PENDING = "PENDING";

    /** a version 4 uuid made by SQLite, one per row (random() & 3 picks the variant digit: 8, 9, a or b) */
    static final String UUID_SQL = "lower(hex(randomblob(4))) || '-' || lower(hex(randomblob(2))) || '-4' || "
            + "substr(lower(hex(randomblob(2))), 2) || '-' || substr('89ab', 1 + (random() & 3), 1) || "
            + "substr(lower(hex(randomblob(2))), 2) || '-' || lower(hex(randomblob(6)))";

    /** the version 5 steps in order; ? = this phone's ANDROID_ID. A new database runs them too, after the version 4
     *  CREATE TABLE, so new and upgraded databases are the same. */
    static final String[] STEPS = {
            "ALTER TABLE plates ADD COLUMN uuid TEXT",
            "ALTER TABLE plates ADD COLUMN captured_at INTEGER",
            "ALTER TABLE plates ADD COLUMN device_id TEXT",
            "ALTER TABLE plates ADD COLUMN sync_status TEXT DEFAULT 'PENDING'",
            "UPDATE plates SET uuid = " + UUID_SQL + " WHERE uuid IS NULL",
            "UPDATE plates SET captured_at = ts WHERE captured_at IS NULL",
            "UPDATE plates SET device_id = ? WHERE device_id IS NULL",
            "CREATE UNIQUE INDEX IF NOT EXISTS plates_uuid ON plates(uuid)",
    };

    private static void run(SQLiteDatabase db, String deviceId) {
        for (String s : STEPS) {
            if (s.indexOf('?') >= 0) db.execSQL(s, new Object[]{deviceId});
            else db.execSQL(s);
        }
    }

    /** PlateStore.onCreate, after its CREATE TABLE */
    static void create(SQLiteDatabase db, Context c) { if (ON) run(db, DeviceInfo.androidId(c)); }

    /** PlateStore.onUpgrade, after its version 2-4 steps */
    static void upgrade(SQLiteDatabase db, int from, Context c) { if (ON && from < 5) run(db, DeviceInfo.androidId(c)); }

    /** a new record (PlateStore.addRow) */
    static void onInsert(ContentValues v, Context c, long ts) {
        if (!ON) return;
        v.put("uuid", UUID.randomUUID().toString());
        v.put("captured_at", ts);
        v.put("device_id", DeviceInfo.androidId(c));
        v.put("sync_status", PENDING);
    }

    /** a better Live reading takes a record's place (PlateStore.replace): the same uuid, the new reading's time */
    static void onReplace(ContentValues v, long ts) {
        if (!ON) return;
        v.put("captured_at", ts);
        v.put("sync_status", PENDING);
    }
}
