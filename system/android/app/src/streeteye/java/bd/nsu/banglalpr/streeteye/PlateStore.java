package bd.nsu.banglalpr.streeteye;

import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.database.sqlite.SQLiteOpenHelper;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.MediaStore;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

import bd.nsu.banglalpr.BuildConfig;
import bd.nsu.banglalpr.core.Pipeline;
import bd.nsu.banglalpr.core.Vocab;

/**
 * Saved plates, all on the phone. Every plate = the original picture + the plate picture + one row in plates.csv.
 *
 *   StreetEye/plates.csv                        newest last; picture columns are paths relative to the CSV
 *   StreetEye/original_images/<date>/<time>.jpg the whole photo / camera frame / video frame (shared by its plates)
 *   StreetEye/plate_images/<date>/<no>_<PLATE>.jpg
 *
 * The folder is the app's external files folder (Android/data/bd.nsu.streeteye/files/StreetEye), which a PC sees
 * over USB. SQLite (streeteye.db) indexes the rows for the list and search; the CSV is rewritten after a delete or an
 * edit so both always match. Export = one zip with plates.csv + both picture folders (copied to Download/StreetEye).
 *
 * Street Eye 1.2 (16 Dec 2026, BuildConfig.LOCATION_NOTES; Street Eye Auto keeps the 1.1 columns): each camera plate
 * also keeps the phone's place (latitude, longitude, accuracy, fix time, street address; {@link Where}) and every
 * record can hold the user's own note. Both are in the CSV, the export page and the search.
 */
final class PlateStore extends SQLiteOpenHelper {
    static final String[] COLS_1_1 = {"No", "Date", "Time", "Plate number (Bangla)", "Plate number (English)", "Status",
            "Source", "File name", "Plate image", "Original image", "Plate box in original (x1 y1 x2 y2)",
            "Night mode", "Edited by user", "Engine reading", "Engine", "Blurry", "Verified check"};
    /** Street Eye 1.2: the place and the note, after the 1.1 columns (so old column numbers stay the same) */
    static final String[] COLS_PLACE_NOTE = {"Latitude", "Longitude", "Location accuracy (m)", "Location time",
            "Location address", "Google Maps link", "Note", "Note time"};
    static final String[] COLS = BuildConfig.LOCATION_NOTES ? join(COLS_1_1, COLS_PLACE_NOTE) : COLS_1_1;

    static String[] join(String[] a, String[] b) {
        String[] out = java.util.Arrays.copyOf(a, a.length + b.length);
        System.arraycopy(b, 0, out, a.length, b.length);
        return out;
    }
    static final String ENGINE = "BanglaLPR V5";

    static final class Row {
        long id, ts;
        String text, english, status, source, fileName, crop, original, modelText;
        boolean valid, night, edited, blurry;      // blurry: Live camera saved it from a blurry frame (9 Dec 2026)
        int checks;                                // Live camera: Verified check 1, 2 or 3 of this plate (10 Dec 2026), 0 = none
        float conf, detConf, x1, y1, x2, y2;
        // Street Eye 1.2 (16 Dec 2026): the phone's place when the camera saved it (null = none), and the user's note
        Double lat, lon;
        float acc = -1;                            // metres, -1 = unknown
        long locTs;                                // the location fix's own time
        String address, note;
        long noteTs;

        boolean hasPlace() { return lat != null && lon != null; }
    }

    private static PlateStore instance;
    static synchronized PlateStore get(Context c) {
        if (instance == null) instance = new PlateStore(c.getApplicationContext());
        return instance;
    }

    final File folder, csv;
    private volatile int changes;          // bumped on every write: screens reload when it moved
    private final Context app;

    private PlateStore(Context c) {
        super(c, "streeteye.db", null, SyncColumns.VERSION);   // 2 (9 Dec 2026): blurry; 3 (10 Dec): checks; 4 (16 Dec): place + note; 5 (1.3): SyncColumns
        app = c;
        // app-private storage (10 Dec 2026): other apps cannot read the plates, even on Android 9-10 with a storage
        // permission. Records from the first builds (external files folder) are moved in once.
        folder = new File(c.getFilesDir(), "StreetEye");
        File ext = c.getExternalFilesDir(null);
        File old = ext == null ? null : new File(ext, "StreetEye");
        if (old != null && new File(old, "plates.csv").exists() && !new File(folder, "plates.csv").exists()) moveTree(old, folder);
        new File(folder, "plate_images").mkdirs();
        new File(folder, "original_images").mkdirs();
        csv = new File(folder, "plates.csv");
        if (!csv.exists() || !header().equals(firstLine(csv))) rewriteCsv();      // new file, or an older column list
    }

    int changes() { return changes; }

    /** copy a folder tree, then delete the source (they are on different storage, so renameTo cannot be used) */
    static void moveTree(File from, File to) {
        try {
            copyTree(from, to);
            deleteTree(from);
        } catch (Exception e) { android.util.Log.w("StreetEye", "move records"); }
    }

    private static void copyTree(File from, File to) throws java.io.IOException {
        if (from.isDirectory()) {
            to.mkdirs();
            File[] fs = from.listFiles();
            if (fs != null) for (File f : fs) copyTree(f, new File(to, f.getName()));
        } else {
            try (InputStream in = new FileInputStream(from); OutputStream o = new FileOutputStream(to)) { copy(in, o); }
        }
    }

    @Override public void onCreate(SQLiteDatabase db) {
        db.execSQL("CREATE TABLE plates (id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, text TEXT, norm TEXT, english TEXT, " +
                "status TEXT, valid INTEGER, conf REAL, det_conf REAL, source TEXT, file_name TEXT, crop TEXT, original TEXT, " +
                "x1 REAL, y1 REAL, x2 REAL, y2 REAL, night INTEGER DEFAULT 0, edited INTEGER DEFAULT 0, model_text TEXT, blurry INTEGER DEFAULT 0, checks INTEGER DEFAULT 0, " +
                "lat REAL, lon REAL, loc_acc REAL, loc_ts INTEGER, address TEXT, note TEXT, note_ts INTEGER)");
        db.execSQL("CREATE INDEX plates_norm ON plates(norm)");
        SyncColumns.create(db, app);                  // 1.3: version 5 columns (ALTER TABLE; Street Eye only)
    }

    @Override public void onUpgrade(SQLiteDatabase db, int o, int n) {
        if (o < 2) db.execSQL("ALTER TABLE plates ADD COLUMN blurry INTEGER DEFAULT 0");
        if (o < 3) db.execSQL("ALTER TABLE plates ADD COLUMN checks INTEGER DEFAULT 0");
        if (o < 4) {                                  // Street Eye 1.2: older records keep no place and no note
            for (String c : new String[]{"lat REAL", "lon REAL", "loc_acc REAL", "loc_ts INTEGER", "address TEXT", "note TEXT", "note_ts INTEGER"})
                db.execSQL("ALTER TABLE plates ADD COLUMN " + c);
        }
        SyncColumns.upgrade(db, o, app);              // 1.3: version 5 columns (ALTER TABLE; Street Eye only)
    }

    static String firstLine(File f) {
        try (java.io.BufferedReader r = new java.io.BufferedReader(new java.io.InputStreamReader(new java.io.FileInputStream(f), StandardCharsets.UTF_8))) {
            String l = r.readLine();
            return l == null ? "" : l + "\r\n";
        } catch (Exception e) { return ""; }
    }

    static String slug(String en) {
        String s = (en == null ? "" : en).replaceAll("[^A-Za-z0-9]+", "-").replaceAll("^-+|-+$", "").toUpperCase(Locale.US);
        if (s.isEmpty()) s = "UNREADABLE";
        return s.length() > 40 ? s.substring(0, 40) : s;
    }

    static String day(long ts) { return new SimpleDateFormat("yyyy-MM-dd", Locale.US).format(new Date(ts)); }

    File file(String rel) { return rel == null ? null : new File(folder, rel); }

    // ------------------------------------------------------------------------------------------ writes
    /** the original picture, saved once for all plates of one photo / frame; returns its path relative to the folder */
    synchronized String saveOriginal(Bitmap bm, long ts) {
        if (bm == null) return null;
        String rel = "original_images/" + day(ts) + "/" + new SimpleDateFormat("HHmmss_SSS", Locale.US).format(new Date(ts)) + ".jpg";
        File f = file(rel);
        f.getParentFile().mkdirs();
        try (FileOutputStream o = new FileOutputStream(f)) {
            bm.compress(Bitmap.CompressFormat.JPEG, 90, o);
            return rel;
        } catch (Exception e) { return null; }
    }

    synchronized Row add(Pipeline.Plate p, Bitmap crop, String original, String source, String fileName, boolean night, long ts) {
        return add(p, crop, original, source, fileName, night, ts, false, 0, null);
    }

    /** Street Eye 1.2: a camera plate with the phone's place (fix null = no place) */
    synchronized Row add(Pipeline.Plate p, Bitmap crop, String original, String source, String fileName, boolean night, long ts, Where.Fix fix) {
        return add(p, crop, original, source, fileName, night, ts, false, 0, fix);
    }

    /** a plate could not be saved (database full or not writable): the screens show se_save_failed */
    static final class SaveFailed extends RuntimeException {
        SaveFailed(Throwable cause) { super("could not save", cause); }
    }

    /** blurry: Live camera saved this plate from a blurry frame; checks: its Verified check number in Live (0 = none) */
    synchronized Row add(Pipeline.Plate p, Bitmap crop, String original, String source, String fileName, boolean night, long ts,
                         boolean blurry, int checks, Where.Fix fix) {
        try { return addRow(p, crop, original, source, fileName, night, ts, blurry, checks, fix); }
        catch (android.database.SQLException e) { throw new SaveFailed(e); }
    }

    /** the place columns of one fix (null = no place); the address is looked up later ({@link Where#addressLater}) */
    private static void putPlace(ContentValues v, Where.Fix fix) {
        if (fix == null) { for (String k : new String[]{"lat", "lon", "loc_acc", "loc_ts", "address"}) v.putNull(k); return; }
        v.put("lat", fix.lat); v.put("lon", fix.lon); v.put("loc_acc", fix.acc); v.put("loc_ts", fix.time); v.putNull("address");
    }

    private static void setPlace(Row r, Where.Fix fix) {
        if (fix == null) return;
        r.lat = fix.lat; r.lon = fix.lon; r.acc = fix.acc; r.locTs = fix.time;
    }

    private void lookUpAddress(long id, Where.Fix fix) {
        if (BuildConfig.LOCATION_NOTES && fix != null) Where.get(app).addressLater(id, fix.lat, fix.lon, null);
    }

    private Row addRow(Pipeline.Plate p, Bitmap crop, String original, String source, String fileName, boolean night, long ts,
                       boolean blurry, int checks, Where.Fix fix) {
        String norm = Vocab.normText(p.text);
        ContentValues v = new ContentValues();
        v.put("ts", ts); v.put("text", p.text); v.put("norm", norm); v.put("english", p.english); v.put("status", p.status);
        v.put("valid", p.valid ? 1 : 0); v.put("conf", p.conf); v.put("det_conf", p.detConf); v.put("source", source);
        v.put("file_name", fileName); v.put("original", original); v.put("night", night ? 1 : 0);
        v.put("x1", p.x1); v.put("y1", p.y1); v.put("x2", p.x2); v.put("y2", p.y2); v.put("blurry", blurry ? 1 : 0);
        v.put("checks", checks);
        if (BuildConfig.LOCATION_NOTES) putPlace(v, fix);
        SyncColumns.onInsert(v, app, ts);              // 1.3: uuid, captured_at, device_id, sync_status
        SQLiteDatabase db = getWritableDatabase();
        long id = db.insertOrThrow("plates", null, v);
        String rel = null;
        if (crop != null) {
            rel = "plate_images/" + day(ts) + "/" + String.format(Locale.US, "%06d", id) + "_" + slug(p.english) + ".jpg";
            File f = file(rel);
            f.getParentFile().mkdirs();
            try (FileOutputStream o = new FileOutputStream(f)) {
                crop.compress(Bitmap.CompressFormat.JPEG, 95, o);
                ContentValues u = new ContentValues();
                u.put("crop", rel);
                db.update("plates", u, "id = ?", new String[]{String.valueOf(id)});
            } catch (Exception e) { rel = null; }
        }
        Row r = new Row();
        r.id = id; r.ts = ts; r.text = p.text; r.english = p.english; r.status = p.status; r.valid = p.valid; r.conf = p.conf;
        r.detConf = p.detConf; r.source = source; r.fileName = fileName; r.crop = rel; r.original = original; r.night = night;
        r.x1 = p.x1; r.y1 = p.y1; r.x2 = p.x2; r.y2 = p.y2; r.blurry = blurry; r.checks = checks;
        if (BuildConfig.LOCATION_NOTES) setPlace(r, fix);
        try (OutputStream o = new FileOutputStream(csv, true)) { o.write(csvLine(r, rel, original).getBytes(StandardCharsets.UTF_8)); }
        catch (Exception ignored) { }
        changes++;
        lookUpAddress(id, fix);
        return r;
    }

    /** the user typed the right number: the row keeps the engine's first reading (Engine reading column) */
    synchronized Row edit(long id, String text) {
        Row r = get(id);
        if (r == null) return null;
        ContentValues v = new ContentValues();
        v.put("text", text); v.put("norm", Vocab.normText(text)); v.put("english", Vocab.toEnglish(text));
        v.put("valid", Vocab.isValidPlate(text) ? 1 : 0); v.put("edited", 1);
        v.put("model_text", r.edited ? r.modelText : r.text);
        getWritableDatabase().update("plates", v, "id = ?", new String[]{String.valueOf(id)});
        rewriteCsv();
        changes++;
        return get(id);
    }

    /** Street Eye Live camera (11 Dec 2026, {@link LiveBest}): a better reading of the same plate within 45 s (20 s until 1.3) takes
     *  the record's place: the same row and No, the new reading, time and pictures. The old plate picture, and the old
     *  original picture when no other plate uses it, are deleted, and the CSV is written again, so it and the export
     *  hold only the final record. A record the user edited or deleted in the meantime is left alone (null). */
    synchronized Row replace(long id, Pipeline.Plate p, Bitmap crop, String original, boolean night, long ts,
                             boolean blurry, int checks) {
        return replace(id, p, crop, original, night, ts, blurry, checks, null);
    }

    /** Street Eye 1.2: the better reading also brings its own place (the user's note stays with the record) */
    synchronized Row replace(long id, Pipeline.Plate p, Bitmap crop, String original, boolean night, long ts,
                             boolean blurry, int checks, Where.Fix fix) {
        try {
            Row old = get(id);
            if (old == null || old.edited) return null;
            ContentValues v = new ContentValues();
            v.put("ts", ts); v.put("text", p.text); v.put("norm", Vocab.normText(p.text)); v.put("english", p.english);
            v.put("status", p.status); v.put("valid", p.valid ? 1 : 0); v.put("conf", p.conf); v.put("det_conf", p.detConf);
            v.put("original", original); v.put("night", night ? 1 : 0);
            v.put("x1", p.x1); v.put("y1", p.y1); v.put("x2", p.x2); v.put("y2", p.y2);
            v.put("blurry", blurry ? 1 : 0); v.put("checks", checks);
            if (BuildConfig.LOCATION_NOTES && fix != null) putPlace(v, fix);       // no new fix: the record keeps its place
            SyncColumns.onReplace(v, ts);                                           // 1.3: same uuid, new captured_at
            String rel = null;
            if (crop != null) {
                rel = "plate_images/" + day(ts) + "/" + String.format(Locale.US, "%06d", id) + "_" + slug(p.english) + ".jpg";
                File f = file(rel);
                f.getParentFile().mkdirs();
                try (FileOutputStream o = new FileOutputStream(f)) { crop.compress(Bitmap.CompressFormat.JPEG, 95, o); }
                catch (Exception e) { rel = null; }
            }
            v.put("crop", rel);
            getWritableDatabase().update("plates", v, "id = ?", new String[]{String.valueOf(id)});
            if (old.crop != null && !old.crop.equals(rel)) file(old.crop).delete();
            if (old.original != null && !old.original.equals(original)
                    && count("original = " + android.database.DatabaseUtils.sqlEscapeString(old.original)) == 0)
                file(old.original).delete();
            rewriteCsv();
            changes++;
            lookUpAddress(id, fix);
            return get(id);
        } catch (android.database.SQLException e) { throw new SaveFailed(e); }
    }

    /** Street Eye 1.2: the street address found for a record's place (database only; the CSV is written by the caller
     *  after a batch, {@link Where#addressLater}) */
    synchronized void setAddress(long id, String address) {
        ContentValues v = new ContentValues();
        v.put("address", address);
        getWritableDatabase().update("plates", v, "id = ? AND lat IS NOT NULL", new String[]{String.valueOf(id)});
        changes++;
    }

    /** Street Eye 1.2: the user's note on a record (empty = no note); the CSV is written again */
    static final int NOTE_MAX = 1000;

    synchronized Row setNote(long id, String note) {
        String n = note == null ? "" : note.trim();
        if (n.length() > NOTE_MAX) n = n.substring(0, NOTE_MAX);
        ContentValues v = new ContentValues();
        if (n.isEmpty()) { v.putNull("note"); v.putNull("note_ts"); }
        else { v.put("note", n); v.put("note_ts", System.currentTimeMillis()); }
        try { getWritableDatabase().update("plates", v, "id = ?", new String[]{String.valueOf(id)}); }
        catch (android.database.SQLException e) { throw new SaveFailed(e); }
        rewriteCsv();
        changes++;
        return get(id);
    }

    synchronized void delete(long id) {
        Row r = get(id);
        if (r == null) return;
        getWritableDatabase().delete("plates", "id = ?", new String[]{String.valueOf(id)});
        if (r.crop != null) file(r.crop).delete();
        if (r.original != null && count("original = " + android.database.DatabaseUtils.sqlEscapeString(r.original)) == 0)
            file(r.original).delete();                // the original is shared by the plates of one photo
        rewriteCsv();
        changes++;
    }

    synchronized void clear() {
        getWritableDatabase().delete("plates", null, null);
        deleteTree(new File(folder, "plate_images"));
        deleteTree(new File(folder, "original_images"));
        new File(folder, "plate_images").mkdirs();
        new File(folder, "original_images").mkdirs();
        rewriteCsv();
        changes++;
    }

    static void deleteTree(File f) {
        File[] fs = f.listFiles();
        if (fs != null) for (File x : fs) deleteTree(x);
        f.delete();
    }

    // ------------------------------------------------------------------------------------------ reads
    Row get(long id) {
        List<Row> rs = query(null, 1, "id = " + id);
        return rs.isEmpty() ? null : rs.get(0);
    }

    List<Row> list(String q, int limit) { return query(q, limit, null); }

    List<Row> query(String q, int limit, String extra) {
        List<Row> out = new ArrayList<>();
        StringBuilder sql = new StringBuilder("SELECT id, ts, text, english, status, valid, conf, det_conf, source, file_name, crop, original, " +
                "x1, y1, x2, y2, night, edited, model_text, blurry, checks, lat, lon, loc_acc, loc_ts, address, note, note_ts FROM plates WHERE 1=1");
        List<String> args = new ArrayList<>();
        if (q != null && !q.trim().isEmpty()) {
            // Street Eye 1.2: a search also finds words in the user's notes and in the street address
            sql.append(BuildConfig.LOCATION_NOTES ? " AND (norm LIKE ? OR english LIKE ? OR note LIKE ? OR address LIKE ?)" : " AND (norm LIKE ? OR english LIKE ?)");
            args.add("%" + Vocab.normText(q.trim()) + "%");
            args.add("%" + q.trim() + "%");
            if (BuildConfig.LOCATION_NOTES) { args.add("%" + q.trim() + "%"); args.add("%" + q.trim() + "%"); }
        }
        if (extra != null) sql.append(" AND ").append(extra);
        sql.append(" ORDER BY id DESC");
        if (limit > 0) sql.append(" LIMIT ").append(limit);
        try (Cursor c = getReadableDatabase().rawQuery(sql.toString(), args.toArray(new String[0]))) {
            while (c.moveToNext()) {
                Row r = new Row();
                r.id = c.getLong(0); r.ts = c.getLong(1); r.text = c.getString(2); r.english = c.getString(3);
                r.status = c.getString(4); r.valid = c.getInt(5) == 1; r.conf = c.getFloat(6); r.detConf = c.getFloat(7);
                r.source = c.getString(8); r.fileName = c.getString(9); r.crop = c.getString(10); r.original = c.getString(11);
                r.x1 = c.getFloat(12); r.y1 = c.getFloat(13); r.x2 = c.getFloat(14); r.y2 = c.getFloat(15);
                r.night = c.getInt(16) == 1; r.edited = c.getInt(17) == 1; r.modelText = c.getString(18); r.blurry = c.getInt(19) == 1;
                r.checks = c.getInt(20);
                if (!c.isNull(21) && !c.isNull(22)) {
                    r.lat = c.getDouble(21); r.lon = c.getDouble(22);
                    r.acc = c.isNull(23) ? -1f : c.getFloat(23); r.locTs = c.isNull(24) ? 0 : c.getLong(24);
                    r.address = c.getString(25);
                }
                r.note = c.getString(26); r.noteTs = c.isNull(27) ? 0 : c.getLong(27);
                out.add(r);
            }
        }
        return out;
    }

    int count(String where) {
        try (Cursor c = getReadableDatabase().rawQuery("SELECT COUNT(*) FROM plates" + (where == null ? "" : " WHERE " + where), null)) {
            c.moveToFirst();
            return c.getInt(0);
        }
    }

    int countToday() {
        java.util.Calendar k = java.util.Calendar.getInstance();
        k.set(java.util.Calendar.HOUR_OF_DAY, 0); k.set(java.util.Calendar.MINUTE, 0);
        k.set(java.util.Calendar.SECOND, 0); k.set(java.util.Calendar.MILLISECOND, 0);
        return count("ts >= " + k.getTimeInMillis());
    }

    // ------------------------------------------------------------------------------------------ CSV
    static String statusWord(String s) {
        if ("verified".equals(s)) return "Verified (readers agree)";
        if ("likely".equals(s)) return "Likely (check if important)";
        if ("review".equals(s)) return "Check manually";
        return s == null ? "" : s;
    }

    static String sourceWord(String s) {
        if ("live".equals(s)) return "Live camera";
        if ("photo".equals(s)) return "Camera photo";
        if ("auto".equals(s)) return "Auto photo";
        if ("gallery".equals(s)) return "Gallery photo";
        if ("video".equals(s)) return "Gallery video";
        if ("shared".equals(s)) return "Shared to the app";
        return s == null ? "" : s;
    }

    static String q(String s) {
        if (s == null) return "";
        // CSV formula injection: Excel / Sheets must not run a cell (a file name, an edited plate) as a formula
        if (!s.isEmpty() && "=+-@\t\r".indexOf(s.charAt(0)) >= 0) s = "'" + s;
        return (s.contains(",") || s.contains("\"") || s.contains("\n") || s.contains("\r")) ? "\"" + s.replace("\"", "\"\"") + "\"" : s;
    }

    /** one CSV line; cropRel / origRel are the picture paths relative to the CSV (records folder or export zip) */
    static String csvLine(Row r, String cropRel, String origRel) {
        Date d = new Date(r.ts);
        String[] v = {String.valueOf(r.id), new SimpleDateFormat("yyyy-MM-dd", Locale.US).format(d),
                new SimpleDateFormat("HH:mm:ss", Locale.US).format(d), r.text, r.english, statusWord(r.status),
                sourceWord(r.source), r.fileName, cropRel == null ? "" : cropRel, origRel == null ? "" : origRel,
                r.x2 > r.x1 ? String.format(Locale.US, "%.0f %.0f %.0f %.0f", r.x1, r.y1, r.x2, r.y2) : "",
                r.night ? "on" : "off", r.edited ? "yes" : "", r.edited && r.modelText != null ? r.modelText : "", ENGINE, r.blurry ? "yes" : "",
                r.checks > 0 ? r.checks + " of " + LiveChecks.MAX : ""};
        if (BuildConfig.LOCATION_NOTES) v = join(v, placeNoteCells(r));
        StringBuilder b = new StringBuilder();
        for (int i = 0; i < v.length; i++) b.append(i == 0 ? "" : ",").append(q(v[i]));
        return b.append("\r\n").toString();
    }

    /** Street Eye 1.2: Latitude, Longitude, accuracy, location time, address, Google Maps link, note, note time */
    static String[] placeNoteCells(Row r) {
        SimpleDateFormat full = new SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US);
        boolean p = r.hasPlace();
        return new String[]{p ? String.format(Locale.US, "%.6f", r.lat) : "", p ? String.format(Locale.US, "%.6f", r.lon) : "",
                p && r.acc >= 0 ? String.format(Locale.US, "%.0f", r.acc) : "", p && r.locTs > 0 ? full.format(new Date(r.locTs)) : "",
                p && r.address != null ? r.address : "", p ? Where.mapsUrl(r.lat, r.lon) : "",
                r.note == null ? "" : r.note, r.note != null && r.noteTs > 0 ? full.format(new Date(r.noteTs)) : ""};
    }

    static String header() { return "﻿" + String.join(",", COLS) + "\r\n"; }     // BOM: Excel shows Bangla

    synchronized void rewriteCsv() {
        List<Row> rows = query(null, 0, null);
        StringBuilder b = new StringBuilder(header());
        for (int i = rows.size() - 1; i >= 0; i--) b.append(csvLine(rows.get(i), rows.get(i).crop, rows.get(i).original));
        File tmp = new File(folder, "plates.csv.tmp");
        try (OutputStream o = new FileOutputStream(tmp)) { o.write(b.toString().getBytes(StandardCharsets.UTF_8)); }
        catch (Exception e) { return; }
        if (!tmp.renameTo(csv)) { csv.delete(); tmp.renameTo(csv); }
    }

    // ------------------------------------------------------------------------------------------ export
    static final class Export { File zip; String publicPath; int plates, plateImages, originals; }

    /** zip of plates.csv + results.html + plate_images/ + original_images/ (paths in the CSV and the page point inside the zip); the zip is made in
     *  the cache (for the share sheet) and copied to Download/StreetEye on Android 10+ */
    Export export(Context ctx, String q) throws Exception {
        List<Row> rows = list(q, 0);
        String name = publicDir(ctx) + "_export_" + new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        File dir = new File(ctx.getCacheDir(), "share");
        dir.mkdirs();
        File zip = new File(dir, name + ".zip");
        Export ex = new Export();
        ex.zip = zip; ex.plates = rows.size();
        StringBuilder csvB = new StringBuilder(header());
        List<Row> order = new ArrayList<>();
        List<String> crops = new ArrayList<>(), origs = new ArrayList<>();
        java.util.Set<String> origDone = new java.util.HashSet<>();
        try (ZipOutputStream z = new ZipOutputStream(new FileOutputStream(zip))) {
            for (int i = rows.size() - 1; i >= 0; i--) {
                Row r = rows.get(i);
                String crop = null, orig = null;
                if (r.crop != null && file(r.crop).exists()) {
                    crop = "plate_images/" + file(r.crop).getName();
                    putFile(z, name + "/" + crop, file(r.crop));
                    ex.plateImages++;
                }
                if (r.original != null && file(r.original).exists()) {
                    orig = "original_images/" + r.original.substring("original_images/".length()).replace('/', '_');
                    if (origDone.add(orig)) { putFile(z, name + "/" + orig, file(r.original)); ex.originals++; }
                }
                csvB.append(csvLine(r, crop, orig));
                order.add(r); crops.add(crop); origs.add(orig);
            }
            z.putNextEntry(new ZipEntry(name + "/plates.csv"));
            z.write(csvB.toString().getBytes(StandardCharsets.UTF_8));
            z.closeEntry();
            z.putNextEntry(new ZipEntry(name + "/results.html"));
            z.write(html(order, crops, origs, System.currentTimeMillis()).getBytes(StandardCharsets.UTF_8));
            z.closeEntry();
        }
        ex.publicPath = toDownloads(ctx, zip, "application/zip");
        return ex;
    }

    /** results.html in the export (10 Dec 2026): one table row a plate with No, Date, Time, the full picture, the plate
     *  picture and the plate text. The pictures are the zip's own files (relative paths), so it opens offline in any
     *  browser after unzipping; a tap on a picture opens it full size. Every text is HTML-escaped. */
    static String html(List<Row> rows, List<String> crops, List<String> origs, long madeAt) {
        SimpleDateFormat day = new SimpleDateFormat("yyyy-MM-dd", Locale.US), time = new SimpleDateFormat("HH:mm:ss", Locale.US);
        StringBuilder b = new StringBuilder();
        b.append("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n")
         .append("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n")
         .append("<title>Street Eye export</title>\n<style>\n")
         .append("body{margin:0;font-family:system-ui,-apple-system,'Segoe UI',Roboto,'Noto Sans Bengali',sans-serif;background:#F2F4F9;color:#0E1A33}\n")
         .append("header{background:linear-gradient(135deg,#0B1F3F,#1C4382);color:#fff;padding:18px 22px;border-bottom:3px solid #FFCC4D}\n")
         .append("header h1{margin:0;font-size:22px}header p{margin:4px 0 0;color:#D9E2F2;font-size:13px}\n")
         .append("main{padding:16px}table{border-collapse:collapse;width:100%;background:#fff;border-radius:12px;overflow:hidden;box-shadow:0 1px 4px #0B1F3F22}\n")
         .append("th{background:#12305E;color:#FFCC4D;text-align:left;padding:10px;font-size:13px;position:sticky;top:0}\n")
         .append("td{padding:10px;border-top:1px solid #DCE2ED;vertical-align:middle;font-size:14px}tr:nth-child(even) td{background:#F8FAFD}\n")
         .append("img.full{width:240px;max-width:40vw;border-radius:8px;display:block}img.lp{width:180px;max-width:30vw;border-radius:6px;display:block;border:1px solid #DCE2ED}\n")
         .append(".text{font-size:20px;font-weight:700}.en{color:#5A6A86;font-size:13px;margin-top:2px}.none{color:#5A6A86;font-size:12px}\n")
         .append(".kind{display:inline-block;margin-top:6px;padding:2px 9px;border-radius:99px;background:#EEF2F8;color:#12305E;font-size:12px;font-weight:600}\n")
         .append(".place a{color:#1C4382;font-weight:600}.note{white-space:pre-wrap;max-width:260px}\n")
         .append("footer{color:#5A6A86;font-size:12px;text-align:center;padding:14px}\n</style>\n</head>\n<body>\n<header>\n<h1>Street Eye: saved plates</h1>\n<p>")
         .append(rows.size()).append(rows.size() == 1 ? " plate" : " plates").append(" &middot; exported ")
         .append(day.format(new Date(madeAt))).append(' ').append(time.format(new Date(madeAt)))
         .append(" &middot; the same rows as plates.csv</p>\n</header>\n<main>\n<table>\n")
         .append("<thead><tr><th>No</th><th>Date</th><th>Time</th><th>Full image</th><th>LP image</th><th>LP text</th>")
         .append(BuildConfig.LOCATION_NOTES ? "<th>Location</th><th>Note</th>" : "").append("</tr></thead>\n<tbody>\n");
        for (int i = 0; i < rows.size(); i++) {
            Row r = rows.get(i);
            Date d = new Date(r.ts);
            b.append("<tr><td>").append(r.id).append("</td><td>").append(day.format(d)).append("</td><td>").append(time.format(d)).append("</td><td>");
            imgCell(b, origs.get(i), "full", "Full picture");
            b.append("</td><td>");
            imgCell(b, crops.get(i), "lp", "Plate picture");
            b.append("</td><td><div class=\"text\">").append(esc(r.text)).append("</div><div class=\"en\">").append(esc(r.english))
             .append("</div><div class=\"kind\">").append(esc(kindWord(r))).append("</div></td>");
            if (BuildConfig.LOCATION_NOTES) placeNoteCells(b, r);
            b.append("</tr>\n");
        }
        return b.append("</tbody>\n</table>\n</main>\n<footer>Street Eye &middot; Student research prototype (NSU CSE498R) &middot; ")
                .append("Readings can be wrong: check important plates by eye.</footer>\n</body>\n</html>\n").toString();
    }

    /** Street Eye 1.2, export page: the place (address, coordinates as a Google Maps link, accuracy) and the note.
     *  The link is the only web address on the page; it opens only when the reader taps it. */
    static void placeNoteCells(StringBuilder b, Row r) {
        b.append("<td class=\"place\">");
        if (!r.hasPlace()) b.append("<span class=\"none\">no location</span>");
        else {
            if (r.address != null) b.append(esc(r.address)).append("<br>");
            b.append("<a href=\"").append(esc(Where.mapsUrl(r.lat, r.lon))).append("\" target=\"_blank\" rel=\"noopener\">")
             .append(esc(Where.coords(r.lat, r.lon))).append("</a>");
            if (r.acc >= 0) b.append("<div class=\"en\">").append(esc(String.format(Locale.US, "about %.0f m", r.acc))).append("</div>");
        }
        b.append("</td><td>");
        if (r.note == null) b.append("<span class=\"none\">&ndash;</span>");
        else b.append("<div class=\"note\">").append(esc(r.note)).append("</div>");
        b.append("</td>");
    }

    /** the reading's kind in English: status, Live Verified check, blurry (export page) */
    static String kindWord(Row r) {
        String s = "verified".equals(r.status) ? "Verified" : "likely".equals(r.status) ? "Likely" : "review".equals(r.status) ? "Check manually"
                : r.status == null ? "" : r.status;
        if (r.checks > 0) s += " · check " + r.checks + " of " + LiveChecks.MAX;
        if (r.blurry) s += " · blurry";
        return s;
    }

    private static void imgCell(StringBuilder b, String path, String cls, String alt) {
        if (path == null) { b.append("<span class=\"none\">no picture</span>"); return; }
        String p = esc(path);
        b.append("<a href=\"").append(p).append("\" target=\"_blank\"><img class=\"").append(cls).append("\" src=\"").append(p)
         .append("\" alt=\"").append(alt).append("\" loading=\"lazy\"></a>");
    }

    /** HTML text and attribute escape */
    static String esc(String s) {
        if (s == null) return "";
        StringBuilder b = new StringBuilder(s.length());
        for (char ch : s.toCharArray()) {
            switch (ch) {
                case '&': b.append("&amp;"); break;
                case '<': b.append("&lt;"); break;
                case '>': b.append("&gt;"); break;
                case '"': b.append("&quot;"); break;
                case '\'': b.append("&#39;"); break;
                default: b.append(ch);
            }
        }
        return b.toString();
    }

    static void putFile(ZipOutputStream z, String entry, File f) throws java.io.IOException {
        z.putNextEntry(new ZipEntry(entry));
        try (InputStream in = new FileInputStream(f)) { copy(in, z); }
        z.closeEntry();
    }

    static void copy(InputStream in, OutputStream o) throws java.io.IOException {
        byte[] buf = new byte[1 << 16];
        int n;
        while ((n = in.read(buf)) > 0) o.write(buf, 0, n);
    }

    /** Android 9 and older (no shared Download / Pictures without a storage permission): a copy the user asked for,
     *  in Android/data/<app>/files/<sub>, which file managers and a USB cable can reach. The records themselves stay
     *  in app-private storage. */
    static File toAppFolder(Context ctx, File f, String sub) throws java.io.IOException {
        File ext = ctx.getExternalFilesDir(null);
        File dir = new File(ext != null ? ext : get(ctx).folder, sub);
        dir.mkdirs();
        File dst = new File(dir, f.getName());
        try (InputStream in = new FileInputStream(f); OutputStream out = new FileOutputStream(dst)) { copy(in, out); }
        return dst;
    }

    /** the public folder name: StreetEye, or StreetEyeAuto for the Street Eye Auto app (its own package), so the
     *  exports and cards of the two apps stay apart */
    static String publicDir(Context ctx) { return ctx.getPackageName().endsWith(".auto") ? "StreetEyeAuto" : "StreetEye"; }

    /** a copy in the phone's public Download/StreetEye folder (Files app); null on Android 9 or older */
    static String toDownloads(Context ctx, File f, String mime) {
        if (Build.VERSION.SDK_INT < 29) return null;
        try {
            ContentValues v = new ContentValues();
            v.put(MediaStore.MediaColumns.DISPLAY_NAME, f.getName());
            v.put(MediaStore.MediaColumns.MIME_TYPE, mime);
            v.put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/" + publicDir(ctx));
            Uri u = ctx.getContentResolver().insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, v);
            if (u == null) return null;
            try (OutputStream o = ctx.getContentResolver().openOutputStream(u); InputStream in = new FileInputStream(f)) { copy(in, o); }
            return "Download/" + publicDir(ctx) + "/" + f.getName();
        } catch (Exception e) { return null; }
    }

    /** a picture in the phone's gallery, Pictures/StreetEye; null on Android 9 or older */
    static String toPictures(Context ctx, File f) {
        if (Build.VERSION.SDK_INT < 29) return null;
        try {
            ContentValues v = new ContentValues();
            v.put(MediaStore.MediaColumns.DISPLAY_NAME, f.getName());
            v.put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg");
            v.put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/" + publicDir(ctx));
            Uri u = ctx.getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, v);
            if (u == null) return null;
            try (OutputStream o = ctx.getContentResolver().openOutputStream(u); InputStream in = new FileInputStream(f)) { copy(in, o); }
            return "Pictures/" + publicDir(ctx) + "/" + f.getName();
        } catch (Exception e) { return null; }
    }
}
