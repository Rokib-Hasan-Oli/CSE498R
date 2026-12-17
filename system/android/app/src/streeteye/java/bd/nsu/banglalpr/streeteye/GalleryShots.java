package bd.nsu.banglalpr.streeteye;

import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.ContentResolver;
import android.content.ContentUris;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.ImageFormat;
import android.media.ExifInterface;
import android.media.MediaScannerConnection;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Size;

import androidx.camera.core.ImageCapture;
import androidx.camera.core.ImageProxy;
import androidx.core.content.ContextCompat;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/**
 * Street Eye 1.5 (17 Dec 2026, user): the camera's plain photos in the phone gallery, Pictures/Street Eye (taken with
 * the small button by the shutter, not read), and the newest photo or video Street Eye saved there (videos:
 * Movies/Street Eye, {@link VideoRec}) for the gallery button, which shows it like a phone camera and opens it.
 * Android 10 and newer: MediaStore, no permission (an app may read what it saved itself). Android 9 and older: a file
 * plus the media scanner, with the storage permission (WRITE_EXTERNAL_STORAGE, maxSdkVersion 28; it also lets the app
 * read the gallery). Image cards stay in Pictures/StreetEye as before. A Photo-tab picture in which no plate is found
 * goes there too ({@link ResultScreen}), as the camera's own full-size JPEG. Street Eye writes no location, plate or
 * note into these photos (they keep only the camera's usual photo details).
 */
final class GalleryShots {
    static final String FOLDER = "Street Eye";

    private GalleryShots() {}

    /** one photo or video in the gallery: its content:// uri, video or photo, when it was added (s) */
    static final class Item {
        final Uri uri; final boolean video; final long added;
        Item(Uri uri, boolean video, long added) { this.uri = uri; this.video = video; this.added = added; }
    }

    /** where ImageCapture writes a photo; file = its path, to hand to the media scanner (Android 9 and older), else null */
    static final class Target {
        final ImageCapture.OutputFileOptions options; final String file;
        Target(ImageCapture.OutputFileOptions options, String file) { this.options = options; this.file = file; }
    }

    /** the permissions still missing to save a photo: storage on Android 9 and older, none on 10 and newer */
    static String[] missing(Context c) {
        return canSave(c) ? new String[0] : new String[]{android.Manifest.permission.WRITE_EXTERNAL_STORAGE};
    }

    static boolean canSave(Context c) {
        return Build.VERSION.SDK_INT >= 29 || ContextCompat.checkSelfPermission(c,
                android.Manifest.permission.WRITE_EXTERNAL_STORAGE) == PackageManager.PERMISSION_GRANTED;
    }

    static String fileName(long now) { return "StreetEye_" + new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date(now)); }

    /** the public Pictures/Street Eye folder (Android 9 and older) */
    @SuppressWarnings("deprecation")
    private static File oldFolder() throws IOException {
        File dir = new File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), FOLDER);
        if (!dir.isDirectory() && !dir.mkdirs()) throw new IOException("cannot make " + Environment.DIRECTORY_PICTURES + "/" + FOLDER);
        return dir;
    }

    private static ContentValues photoValues(long now) {
        ContentValues v = new ContentValues();
        v.put(MediaStore.MediaColumns.DISPLAY_NAME, fileName(now) + ".jpg");
        v.put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg");
        v.put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/" + FOLDER);
        return v;
    }

    static Target photoTarget(Context c) throws IOException {
        long now = System.currentTimeMillis();
        if (Build.VERSION.SDK_INT >= 29) {
            return new Target(new ImageCapture.OutputFileOptions.Builder(c.getContentResolver(),
                    MediaStore.Images.Media.EXTERNAL_CONTENT_URI, photoValues(now)).build(), null);
        }
        File f = uniqueFile(oldFolder(), now);
        return new Target(new ImageCapture.OutputFileOptions.Builder(f).build(), f.getAbsolutePath());
    }

    /** Android 9 and older: StreetEye_<time>.jpg, or _2, _3, ... when a photo of the same second is already there */
    private static File uniqueFile(File dir, long now) {
        String base = fileName(now);
        File f = new File(dir, base + ".jpg");
        for (int n = 2; f.exists(); n++) f = new File(dir, base + "_" + n + ".jpg");
        return f;
    }

    /** writes the JPEG of one photo */
    private interface Jpeg { void to(OutputStream o) throws IOException; }

    /** one new photo in Pictures/Street Eye. Android 10 and newer: a MediaStore entry, hidden until written (null is
     *  returned); older: a file, whose path is returned for the media scanner. A half-written photo is removed. */
    private static String write(Context c, Jpeg jpeg) throws IOException {
        long now = System.currentTimeMillis();
        if (Build.VERSION.SDK_INT >= 29) {
            ContentResolver cr = c.getContentResolver();
            ContentValues v = photoValues(now);
            v.put(MediaStore.MediaColumns.IS_PENDING, 1);
            Uri u = cr.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, v);
            if (u == null) throw new IOException("no gallery entry");
            try (OutputStream o = cr.openOutputStream(u)) {
                if (o == null) throw new IOException("no gallery file");
                jpeg.to(o);
            } catch (IOException | RuntimeException e) {
                cr.delete(u, null, null);
                throw e;
            }
            v.clear();
            v.put(MediaStore.MediaColumns.IS_PENDING, 0);
            cr.update(u, v, null, null);
            return null;
        }
        File f = uniqueFile(oldFolder(), now);
        try (OutputStream o = new FileOutputStream(f)) {
            jpeg.to(o);
        } catch (IOException | RuntimeException e) {
            //noinspection ResultOfMethodCallIgnored
            f.delete();
            throw e;
        }
        return f.getAbsolutePath();
    }

    /** a Live frame as the photo (a camera that gives no photo stream next to Live), saved the same way; then done runs */
    static void saveJpeg(Context c, Bitmap bm, Runnable done) throws IOException {
        String path = write(c, o -> { if (!bm.compress(Bitmap.CompressFormat.JPEG, 92, o)) throw new IOException("JPEG"); });
        if (path == null) done.run(); else scan(c, path, done);
    }

    /** the camera's own JPEG of a taken photo (full size), or null when the camera gave another kind of picture */
    static byte[] jpegBytes(ImageProxy img) {
        if (img.getFormat() != ImageFormat.JPEG) return null;
        ByteBuffer b = img.getPlanes()[0].getBuffer();
        b.rewind();
        byte[] out = new byte[b.remaining()];
        b.get(out);
        b.rewind();
        return out;
    }

    /** a Photo-tab picture with no plate (1.5): the camera's own JPEG, full size, into Pictures/Street Eye. Its EXIF
     *  orientation tag is set to turn (CameraX's rotation degrees) so the gallery shows it upright; the pixels stay as
     *  the camera gave them. Worker thread; on Android 9 and older it waits (at most 3 s) until the gallery has it. */
    static void saveCameraJpeg(Context c, byte[] jpeg, int turn) throws IOException {
        File tmp = new File(c.getCacheDir(), "gallery_" + System.nanoTime() + ".jpg");
        try {
            try (OutputStream o = new FileOutputStream(tmp)) { o.write(jpeg); }
            ExifInterface ex = new ExifInterface(tmp.getAbsolutePath());
            String want = String.valueOf(Rot.exifOrientation(turn));
            if (!want.equals(ex.getAttribute(ExifInterface.TAG_ORIENTATION))) {
                ex.setAttribute(ExifInterface.TAG_ORIENTATION, want);
                ex.saveAttributes();
            }
            String path = write(c, o -> {
                try (InputStream in = new FileInputStream(tmp)) {
                    byte[] buf = new byte[64 * 1024];
                    for (int n; (n = in.read(buf)) > 0; ) o.write(buf, 0, n);
                }
            });
            if (path != null) {
                CountDownLatch seen = new CountDownLatch(1);
                scan(c, path, seen::countDown);
                try { seen.await(3, TimeUnit.SECONDS); }
                catch (InterruptedException e) { Thread.currentThread().interrupt(); }
            }
        } finally {
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
        }
    }

    /** Android 9 and older: add a written file to the gallery; done runs when the scanner has it (any thread) */
    static void scan(Context c, String path, Runnable done) {
        MediaScannerConnection.scanFile(c.getApplicationContext(), new String[]{path}, null, (p, uri) -> done.run());
    }

    /** the newest photo (Pictures/Street Eye) or video (Movies/Street Eye) that Street Eye saved; null = none, or none
     *  this app may read (Android 9 and older without the storage permission). Any thread, best on a worker. */
    static Item newest(Context c) {
        Item p = newestIn(c, MediaStore.Images.Media.EXTERNAL_CONTENT_URI, Environment.DIRECTORY_PICTURES, false);
        Item v = newestIn(c, MediaStore.Video.Media.EXTERNAL_CONTENT_URI, Environment.DIRECTORY_MOVIES, true);
        if (p == null) return v;
        if (v == null) return p;
        return v.added > p.added ? v : p;
    }

    @SuppressWarnings("deprecation")
    private static Item newestIn(Context c, Uri coll, String dir, boolean video) {
        String sel;
        String[] args;
        if (Build.VERSION.SDK_INT >= 29) { sel = MediaStore.MediaColumns.RELATIVE_PATH + "=?"; args = new String[]{dir + "/" + FOLDER + "/"}; }
        else { sel = MediaStore.MediaColumns.DATA + " LIKE ?"; args = new String[]{"%/" + dir + "/" + FOLDER + "/%"}; }
        try (Cursor cu = c.getContentResolver().query(coll, new String[]{MediaStore.MediaColumns._ID, MediaStore.MediaColumns.DATE_ADDED},
                sel, args, MediaStore.MediaColumns.DATE_ADDED + " DESC")) {
            if (cu == null || !cu.moveToFirst()) return null;
            return new Item(ContentUris.withAppendedId(coll, cu.getLong(0)), video, cu.getLong(1));
        } catch (RuntimeException e) {                     // e.g. no storage permission on Android 9 and older
            return null;
        }
    }

    /** a small picture of it (about px wide), or null */
    @SuppressWarnings("deprecation")
    static Bitmap thumb(Context c, Item it, int px) {
        try {
            if (Build.VERSION.SDK_INT >= 29) return c.getContentResolver().loadThumbnail(it.uri, new Size(px, px), null);
            long id = ContentUris.parseId(it.uri);
            return it.video ? MediaStore.Video.Thumbnails.getThumbnail(c.getContentResolver(), id, MediaStore.Video.Thumbnails.MINI_KIND, null)
                    : MediaStore.Images.Thumbnails.getThumbnail(c.getContentResolver(), id, MediaStore.Images.Thumbnails.MINI_KIND, null);
        } catch (Exception | OutOfMemoryError e) {
            return null;
        }
    }

    /** open it in the phone's own photo or video viewer; false = no app can */
    static boolean open(Activity a, Item it) {
        Intent i = new Intent(Intent.ACTION_VIEW).setDataAndType(it.uri, it.video ? "video/*" : "image/*")
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        try { a.startActivity(i); return true; }
        catch (ActivityNotFoundException | SecurityException e) { return false; }
    }
}
