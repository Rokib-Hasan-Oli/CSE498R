package bd.nsu.banglalpr.streeteye;

import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.ImageDecoder;
import android.graphics.Matrix;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.util.LruCache;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.core.content.FileProvider;

import java.io.File;
import java.io.InputStream;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;

import bd.nsu.banglalpr.R;

/** Small shared helpers: sizes, colours, pictures (always downscaled), share sheet, clipboard. */
final class Ui {
    private Ui() { }

    /** biggest side of a picture given to the engine: the same cap as the V5 app's photo mode */
    static final int MAX_PHOTO = 1600;

    static int dp(Context c, float v) { return Math.round(v * c.getResources().getDisplayMetrics().density); }

    static void toast(Context c, String s) { Toast.makeText(c.getApplicationContext(), s, Toast.LENGTH_SHORT).show(); }

    static int statusColor(Context c, String s) {
        return c.getColor("verified".equals(s) ? R.color.se_ok : "likely".equals(s) ? R.color.se_warn : R.color.se_bad);
    }

    static int statusSoft(Context c, String s) {
        return c.getColor("verified".equals(s) ? R.color.se_ok_soft : "likely".equals(s) ? R.color.se_warn_soft : R.color.se_bad_soft);
    }

    /** the plate status in the app's language (the CSV keeps PlateStore.statusWord, always English) */
    static String statusName(Context c, String s) {
        return c.getString("verified".equals(s) ? R.string.se_status_verified : "likely".equals(s) ? R.string.se_status_likely : R.string.se_status_review);
    }

    /** where a plate came from, in the app's language (the CSV keeps PlateStore.sourceWord, always English) */
    static String sourceName(Context c, String s) {
        if ("live".equals(s)) return c.getString(R.string.se_src_live);
        if ("photo".equals(s)) return c.getString(R.string.se_src_photo);
        if ("auto".equals(s)) return c.getString(R.string.se_src_auto);
        if ("gallery".equals(s)) return c.getString(R.string.se_src_gallery);
        if ("video".equals(s)) return c.getString(R.string.se_src_video);
        if ("shared".equals(s)) return c.getString(R.string.se_src_shared);
        return s == null ? "" : s;
    }

    /** a small rounded chip: status colour on its soft background */
    static void statusChip(TextView t, String status) {
        Context c = t.getContext();
        t.setText(statusName(c, status));
        t.setTextColor(statusColor(c, status));
        t.setBackground(round(c, statusSoft(c, status), 99));
    }

    static GradientDrawable round(Context c, int fill, float radiusDp) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(fill);
        g.setCornerRadius(dp(c, radiusDp));
        return g;
    }

    /** the app's language for dates and numbers on screen: Locale.US (English, the default) or bn-BD (Bangla digits and
     *  month names). Set by StreetEyeActivity.attachBaseContext. File names and the CSV always use Locale.US. */
    static volatile Locale loc = Locale.US;

    static boolean bangla() { return "bn".equals(loc.getLanguage()); }

    static String num(long n) { return String.format(loc, "%d", n); }

    /** a record's kind for the screens: status, Live Verified check n of 3, blurry */
    static String kind(Context c, PlateStore.Row r) {
        return statusName(c, r.status) + (r.checks > 0 ? " · " + c.getString(R.string.se_check, num(r.checks), num(LiveChecks.MAX)) : "")
                + (r.blurry ? " · " + c.getString(R.string.se_cam_blurry) : "");
    }

    static String date(long ts) { return new SimpleDateFormat("d MMM yyyy", loc).format(new Date(ts)); }
    static String time(long ts) { return new SimpleDateFormat("h:mm:ss a", loc).format(new Date(ts)); }
    static String dateTime(long ts) { return new SimpleDateFormat("d MMM yyyy, h:mm a", loc).format(new Date(ts)); }

    /** a gallery / shared picture, decoded straight to at most MAX_PHOTO px on the long side (low memory) */
    static Bitmap decode(Context c, Uri uri) throws Exception {
        Bitmap bm;
        if (Build.VERSION.SDK_INT >= 28) {
            bm = ImageDecoder.decodeBitmap(ImageDecoder.createSource(c.getContentResolver(), uri), (d, info, src) -> {
                d.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
                int big = Math.max(info.getSize().getWidth(), info.getSize().getHeight());
                if (big > MAX_PHOTO) {
                    float s = (float) MAX_PHOTO / big;
                    d.setTargetSize(Math.round(info.getSize().getWidth() * s), Math.round(info.getSize().getHeight() * s));
                }
            });
        } else {
            BitmapFactory.Options o = new BitmapFactory.Options();
            o.inJustDecodeBounds = true;
            try (InputStream in = c.getContentResolver().openInputStream(uri)) { BitmapFactory.decodeStream(in, null, o); }
            o.inSampleSize = 1;
            while (Math.max(o.outWidth, o.outHeight) / (o.inSampleSize * 2) >= MAX_PHOTO) o.inSampleSize *= 2;
            o.inJustDecodeBounds = false;
            try (InputStream in = c.getContentResolver().openInputStream(uri)) { bm = BitmapFactory.decodeStream(in, null, o); }
            if (bm == null) throw new IllegalArgumentException("not a picture");
            bm = rotateExif(c, uri, bm);
            bm = fit(bm, MAX_PHOTO);
        }
        return bm.getConfig() == Bitmap.Config.ARGB_8888 && bm.isMutable() ? bm : bm.copy(Bitmap.Config.ARGB_8888, true);
    }

    static Bitmap rotateExif(Context c, Uri uri, Bitmap bm) {
        try (InputStream in = c.getContentResolver().openInputStream(uri)) {
            android.media.ExifInterface e = new android.media.ExifInterface(in);
            int o = e.getAttributeInt(android.media.ExifInterface.TAG_ORIENTATION, 1);
            int deg = o == 6 ? 90 : o == 3 ? 180 : o == 8 ? 270 : 0;
            return rotate(bm, deg);
        } catch (Throwable t) { return bm; }
    }

    static Bitmap rotate(Bitmap bm, int deg) {
        if (deg == 0 || bm == null) return bm;
        Matrix m = new Matrix();
        m.postRotate(deg);
        return Bitmap.createBitmap(bm, 0, 0, bm.getWidth(), bm.getHeight(), m, true);
    }

    static Bitmap fit(Bitmap bm, int max) {
        int big = Math.max(bm.getWidth(), bm.getHeight());
        if (big <= max) return bm;
        return Bitmap.createScaledBitmap(bm, Math.round(bm.getWidth() * (float) max / big), Math.round(bm.getHeight() * (float) max / big), true);
    }

    // ------------------------------------------------------------------------------------------ saved pictures
    /** decoded saved pictures, keyed by path + size; about 1/10 of the app's memory */
    static final LruCache<String, Bitmap> CACHE = new LruCache<String, Bitmap>((int) Math.min(48L << 20, Runtime.getRuntime().maxMemory() / 10)) {
        @Override protected int sizeOf(String k, Bitmap b) { return b.getByteCount(); }
    };

    /** a saved picture, downscaled so its long side is about maxPx (never the full size for a list or preview) */
    static Bitmap load(File f, int maxPx) {
        if (f == null || !f.exists()) return null;
        String key = f.getAbsolutePath() + "@" + maxPx + "@" + f.lastModified();
        Bitmap b = CACHE.get(key);
        if (b != null) return b;
        BitmapFactory.Options o = new BitmapFactory.Options();
        o.inJustDecodeBounds = true;
        BitmapFactory.decodeFile(f.getAbsolutePath(), o);
        o.inSampleSize = 1;
        while (Math.max(o.outWidth, o.outHeight) / (o.inSampleSize * 2) >= maxPx) o.inSampleSize *= 2;
        o.inJustDecodeBounds = false;
        b = BitmapFactory.decodeFile(f.getAbsolutePath(), o);
        if (b != null) CACHE.put(key, b);
        return b;
    }

    /** load on the io thread, then set on the view if it still wants this file (list rows are reused) */
    static void loadInto(ImageView iv, File f, int maxPx) {
        String tag = f == null ? "" : f.getAbsolutePath();
        iv.setTag(R.id.se_image_tag, tag);
        Bitmap hit = f == null ? null : CACHE.get(f.getAbsolutePath() + "@" + maxPx + "@" + f.lastModified());
        if (hit != null) { iv.setImageBitmap(hit); return; }
        iv.setImageDrawable(null);
        if (f == null) return;
        Engine.get().io.execute(() -> {
            Bitmap b = load(f, maxPx);
            iv.post(() -> { if (tag.equals(iv.getTag(R.id.se_image_tag))) iv.setImageBitmap(b); });
        });
    }

    // ------------------------------------------------------------------------------------------ share
    static Uri uriFor(Context c, File f) { return FileProvider.getUriForFile(c, c.getPackageName() + ".files", f); }

    static void share(Context c, File f, String mime, String text, String title) {
        try {
            Intent i = new Intent(Intent.ACTION_SEND).setType(mime)
                    .putExtra(Intent.EXTRA_STREAM, uriFor(c, f)).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            if (text != null) i.putExtra(Intent.EXTRA_TEXT, text);
            Intent ch = Intent.createChooser(i, title);
            // Street Eye itself takes shared pictures: leave it out of its own share list
            ch.putExtra(Intent.EXTRA_EXCLUDE_COMPONENTS, new android.content.ComponentName[]{
                    new android.content.ComponentName(c, StreetEyeActivity.class)});
            c.startActivity(ch);
        } catch (Exception e) { toast(c, c.getString(R.string.se_share_failed, e.getMessage())); }
    }

    static void copy(Context c, String s) {
        ClipboardManager cm = (ClipboardManager) c.getSystemService(Context.CLIPBOARD_SERVICE);
        if (cm != null) { cm.setPrimaryClip(ClipData.newPlainText("plate", s)); toast(c, c.getString(R.string.se_copied, s)); }
    }

    static void vibrate(Context c, long ms) {
        try {
            Vibrator v = (Vibrator) c.getSystemService(Context.VIBRATOR_SERVICE);
            if (v == null) return;
            if (Build.VERSION.SDK_INT >= 26) v.vibrate(VibrationEffect.createOneShot(ms, VibrationEffect.DEFAULT_AMPLITUDE));
            else v.vibrate(ms);
        } catch (Throwable ignored) { }
    }

    static String err(Throwable e) {
        if (e instanceof PlateStore.SaveFailed && StreetEyeActivity.texts != null) return StreetEyeActivity.texts.getString(R.string.se_save_failed);
        String m = e.getMessage();
        return e.getClass().getSimpleName() + (m == null ? "" : ": " + m);
    }
}
