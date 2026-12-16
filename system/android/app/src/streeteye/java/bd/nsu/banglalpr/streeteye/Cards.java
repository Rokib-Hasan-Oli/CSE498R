package bd.nsu.banglalpr.streeteye;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Shader;
import android.graphics.Typeface;

import java.io.File;
import java.io.FileOutputStream;

import bd.nsu.banglalpr.BuildConfig;
import bd.nsu.banglalpr.R;

/**
 * The image card of one saved plate: one picture holding the original picture (plate box marked), the plate picture,
 * the plate number (Bangla + English) and the date and time, with the app name and the prototype note. Made on demand
 * (never stored with the records), 1080 px wide JPEG in the cache for the share sheet, or copied to Pictures/StreetEye
 * (Pictures/StreetEyeAuto in Street Eye Auto).
 * Street Eye 1.2: a record with a place also shows it (street address, or the coordinates) under the date and time,
 * and the share text carries a Google Maps link. The user's note is not on the card (it may be private).
 */
final class Cards {
    private Cards() { }

    static final int W = 1080, PAD = 48;

    static File make(Context c, PlateStore.Row r) throws Exception {
        PlateStore st = PlateStore.get(c);
        Bitmap orig = r.original == null ? null : BitmapFactory.decodeFile(st.file(r.original).getAbsolutePath());
        Bitmap crop = r.crop == null ? null : BitmapFactory.decodeFile(st.file(r.crop).getAbsolutePath());
        Bitmap logo = BitmapFactory.decodeResource(c.getResources(), R.drawable.se_logo_small);
        int navy = c.getColor(R.color.se_navy_900), navy2 = c.getColor(R.color.se_navy_700), gold = c.getColor(R.color.se_gold),
                ink = c.getColor(R.color.se_ink), muted = c.getColor(R.color.se_muted), bg = c.getColor(R.color.se_bg);

        int headH = 190, cw = W - 2 * PAD;
        int origH = orig == null ? 0 : Math.min(Math.round(cw * (float) orig.getHeight() / orig.getWidth()), 720);
        int cropH = crop == null ? 0 : Math.min(Math.round(Math.min(cw, crop.getWidth() * 4f) * (float) crop.getHeight() / crop.getWidth()), 230);
        boolean place = BuildConfig.LOCATION_NOTES && r.hasPlace();
        int panelH = 60 + (cropH > 0 ? cropH + 40 : 0) + 120 + 60 + 70 + 150 + (place ? 140 : 0);
        int H = headH + 36 + (origH > 0 ? origH + 32 : 0) + panelH + 50 + 40 + 44;
        Bitmap out = Bitmap.createBitmap(W, H, Bitmap.Config.ARGB_8888);
        Canvas cv = new Canvas(out);
        cv.drawColor(bg);
        Paint p = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);

        // header: navy band, logo, name, record number
        p.setShader(new LinearGradient(0, 0, W, headH, c.getColor(R.color.se_navy_950), navy2, Shader.TileMode.CLAMP));
        cv.drawRect(0, 0, W, headH, p);
        p.setShader(null);
        p.setColor(gold);
        cv.drawRect(0, headH - 6, W, headH, p);
        if (logo != null) cv.drawBitmap(logo, null, new RectF(PAD - 8, 22, PAD - 8 + 146, 22 + 146), p);
        p.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        p.setTextSize(56);
        p.setColor(gold);
        cv.drawText(c.getString(R.string.app_name), PAD + 160, 98, p);
        p.setTypeface(Typeface.DEFAULT);
        p.setTextSize(30);
        p.setColor(Color.argb(210, 255, 255, 255));
        cv.drawText(c.getString(R.string.se_card_sub), PAD + 162, 142, p);
        p.setTextAlign(Paint.Align.RIGHT);
        p.setTextSize(30);
        p.setColor(Color.argb(170, 255, 255, 255));
        cv.drawText(c.getString(R.string.se_card_no, r.id), W - PAD, 98, p);
        p.setTextAlign(Paint.Align.LEFT);

        int y = headH + 36;
        // original picture with the plate box
        if (orig != null) {
            RectF box = new RectF(PAD, y, PAD + cw, y + origH);
            p.setColor(navy);
            cv.drawRoundRect(box, 24, 24, p);
            float s = Math.min(cw / (float) orig.getWidth(), origH / (float) orig.getHeight());
            float dw = orig.getWidth() * s, dh = orig.getHeight() * s, ox = PAD + (cw - dw) / 2, oy = y + (origH - dh) / 2;
            cv.save();
            android.graphics.Path clip = new android.graphics.Path();
            clip.addRoundRect(box, 24, 24, android.graphics.Path.Direction.CW);
            cv.clipPath(clip);
            cv.drawBitmap(orig, null, new RectF(ox, oy, ox + dw, oy + dh), p);
            cv.restore();
            if (r.x2 > r.x1) {
                Paint b = new Paint(Paint.ANTI_ALIAS_FLAG);
                b.setStyle(Paint.Style.STROKE);
                b.setStrokeWidth(7);
                b.setColor(gold);
                cv.drawRoundRect(new RectF(ox + r.x1 * s - 6, oy + r.y1 * s - 6, ox + r.x2 * s + 6, oy + r.y2 * s + 6), 10, 10, b);
            }
            y += origH + 32;
        }
        // white panel: plate picture, number, date and time
        int panelTop = y;
        p.setColor(Color.WHITE);
        cv.drawRoundRect(new RectF(PAD, panelTop, PAD + cw, panelTop + panelH), 28, 28, p);
        y += 60;
        p.setTextSize(26);
        p.setColor(muted);
        p.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        p.setLetterSpacing(Ui.bangla() ? 0 : 0.12f);
        p.setTextAlign(Paint.Align.CENTER);
        cv.drawText(c.getString(R.string.se_card_plate), W / 2f, y - 14, p);
        p.setLetterSpacing(0);
        if (crop != null) {
            int cwid = Math.round(cropH * (float) crop.getWidth() / crop.getHeight());
            if (cwid > cw - 80) { cwid = cw - 80; }
            int ch2 = Math.round(cwid * (float) crop.getHeight() / crop.getWidth());
            RectF cr = new RectF((W - cwid) / 2f, y + 10, (W + cwid) / 2f, y + 10 + ch2);
            p.setColor(navy);
            cv.drawRoundRect(new RectF(cr.left - 10, cr.top - 10, cr.right + 10, cr.bottom + 10), 16, 16, p);
            cv.drawBitmap(crop, null, cr, p);
            y += cropH + 40;
        }
        String text = r.text == null || r.text.isEmpty() ? c.getString(R.string.se_could_not_read) : r.text;
        p.setColor(ink);
        p.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        fitText(p, text, cw - 60, 76);
        cv.drawText(text, W / 2f, y + 80, p);
        y += 120;
        p.setTypeface(Typeface.MONOSPACE);
        p.setColor(muted);
        fitText(p, r.english == null ? "" : r.english, cw - 60, 36);
        cv.drawText(r.english == null ? "" : r.english, W / 2f, y + 30, p);
        y += 60;
        // status chip
        p.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        p.setTextSize(28);
        String stTxt = Ui.kind(c, r) + (r.edited ? " · " + c.getString(R.string.se_card_edited) : "");
        float tw = p.measureText(stTxt);
        p.setColor(Ui.statusSoft(c, r.status));
        cv.drawRoundRect(new RectF(W / 2f - tw / 2 - 26, y, W / 2f + tw / 2 + 26, y + 50), 25, 25, p);
        p.setColor(Ui.statusColor(c, r.status));
        cv.drawText(stTxt, W / 2f, y + 35, p);
        y += 70;
        // date | time | source
        p.setColor(c.getColor(R.color.se_line));
        cv.drawRect(PAD + 40, y, PAD + cw - 40, y + 2, p);
        String[][] cells = {{c.getString(R.string.se_card_date), Ui.date(r.ts)}, {c.getString(R.string.se_card_time), Ui.time(r.ts)}, {c.getString(R.string.se_card_source), Ui.sourceName(c, r.source)}};
        float colW = (cw - 80) / 3f;
        for (int i = 0; i < 3; i++) {
            float cx = PAD + 40 + colW * i + colW / 2;
            p.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
            p.setLetterSpacing(Ui.bangla() ? 0 : 0.1f);
            p.setTextSize(24);
            p.setColor(muted);
            cv.drawText(cells[i][0], cx, y + 56, p);
            p.setLetterSpacing(0);
            p.setColor(ink);
            fitText(p, cells[i][1], colW - 16, 34);
            cv.drawText(cells[i][1], cx, y + 104, p);
        }
        if (place) {                                     // Street Eye 1.2: LOCATION, then the address or coordinates
            float ly = y + 150;
            p.setColor(c.getColor(R.color.se_line));
            cv.drawRect(PAD + 40, ly - 10, PAD + cw - 40, ly - 8, p);
            p.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
            p.setLetterSpacing(Ui.bangla() ? 0 : 0.1f);
            p.setTextSize(24);
            p.setColor(muted);
            cv.drawText(c.getString(R.string.se_card_place), W / 2f, ly + 36, p);
            p.setLetterSpacing(0);
            p.setColor(ink);
            String where = r.address != null ? r.address : Where.coords(r.lat, r.lon);
            fitText(p, where, cw - 80, 32);
            cv.drawText(where, W / 2f, ly + 82, p);
            if (r.address != null) {
                p.setTypeface(Typeface.MONOSPACE);
                p.setColor(muted);
                fitText(p, Where.coords(r.lat, r.lon), cw - 80, 24);
                cv.drawText(Where.coords(r.lat, r.lon), W / 2f, ly + 114, p);
            }
        }
        y = panelTop + panelH + 50;
        // footer: the prototype note (a card can be passed on without the app)
        p.setTypeface(Typeface.DEFAULT);
        p.setColor(muted);
        p.setTextSize(25);
        cv.drawText(c.getString(R.string.se_card_footer), W / 2f, y, p);
        p.setColor(c.getColor(R.color.se_gold_text));
        p.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        fitText(p, c.getString(R.string.se_disclaimer), cw, 25);
        cv.drawText(c.getString(R.string.se_disclaimer), W / 2f, y + 40, p);

        File dir = new File(c.getCacheDir(), "share");
        dir.mkdirs();
        File f = new File(dir, PlateStore.publicDir(c) + "_card_" + String.format(java.util.Locale.US, "%06d", r.id) + "_" + PlateStore.slug(r.english) + ".jpg");
        try (FileOutputStream o = new FileOutputStream(f)) { out.compress(Bitmap.CompressFormat.JPEG, 92, o); }
        out.recycle();
        return f;
    }

    /** largest text size up to maxSize that fits the width */
    static void fitText(Paint p, String s, float width, float maxSize) {
        float size = maxSize;
        p.setTextSize(size);
        while (size > 14 && p.measureText(s) > width) { size -= 2; p.setTextSize(size); }
    }

    /** the share-sheet text that goes with a card */
    static String shareText(Context c, PlateStore.Row r) {
        String t = c.getString(R.string.se_card_share_text, r.text == null ? "" : r.text, r.english == null ? "" : r.english,
                Ui.dateTime(r.ts), Ui.sourceName(c, r.source));
        if (BuildConfig.LOCATION_NOTES && r.hasPlace())
            t += "\n" + c.getString(R.string.se_card_share_place, r.address != null ? r.address : Where.coords(r.lat, r.lon), Where.mapsUrl(r.lat, r.lon));
        return t;
    }
}
