package bd.nsu.banglalpr.streeteye;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.net.Uri;
import android.util.Log;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import bd.nsu.banglalpr.BuildConfig;
import bd.nsu.banglalpr.R;
import bd.nsu.banglalpr.core.Img;
import bd.nsu.banglalpr.core.Pipeline;

/** One picture (camera photo, gallery photo or a picture shared to the app): read on the engine thread, every plate
 *  saved (original picture once + plate picture + row), then shown with the plates marked.
 *  Street Eye 1.5 (17 Dec 2026, user): a camera photo (the Photo tab) in which no plate is found, or which could not be
 *  read, is not lost: it goes to the phone gallery, Pictures/Street Eye, like a phone camera's photo (the camera's own
 *  full-size JPEG when it gave one, else the picture that was read). A note under the result says so. Android 9 and
 *  older ask for the storage permission first. Gallery and shared pictures are not copied. */
final class ResultScreen extends Screen implements Engine.Listener {
    private final Uri uri;
    private Bitmap given;
    private final String source, fileName;
    private boolean started;
    private ImageView image;
    private View busyView;
    private TextView summary;
    private LinearLayout plates;

    /** Street Eye 1.2: where the phone was when the camera photo was taken (null = no place; gallery and shared pictures) */
    private final Where.Fix fix;

    /** 1.5: the camera's own JPEG (full size; null = save the picture that was read) and how far it turns to stand upright */
    private volatile byte[] jpeg;
    private int jpegTurn;
    /** 1.5: the picture that was read, kept for the gallery while the storage question is open (no JPEG) */
    private volatile Bitmap keep;
    /** 1.5: the note under the result (0 = none) and its error text */
    private int galleryNote;
    private String galleryErr;
    private TextView galleryText;

    ResultScreen(StreetEyeActivity a, Uri uri, Bitmap given, String source, String fileName) {
        this(a, uri, given, source, fileName, null);
    }

    ResultScreen(StreetEyeActivity a, Uri uri, Bitmap given, String source, String fileName, Where.Fix fix) {
        super(a);
        this.uri = uri; this.given = given; this.source = source; this.fileName = fileName == null ? source : fileName;
        this.fix = fix;
    }

    /** 1.5: the camera's own JPEG of this photo, for the gallery if no plate is found */
    ResultScreen keepForGallery(byte[] jpeg, int turn) { this.jpeg = jpeg; this.jpegTurn = turn; return this; }

    /** 1.5: camera photos only (Street Eye); gallery and shared pictures are in the gallery already */
    private boolean galleryWanted() { return BuildConfig.PHONE_CAMERA_UI && "photo".equals(source); }

    @Override String guideKey() { return "result"; }
    @Override boolean guideOnOpen() { return false; }      // started in show(), when the plates are on screen

    @Override boolean rotates() { return true; }

    @Override View create(LayoutInflater inf, ViewGroup parent) {
        root = inf.inflate(R.layout.screen_result, parent, false);
        image = find(R.id.res_image); busyView = find(R.id.res_busy); summary = find(R.id.res_summary); plates = find(R.id.res_plates);
        ((TextView) find(R.id.res_title)).setText("photo".equals(source) ? R.string.se_res_title_photo : R.string.se_res_title_picture);
        find(R.id.res_back).setOnClickListener(v -> a.back());
        find(R.id.res_info).setOnClickListener(v -> a.showGuide(this));
        Button again = find(R.id.res_again);
        again.setText("photo".equals(source) ? R.string.se_res_again_photo : R.string.se_res_again_picture);
        again.setOnClickListener(v -> { if ("photo".equals(source)) a.back(); else a.openGallery(); });
        summary.setText(R.string.se_res_reading);
        return root;
    }

    @Override void onShow() {
        if (started) return;
        Engine.get().listen(this);           // runs at once if the engine is ready, else when it is
    }

    @Override void onHide() { Engine.get().unlisten(this); }

    @Override public void onEngine(Engine e) {
        if (started) return;
        if (e.state == Engine.FAILED) { summary.setText(str(R.string.se_engine_failed, e.error)); busyView.setVisibility(View.GONE); return; }
        if (e.state != Engine.READY) { summary.setText(R.string.se_res_wait_engine); return; }
        started = true;
        Engine.get().unlisten(this);
        run();
    }

    private void run() {
        PlateStore st = PlateStore.get(a);
        Engine.get().worker.execute(() -> {
            Bitmap bm = null;
            try {
                bm = given != null ? given : Ui.decode(a, uri);
                given = null;
                int w = bm.getWidth(), h = bm.getHeight();
                int[] px = new int[w * h];
                bm.getPixels(px, 0, w, 0, 0, w, h);
                float light = Engine.frameLight(px, w, h);
                Pipeline.Result r = Engine.get().lpr.process(Img.fromArgb(px, w, h), Engine.nightNow());
                px = null;
                long ts = System.currentTimeMillis();
                List<PlateStore.Row> rows = new ArrayList<>();
                List<Bitmap> crops = new ArrayList<>();
                if (!r.plates.isEmpty()) {
                    String orig = st.saveOriginal(bm, ts);
                    for (Pipeline.Plate p : r.plates) {
                        Bitmap crop = Engine.toBitmap(p.crop);
                        crops.add(crop);
                        rows.add(st.add(p, crop, orig, source, fileName, r.night, ts, fix));
                    }
                }
                boolean toGallery = r.plates.isEmpty() && galleryWanted() && forGallery(bm);
                Bitmap shown = annotate(a, Ui.fit(bm, 1280), r.plates, w);
                root.post(() -> show(shown, r, rows, crops, light));
                if (toGallery) startGallery();
            } catch (Throwable e) {
                Log.e("StreetEye", "photo", e);
                boolean toGallery = galleryWanted() && forGallery(bm);      // 1.5: a photo that could not be read is kept too
                root.post(() -> { busyView.setVisibility(View.GONE); summary.setText(str(R.string.se_res_failed, Ui.err(e))); showGallery(); });
                if (toGallery) startGallery();
            }
        });
    }

    // ------------------------------------------------------------------------------------------ to the gallery (1.5)
    /** engine thread: is there a photo for the gallery? Sets the first note (saving, or the storage question) */
    private boolean forGallery(Bitmap bm) {
        if (jpeg == null) keep = bm;
        if (jpeg == null && keep == null) return false;
        galleryNote = GalleryShots.canSave(a) ? R.string.se_res_gallery_saving : R.string.se_res_gallery_ask;
        return true;
    }

    /** save it now, unless the storage question must come first (asked by showGallery) */
    private void startGallery() {
        if (galleryNote == R.string.se_res_gallery_saving) Engine.get().io.execute(this::saveGallery);
    }

    /** io thread: the camera's JPEG (or the read picture) into Pictures/Street Eye, then the note says how it went */
    private void saveGallery() {
        byte[] j = jpeg;
        Bitmap bm = keep;
        jpeg = null; keep = null;
        int note = R.string.se_res_gallery_saved;
        String err = null;
        try {
            if (j != null) GalleryShots.saveCameraJpeg(a, j, jpegTurn);
            else if (bm != null) GalleryShots.saveJpeg(a, bm, () -> { });
            else return;
        } catch (Throwable e) {
            Log.w("StreetEye", "gallery photo", e);
            note = R.string.se_res_gallery_failed;
            err = Ui.err(e);
        }
        final int n = note;
        final String er = err;
        root.post(() -> setGalleryNote(n, er));
    }

    /** UI thread: the note card under the result; asks for the storage permission when Android needs it (9 and older) */
    private void showGallery() {
        if (galleryNote == 0 || galleryText != null) return;
        galleryText = new TextView(a);
        galleryText.setBackgroundResource(R.drawable.card);
        int p = Ui.dp(a, 16);
        galleryText.setPadding(p, p, p, p);
        galleryText.setTextAppearance(R.style.SE_Body);
        galleryText.setCompoundDrawablesRelativeWithIntrinsicBounds(R.drawable.ic_gallery, 0, 0, 0);
        galleryText.setCompoundDrawablePadding(Ui.dp(a, 12));
        galleryText.setCompoundDrawableTintList(galleryText.getTextColors());     // the icon is white: the text colour
        galleryText.setGravity(android.view.Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.topMargin = Ui.dp(a, 12);
        plates.addView(galleryText, lp);
        setGalleryNote(galleryNote, galleryErr);
        if (galleryNote == R.string.se_res_gallery_ask) {
            a.needPermissions(GalleryShots.missing(a), res -> {
                if (GalleryShots.canSave(a) && (jpeg != null || keep != null)) {
                    setGalleryNote(R.string.se_res_gallery_saving, null);
                    Engine.get().io.execute(this::saveGallery);
                } else {
                    jpeg = null; keep = null;
                    setGalleryNote(R.string.se_res_gallery_no_perm, null);
                }
            });
        }
    }

    private void setGalleryNote(int note, String err) {
        galleryNote = note; galleryErr = err;
        if (galleryText != null) galleryText.setText(err == null ? str(note) : str(note, err));
    }

    /** boxes and texts drawn on a display copy (the saved original stays clean); w = width the boxes refer to */
    static Bitmap annotate(android.content.Context c, Bitmap bm, List<Pipeline.Plate> plates, int w) {
        Bitmap out = bm.isMutable() && bm.getConfig() == Bitmap.Config.ARGB_8888 ? bm : bm.copy(Bitmap.Config.ARGB_8888, true);
        if (plates.isEmpty()) return out;
        float s = out.getWidth() / (float) w;
        Canvas cv = new Canvas(out);
        Paint box = new Paint(Paint.ANTI_ALIAS_FLAG), txt = new Paint(Paint.ANTI_ALIAS_FLAG), bg = new Paint(Paint.ANTI_ALIAS_FLAG);
        box.setStyle(Paint.Style.STROKE);
        box.setStrokeWidth(Math.max(3, out.getWidth() / 260f));
        txt.setColor(0xFFFFFFFF);
        txt.setTextSize(Math.max(20, out.getWidth() / 30f));
        txt.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        for (Pipeline.Plate p : plates) {
            int col = Ui.statusColor(c, p.status);
            box.setColor(col); bg.setColor(col);
            RectF r = new RectF(p.x1 * s, p.y1 * s, p.x2 * s, p.y2 * s);
            cv.drawRoundRect(r, 6, 6, box);
            String lab = p.text.isEmpty() ? "?" : p.text;
            float th = txt.getTextSize(), ty = r.top - th * 0.45f;
            if (ty - th < 0) ty = r.bottom + th * 1.1f;
            cv.drawRoundRect(new RectF(r.left, ty - th, r.left + txt.measureText(lab) + 16, ty + th * 0.3f), 8, 8, bg);
            cv.drawText(lab, r.left + 8, ty, txt);
        }
        return out;
    }

    private void show(Bitmap shown, Pipeline.Result r, List<PlateStore.Row> rows, List<Bitmap> crops, float light) {
        busyView.setVisibility(View.GONE);
        root.post(() -> a.autoGuide(this));
        image.setImageBitmap(shown);
        plates.removeAllViews();
        if (rows.isEmpty()) {
            summary.setText(str(R.string.se_res_none, r.msTotal / 1000));
            TextView t = new TextView(a);
            t.setBackgroundResource(R.drawable.card);
            int p = Ui.dp(a, 16);
            t.setPadding(p, p, p, p);
            t.setTextAppearance(R.style.SE_Body);
            t.setText(light >= 0 && light < Engine.DARK_LUX
                    ? str(R.string.se_res_hint_dark)
                    : str(R.string.se_res_hint));
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
            lp.topMargin = Ui.dp(a, 12);
            plates.addView(t, lp);
            showGallery();                       // 1.5: the photo went to the gallery
            return;
        }
        summary.setText(a.getResources().getQuantityString(R.plurals.se_res_found, rows.size(), rows.size(), r.msTotal / 1000)
                + (r.night ? " · " + str(R.string.se_night_reading) : ""));
        LayoutInflater inf = LayoutInflater.from(a);
        for (int i = 0; i < rows.size(); i++) plates.addView(plateView(a, inf, plates, rows.get(i), crops.get(i)));
    }

    /** a plate card with Share (image card) and Open record (also used by the video page) */
    static View plateView(StreetEyeActivity a, LayoutInflater inf, ViewGroup parent, PlateStore.Row r, Bitmap crop) {
        View v = inf.inflate(R.layout.item_plate, parent, false);
        ((ImageView) v.findViewById(R.id.pl_crop)).setImageBitmap(crop);
        ((TextView) v.findViewById(R.id.pl_text)).setText(r.text == null || r.text.isEmpty() ? a.getString(R.string.se_could_not_read) : r.text);
        ((TextView) v.findViewById(R.id.pl_en)).setText(r.english);
        Ui.statusChip(v.findViewById(R.id.pl_status), r.status);
        ((TextView) v.findViewById(R.id.pl_saved)).setText(a.getString(R.string.se_saved_as, r.id) + "  ·  " + Ui.time(r.ts));
        v.findViewById(R.id.pl_share).setOnClickListener(x -> RecordScreen.shareCard(a, r));
        v.findViewById(R.id.pl_open).setOnClickListener(x -> a.push(new RecordScreen(a, r.id)));
        return v;
    }

    @Override List<CoachMarks.Step> guide() {
        List<CoachMarks.Step> s = new ArrayList<>();
        s.add(step(find(R.id.res_image_box), R.drawable.ic_gallery, str(R.string.se_g_res_pic_t),
                str(R.string.se_g_res_pic)));
        View first = plates.getChildCount() > 0 ? plates.getChildAt(0) : null;
        if (first != null && first.findViewById(R.id.pl_share) != null) {
            s.add(step(first.findViewById(R.id.pl_crop), R.drawable.ic_plate, str(R.string.se_g_res_plate_t),
                    str(R.string.se_g_res_plate)));
            s.add(step(first.findViewById(R.id.pl_share), R.drawable.ic_share, str(R.string.se_share),
                    str(R.string.se_g_res_share)));
        }
        s.add(step(find(R.id.res_again), R.drawable.ic_camera, str(R.string.se_g_res_next_t), str(R.string.se_g_res_next)));
        return s;
    }
}
