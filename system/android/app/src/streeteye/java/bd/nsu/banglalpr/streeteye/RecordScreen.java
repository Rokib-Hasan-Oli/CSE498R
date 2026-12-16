package bd.nsu.banglalpr.streeteye;

import android.app.AlertDialog;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.RectF;
import android.text.InputType;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import bd.nsu.banglalpr.BuildConfig;
import bd.nsu.banglalpr.R;

/** One saved plate: original picture (plate marked), plate picture, number, facts; Share, image card, copy, edit, delete.
 *  Street Eye 1.2 (BuildConfig.LOCATION_NOTES, 16 Dec 2026): the place card (street address, coordinates, accuracy,
 *  a small Google map, Open in Google Maps, Copy) and the note card (the user's own note: add, edit, delete). */
final class RecordScreen extends Screen {
    private final long id;
    private PlateStore.Row row;
    private ImageView original, crop;
    private TextView text, en, status, edited, titleView;
    private LinearLayout facts;
    private PlaceMap map;                       // Street Eye 1.2: the map of the record's place (null = none)
    private boolean addressAsked;

    RecordScreen(StreetEyeActivity a, long id) { super(a); this.id = id; }

    @Override String guideKey() { return "record"; }
    @Override boolean guideOnOpen() { return false; }      // started in bind(), when the record is on screen

    @Override View create(LayoutInflater inf, ViewGroup parent) {
        root = inf.inflate(R.layout.screen_record, parent, false);
        original = find(R.id.rd_original); crop = find(R.id.rd_crop); text = find(R.id.rd_text); en = find(R.id.rd_en);
        status = find(R.id.rd_status); edited = find(R.id.rd_edited); facts = find(R.id.rd_facts); titleView = find(R.id.rd_title);
        find(R.id.rd_back).setOnClickListener(v -> a.back());
        find(R.id.rd_info).setOnClickListener(v -> a.showGuide(this));
        find(R.id.rd_share).setOnClickListener(v -> { if (row != null) shareCard(a, row); });
        find(R.id.rd_card).setOnClickListener(v -> saveCard());
        find(R.id.rd_copy).setOnClickListener(v -> { if (row != null) Ui.copy(a, row.text); });
        find(R.id.rd_edit).setOnClickListener(v -> edit());
        find(R.id.rd_delete).setOnClickListener(v -> delete());
        if (BuildConfig.LOCATION_NOTES) {
            find(R.id.rd_place_card).setVisibility(View.VISIBLE);
            find(R.id.rd_note_card).setVisibility(View.VISIBLE);
            find(R.id.rd_place_open).setOnClickListener(v -> openPlace());
            find(R.id.rd_place_copy).setOnClickListener(v -> {
                PlateStore.Row r = row;
                if (r != null && r.hasPlace()) Ui.copy(a, (r.address != null ? r.address + "\n" : "") + Where.coords(r.lat, r.lon) + "\n" + Where.mapsUrl(r.lat, r.lon));
            });
            find(R.id.rd_note_btn).setOnClickListener(v -> editNote());
            find(R.id.rd_note_text).setOnClickListener(v -> { if (row != null && row.note == null) editNote(); });
        }
        return root;
    }

    @Override void onShow() {
        load();
        if (map != null) map.resume();
    }

    @Override void onHide() { if (map != null) map.pause(); }

    @Override void onDestroy() {
        if (map != null) { map.destroy(); map = null; }
    }

    private void load() {
        PlateStore st = PlateStore.get(a);
        Engine.get().io.execute(() -> {
            PlateStore.Row r = st.get(id);
            Bitmap o = null;
            if (r != null && r.original != null) {
                File f = st.file(r.original);
                Bitmap b = Ui.load(f, 1280);
                if (b != null) o = marked(b, r, f);
            }
            Bitmap c = r == null ? null : Ui.load(st.file(r.crop), 640);
            final Bitmap ob = o;
            root.post(() -> bind(r, ob, c));
        });
    }

    /** the plate box on a downscaled copy of the original (the saved file is not changed) */
    private Bitmap marked(Bitmap b, PlateStore.Row r, File f) {
        if (r.x2 <= r.x1) return b;
        android.graphics.BitmapFactory.Options o = new android.graphics.BitmapFactory.Options();
        o.inJustDecodeBounds = true;
        android.graphics.BitmapFactory.decodeFile(f.getAbsolutePath(), o);
        float s = o.outWidth > 0 ? b.getWidth() / (float) o.outWidth : 1f;
        Bitmap out = b.copy(Bitmap.Config.ARGB_8888, true);
        Canvas cv = new Canvas(out);
        Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
        p.setStyle(Paint.Style.STROKE);
        p.setStrokeWidth(Math.max(3, out.getWidth() / 220f));
        p.setColor(a.getColor(R.color.se_gold));
        float pad = p.getStrokeWidth();
        cv.drawRoundRect(new RectF(r.x1 * s - pad, r.y1 * s - pad, r.x2 * s + pad, r.y2 * s + pad), 8, 8, p);
        return out;
    }

    private void bind(PlateStore.Row r, Bitmap o, Bitmap c) {
        row = r;
        if (r == null) { Ui.toast(a, str(R.string.se_rd_gone)); a.back(); return; }
        titleView.setText(str(R.string.se_rd_title_n, r.id));
        original.setImageBitmap(o);
        original.setVisibility(o == null ? View.GONE : View.VISIBLE);
        crop.setImageBitmap(c);
        text.setText(r.text == null || r.text.isEmpty() ? str(R.string.se_could_not_read) : r.text);
        en.setText(r.english);
        Ui.statusChip(status, r.status);
        edited.setVisibility(r.edited ? View.VISIBLE : View.GONE);
        facts.removeAllViews();
        fact(str(R.string.se_rd_date), Ui.date(r.ts));
        fact(str(R.string.se_rd_time), Ui.time(r.ts));
        fact(str(R.string.se_rd_source), Ui.sourceName(a, r.source));
        if (r.fileName != null && !r.fileName.isEmpty() && !"live camera".equals(r.fileName) && !"camera photo".equals(r.fileName) && !"auto photo".equals(r.fileName)) fact(str(R.string.se_rd_file), r.fileName);
        if (r.checks > 0) fact(str(R.string.se_rd_check), str(R.string.se_check, Ui.num(r.checks), Ui.num(LiveChecks.MAX)));
        if (r.blurry) fact(str(R.string.se_rd_picture), str(R.string.se_rd_blurry_val));
        if (r.night) fact(str(R.string.se_rd_reading), str(R.string.se_rd_night));
        if (r.edited && r.modelText != null) fact(str(R.string.se_rd_engine_read), r.modelText);
        fact(str(R.string.se_plate_picture), r.crop == null ? "–" : r.crop);
        if (BuildConfig.LOCATION_NOTES) { bindPlace(r); bindNote(r); }
        root.post(() -> a.autoGuide(this));
    }

    // ------------------------------------------------------------------------------------------ place (1.2)
    private void bindPlace(PlateStore.Row r) {
        TextView addr = find(R.id.rd_place_addr), coords = find(R.id.rd_place_coords), acc = find(R.id.rd_place_acc);
        FrameLayout box = find(R.id.rd_map_box);
        View msg = find(R.id.rd_map_msg), btns = find(R.id.rd_place_btns);
        if (!r.hasPlace()) {
            boolean media = "gallery".equals(r.source) || "video".equals(r.source) || "shared".equals(r.source);
            acc.setVisibility(View.GONE);
            addr.setText(R.string.se_loc_none);
            addr.setTextColor(a.getColor(R.color.se_ink));
            coords.setText(media ? R.string.se_loc_none_media : R.string.se_loc_none_camera);
            coords.setTypeface(android.graphics.Typeface.DEFAULT);
            box.setVisibility(View.GONE); msg.setVisibility(View.GONE); btns.setVisibility(View.GONE);
            if (map != null) { map.destroy(); map = null; }
            return;
        }
        String accText = r.acc >= 0 ? str(R.string.se_loc_acc, Ui.num(Math.max(1, Math.round(r.acc)))) : null;
        if (r.locTs > 0 && Math.abs(r.ts - r.locTs) > 10_000) {           // the fix is older than the picture
            String at = str(R.string.se_loc_fix_at, Ui.time(r.locTs));
            accText = accText == null ? at : accText + " · " + at;
        }
        acc.setVisibility(accText == null ? View.GONE : View.VISIBLE);
        acc.setText(accText);
        acc.setBackground(Ui.round(a, a.getColor(R.color.se_navy_100), 99));
        addr.setText(r.address != null ? r.address : str(R.string.se_loc_addr_wait));
        addr.setTextColor(a.getColor(r.address != null ? R.color.se_ink : R.color.se_muted));
        coords.setText(Where.coords(r.lat, r.lon));
        coords.setTypeface(android.graphics.Typeface.MONOSPACE);
        btns.setVisibility(View.VISIBLE);
        if (r.address == null && !addressAsked) {          // saved offline: ask again now (needs the internet)
            addressAsked = true;
            Where.get(a).addressLater(r.id, r.lat, r.lon, this::reloadPlace);
        }
        if (!PlaceMap.available(a)) { box.setVisibility(View.GONE); msg.setVisibility(View.GONE); return; }
        if (map != null && map.lat == r.lat && map.lon == r.lon) return;
        if (map != null) map.destroy();
        box.setVisibility(View.VISIBLE);
        msg.setVisibility(View.GONE);
        try {
            map = new PlaceMap(a, box, r.lat, r.lon, r.text, this::openPlace, () -> { if (map != null && visible) msg.setVisibility(View.VISIBLE); });
        } catch (Throwable e) {                             // Play services too old or missing parts: no map, the rest stays
            android.util.Log.w("StreetEye", "map");
            map = null;
            box.setVisibility(View.GONE);
        }
    }

    /** the address came in: show it (the pictures are not loaded again) */
    private void reloadPlace() {
        if (!visible) return;
        Engine.get().io.execute(() -> {
            PlateStore.Row r = PlateStore.get(a).get(id);
            if (r != null) root.post(() -> { row = r; bindPlace(r); });
        });
    }

    private void openPlace() {
        PlateStore.Row r = row;
        if (r != null && r.hasPlace()) openMap(a, r.lat, r.lon, r.text);
    }

    /** the place in the phone's map app (Google Maps when installed), else in the browser */
    static void openMap(android.content.Context c, double lat, double lon, String label) {
        String q = String.format(Locale.US, "%.6f,%.6f", lat, lon) + (label == null || label.isEmpty() ? "" : "(" + label + ")");
        try {
            c.startActivity(new android.content.Intent(android.content.Intent.ACTION_VIEW, android.net.Uri.parse("geo:0,0?q=" + android.net.Uri.encode(q))));
        } catch (android.content.ActivityNotFoundException e) {
            try { c.startActivity(new android.content.Intent(android.content.Intent.ACTION_VIEW, android.net.Uri.parse(Where.mapsUrl(lat, lon)))); }
            catch (android.content.ActivityNotFoundException e2) { Ui.toast(c, c.getString(R.string.se_loc_no_map_app)); }
        }
    }

    // ------------------------------------------------------------------------------------------ note (1.2)
    private void bindNote(PlateStore.Row r) {
        TextView t = find(R.id.rd_note_text), when = find(R.id.rd_note_when);
        android.widget.Button b = find(R.id.rd_note_btn);
        boolean has = r.note != null && !r.note.isEmpty();
        t.setText(has ? r.note : str(R.string.se_note_none));
        t.setTextColor(a.getColor(has ? R.color.se_ink : R.color.se_muted));
        when.setText(has && r.noteTs > 0 ? Ui.dateTime(r.noteTs) : "");
        b.setText(has ? R.string.se_note_edit : R.string.se_note_add);
    }

    private void editNote() {
        PlateStore.Row r = row;
        if (r == null) return;
        boolean has = r.note != null && !r.note.isEmpty();
        EditText in = new EditText(a);
        in.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        in.setFilters(new android.text.InputFilter[]{new android.text.InputFilter.LengthFilter(PlateStore.NOTE_MAX)});
        in.setMinLines(3);
        in.setMaxLines(8);
        in.setGravity(android.view.Gravity.TOP | android.view.Gravity.START);
        in.setHint(R.string.se_note_hint);
        if (has) { in.setText(r.note); in.setSelection(in.getText().length()); }
        FrameLayout box = new FrameLayout(a);
        int p = Ui.dp(a, 20);
        box.setPadding(p, Ui.dp(a, 8), p, 0);
        box.addView(in);
        AlertDialog.Builder b = new AlertDialog.Builder(a)
                .setTitle(str(R.string.se_note_dialog_t, r.text == null || r.text.isEmpty() ? str(R.string.se_could_not_read) : r.text))
                .setView(box)
                .setPositiveButton(R.string.se_save, (d, w) -> saveNote(r.id, in.getText().toString()))
                .setNegativeButton(R.string.se_cancel, null);
        if (has) b.setNeutralButton(R.string.se_note_delete, (d, w) -> saveNote(r.id, ""));
        AlertDialog d = b.create();
        if (d.getWindow() != null) d.getWindow().setSoftInputMode(android.view.WindowManager.LayoutParams.SOFT_INPUT_STATE_VISIBLE);
        d.show();
        in.requestFocus();
    }

    private void saveNote(long rid, String note) {
        boolean empty = note.trim().isEmpty();
        Engine.get().io.execute(() -> {
            try {
                PlateStore.Row r = PlateStore.get(a).setNote(rid, note);
                root.post(() -> {
                    if (r == null) return;
                    row = r;
                    bindNote(r);
                    Ui.toast(a, str(empty ? R.string.se_note_deleted : R.string.se_note_saved));
                });
            } catch (Throwable e) { root.post(() -> Ui.toast(a, Ui.err(e))); }
        });
    }

    private void fact(String k, String v) {
        LinearLayout l = new LinearLayout(a);
        l.setPadding(0, Ui.dp(a, 9), 0, 0);
        TextView kt = new TextView(a), vt = new TextView(a);
        kt.setText(k); kt.setTextColor(a.getColor(R.color.se_muted)); kt.setTextSize(13.5f);
        vt.setText(v); vt.setTextColor(a.getColor(R.color.se_ink)); vt.setTextSize(13.5f);
        vt.setGravity(android.view.Gravity.END);
        l.addView(kt, new LinearLayout.LayoutParams(Ui.dp(a, 110), -2));
        l.addView(vt, new LinearLayout.LayoutParams(0, -2, 1));
        facts.addView(l);
    }

    /** the image card to the share sheet (with the plate as text too) */
    static void shareCard(StreetEyeActivity a, PlateStore.Row r) {
        Ui.toast(a, a.getString(R.string.se_rd_making));
        Engine.get().io.execute(() -> {
            try {
                File f = Cards.make(a, r);
                a.runOnUiThread(() -> Ui.share(a, f, "image/jpeg", Cards.shareText(a, r), a.getString(R.string.se_rd_share_plate, r.english == null ? "" : r.english)));
            } catch (Throwable e) { a.runOnUiThread(() -> Ui.toast(a, a.getString(R.string.se_rd_card_failed, Ui.err(e)))); }
        });
    }

    private void saveCard() {
        PlateStore.Row r = row;
        if (r == null) return;
        Engine.get().io.execute(() -> {
            try {
                File f = Cards.make(a, r);
                String where = PlateStore.toPictures(a, f);
                if (where == null) where = PlateStore.toAppFolder(a, f, "image_cards").getAbsolutePath();   // Android 9 and older
                String w = where;
                a.runOnUiThread(() -> new AlertDialog.Builder(a).setTitle(R.string.se_rd_card_saved)
                        .setMessage(str(R.string.se_rd_card_saved_msg, w))
                        .setPositiveButton(R.string.se_share, (d, x) -> Ui.share(a, f, "image/jpeg", Cards.shareText(a, r), str(R.string.se_rd_share_card)))
                        .setNegativeButton(R.string.se_done, null).show());
            } catch (Throwable e) { a.runOnUiThread(() -> Ui.toast(a, str(R.string.se_rd_save_failed, Ui.err(e)))); }
        });
    }

    private void edit() {
        PlateStore.Row r = row;
        if (r == null) return;
        EditText in = new EditText(a);
        in.setText(r.text);
        in.setSelection(in.getText().length());
        in.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        FrameLayout box = new FrameLayout(a);
        int p = Ui.dp(a, 20);
        box.setPadding(p, Ui.dp(a, 8), p, 0);
        box.addView(in);
        new AlertDialog.Builder(a).setTitle(R.string.se_rd_edit_t)
                .setMessage(R.string.se_rd_edit_msg)
                .setView(box)
                .setPositiveButton(R.string.se_save, (d, w) -> {
                    String t = in.getText().toString().trim();
                    if (t.isEmpty() || t.equals(r.text)) return;
                    Engine.get().io.execute(() -> { PlateStore.get(a).edit(r.id, t); root.post(this::load); });
                })
                .setNegativeButton(R.string.se_cancel, null).show();
    }

    private void delete() {
        PlateStore.Row r = row;
        if (r == null) return;
        new AlertDialog.Builder(a).setTitle(R.string.se_rd_del_t)
                .setMessage(str(R.string.se_rd_del_msg, r.text))
                .setPositiveButton(R.string.se_delete, (d, w) -> Engine.get().io.execute(() -> {
                    PlateStore.get(a).delete(r.id);
                    root.post(() -> { Ui.toast(a, str(R.string.se_rd_deleted)); a.back(); });
                }))
                .setNegativeButton(R.string.se_cancel, null).show();
    }

    @Override List<CoachMarks.Step> guide() {
        List<CoachMarks.Step> s = new ArrayList<>();
        s.add(step(original, R.drawable.ic_gallery, str(R.string.se_original_picture), str(R.string.se_g_rd_orig)));
        s.add(step(find(R.id.rd_plate_card), R.drawable.ic_plate, str(R.string.se_g_rd_plate_t),
                str(R.string.se_g_rd_plate)));
        s.add(step(find(R.id.rd_share), R.drawable.ic_share, str(R.string.se_share), str(R.string.se_g_rd_share)));
        s.add(step(find(R.id.rd_card), R.drawable.ic_card, str(R.string.se_rd_save_card), str(R.string.se_g_rd_card)));
        s.add(step(find(R.id.rd_edit), R.drawable.ic_edit, str(R.string.se_rd_edit), str(R.string.se_g_rd_edit)));
        if (BuildConfig.LOCATION_NOTES) {
            s.add(step(find(R.id.rd_place_card), R.drawable.ic_place, str(R.string.se_loc_title), str(R.string.se_g_rd_place)));
            s.add(step(find(R.id.rd_note_card), R.drawable.ic_note, str(R.string.se_note_title), str(R.string.se_g_rd_note)));
        }
        return s;
    }
}
