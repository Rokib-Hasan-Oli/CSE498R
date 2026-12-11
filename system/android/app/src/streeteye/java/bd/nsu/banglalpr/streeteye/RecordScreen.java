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

import bd.nsu.banglalpr.R;

/** One saved plate: original picture (plate marked), plate picture, number, facts; Share, image card, copy, edit, delete. */
final class RecordScreen extends Screen {
    private final long id;
    private PlateStore.Row row;
    private ImageView original, crop;
    private TextView text, en, status, edited, titleView;
    private LinearLayout facts;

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
        return root;
    }

    @Override void onShow() { load(); }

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
        root.post(() -> a.autoGuide(this));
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
        return s;
    }
}
