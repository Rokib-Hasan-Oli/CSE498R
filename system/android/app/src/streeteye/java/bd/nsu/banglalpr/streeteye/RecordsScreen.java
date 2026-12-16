package bd.nsu.banglalpr.streeteye;

import android.app.AlertDialog;
import android.text.Editable;
import android.text.TextWatcher;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.BaseAdapter;
import android.widget.EditText;
import android.widget.ListView;
import android.widget.TextView;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import bd.nsu.banglalpr.BuildConfig;
import bd.nsu.banglalpr.R;

/** Records: every saved plate (newest first), search, Export (CSV + pictures) and Delete all. */
final class RecordsScreen extends Screen {
    private ListView list;
    private EditText search;
    private TextView count, emptyText;
    private View empty, footer;
    private final List<PlateStore.Row> rows = new ArrayList<>();
    private final Adapter adapter = new Adapter();
    private int shownChanges = -1;
    private String shownQuery = "";
    private final Runnable doSearch = () -> load(true);

    RecordsScreen(StreetEyeActivity a) { super(a); }

    @Override int tab() { return 2; }
    @Override String guideKey() { return "records"; }
    @Override boolean guideOnOpen() { return false; }      // started in load(), when the list is filled

    @Override View create(LayoutInflater inf, ViewGroup parent) {
        root = inf.inflate(R.layout.screen_records, parent, false);
        list = find(R.id.rec_list); search = find(R.id.rec_search); count = find(R.id.rec_count);
        empty = find(R.id.rec_empty); emptyText = find(R.id.rec_empty_text);
        footer = inf.inflate(R.layout.item_delete_all, list, false);
        footer.findViewById(R.id.rec_delete_all).setOnClickListener(v -> askDeleteAll());
        list.addFooterView(footer, null, false);
        list.setAdapter(adapter);
        list.setOnItemClickListener((p, v, pos, id) -> { if (pos < rows.size()) a.push(new RecordScreen(a, rows.get(pos).id)); });
        search.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int st, int c, int af) { }
            @Override public void onTextChanged(CharSequence s, int st, int b, int c) { }
            @Override public void afterTextChanged(Editable e) { root.removeCallbacks(doSearch); root.postDelayed(doSearch, 250); }
        });
        find(R.id.rec_export).setOnClickListener(v -> askExport());
        if (BuildConfig.LOCATION_NOTES) search.setHint(R.string.se_rec_search_hint_v2);
        find(R.id.rec_info).setOnClickListener(v -> a.showGuide(this));
        return root;
    }

    /** 16 Dec 2026 (1.3, Street Eye only, the team's choice): a ListView put back on screen marks its data as changed and
     *  ignores taps on rows until its next layout. When the records had not changed, nothing asked for one at the same
     *  window size (Records -> Home -> Records), so a tap on a record did nothing until the list was scrolled. Street Eye
     *  Auto keeps its 10 Dec behaviour. */
    private static final boolean RELAYOUT_ON_SHOW = "streeteye".equals(BuildConfig.FLAVOR);

    @Override void onShow() {
        if (RELAYOUT_ON_SHOW) list.requestLayout();       // lay the list out again, so its rows take taps at once
        load(false);
    }

    private void load(boolean force) {
        PlateStore st = PlateStore.get(a);
        String q = search.getText().toString().trim();
        if (!force && st.changes() == shownChanges && q.equals(shownQuery)) { a.autoGuide(this); return; }
        Engine.get().io.execute(() -> {
            int ch = st.changes();
            List<PlateStore.Row> r = st.list(q, 0);
            int all = q.isEmpty() ? r.size() : st.count(null);
            root.post(() -> {
                shownChanges = ch; shownQuery = q;
                rows.clear(); rows.addAll(r);
                adapter.notifyDataSetChanged();
                count.setText(q.isEmpty() ? a.getResources().getQuantityString(R.plurals.se_rec_count, all, all)
                        : str(R.string.se_rec_match, r.size(), all, q));
                empty.setVisibility(r.isEmpty() ? View.VISIBLE : View.GONE);
                footer.setVisibility(r.isEmpty() || !q.isEmpty() ? View.GONE : View.VISIBLE);
                a.autoGuide(this);
                emptyText.setText(q.isEmpty() ? str(R.string.se_rec_empty) : str(R.string.se_rec_empty_q, q));
            });
        });
    }

    /** one row of the list (also used on Home) */
    static void bind(View v, PlateStore.Row r, PlateStore st) {
        ((TextView) v.findViewById(R.id.ri_text)).setText(r.text == null || r.text.isEmpty() ? v.getContext().getString(R.string.se_could_not_read) : r.text);
        ((TextView) v.findViewById(R.id.ri_en)).setText(r.english);
        android.content.Context c = v.getContext();
        ((TextView) v.findViewById(R.id.ri_when)).setText(Ui.dateTime(r.ts) + "  ·  " + Ui.sourceName(c, r.source)
                + (r.checks > 0 ? "  ·  " + c.getString(R.string.se_check, Ui.num(r.checks), Ui.num(LiveChecks.MAX)) : "")
                + (r.blurry ? "  ·  " + c.getString(R.string.se_cam_blurry) : ""));
        v.findViewById(R.id.ri_dot).setBackground(Ui.round(v.getContext(), Ui.statusColor(v.getContext(), r.status), 99));
        Ui.loadInto(v.findViewById(R.id.ri_crop), st.file(r.crop), 320);
        TextView extra = v.findViewById(R.id.ri_extra);
        if (extra != null) {
            CharSequence x = BuildConfig.LOCATION_NOTES ? extraLine(c, r) : null;
            extra.setVisibility(x == null ? View.GONE : View.VISIBLE);
            extra.setText(x);
        }
    }

    /** Street Eye 1.2: "(pin) street address  (page) note" for a list row, null when the record has neither */
    static CharSequence extraLine(android.content.Context c, PlateStore.Row r) {
        boolean note = r.note != null && !r.note.isEmpty();
        if (!r.hasPlace() && !note) return null;
        android.text.SpannableStringBuilder b = new android.text.SpannableStringBuilder();
        if (r.hasPlace()) {
            icon(c, b, R.drawable.ic_place_small);
            b.append(r.address != null ? r.address : Where.coords(r.lat, r.lon));
        }
        if (note) {
            if (b.length() > 0) b.append("    ");
            icon(c, b, R.drawable.ic_note_small);
            b.append(r.note.replace('\n', ' '));
        }
        return b;
    }

    private static void icon(android.content.Context c, android.text.SpannableStringBuilder b, int res) {
        android.graphics.drawable.Drawable d = c.getDrawable(res);
        if (d == null) return;
        d = d.mutate();
        d.setTint(c.getColor(R.color.se_navy_800));
        int s = Ui.dp(c, 13);
        d.setBounds(0, 0, s, s);
        int at = b.length();
        b.append("\u00A0\u00A0");
        b.setSpan(new android.text.style.ImageSpan(d, android.text.style.ImageSpan.ALIGN_BOTTOM), at, at + 1, android.text.Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
    }

    private final class Adapter extends BaseAdapter {
        @Override public int getCount() { return rows.size(); }
        @Override public Object getItem(int i) { return rows.get(i); }
        @Override public long getItemId(int i) { return rows.get(i).id; }
        @Override public View getView(int i, View v, ViewGroup parent) {
            if (v == null) v = LayoutInflater.from(a).inflate(R.layout.item_record, parent, false);
            bind(v, rows.get(i), PlateStore.get(a));
            return v;
        }
    }

    private void askExport() {
        String q = search.getText().toString().trim();
        if (rows.isEmpty()) { Ui.toast(a, str(R.string.se_rec_nothing)); return; }
        String what = q.isEmpty() ? str(R.string.se_rec_what_all, rows.size()) : str(R.string.se_rec_what_q, rows.size(), q);
        new AlertDialog.Builder(a)
                .setTitle(R.string.se_rec_export_t)
                .setMessage(str(R.string.se_rec_export_msg, what))
                .setPositiveButton(R.string.se_rec_share_dots, (d, w) -> export(q, true))
                .setNeutralButton(R.string.se_rec_save_phone, (d, w) -> export(q, false))
                .setNegativeButton(R.string.se_cancel, null)
                .show();
    }

    private void export(String q, boolean share) {
        Ui.toast(a, str(R.string.se_rec_exporting));
        Engine.get().io.execute(() -> {
            try {
                PlateStore.Export ex = PlateStore.get(a).export(a, q);
                // Android 9 and older: keep the saved copy in the app's own folder, not in the cache
                java.io.File kept = share || ex.publicPath != null ? null : PlateStore.toAppFolder(a, ex.zip, "exports");
                root.post(() -> {
                    if (share) { Ui.share(a, ex.zip, "application/zip", str(R.string.se_rec_export_text, ex.plates), str(R.string.se_rec_share_export)); return; }
                    String where = ex.publicPath != null ? str(R.string.se_rec_saved_files, ex.publicPath)
                            : str(R.string.se_rec_saved_app, kept.getAbsolutePath());
                    new AlertDialog.Builder(a).setTitle(R.string.se_rec_ready)
                            .setMessage(str(R.string.se_rec_ready_msg, ex.plates, ex.plateImages, ex.originals, where))
                            .setPositiveButton(R.string.se_share, (d, w) -> Ui.share(a, ex.zip, "application/zip", null, str(R.string.se_rec_share_export)))
                            .setNegativeButton(R.string.se_done, null).show();
                });
            } catch (Throwable e) {
                root.post(() -> Ui.toast(a, str(R.string.se_rec_export_failed, Ui.err(e))));
            }
        });
    }

    private void askDeleteAll() {
        new AlertDialog.Builder(a).setTitle(R.string.se_rec_del_t)
                .setMessage(str(R.string.se_rec_del_msg, rows.size()))
                .setPositiveButton(R.string.se_rec_del_btn, (d, w) -> Engine.get().io.execute(() -> {
                    PlateStore.get(a).clear();
                    Ui.CACHE.evictAll();
                    root.post(() -> { load(true); Ui.toast(a, str(R.string.se_rec_deleted)); });
                }))
                .setNegativeButton(R.string.se_cancel, null).show();
    }

    @Override List<CoachMarks.Step> guide() {
        List<CoachMarks.Step> s = new ArrayList<>();
        s.add(step(find(R.id.rec_search_box), R.drawable.ic_search, str(R.string.se_g_rec_search_t),
                str(BuildConfig.LOCATION_NOTES ? R.string.se_g_rec_search_v2 : R.string.se_g_rec_search)));
        s.add(step(find(R.id.rec_export), R.drawable.ic_csv, str(R.string.se_rec_export_t),
                str(R.string.se_g_rec_export)));
        View first = list.getChildCount() > 0 && !rows.isEmpty() ? list.getChildAt(0) : null;
        if (first != null) s.add(step(first, R.drawable.ic_plate, str(R.string.se_g_rec_row_t),
                str(R.string.se_g_rec_row)));
        else s.add(step(find(R.id.rec_empty), R.drawable.ic_plate, str(R.string.se_g_rec_empty_t),
                str(R.string.se_g_rec_empty)));
        return s;
    }
}
