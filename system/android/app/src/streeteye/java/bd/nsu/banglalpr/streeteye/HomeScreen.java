package bd.nsu.banglalpr.streeteye;

import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.util.ArrayList;
import java.util.List;

import bd.nsu.banglalpr.BuildConfig;
import bd.nsu.banglalpr.R;

/** Home: the engine state, two counts, the three ways to read a plate, and the last three plates. */
final class HomeScreen extends Screen implements Engine.Listener {
    private TextView engine, today, total;
    private LinearLayout recent;
    private View empty;
    private int shownChanges = -1;

    HomeScreen(StreetEyeActivity a) { super(a); }

    @Override int tab() { return 1; }
    @Override String guideKey() { return "home"; }

    @Override View create(LayoutInflater inf, ViewGroup parent) {
        root = inf.inflate(R.layout.screen_home, parent, false);
        engine = find(R.id.home_engine); today = find(R.id.home_today); total = find(R.id.home_total);
        recent = find(R.id.home_recent); empty = find(R.id.home_empty);
        button(find(R.id.home_live), () -> a.openCamera(CameraScreen.LIVE));
        button(find(R.id.home_photo), () -> a.openCamera(CameraScreen.PHOTO));
        button(find(R.id.home_gallery), a::openGallery);
        find(R.id.home_all).setOnClickListener(v -> a.tab(2));
        find(R.id.home_info).setOnClickListener(v -> a.showGuide(this));
        return root;
    }

    @Override void onShow() {
        Engine.get().listen(this);
        refresh();
    }

    @Override void onHide() { Engine.get().unlisten(this); }

    @Override public void onEngine(Engine e) {
        if (engine == null) return;
        if (e.state == Engine.READY) { engine.setText(R.string.se_home_engine_ready); engine.setTextColor(0xFF8BE3B5); }
        else if (e.state == Engine.FAILED) { engine.setText("●  " + str(R.string.se_engine_failed, e.error)); engine.setTextColor(0xFFFF9AA5); }
        else { engine.setText(R.string.se_home_engine_loading); engine.setTextColor(0xFFFFE9B9); }
    }

    private void refresh() {
        PlateStore st = PlateStore.get(a);
        if (st.changes() == shownChanges && shownChanges >= 0) return;
        Engine.get().io.execute(() -> {
            int ch = st.changes();
            int t = st.countToday(), n = st.count(null);
            List<PlateStore.Row> rows = st.list(null, 3);
            root.post(() -> {
                shownChanges = ch;
                today.setText(Ui.num(t));
                total.setText(Ui.num(n));
                recent.removeAllViews();
                LayoutInflater inf = LayoutInflater.from(a);
                for (PlateStore.Row r : rows) {
                    View v = inf.inflate(R.layout.item_record, recent, false);
                    RecordsScreen.bind(v, r, st);
                    v.setOnClickListener(x -> a.push(new RecordScreen(a, r.id)));
                    recent.addView(v);
                }
                empty.setVisibility(rows.isEmpty() ? View.VISIBLE : View.GONE);
            });
        });
    }

    /** the three ways in act as real buttons: a light tap feel, and screen readers say "button" */
    private static void button(android.view.View v, Runnable go) {
        v.setClipToOutline(true);          // the rounded tile cuts off its soft circle (the XML attribute needs Android 12)
        v.setOnClickListener(x -> { x.performHapticFeedback(android.view.HapticFeedbackConstants.VIRTUAL_KEY); go.run(); });
        v.setAccessibilityDelegate(new android.view.View.AccessibilityDelegate() {
            @Override public void onInitializeAccessibilityNodeInfo(android.view.View host, android.view.accessibility.AccessibilityNodeInfo info) {
                super.onInitializeAccessibilityNodeInfo(host, info);
                info.setClassName(android.widget.Button.class.getName());
            }
        });
    }

    @Override List<CoachMarks.Step> guide() {
        List<CoachMarks.Step> s = new ArrayList<>();
        s.add(step(find(R.id.home_live), R.drawable.ic_live, str(R.string.se_live_camera),
                str(BuildConfig.LIVE_V2 ? R.string.se_g_home_live_v2 : R.string.se_g_home_live)));
        s.add(step(find(R.id.home_photo), R.drawable.ic_camera, str(R.string.se_take_photo),
                str(R.string.se_g_home_photo)));
        s.add(step(find(R.id.home_gallery), R.drawable.ic_gallery, str(R.string.se_from_gallery),
                str(R.string.se_g_home_gallery)));
        s.add(step(find(R.id.home_engine), R.drawable.ic_lock, str(R.string.se_g_home_offline_t),
                str(R.string.se_g_home_offline)));
        View list = recent.getChildCount() > 0 ? recent : empty;
        s.add(step(list, R.drawable.ic_plate, str(R.string.se_home_recent),
                str(R.string.se_g_home_recent)));
        s.add(step(a.navItem(2), R.drawable.ic_records, str(R.string.se_records),
                str(R.string.se_g_home_records)));
        s.add(step(find(R.id.home_info), R.drawable.ic_info, str(R.string.se_g_home_help_t),
                str(R.string.se_g_home_help)));
        return s;
    }
}
