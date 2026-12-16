package bd.nsu.banglalpr.streeteye;

import android.view.GestureDetector;
import android.view.LayoutInflater;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

import bd.nsu.banglalpr.BuildConfig;
import bd.nsu.banglalpr.R;

/** The welcome guide for a first start: four short pages, Skip on every page, swipe or Next. */
final class OnboardingScreen extends Screen {
    static final int[] ICONS = {0, R.drawable.ic_live, R.drawable.ic_records, R.drawable.ic_share};
    static final int[] TITLES = {R.string.se_ob_t1, R.string.se_ob_t2, R.string.se_ob_t3, R.string.se_ob_t4};
    static final int[] TEXTS = {R.string.se_ob_x1, R.string.se_ob_x2, R.string.se_ob_x3, R.string.se_ob_x4};
    private int page = 0;
    private TextView title, text;
    private View note, art;
    private ImageView logo, icon;
    private LinearLayout dots;
    private Button next;

    OnboardingScreen(StreetEyeActivity a) { super(a); }

    @Override View create(LayoutInflater inf, ViewGroup parent) {
        root = inf.inflate(R.layout.screen_onboarding, parent, false);
        title = find(R.id.ob_title); text = find(R.id.ob_text); note = find(R.id.ob_note); art = find(R.id.ob_art);
        logo = find(R.id.ob_logo); icon = find(R.id.ob_icon); dots = find(R.id.ob_dots); next = find(R.id.ob_next);
        find(R.id.ob_skip).setOnClickListener(v -> a.onboardingDone());
        // English / Bangla on the first page too (the button shows the other language); the welcome pages open again in it
        find(R.id.ob_lang).setOnClickListener(v -> a.setLanguage(a.bangla() ? "en" : "bn", "welcome"));
        next.setOnClickListener(v -> go(page + 1));
        GestureDetector g = new GestureDetector(a, new GestureDetector.SimpleOnGestureListener() {
            @Override public boolean onDown(MotionEvent e) { return true; }
            @Override public boolean onFling(MotionEvent e1, MotionEvent e2, float vx, float vy) {
                if (Math.abs(vx) < Math.abs(vy) * 1.2f) return false;
                go(vx < 0 ? page + 1 : page - 1);
                return true;
            }
        });
        root.setOnTouchListener((v, e) -> g.onTouchEvent(e));
        int d8 = Ui.dp(a, 8);
        for (int i = 0; i < TITLES.length; i++) {
            View dot = new View(a);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(d8, d8);
            lp.rightMargin = Ui.dp(a, 6);
            dots.addView(dot, lp);
        }
        bind(false);
        return root;
    }

    private void go(int p) {
        if (p < 0) return;
        if (p >= TITLES.length) { a.onboardingDone(); return; }
        if (p == page) return;
        boolean fwd = p > page;
        page = p;
        float dx = Ui.dp(a, 40) * (fwd ? 1 : -1);
        for (View v : new View[]{title, text, art}) { v.setAlpha(0f); v.setTranslationX(dx); v.animate().alpha(1f).translationX(0).setDuration(220).start(); }
        bind(true);
    }

    private void bind(boolean anim) {
        title.setText(TITLES[page]);
        // Street Eye 1.2: the first page no longer says "no internet" for everything (the map uses it)
        text.setText(page == 0 && BuildConfig.LOCATION_NOTES ? R.string.se_ob_x1_v2 : TEXTS[page]);
        note.setVisibility(page == 0 ? View.VISIBLE : View.GONE);
        logo.setVisibility(ICONS[page] == 0 ? View.VISIBLE : View.GONE);
        icon.setVisibility(ICONS[page] == 0 ? View.GONE : View.VISIBLE);
        if (ICONS[page] != 0) icon.setImageResource(ICONS[page]);
        next.setText(page == TITLES.length - 1 ? R.string.se_ob_start : R.string.se_next);
        for (int i = 0; i < dots.getChildCount(); i++) {
            View dot = dots.getChildAt(i);
            dot.setBackgroundResource(i == page ? R.drawable.dot_on : R.drawable.dot_off);
            ViewGroup.LayoutParams lp = dot.getLayoutParams();
            lp.width = Ui.dp(a, i == page ? 24 : 8);
            dot.setLayoutParams(lp);
        }
    }

    @Override boolean onBack() {
        if (page > 0) { go(page - 1); return true; }
        return false;
    }
}
