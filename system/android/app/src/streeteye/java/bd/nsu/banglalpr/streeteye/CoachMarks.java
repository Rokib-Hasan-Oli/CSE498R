package bd.nsu.banglalpr.streeteye;

import android.app.Activity;
import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.view.LayoutInflater;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.TextView;

import java.util.List;

import bd.nsu.banglalpr.R;

/**
 * The page guide ("i" button): the page is dimmed except the part being explained, and a white card with a small
 * pointer explains it (title, one or two sentences, Skip, step count, Next). Tapping anywhere also goes on.
 * Built on the activity's content view, so it works on every screen without changing its layout.
 */
final class CoachMarks extends FrameLayout {
    static final class Step {
        final View target; final int icon; final String title, text;
        Step(View target, int icon, String title, String text) { this.target = target; this.icon = icon; this.title = title; this.text = text; }
    }

    private final List<Step> steps;
    private final Runnable done;
    private int at = -1, scrolledFor = -1;
    private long stepShownAt;
    private boolean downHere;
    private final RectF hole = new RectF();
    private boolean hasHole;
    private final Paint scrim = new Paint(Paint.ANTI_ALIAS_FLAG), ring = new Paint(Paint.ANTI_ALIAS_FLAG), arrow = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final View card;
    private final TextView title, body, count, next;
    private final ImageView icon;
    private float arrowX, arrowY; private boolean arrowUp;
    private final float d;

    static CoachMarks show(Activity a, List<Step> steps, Runnable done) {
        ViewGroup root = a.findViewById(android.R.id.content);
        CoachMarks old = root.findViewWithTag("coach");
        if (old != null) root.removeView(old);
        CoachMarks cm = new CoachMarks(a, steps, done);
        cm.setTag("coach");
        root.addView(cm, new LayoutParams(-1, -1));
        cm.post(() -> cm.go(0));
        return cm;
    }

    static boolean dismissIfShown(Activity a) {
        ViewGroup root = a.findViewById(android.R.id.content);
        View old = root.findViewWithTag("coach");
        if (old instanceof CoachMarks) { ((CoachMarks) old).finish(); return true; }
        return false;
    }

    private CoachMarks(Context c, List<Step> steps, Runnable done) {
        super(c);
        this.steps = steps; this.done = done;
        d = c.getResources().getDisplayMetrics().density;
        setWillNotDraw(false);
        setClickable(true);
        scrim.setColor(c.getColor(R.color.se_scrim));
        ring.setStyle(Paint.Style.STROKE);
        ring.setStrokeWidth(2.5f * d);
        ring.setColor(c.getColor(R.color.se_gold));
        arrow.setColor(Color.WHITE);
        card = LayoutInflater.from(c).inflate(R.layout.coach_card, this, false);
        addView(card);
        title = card.findViewById(R.id.coach_title);
        body = card.findViewById(R.id.coach_text);
        count = card.findViewById(R.id.coach_count);
        next = card.findViewById(R.id.coach_next);
        icon = card.findViewById(R.id.coach_icon);
        next.setOnClickListener(v -> { if (android.os.SystemClock.uptimeMillis() - stepShownAt > 350) go(at + 1); });
        card.findViewById(R.id.coach_skip).setOnClickListener(v -> finish());
        card.setOnClickListener(v -> { });
        setAlpha(0f);
        animate().alpha(1f).setDuration(160).start();
    }

    @Override public boolean onTouchEvent(MotionEvent e) {
        // a tap anywhere goes on, but only a whole tap on the guide itself and not in a step's first 350 ms: the end of a
        // tap from the page before (photo picker, permission dialog) must not skip steps
        if (e.getAction() == MotionEvent.ACTION_DOWN) downHere = android.os.SystemClock.uptimeMillis() - stepShownAt > 350;
        else if (e.getAction() == MotionEvent.ACTION_UP && downHere) { downHere = false; go(at + 1); }
        else if (e.getAction() == MotionEvent.ACTION_CANCEL) downHere = false;
        return true;
    }

    void finish() {
        ViewGroup p = (ViewGroup) getParent();
        if (p != null) p.removeView(this);
        if (done != null) done.run();
    }

    private void go(int i) {
        // skip steps whose part of the page is hidden
        while (i < steps.size() && steps.get(i).target != null && !steps.get(i).target.isShown()) i++;
        if (i >= steps.size()) { finish(); return; }
        at = i;
        stepShownAt = android.os.SystemClock.uptimeMillis();
        Step s = steps.get(i);
        title.setText(s.title);
        body.setText(s.text);
        icon.setImageResource(s.icon);
        int shown = 0, total = 0;
        for (int k = 0; k < steps.size(); k++) {
            Step t = steps.get(k);
            if (t.target == null || t.target.isShown()) { total++; if (k <= i) shown++; }
        }
        count.setText(getContext().getString(R.string.se_step_of, shown, total));
        next.setText(shown == total ? R.string.se_got_it : R.string.se_next);
        hasHole = false;
        if (s.target != null) {
            int[] me = new int[2], t = new int[2];
            getLocationInWindow(me);
            s.target.getLocationInWindow(t);
            int top = t[1] - me[1], bottom = top + s.target.getHeight();
            if (scrolledFor != i && (top < 0 || bottom > getHeight()) && s.target.getHeight() < getHeight()) {
                scrolledFor = i;                     // part of a scrolling page below the fold: bring it up first
                s.target.requestRectangleOnScreen(new android.graphics.Rect(0, 0, s.target.getWidth(), s.target.getHeight()), true);
                final int again = i;
                post(() -> go(again));
                return;
            }
            float pad = 6 * d;
            hole.set(t[0] - me[0] - pad, t[1] - me[1] - pad, t[0] - me[0] + s.target.getWidth() + pad, t[1] - me[1] + s.target.getHeight() + pad);
            hasHole = hole.width() > 0 && hole.height() > 0;
        }
        layoutCard();
        card.setAlpha(0f);
        card.animate().alpha(1f).setDuration(140).start();
        invalidate();
    }

    private void layoutCard() {
        int W = getWidth(), H = getHeight(), m = Math.round(16 * d);
        card.measure(MeasureSpec.makeMeasureSpec(W - 2 * m, MeasureSpec.EXACTLY), MeasureSpec.makeMeasureSpec(H, MeasureSpec.AT_MOST));
        int ch = card.getMeasuredHeight(), gap = Math.round(14 * d);
        int top;
        if (!hasHole) { top = (H - ch) / 2; arrowY = -1; }
        else if (hole.bottom + gap + ch < H - m) {          // below the part
            top = Math.round(hole.bottom + gap); arrowUp = true; arrowY = top; arrowX = hole.centerX();
        } else if (hole.top - gap - ch > m) {               // above it
            top = Math.round(hole.top - gap - ch); arrowUp = false; arrowY = top + ch; arrowX = hole.centerX();
        } else { top = Math.max(m, H - ch - m); arrowY = -1; }   // a big part: the card over its lower edge
        top = Math.max(m, Math.min(top, H - ch - m));
        LayoutParams lp = new LayoutParams(W - 2 * m, -2);
        lp.leftMargin = m; lp.topMargin = top;
        card.setLayoutParams(lp);
        arrowX = Math.max(m + 24 * d, Math.min(W - m - 24 * d, arrowX));
    }

    @Override protected void onDraw(Canvas c) {
        Path p = new Path();
        p.setFillType(Path.FillType.EVEN_ODD);
        p.addRect(0, 0, getWidth(), getHeight(), Path.Direction.CW);
        if (hasHole) p.addRoundRect(hole, 16 * d, 16 * d, Path.Direction.CW);
        c.drawPath(p, scrim);
        if (hasHole) c.drawRoundRect(hole, 16 * d, 16 * d, ring);
    }

    @Override protected void dispatchDraw(Canvas c) {
        super.dispatchDraw(c);
        if (arrowY < 0 || !hasHole) return;
        float a = 11 * d;
        Path t = new Path();
        if (arrowUp) { t.moveTo(arrowX - a, arrowY + 1); t.lineTo(arrowX, arrowY - a); t.lineTo(arrowX + a, arrowY + 1); }
        else { t.moveTo(arrowX - a, arrowY - 1); t.lineTo(arrowX, arrowY + a); t.lineTo(arrowX + a, arrowY - 1); }
        t.close();
        c.drawPath(t, arrow);
    }
}
