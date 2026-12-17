package bd.nsu.banglalpr.streeteye;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.os.Bundle;
import android.util.AttributeSet;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewConfiguration;
import android.view.accessibility.AccessibilityNodeInfo;

import bd.nsu.banglalpr.R;

/**
 * Street Eye 1.5 (17 Dec 2026, user: "removed that zoom icon make new one like in the sample"): the zoom as a slider
 * above the camera tabs, like a phone camera. A thin line and a round knob that shows the zoom ("1.5x"). Slide the knob,
 * or tap a place on the line, to zoom; a tap on the knob goes back to 1x; the arrow keys and TalkBack step through the
 * + / − steps ({@link LiveZoom#next}). The bar is a log scale ({@link LiveZoom#toPos}). Two fingers still zoom on the
 * picture. Only Street Eye shows it (BuildConfig.PHONE_CAMERA_UI); Street Eye Auto keeps the + / − buttons.
 */
final class ZoomBar extends View {
    interface Listener { void onZoom(float z); }

    private float lo = 1f, hi = LiveZoom.MAX, z = 1f;
    private String label = "1.0x";
    private Listener listener;
    private final float d, knobR, slop;
    private final Paint line = new Paint(Paint.ANTI_ALIAS_FLAG), dot = new Paint(Paint.ANTI_ALIAS_FLAG),
            knob = new Paint(Paint.ANTI_ALIAS_FLAG), text = new Paint(Paint.ANTI_ALIAS_FLAG);
    private float downX;
    private boolean onKnob, dragging;

    public ZoomBar(Context c, AttributeSet a) {
        super(c, a);
        d = c.getResources().getDisplayMetrics().density;
        knobR = 17 * d;
        slop = ViewConfiguration.get(c).getScaledTouchSlop();
        line.setColor(Color.argb(150, 255, 255, 255));
        line.setStrokeWidth(2 * d);
        line.setStrokeCap(Paint.Cap.ROUND);
        dot.setColor(Color.argb(170, 255, 255, 255));
        knob.setColor(Color.WHITE);
        knob.setShadowLayer(4 * d, 0, d, Color.argb(120, 0, 0, 0));
        text.setColor(c.getColor(R.color.se_navy_900));
        text.setTextSize(11 * c.getResources().getDisplayMetrics().scaledDensity);
        text.setFakeBoldText(true);
        text.setTextAlign(Paint.Align.CENTER);
        setLayerType(LAYER_TYPE_SOFTWARE, null);           // the knob's shadow
        setFocusable(true);
    }

    void setListener(Listener l) { listener = l; }

    /** the camera's range (lo..hi), the zoom now and its text */
    void set(float lo, float hi, float z, String label) {
        this.lo = lo; this.hi = Math.max(lo, hi); this.z = z; this.label = label;
        invalidate();
    }

    private float left() { return getPaddingLeft() + knobR; }
    private float right() { return getWidth() - getPaddingRight() - knobR; }
    private float knobX() { return left() + (right() - left()) * LiveZoom.toPos(z, lo, hi); }

    @Override protected void onDraw(Canvas c) {
        float cy = getHeight() / 2f, l = left(), r = right();
        if (r <= l) return;
        c.drawLine(l, cy, r, cy, line);
        for (float s : LiveZoom.STEPS)                     // a small dot at each + / − step this camera offers
            if (s >= lo - 0.01f && s <= hi + 0.01f) c.drawCircle(l + (r - l) * LiveZoom.toPos(s, lo, hi), cy, 2.5f * d, dot);
        float kx = knobX();
        c.drawCircle(kx, cy, knobR, knob);
        c.drawText(label, kx, cy - (text.descent() + text.ascent()) / 2f, text);
    }

    private void zoomAt(float x) {
        float t = (x - left()) / Math.max(1f, right() - left());
        if (listener != null) listener.onZoom(LiveZoom.fromPos(t, lo, hi));
    }

    @Override public boolean onTouchEvent(MotionEvent e) {
        if (!isEnabled()) return false;
        switch (e.getActionMasked()) {
            case MotionEvent.ACTION_DOWN:
                if (getParent() != null) getParent().requestDisallowInterceptTouchEvent(true);
                downX = e.getX();
                onKnob = Math.abs(downX - knobX()) <= knobR * 1.3f;
                dragging = false;
                return true;
            case MotionEvent.ACTION_MOVE:
                if (!dragging && Math.abs(e.getX() - downX) > slop) dragging = true;
                if (dragging) zoomAt(e.getX());
                return true;
            case MotionEvent.ACTION_UP:
                if (!dragging) {
                    if (onKnob) { if (listener != null) listener.onZoom(1f); }    // a tap on the knob: 1x
                    else zoomAt(e.getX());
                    performClick();
                }
                dragging = false;
                return true;
            case MotionEvent.ACTION_CANCEL:
                dragging = false;
                return true;
        }
        return super.onTouchEvent(e);
    }

    @Override public boolean performClick() { return super.performClick(); }

    private boolean step(int dir) {
        float n = LiveZoom.next(z, dir);
        if (n == z || listener == null) return false;
        listener.onZoom(n);
        return true;
    }

    @Override public boolean onKeyDown(int code, KeyEvent e) {
        if (code == KeyEvent.KEYCODE_DPAD_RIGHT && step(+1)) return true;
        if (code == KeyEvent.KEYCODE_DPAD_LEFT && step(-1)) return true;
        return super.onKeyDown(code, e);
    }

    @Override public void onInitializeAccessibilityNodeInfo(AccessibilityNodeInfo info) {
        super.onInitializeAccessibilityNodeInfo(info);
        info.setClassName("android.widget.SeekBar");
        if (z < hi - 0.01f) info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_FORWARD);
        if (z > lo + 0.01f) info.addAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_SCROLL_BACKWARD);
    }

    @Override public boolean performAccessibilityAction(int action, Bundle args) {
        if (action == AccessibilityNodeInfo.ACTION_SCROLL_FORWARD) return step(+1);
        if (action == AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD) return step(-1);
        return super.performAccessibilityAction(action, args);
    }
}
