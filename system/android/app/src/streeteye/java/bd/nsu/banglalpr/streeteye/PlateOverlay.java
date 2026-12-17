package bd.nsu.banglalpr.streeteye;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.util.AttributeSet;
import android.view.View;

import java.util.ArrayList;
import java.util.List;

import bd.nsu.banglalpr.BuildConfig;

/**
 * Over the camera preview: gold corner marks (aim here) and one rounded box per plate in the status colour, with its
 * text and the vote count (1/3, 2/3, then a tick when saved). Frame pixels are mapped like PreviewView FILL_CENTER.
 * show() can be called from any thread; drawing happens on the UI thread.
 */
public final class PlateOverlay extends View {
    static final class Item { float x1, y1, x2, y2; String label; String status; }

    private final Paint box = new Paint(Paint.ANTI_ALIAS_FLAG), text = new Paint(Paint.ANTI_ALIAS_FLAG),
            pill = new Paint(Paint.ANTI_ALIAS_FLAG), aim = new Paint(Paint.ANTI_ALIAS_FLAG);
    private volatile List<Item> items = new ArrayList<>();
    private volatile int imgW = 1, imgH = 1;
    private boolean showAim = !BuildConfig.PHONE_CAMERA_UI;     // Street Eye 1.5: no aim corners (user)
    private final float d;

    public PlateOverlay(Context c, AttributeSet a) {
        super(c, a);
        d = c.getResources().getDisplayMetrics().density;
        box.setStyle(Paint.Style.STROKE);
        box.setStrokeWidth(3 * d);
        text.setColor(Color.WHITE);
        text.setTextSize(15 * d);
        text.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        aim.setStyle(Paint.Style.STROKE);
        aim.setStrokeWidth(3 * d);
        aim.setStrokeCap(Paint.Cap.ROUND);
        aim.setColor(Color.argb(200, 255, 204, 77));
    }

    void show(List<Item> it, int w, int h) { items = it; imgW = Math.max(1, w); imgH = Math.max(1, h); postInvalidate(); }

    void clear() { items = new ArrayList<>(); postInvalidate(); }

    void setAim(boolean on) { showAim = on && !BuildConfig.PHONE_CAMERA_UI; invalidate(); }

    @Override protected void onDraw(Canvas c) {
        int W = getWidth(), H = getHeight();
        List<Item> its = items;
        if (showAim && its.isEmpty()) {                     // corner marks: a plate-shaped target in the middle
            float aw = W * 0.72f, ah = aw * 0.42f, l = (W - aw) / 2, t = H * 0.40f - ah / 2, k = 26 * d;
            c.drawLine(l, t + k, l, t, aim); c.drawLine(l, t, l + k, t, aim);
            c.drawLine(l + aw - k, t, l + aw, t, aim); c.drawLine(l + aw, t, l + aw, t + k, aim);
            c.drawLine(l, t + ah - k, l, t + ah, aim); c.drawLine(l, t + ah, l + k, t + ah, aim);
            c.drawLine(l + aw - k, t + ah, l + aw, t + ah, aim); c.drawLine(l + aw, t + ah - k, l + aw, t + ah, aim);
        }
        float s = Math.max((float) W / imgW, (float) H / imgH);
        float ox = (W - imgW * s) / 2, oy = (H - imgH * s) / 2;
        for (Item i : its) {
            int col = Ui.statusColor(getContext(), i.status);
            box.setColor(col);
            RectF r = new RectF(i.x1 * s + ox, i.y1 * s + oy, i.x2 * s + ox, i.y2 * s + oy);
            c.drawRoundRect(r, 8 * d, 8 * d, box);
            if (i.label != null && !i.label.isEmpty()) {
                float tw = text.measureText(i.label), ph = 26 * d;
                float px = Math.max(4 * d, Math.min(r.left, W - tw - 24 * d)), py = r.top - ph - 6 * d;
                if (py < 4 * d) py = r.bottom + 6 * d;
                pill.setColor(col);
                c.drawRoundRect(new RectF(px, py, px + tw + 20 * d, py + ph), ph / 2, ph / 2, pill);
                c.drawText(i.label, px + 10 * d, py + ph / 2 + text.getTextSize() * 0.36f, text);
            }
        }
    }
}
