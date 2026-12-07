package bd.nsu.banglalpr.core;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Live scan: read the same plate on several camera frames and save it only when the frames agree.
 *
 *  One night frame is noisy (blur, glare, sensor noise), so a single reading can be wrong but still look like a valid
 *  plate. The idea is the multi-frame vote of the UFPR-SR-Plates paper (one OCR result per frame, majority vote) and
 *  of our own video mode (V3 lpr/video.py: one vote per tracked vehicle). Each plate box is followed from frame to
 *  frame by box overlap (IoU); its layout-valid readings vote; the plate is confirmed when AGREE readings of the last
 *  WINDOW are the same text and that text has more votes than any other. Each text is confirmed once per tracked
 *  box; when the box starts to read another text (the next plate at the same spot), the vote starts again.
 *  Plain Java (no Android classes), so it is tested on the PC (desktop-test/src/FrameVoteTest.java). */
public final class FrameVote<T> {

    /** One plate seen on one frame. After update(): agree = votes for this text in its track so far, needed = AGREE. */
    public static final class Obs<T> {
        public final float x1, y1, x2, y2;
        public final boolean valid;
        public final String key, text;
        public final T payload;
        public int agree, needed, track;
        public boolean confirmed;

        public Obs(float x1, float y1, float x2, float y2, boolean valid, String key, String text, T payload) {
            this.x1 = x1; this.y1 = y1; this.x2 = x2; this.y2 = y2;
            this.valid = valid; this.key = key == null ? "" : key; this.text = text == null ? "" : text; this.payload = payload;
        }
    }

    /** A confirmed plate: the agreed text, how many readings agreed / were taken, and the best frame's payload. */
    public static final class Done<T> {
        public final String key, text;
        public final int agree, reads;
        public final T best;

        Done(String key, String text, int agree, int reads, T best) {
            this.key = key; this.text = text; this.agree = agree; this.reads = reads; this.best = best;
        }
    }

    static final class Track<T> {
        final int id;
        float x1, y1, x2, y2;
        long lastSeen;
        boolean done;
        final List<Obs<T>> reads = new ArrayList<>();      // layout-valid readings only, newest last
        final java.util.Set<String> confirmedKeys = new java.util.HashSet<>();

        Track(int id) { this.id = id; }
    }

    public final int agree, window;
    public final long forgetMs;
    public final float minIou;
    private final List<Track<T>> tracks = new ArrayList<>();
    private int nextId = 1;

    /** agree: matching readings needed (3); window: readings looked at (8); forgetMs: a plate not seen for this long
     *  starts a new track (2000 ms); minIou: box overlap to follow a plate between frames (0.3). */
    public FrameVote(int agree, int window, long forgetMs, float minIou) {
        this.agree = agree; this.window = window; this.forgetMs = forgetMs; this.minIou = minIou;
    }

    public FrameVote() { this(3, 8, 2000, 0.3f); }

    public synchronized void clear() { tracks.clear(); }

    public synchronized int trackCount() { return tracks.size(); }

    static float iou(float ax1, float ay1, float ax2, float ay2, float bx1, float by1, float bx2, float by2) {
        float ix = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1)) * Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
        float u = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - ix;
        return u > 0 ? ix / u : 0;
    }

    /** Feed the plates of one frame (time in ms); returns the plates confirmed on this frame. */
    public synchronized List<Done<T>> update(List<Obs<T>> obs, long now) {
        tracks.removeIf(t -> now - t.lastSeen > forgetMs);
        // greedy matching: highest overlap first, each track and each observation used once
        List<float[]> pairs = new ArrayList<>();
        for (int i = 0; i < obs.size(); i++)
            for (int j = 0; j < tracks.size(); j++) {
                Obs<T> o = obs.get(i);
                Track<T> t = tracks.get(j);
                float v = iou(o.x1, o.y1, o.x2, o.y2, t.x1, t.y1, t.x2, t.y2);
                if (v >= minIou) pairs.add(new float[]{v, i, j});
            }
        pairs.sort((a, b) -> Float.compare(b[0], a[0]));
        Track<T>[] of = newArray(obs.size());
        boolean[] used = new boolean[tracks.size()];
        for (float[] p : pairs) {
            int i = (int) p[1], j = (int) p[2];
            if (of[i] == null && !used[j]) { of[i] = tracks.get(j); used[j] = true; }
        }
        List<Done<T>> out = new ArrayList<>();
        for (int i = 0; i < obs.size(); i++) {
            Obs<T> o = obs.get(i);
            Track<T> t = of[i];
            if (t == null) { t = new Track<>(nextId++); tracks.add(t); }
            t.x1 = o.x1; t.y1 = o.y1; t.x2 = o.x2; t.y2 = o.y2; t.lastSeen = now;
            if (o.valid && !o.key.isEmpty()) {
                // a confirmed track that now reads another text: the camera moved to the next plate at the same
                // spot (or a noisy frame). Start the vote again; a text already confirmed here is not reported twice.
                if (t.done && !t.confirmedKeys.contains(o.key)) { t.done = false; t.reads.clear(); }
                t.reads.add(o);
                while (t.reads.size() > window) t.reads.remove(0);
            }
            Map<String, Integer> votes = new HashMap<>();
            for (Obs<T> r : t.reads) votes.merge(r.key, 1, Integer::sum);
            String top = null; int n1 = 0, n2 = 0;
            for (Map.Entry<String, Integer> e : votes.entrySet()) {
                if (e.getValue() > n1) { n2 = n1; n1 = e.getValue(); top = e.getKey(); }
                else if (e.getValue() > n2) n2 = e.getValue();
            }
            o.track = t.id;
            o.needed = agree;
            o.agree = votes.getOrDefault(o.key, 0);
            o.confirmed = t.done;
            if (!t.done && top != null && n1 >= agree && n1 > n2) {
                t.done = true;
                o.confirmed = true;
                if (!t.confirmedKeys.add(top)) continue;      // this text was already confirmed on this track
                Obs<T> best = null;                       // the newest frame that read the agreed text
                for (Obs<T> r : t.reads) if (r.key.equals(top)) best = r;
                out.add(new Done<>(top, best.text, n1, t.reads.size(), best.payload));
            }
        }
        return out;
    }

    @SuppressWarnings("unchecked")
    private Track<T>[] newArray(int n) { return (Track<T>[]) new Track[n]; }
}
