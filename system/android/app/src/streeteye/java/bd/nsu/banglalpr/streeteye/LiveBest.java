package bd.nsu.banglalpr.streeteye;

import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;

/**
 * Street Eye Live camera, 11 Dec 2026 (user: "if the number plate same of 20s then most verified (verified blurry <
 * verified 1 < verified 2 < verified 3) will be selected"; Street Eye only, BuildConfig.LIVE_V2). One record per plate
 * number per 20 s window, counted from its first reading. The record keeps the best reading so far; a better reading
 * replaces its text and pictures (the same row, no second one).
 * <p>Grade of a reading: {@link #NOT_VERIFIED} (-1) = 3 sharp frames agreed on a Likely / Check-manually text;
 * {@link #BLURRY} (0) = Verified in a blurry frame; n (1..3) = Verified in a sharp frame, the n-th Verified reading of
 * the number in this window (up to 3). A higher grade wins; on the same grade a frame at least 15 % sharper wins (the
 * margin stops a new picture every frame). After the window the next reading starts a new record.
 * <p>Plain Java (unit-tested on the PC); engine thread only. The saving thread sets {@link Rec#row}.
 */
final class LiveBest {
    static final long WINDOW_MS = 20_000;
    static final int MAX = 3;
    static final int NOT_VERIFIED = -1, BLURRY = 0;
    static final double SHARPER = 1.15;
    /** what {@link #offer} asks for */
    static final int NONE = 0, NEW = 1, BETTER = 2;

    static final class Rec {
        final String key;
        final long start;
        int grade, verified, prevGrade;
        double sharp;
        String status, prevStatus;
        /** the saved record (set on the saving thread; null until it is saved) */
        volatile PlateStore.Row row;
        Rec(String key, long start) { this.key = key; this.start = start; }
    }

    private final Map<String, Rec> open = new HashMap<>();

    /** a reading of the number key at now (verified: both V5 char readers agree; blurry: the frame is blurry; status:
     *  the reading's status, for the Live card). NEW = save a record, BETTER = replace the record's reading, NONE. */
    int offer(String key, boolean verified, boolean blurry, double sharpness, String status, long now) {
        if (open.size() > 500) forgetOld(now);
        Rec r = open.get(key);
        boolean fresh = r == null || now - r.start >= WINDOW_MS;
        if (fresh) { r = new Rec(key, now); open.put(key, r); }
        int g = NOT_VERIFIED;
        if (verified) {
            if (r.verified < MAX) r.verified++;
            g = blurry ? BLURRY : r.verified;
        }
        if (fresh) { r.grade = r.prevGrade = g; r.sharp = sharpness; r.status = r.prevStatus = status; return NEW; }
        if (g > r.grade || (g == r.grade && sharpness >= r.sharp * SHARPER && sharpness > r.sharp)) {
            r.prevGrade = r.grade; r.prevStatus = r.status;
            r.grade = g; r.sharp = sharpness; r.status = status;
            return BETTER;
        }
        return NONE;
    }

    /** the record of key in its window at now, or null */
    Rec rec(String key, long now) {
        Rec r = open.get(key);
        return r == null || now - r.start >= WINDOW_MS ? null : r;
    }

    /** Verified readings of key in its window (0 = none) */
    int verified(String key, long now) {
        Rec r = rec(key, now);
        return r == null ? 0 : r.verified;
    }

    /** the record's "Verified check" number: the grade for a sharp Verified reading, 0 otherwise (blurry is its own mark) */
    static int checks(int grade) { return grade > 0 ? grade : 0; }

    void clear() { open.clear(); }

    private void forgetOld(long now) {
        for (Iterator<Rec> it = open.values().iterator(); it.hasNext(); ) if (now - it.next().start >= WINDOW_MS) it.remove();
    }
}
