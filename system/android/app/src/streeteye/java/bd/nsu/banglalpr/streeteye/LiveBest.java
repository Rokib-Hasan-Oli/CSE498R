package bd.nsu.banglalpr.streeteye;

import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;

/**
 * Street Eye Live camera, 11 Dec 2026 (user: "if the number plate same of 20s then most verified (verified blurry <
 * verified 1 < verified 2 < verified 3) will be selected"; Street Eye only, BuildConfig.LIVE_V2). One record per plate
 * number per window, counted from its first reading. The record keeps the best reading so far; a better reading
 * replaces its text and pictures (the same row, no second one).
 * <p>16 Dec 2026 (Street Eye 1.3): the window is 45 s (was 20 s), per normalized plate number ({@link PlateKey}: Bangla
 * digits as English digits, no spaces or dashes; the record keeps the Bangla text), and the better reading is chosen
 * by grade, then confidence, then sharpness.
 * <p>Grade of a reading: {@link #NOT_VERIFIED} (-1) = 3 sharp frames agreed on a Likely / Check-manually text;
 * {@link #BLURRY} (0) = Verified in a blurry frame; n (1..3) = Verified in a sharp frame, the n-th Verified reading of
 * the number in this window (up to 3). A higher grade wins; on the same grade a reading at least {@link #CONF_MARGIN}
 * surer (reader confidence) wins and one that much less sure loses; about as sure, a frame at least 15 % sharper wins
 * (the margins stop a new picture every frame). After the window the next reading starts a new record.
 * <p>Plain Java (unit-tested on the PC); engine thread only. The saving thread sets {@link Rec#row}.
 */
final class LiveBest {
    static final long WINDOW_MS = 45_000;               // 1.3, 16 Dec 2026 (was 20 s)
    static final int MAX = 3;
    static final int NOT_VERIFIED = -1, BLURRY = 0;
    static final double SHARPER = 1.15;
    static final float CONF_MARGIN = 0.02f;              // 1.3: 2 points of reader confidence (0-1)
    /** what {@link #offer} asks for */
    static final int NONE = 0, NEW = 1, BETTER = 2;

    static final class Rec {
        final String key;
        final long start;
        int grade, verified, prevGrade;
        double sharp;
        float conf;                                      // 1.3: the kept reading's confidence (NaN = unknown)
        String status, prevStatus;
        /** the saved record (set on the saving thread; null until it is saved) */
        volatile PlateStore.Row row;
        Rec(String key, long start) { this.key = key; this.start = start; }
    }

    private final Map<String, Rec> open = new HashMap<>();

    /** a reading of the number key at now (verified: both V5 char readers agree; blurry: the frame is blurry; conf: the
     *  reading's confidence, NaN = unknown; status: the reading's status, for the Live card). NEW = save a record,
     *  BETTER = replace the record's reading, NONE. */
    int offer(String key, boolean verified, boolean blurry, float conf, double sharpness, String status, long now) {
        key = PlateKey.of(key);
        if (open.size() > 500) forgetOld(now);
        Rec r = open.get(key);
        boolean fresh = r == null || now - r.start >= WINDOW_MS;
        if (fresh) { r = new Rec(key, now); open.put(key, r); }
        int g = NOT_VERIFIED;
        if (verified) {
            if (r.verified < MAX) r.verified++;
            g = blurry ? BLURRY : r.verified;
        }
        if (fresh) { r.grade = r.prevGrade = g; r.sharp = sharpness; r.conf = conf; r.status = r.prevStatus = status; return NEW; }
        if (better(g, conf, sharpness, r)) {
            r.prevGrade = r.grade; r.prevStatus = r.status;
            r.grade = g; r.sharp = sharpness; r.conf = conf; r.status = status;
            return BETTER;
        }
        return NONE;
    }

    /** 1.3: grade, then confidence, then sharpness (each with a margin; see the class comment) */
    static boolean better(int grade, float conf, double sharpness, Rec r) {
        if (grade != r.grade) return grade > r.grade;
        if (!Float.isNaN(conf) && !Float.isNaN(r.conf)) {
            if ((double) conf >= (double) r.conf + CONF_MARGIN - 1e-6) return true;     // clearly surer
            if ((double) conf <= (double) r.conf - CONF_MARGIN + 1e-6) return false;    // clearly less sure
        }
        return sharpness >= r.sharp * SHARPER && sharpness > r.sharp;                  // about as sure: clearly sharper
    }

    /** the record of key in its window at now, or null */
    Rec rec(String key, long now) {
        Rec r = open.get(PlateKey.of(key));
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
