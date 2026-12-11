package bd.nsu.banglalpr.streeteye;

import java.util.HashMap;
import java.util.Iterator;
import java.util.Map;

/**
 * Live camera, Verified readings (user, 10 Dec 2026, after a street test on a phone where passing plates were read
 * Verified in only one frame and nothing was saved: "save all detection ... blurry, verified 1, verified 2, verified
 * 3, i want all the image"). Every Verified reading is saved at once with its own picture, sharp or blurry, as check
 * 1, 2 and 3 of that plate number. After 3 checks the number is not saved again until it has not been read as
 * Verified for GAP_MS; then it starts again at check 1. Plain Java (unit-tested on the PC); engine thread only.
 */
final class LiveChecks {
    static final int MAX = 3;
    static final long GAP_MS = 10_000;

    /** plate number (normalised text) -> {checks saved in this pass, time of its last Verified reading} */
    private final Map<String, long[]> seen = new HashMap<>();

    /** a Verified reading of key at now: the check number to save it as (1..MAX), or 0 when the number already has MAX */
    int next(String key, long now) {
        if (seen.size() > 500) forgetOld(now);
        long[] s = seen.get(key);
        if (s == null || now - s[1] > GAP_MS) { s = new long[]{0, now}; seen.put(key, s); }
        s[1] = now;
        if (s[0] >= MAX) return 0;
        return (int) ++s[0];
    }

    /** checks saved for key in its current pass (0 = none, or the pass ended) */
    int saved(String key, long now) {
        long[] s = seen.get(key);
        return s == null || now - s[1] > GAP_MS ? 0 : (int) s[0];
    }

    void clear() { seen.clear(); }

    private void forgetOld(long now) {
        for (Iterator<long[]> it = seen.values().iterator(); it.hasNext(); ) if (now - it.next()[1] > GAP_MS) it.remove();
    }
}
