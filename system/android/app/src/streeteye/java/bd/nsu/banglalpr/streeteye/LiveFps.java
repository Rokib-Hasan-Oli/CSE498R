package bd.nsu.banglalpr.streeteye;

/**
 * The Live FPS choice (user, 10 Dec 2026): Auto, or 10, 15, 30, 45 or 60 frames a second, plus every other rate the
 * phone's camera lists (for example 24, 20, 90 or 120: "more based on the mobile"). The camera is asked for the
 * rate it offers nearest the choice (many phones top out at 30: the list then says what the camera runs), and Live
 * reads at most that many frames a second. A phone reads only as many as it can (the user's phone took 0.2 to 1.8 s a
 * frame), so the camera rate mainly sets how long each picture is exposed. Plain Java, unit-tested on the PC.
 */
final class LiveFps {
    static final int[] STEPS = {10, 15, 30, 45, 60};
    static final int MIN = 5, MAX = 120;

    private LiveFps() {}

    /** the camera range (lo[i], hi[i]) for n FPS: the top rate nearest n; on a tie the faster, then the steadier
     *  (higher lowest rate); -1 = the camera lists none */
    static int pick(int[] lo, int[] hi, int n) {
        int best = -1;
        for (int i = 0; i < hi.length; i++) {
            if (best < 0) { best = i; continue; }
            int d = Math.abs(hi[i] - n), bd = Math.abs(hi[best] - n);
            if (d < bd || d == bd && (hi[i] > hi[best] || hi[i] == hi[best] && lo[i] > lo[best])) best = i;
        }
        return best;
    }

    /** the choices: STEPS plus the top rates the camera lists (hi), within MIN..MAX, in order, each once */
    static int[] steps(int[] hi) {
        java.util.TreeSet<Integer> s = new java.util.TreeSet<>();
        for (int k : STEPS) s.add(k);
        for (int h : hi) if (h >= MIN && h <= MAX) s.add(h);
        int[] out = new int[s.size()];
        int i = 0;
        for (int k : s) out[i++] = k;
        return out;
    }

    /** the shortest time between the starts of two read Live frames for n FPS (0 = Auto: as fast as the phone reads) */
    static int gapMs(int n) { return n > 0 ? 1000 / n : 0; }

    /** the saved choice: "30" (or "30-30" from the first build of 10 Dec) -> 30; Auto or out of MIN..MAX -> 0 */
    static int parse(String s) {
        if (s == null || s.isEmpty()) return 0;
        try {
            int n = Integer.parseInt(s.substring(s.indexOf('-') + 1));
            if (n >= MIN && n <= MAX) return n;
        } catch (NumberFormatException e) { /* Auto */ }
        return 0;
    }
}
