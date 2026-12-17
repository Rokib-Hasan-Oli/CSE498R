package bd.nsu.banglalpr.streeteye;

/**
 * Zoom by hand on the camera page (user, 10 Dec 2026). The V4 auto zoom went to 2x and 4x on a far plate; in the
 * user's street video it then lost the passing car, and the frames there took up to 1.8 s. Now the user zooms with the
 * + and − buttons (these steps) or with two fingers, and the app never zooms by itself. Plain Java, unit-tested on the PC.
 */
final class LiveZoom {
    static final float MAX = 10f;
    static final float[] STEPS = {1f, 1.5f, 2f, 3f, 4f, 6f, 8f, 10f};

    private LiveZoom() {}

    /** the next step up (dir > 0) or down (dir < 0) from z; z itself when there is none */
    static float next(float z, int dir) {
        if (dir > 0) { for (float s : STEPS) if (s > z + 0.05f) return s; }
        else for (int i = STEPS.length - 1; i >= 0; i--) if (STEPS[i] < z - 0.05f) return STEPS[i];
        return z;
    }

    /** z kept within 1x (no wide lens: plates would only get smaller) and what the camera offers, at most MAX */
    static float clamp(float z, float camMin, float camMax) {
        float lo = lowest(camMin), hi = highest(camMin, camMax);
        return Math.max(lo, Math.min(hi, z));
    }

    static float lowest(float camMin) { return Math.max(1f, camMin); }

    static float highest(float camMin, float camMax) { return Math.max(lowest(camMin), Math.min(MAX, camMax)); }

    /** Street Eye 1.5, the zoom bar ({@link ZoomBar}): where z sits on the bar, 0 (left, lo) to 1 (right, hi), on a log
     *  scale, so 1x-2x gets as much room as 5x-10x */
    static float toPos(float z, float lo, float hi) {
        if (hi <= lo + 0.01f) return 0f;
        float t = (float) (Math.log(Math.max(z, lo) / lo) / Math.log(hi / lo));
        return Math.max(0f, Math.min(1f, t));
    }

    /** the zoom at a place on the bar (0..1), to 0.1x, kept within lo and hi */
    static float fromPos(float t, float lo, float hi) {
        if (hi <= lo + 0.01f) return lo;
        t = Math.max(0f, Math.min(1f, t));
        float z = Math.round((float) (lo * Math.exp(t * Math.log(hi / lo))) * 10f) / 10f;
        return Math.max(lo, Math.min(hi, z));
    }
}
