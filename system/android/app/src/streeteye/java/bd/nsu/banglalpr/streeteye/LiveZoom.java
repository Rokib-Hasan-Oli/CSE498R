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
}
