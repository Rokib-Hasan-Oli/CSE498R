package bd.nsu.banglalpr.streeteye;

/**
 * Street Eye Live camera, "Moving cars" (11 Dec 2026, Street Eye only, BuildConfig.LIVE_V2). A moving car is blurred
 * mostly because the camera keeps the shutter open too long. When the phone's camera allows manual exposure
 * (Camera2 MANUAL_SENSOR), Live asks for a short exposure, 1/500 s, and raises the sensitivity (ISO) to keep the same
 * brightness. Where the light is too low for that even at the highest ISO, the shutter is eased back as far as 1/125 s;
 * darker still, the phone's own auto exposure and the V4/V5 night rules (light, night scene) take over again.
 * <p>"Light" here = exposure time (ns) x ISO, the brightness the auto exposure chose. While the shutter is set by hand
 * the camera no longer meters, so the frame's mean grey is kept where it was ({@link #adjust}).
 * Plain Java (unit-tested on the PC).
 */
final class Shutter {
    /** 1/500 s: the shutter asked for */
    static final long FAST_NS = 2_000_000L;
    /** 1/125 s: the longest it eases back to in dim light */
    static final long SLOWEST_NS = 8_000_000L;
    /** one step of the brightness feedback at most this often */
    static final long STEP_MS = 400;

    private Shutter() {}

    /** the auto exposure chose eAutoNs: worth setting the shutter by hand? (no when it is already about 1/500 s or shorter) */
    static boolean worth(long eAutoNs) { return eAutoNs > FAST_NS * 6 / 5; }

    /** the exposure {time ns, ISO} that gives this light within the camera's ranges, or null = too dark for 1/125 s at
     *  the highest ISO (use the phone's auto exposure) */
    static long[] pick(double light, long eMin, long eMax, int isoMin, int isoMax) {
        if (light <= 0 || isoMax <= 0) return null;
        long e = Math.max(FAST_NS, eMin);
        double iso = light / e;
        if (iso > isoMax) {                                  // dim: the highest ISO, a longer shutter
            iso = isoMax;
            e = (long) Math.ceil(light / isoMax);
            if (e > Math.min(SLOWEST_NS, eMax)) return null;
        } else if (iso < isoMin) {                           // very bright: the lowest ISO, an even shorter shutter
            iso = isoMin;
            e = Math.max(eMin, (long) (light / isoMin));
        }
        e = Math.max(eMin, Math.min(eMax, e));
        return new long[]{e, Math.round(iso)};
    }

    /** the grey to keep while the shutter is set by hand: the grey when it started, within 80..140 */
    static float want(float grey) { return Math.max(80f, Math.min(140f, grey)); }

    /** one feedback step: the frame's mean grey against the grey wanted (no change within 8 %, at most x0.7 .. x1.4) */
    static double adjust(double light, float grey, float want) {
        if (grey < 1f) return light * 1.4;
        double r = want / grey;
        if (Math.abs(r - 1) < 0.08) return light;
        return light * Math.max(0.7, Math.min(1.4, r));
    }

    /** 1/n s for the Live line (e.g. 2,000,000 ns = 500) */
    static long oneOver(long ns) { return ns <= 0 ? 0 : Math.round(1e9 / ns); }
}
