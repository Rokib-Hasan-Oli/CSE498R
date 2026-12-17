package bd.nsu.banglalpr.streeteye;

/** Landscape support (10 Dec 2026), plain Java so the PC test can check it (desktop-test/src/RotTest.java).
 *  Camera frames are turned upright for the way the phone is HELD (its orientation sensor), so the unchanged models
 *  see upright plates even when the screen does not turn (auto-rotate off). The boxes are then turned to the way the
 *  SCREEN shows the preview. Rotations are Surface.ROTATION_0..3 (0, 1, 2, 3 = 0, 90, 180, 270 degrees). */
final class Rot {
    private Rot() { }

    static int deg(int surfaceRotation) { return ((surfaceRotation % 4) + 4) % 4 * 90; }

    /** OrientationEventListener degrees (0 = upright, 90 = turned right, ...) to the target rotation CameraX wants;
     *  -1 = unknown (lying flat, or no sensor as in BlueStacks: then the screen's rotation is used) */
    static int fromOrientation(int degrees) {
        if (degrees < 0) return -1;
        int d = degrees % 360;
        if (d >= 45 && d < 135) return 3;        // ROTATION_270
        if (d >= 135 && d < 225) return 2;       // ROTATION_180
        if (d >= 225 && d < 315) return 1;       // ROTATION_90
        return 0;                                // ROTATION_0
    }

    /** a box (x1, y1, x2, y2) in a w x h frame, turned clockwise by k (0, 90, 180, 270) degrees together with the
     *  frame; returns {x1, y1, x2, y2, new width, new height} */
    static float[] box(float x1, float y1, float x2, float y2, int w, int h, int k) {
        k = ((k % 360) + 360) % 360;
        float[] a = pt(x1, y1, w, h, k), b = pt(x2, y2, w, h, k);
        boolean swap = k == 90 || k == 270;
        return new float[]{Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1]),
                swap ? h : w, swap ? w : h};
    }

    /** Street Eye 1.5 (17 Dec 2026): the EXIF orientation tag of a camera JPEG that must turn clockwise by turn degrees
     *  to stand upright (CameraX's rotation degrees): 1 = as it is, 6 = 90, 3 = 180, 8 = 270 */
    static int exifOrientation(int turn) {
        switch (((turn % 360) + 360) % 360) {
            case 90: return 6;
            case 180: return 3;
            case 270: return 8;
            default: return 1;
        }
    }

    static float[] pt(float x, float y, int w, int h, int k) {
        switch (k) {
            case 90: return new float[]{h - y, x};
            case 180: return new float[]{w - x, h - y};
            case 270: return new float[]{y, w - x};
            default: return new float[]{x, y};
        }
    }

    /** how far (clockwise) the screen's upright view is turned from the frame the engine read */
    static int frameToScreen(int frameRotationDegrees, int screenRotationDegrees) {
        return ((screenRotationDegrees - frameRotationDegrees) % 360 + 360) % 360;
    }
}
