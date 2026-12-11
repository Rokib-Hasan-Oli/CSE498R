package bd.nsu.banglalpr.streeteye;

/**
 * Street Eye Auto (user, 10 Dec 2026): when Live sees a plate it cannot verify, the app takes a full photo by itself
 * and reads it like Take photo. In the user's street videos a moving car was not verified in Live, but a photo of it
 * was read: a photo is 2048x1536 (about 2x the plate pixels of a 1280x720 Live frame) and is read with the full V5
 * engine. Only in the Street Eye Auto app (BuildConfig.AUTO_PHOTO); Street Eye itself has no auto photo.
 * The rules, plain Java so the PC unit test can check them.
 */
final class AutoPhoto {
    /** at least 3 s from the end of one auto photo to the next (each one pauses Live while it is read) */
    static final long GAP_MS = 3000;
    /** a number saved in the last 10 s (Live checks, the 3-frame rule or an earlier auto photo) is not saved again */
    static final long REPEAT_MS = 10_000;
    /** only a box the detector is fairly sure is a plate starts an auto photo (not a sign or a light) */
    static final float MIN_DET = 0.5f;

    private AutoPhoto() {}

    /** does this Live box ask for an auto photo? not Verified, a fairly sure plate box, its number not saved as Verified */
    static boolean wants(boolean verified, float detConf, int liveChecks) {
        return !verified && detConf >= MIN_DET && liveChecks == 0;
    }

    /** take an auto photo now? */
    static boolean due(boolean on, boolean wanted, boolean busy, boolean photoStream, long now, long lastEnd) {
        return on && wanted && !busy && photoStream && now - lastEnd >= GAP_MS;
    }

    /** save this plate from the auto photo? a valid reading whose number was not saved in the last 10 s */
    static boolean keep(boolean valid, int liveChecks, Long lastSaved, long now) {
        return valid && liveChecks == 0 && (lastSaved == null || now - lastSaved >= REPEAT_MS);
    }
}
