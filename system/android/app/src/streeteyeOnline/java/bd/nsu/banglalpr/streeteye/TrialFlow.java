package bd.nsu.banglalpr.streeteye;

import java.util.HashMap;
import java.util.Map;

/**
 * Street Eye 1.3 (16 Dec 2026): one trial check against the server. Plain Java over {@link Server}, so the whole flow is
 * unit-tested on the PC with a fake server; on the phone {@link FirestoreServer} is the server.
 * <ol>
 * <li>sign in anonymously (the same user id each time; no login screen);</li>
 * <li>read config/app;</li>
 * <li>read this phone's device document (id = the user id);</li>
 * <li>registered: report in (last_seen = the server's time; model and app version) and read it back: the server's time
 *     of this check, for the expiry;<br>
 *     not registered: read the device counter. Full (and not unlimited) = "device limit full", nothing written. Else
 *     register (own document + counter +1, one batch) and read it back.</li>
 * </ol>
 * Every read comes from the server, never a cache. Any error (no network, timeout, quota, a refused write, a missing or
 * bad document) = no answer: the caller keeps its last state, so an error never locks.
 */
final class TrialFlow {
    private TrialFlow() { }

    /** the server; times in returned documents are ms since 1970 UTC (Long), whole numbers are Long */
    interface Server {
        /** the anonymous user id (signs in only the first time) */
        String signIn() throws Exception;
        /** config/app, null = no such document */
        Map<String, Object> config() throws Exception;
        /** devices/{uid}, null = not registered */
        Map<String, Object> device(String uid) throws Exception;
        /** stats/devices, null = no such document */
        Map<String, Object> stats() throws Exception;
        /** one batch: devices/{uid} = fields + first_seen = last_seen = server time; stats/devices count + 1 */
        void register(String uid, Map<String, Object> fields) throws Exception;
        /** devices/{uid}: fields + last_seen = server time */
        void touch(String uid, Map<String, Object> fields) throws Exception;
    }

    static final class Outcome {
        final boolean answered;            // the server answered every step: decision holds
        final String decision;             // TrialRules.* (answered only)
        final String error;                // why there is no answer (log only; never a lock)
        final Long serverNow;              // the server's time of this check (null: nothing written)
        final TrialRules.Config config;    // answered only
        final long count;                  // the device counter, -1 = not read

        private Outcome(boolean answered, String decision, String error, Long serverNow, TrialRules.Config config, long count) {
            this.answered = answered; this.decision = decision; this.error = error; this.serverNow = serverNow;
            this.config = config; this.count = count;
        }

        static Outcome answer(String decision, Long serverNow, TrialRules.Config c, long count) {
            return new Outcome(true, decision, null, serverNow, c, count);
        }

        static Outcome noAnswer(String why) { return new Outcome(false, null, why, null, null, -1); }
    }

    static Outcome run(Server s, String deviceId, String model, String appVersion) {
        try {
            String uid = s.signIn();
            if (uid == null || uid.isEmpty()) return Outcome.noAnswer("no user id");
            TrialRules.Config c = TrialRules.Config.of(s.config());
            if (c == null) return Outcome.noAnswer("no or bad config");
            Map<String, Object> dev = s.device(uid);
            long count = -1;
            Map<String, Object> f = new HashMap<>();
            f.put("model", model);
            f.put("app_version", appVersion);
            if (dev == null) {
                Map<String, Object> st = s.stats();
                Object n = st == null ? null : st.get("count");
                if (!(n instanceof Long) || (Long) n < 0) return Outcome.noAnswer("no or bad counter");
                count = (Long) n;
                if (!c.unlimited && count >= c.maxDevices)           // the server says: full; nothing is written
                    return Outcome.answer(TrialRules.decide(c, false, false, null, count), null, c, count);
                f.put("device_id", deviceId);
                s.register(uid, f);
            } else {
                s.touch(uid, f);
            }
            dev = s.device(uid);
            if (dev == null) return Outcome.noAnswer("device document missing after the write");
            Object t = dev.get("last_seen"), b = dev.get("is_blocked");
            if (!(t instanceof Long)) return Outcome.noAnswer("no server time");
            if (b != null && !(b instanceof Boolean)) return Outcome.noAnswer("bad is_blocked");
            long now = (Long) t;
            return Outcome.answer(TrialRules.decide(c, true, Boolean.TRUE.equals(b), now, count), now, c, count);
        } catch (Exception e) {
            return Outcome.noAnswer(e.getClass().getSimpleName());
        }
    }
}
