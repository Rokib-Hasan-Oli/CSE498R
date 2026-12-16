package bd.nsu.banglalpr.streeteye;

import java.util.HashMap;
import java.util.Map;

/**
 * Street Eye 1.3 (16 Dec 2026): what the phone keeps between checks ({@link TrialStore}): locked or not, why, and the
 * last answer (for the lock page). Only an answered check changes it; errors never do. Plain Java (PC-tested).
 */
final class TrialState {
    final boolean locked;
    final String reason;            // TrialRules.* of the last answer, "" = never answered
    final long serverTime;          // the server's time of the last answer that had one (0 = none)
    final long answeredAt;          // phone clock at the last answer, only to show "last checked"
    final long expiresAt;           // the trial end in the last answer (0 = unknown)
    final boolean lifetime, unlimited;
    final long count, max;          // the device counter and limit in the last answer (-1 = unknown)

    TrialState(boolean locked, String reason, long serverTime, long answeredAt, long expiresAt, boolean lifetime,
               boolean unlimited, long count, long max) {
        this.locked = locked; this.reason = reason == null ? "" : reason; this.serverTime = serverTime;
        this.answeredAt = answeredAt; this.expiresAt = expiresAt; this.lifetime = lifetime; this.unlimited = unlimited;
        this.count = count; this.max = max;
    }

    static final TrialState NEW = new TrialState(false, "", 0, 0, 0, false, false, -1, -1);

    /** the state after one check (phoneNow only for "last checked"); the same object when the server did not answer */
    TrialState after(TrialFlow.Outcome o, long phoneNow) {
        if (o == null || !o.answered || o.config == null) return this;
        return new TrialState(TrialRules.locks(o.decision), o.decision, o.serverNow != null ? o.serverNow : serverTime,
                phoneNow, o.config.expiresAt, o.config.lifetime, o.config.unlimited, o.count >= 0 ? o.count : count,
                o.config.maxDevices);
    }

    Map<String, Object> toMap() {
        Map<String, Object> m = new HashMap<>();
        m.put("locked", locked); m.put("reason", reason); m.put("server_time", serverTime); m.put("answered_at", answeredAt);
        m.put("expires_at", expiresAt); m.put("lifetime", lifetime); m.put("unlimited", unlimited); m.put("count", count);
        m.put("max", max);
        return m;
    }

    /** from the store; missing or odd values = the defaults (an empty store = never locked) */
    static TrialState fromMap(Map<String, ?> m) {
        if (m == null || m.isEmpty()) return NEW;
        return new TrialState(bool(m.get("locked")), m.get("reason") instanceof String ? (String) m.get("reason") : "",
                num(m.get("server_time"), 0), num(m.get("answered_at"), 0), num(m.get("expires_at"), 0),
                bool(m.get("lifetime")), bool(m.get("unlimited")), num(m.get("count"), -1), num(m.get("max"), -1));
    }

    private static boolean bool(Object o) { return o instanceof Boolean && (Boolean) o; }
    private static long num(Object o, long d) { return o instanceof Long ? (Long) o : o instanceof Integer ? (Integer) o : d; }
}
