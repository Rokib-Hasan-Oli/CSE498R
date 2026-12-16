package bd.nsu.banglalpr.streeteye;

import java.util.Map;

/**
 * Street Eye 1.3 (16 Dec 2026): the trial lock decision from what the server said in one check. Plain Java,
 * unit-tested on the PC. The app locks ONLY on one of these answers; an error never locks ({@link TrialFlow}).
 * Order: this phone blocked > trial switched off > expired (server time) > device limit full (a phone not yet registered).
 */
final class TrialRules {
    private TrialRules() { }

    static final String OK = "ok", BLOCKED = "blocked", INACTIVE = "inactive", EXPIRED = "expired", LIMIT_FULL = "limit_full";

    /** config/app, the admin's settings, as read from the server (times in ms since 1970 UTC) */
    static final class Config {
        final boolean isActive, lifetime, unlimited;
        final long expiresAt, maxDevices;

        Config(boolean isActive, boolean lifetime, long expiresAt, boolean unlimited, long maxDevices) {
            this.isActive = isActive; this.lifetime = lifetime; this.expiresAt = expiresAt;
            this.unlimited = unlimited; this.maxDevices = maxDevices;
        }

        /** the settings in a server document, or null when one is missing or of the wrong type (bad data = no answer) */
        static Config of(Map<String, Object> m) {
            if (m == null) return null;
            Object a = m.get("is_active"), l = m.get("lifetime"), e = m.get("expires_at"), u = m.get("unlimited_devices"),
                    x = m.get("max_devices");
            if (!(a instanceof Boolean) || !(l instanceof Boolean) || !(u instanceof Boolean) || !(e instanceof Long)
                    || !(x instanceof Long) || (Long) x < 0) return null;
            return new Config((Boolean) a, (Boolean) l, (Long) e, (Boolean) u, (Long) x);
        }
    }

    /**
     * registered: this phone has its device document; blocked: its is_blocked; serverNow: the server's time of this
     * check (null when the phone wrote nothing: then the expiry is not judged); count: the device counter (read only for
     * a phone not yet registered). The phone clock is never used.
     */
    static String decide(Config c, boolean registered, boolean blocked, Long serverNow, long count) {
        if (registered && blocked) return BLOCKED;
        if (!c.isActive) return INACTIVE;
        if (!c.lifetime && serverNow != null && serverNow >= c.expiresAt) return EXPIRED;
        if (!registered && !c.unlimited && count >= c.maxDevices) return LIMIT_FULL;
        return OK;
    }

    static boolean locks(String decision) { return decision != null && !decision.isEmpty() && !OK.equals(decision); }
}
