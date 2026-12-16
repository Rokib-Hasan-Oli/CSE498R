package bd.nsu.banglalpr.streeteye;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import bd.nsu.banglalpr.core.Vocab;

/**
 * Street Eye 1.3 unit tests on the PC (16 Dec 2026): the 45 s Live rule (PlateKey, LiveBest's confidence step) and the
 * online trial check: the lock decision (TrialRules), one check against a fake server (TrialFlow: every path and an
 * error at every step), the kept state (TrialState: errors never lock, re-enabled = unlocked, kept across a restart)
 * and when checks run (TrialPacer). No Android and no Firebase: these classes are plain Java.
 *   javac -encoding UTF-8 -nowarn -cp "D:/498R/_android/sdk/platforms/android-34/android.jar;D:/498R/_android/dl/onnxruntime-1.20.0.jar"
 *         -sourcepath "../app/src/main/java;../app/src/streeteye/java;../app/src/streeteyeOnline/java;../app/build/generated/source/buildConfig/streeteye/release"
 *         -d out/ut src/streeteye/OnlineUnitTest.java
 *   java -cp "out/ut;D:/498R/_android/sdk/platforms/android-34/android.jar" bd.nsu.banglalpr.streeteye.OnlineUnitTest
 */
public class OnlineUnitTest {
    static int run, failed;

    static void check(String name, boolean ok) {
        run++;
        System.out.println((ok ? "PASS  " : "FAIL  ") + name);
        if (!ok) failed++;
    }

    // ------------------------------------------------------------------------------------------ a fake server
    static final long DAY = 86_400_000L;

    /** behaves like the Firestore rules: register only when not registered and within the limit; times = serverNow */
    static final class Fake implements TrialFlow.Server {
        String uid = "uid-A";
        Map<String, Object> config = cfg(true, false, 1_000 * DAY, false, 2);
        Map<String, Object> stats = map("count", 0L);
        final Map<String, Map<String, Object>> devices = new HashMap<>();
        long serverNow = 500 * DAY;
        String failAt;                       // signIn, config, device, stats, register, touch, device2
        final List<String> calls = new ArrayList<>();
        int deviceReads;

        void fail(String step) throws Exception { if (step.equals(failAt)) throw new java.io.IOException("no network at " + step); }

        @Override public String signIn() throws Exception { calls.add("signIn"); fail("signIn"); return uid; }
        @Override public Map<String, Object> config() throws Exception { calls.add("config"); fail("config"); return config == null ? null : new HashMap<>(config); }
        @Override public Map<String, Object> stats() throws Exception { calls.add("stats"); fail("stats"); return stats == null ? null : new HashMap<>(stats); }
        @Override public Map<String, Object> device(String u) throws Exception {
            calls.add("device");
            fail(++deviceReads == 1 ? "device" : "device2");
            Map<String, Object> d = devices.get(u);
            return d == null ? null : new HashMap<>(d);
        }
        @Override public void register(String u, Map<String, Object> f) throws Exception {
            calls.add("register");
            fail("register");
            if (devices.containsKey(u)) throw new IllegalStateException("PERMISSION_DENIED: exists");
            long n = (Long) stats.get("count") + 1;
            if (!(Boolean) config.get("unlimited_devices") && n > (Long) config.get("max_devices")) throw new IllegalStateException("PERMISSION_DENIED: full");
            Map<String, Object> d = new HashMap<>(f);
            d.put("first_seen", serverNow);
            d.put("last_seen", serverNow);
            devices.put(u, d);
            stats.put("count", n);
        }
        @Override public void touch(String u, Map<String, Object> f) throws Exception {
            calls.add("touch");
            fail("touch");
            Map<String, Object> d = devices.get(u);
            if (d == null) throw new IllegalStateException("NOT_FOUND");
            d.putAll(f);
            d.put("last_seen", serverNow);
        }

        Fake registered(Boolean blocked) {
            Map<String, Object> d = map("device_id", "a1b2", "model", "Pixel", "app_version", "1.2", "first_seen", 1L, "last_seen", 1L);
            if (blocked != null) d.put("is_blocked", blocked);
            devices.put(uid, d);
            stats.put("count", (Long) stats.get("count") + 1);
            return this;
        }
    }

    static Map<String, Object> map(Object... kv) {
        Map<String, Object> m = new HashMap<>();
        for (int i = 0; i < kv.length; i += 2) m.put((String) kv[i], kv[i + 1]);
        return m;
    }

    static Map<String, Object> cfg(boolean active, boolean lifetime, long expires, boolean unlimited, long max) {
        return map("is_active", active, "lifetime", lifetime, "expires_at", expires, "unlimited_devices", unlimited, "max_devices", max);
    }

    static TrialFlow.Outcome go(Fake f) { return TrialFlow.run(f, "a1b2c3d4e5f60718", "Google Pixel 7", "1.3 (V5 engine)"); }

    static boolean is(TrialFlow.Outcome o, String decision) { return o.answered && decision.equals(o.decision); }

    public static void main(String[] args) {
        plateKey();
        liveBest();
        rules();
        flow();
        state();
        pacer();
        System.out.println("Street Eye 1.3 unit tests: " + (run - failed) + " of " + run + " passed");
        if (failed > 0) System.exit(1);
    }

    // ------------------------------------------------------------------------------------------ PlateKey
    static void plateKey() {
        check("key: Bangla digits -> English, no spaces or dashes", PlateKey.of("ঢাকা মেট্রো-গ ১২-৩৪৫৬").equals("ঢাকামেট্রোগ123456"));
        check("key: the same plate in Bangla or English digits, with or without separators",
                PlateKey.of("ঢাকা মেট্রো গ 12 3456").equals(PlateKey.of("ঢাকা মেট্রো-গ ১২-৩৪৫৬"))
                        && PlateKey.of("ঢাকামেট্রো-গ১২৩৪৫৬").equals(PlateKey.of("ঢাকা  মেট্রো - গ  ১২ - ৩৪৫৬")));
        check("key: every Bangla digit", PlateKey.of("০১২৩৪৫৬৭৮৯").equals("0123456789"));
        check("key: en dash, em dash, minus, other dashes", PlateKey.of("১২–৩৪—৫৬−৭‐৮‑৯").equals("123456789"));
        check("key: tab, new line, no-break space", PlateKey.of("ঢাকা\tমেট্রো\nগ\u00A0১২").equals("ঢাকামেট্রোগ12"));
        check("key: . : , _ dropped like the engine's own key", PlateKey.of("১২.৩৪:৫৬,৭_৮").equals("12345678"));
        check("key: letters kept (different plates stay apart)", !PlateKey.of("ঢাকা মেট্রো-গ ১২-৩৪৫৬").equals(PlateKey.of("ঢাকা মেট্রো-ঘ ১২-৩৪৫৬"))
                && !PlateKey.of("ঢাকা মেট্রো-গ ১২-৩৪৫৬").equals(PlateKey.of("ঢাকা মেট্রো-গ ১২-৩৪৫৭")));
        check("key: null and empty", PlateKey.of(null).isEmpty() && PlateKey.of("").isEmpty() && PlateKey.of(" - ").isEmpty());
        check("key: the same twice (idempotent)", PlateKey.of(PlateKey.of("চট্ট মেট্রো-হ ১১-০৯৮৭")).equals(PlateKey.of("চট্ট মেট্রো-হ ১১-০৯৮৭")));
        check("key: Unicode forms of য় are one key", PlateKey.of("\u09DF").equals(PlateKey.of("\u09AF\u09BC")));
        String text = "ঢাকা মেট্রো-গ ১২-৩৪৫৬";
        PlateKey.of(text);
        check("key: the plate text itself is not changed (stored text stays Bangla)", text.equals("ঢাকা মেট্রো-গ ১২-৩৪৫৬"));
        String[] plates = {"ঢাকা মেট্রো-গ ১২-৩৪৫৬", "ঢাকা মেট্রো-গ 12-3456", "ঢাকা মেট্রো গ ১২ ৩৪৫৬", "খুলনা-ক ১১-০০০১", "খুলনা ক 11 0001", "সিলেট-থ ১৩-৫৫৫৫"};
        boolean same = true;
        for (String a : plates) for (String b : plates)
            if (Vocab.normText(a).equals(Vocab.normText(b)) != PlateKey.of(a).equals(PlateKey.of(b))) same = false;
        check("key: groups plates exactly like the engine's vote key (Vocab.normText)", same);
        check("key: works on the vote key too (LiveBest gets FrameVote's key)", PlateKey.of(Vocab.normText("ঢাকা মেট্রো-গ 12-3456")).equals("ঢাকামেট্রোগ123456"));
    }

    // ------------------------------------------------------------------------------------------ LiveBest, 1.3
    static void liveBest() {
        check("45 s: the window", LiveBest.WINDOW_MS == 45_000);
        LiveBest b = new LiveBest();
        check("45 s: one record for the Bangla and the English-digit spelling",
                b.offer("ঢাকা মেট্রো-গ ১২-৩৪৫৬", true, false, 0.85f, 900, "verified", 0) == LiveBest.NEW
                        && b.offer("ঢাকা মেট্রো গ 12 3456", true, false, 0.85f, 900, "verified", 1_000) == LiveBest.BETTER   // Verified 2
                        && b.verified("ঢাকামেট্রোগ123456", 1_000) == 2 && b.rec("ঢাকা মেট্রো-গ ১২-৩৪৫৬", 1_000).grade == 2);
        check("45 s: the kept key is the normalized one", b.rec("ঢাকা মেট্রো-গ ১২-৩৪৫৬", 1_000).key.equals("ঢাকামেট্রোগ123456"));
        b.offer("ঢাকা মেট্রো-গ ১২-৩৪৫৬", true, false, 0.85f, 900, "verified", 2_000);                                 // Verified 3
        check("45 s: still the same record at 44.999 s", b.offer("ঢাকা মেট্রো-গ ১২-৩৪৫৬", true, false, 0.85f, 900, "verified", 44_999) == LiveBest.NONE);
        check("45 s: a new record at 45 s", b.offer("ঢাকা মেট্রো-গ ১২-৩৪৫৬", true, false, 0.85f, 900, "verified", 45_000) == LiveBest.NEW
                && b.rec("ঢাকা মেট্রো-গ ১২-৩৪৫৬", 45_000).grade == 1);
        check("45 s: the old 20 s rule no longer splits a plate", first("P", false, 0.9f, 900)
                .offer("P", true, false, 0.9f, 900, "verified", 25_000) != LiveBest.NEW);
        check("45 s: two plates in the same 45 s are two records", new LiveBest().offer("খুলনা-ক ১১-০০০১", true, false, 0.9f, 900, "verified", 0) == LiveBest.NEW);

        LiveBest c = new LiveBest();                        // a record at Verified 3, confidence 0.85, sharpness 1000
        c.offer("X", true, false, 0.85f, 1000, "verified", 0);
        c.offer("X", true, false, 0.85f, 1000, "verified", 100);
        c.offer("X", true, false, 0.85f, 1000, "verified", 200);
        check("conf: setup at Verified 3", c.rec("X", 200).grade == 3 && Math.abs(c.rec("X", 200).conf - 0.85f) < 1e-6);
        check("conf: same grade, clearly surer (+0.03) wins even when less sharp", c.offer("X", true, false, 0.88f, 600, "verified", 300) == LiveBest.BETTER
                && Math.abs(c.rec("X", 300).conf - 0.88f) < 1e-6 && c.rec("X", 300).sharp == 600);
        check("conf: same grade, clearly less sure (-0.03) loses even when twice as sharp", c.offer("X", true, false, 0.85f, 1200, "verified", 400) == LiveBest.NONE);
        check("conf: exactly +0.02 counts as surer", c.offer("X", true, false, 0.90f, 100, "verified", 500) == LiveBest.BETTER);
        check("conf: about as sure (+0.01): 15 % sharper wins", c.offer("X", true, false, 0.91f, 115, "verified", 600) == LiveBest.BETTER);
        check("conf: about as sure (-0.01): 10 % sharper does not win", c.offer("X", true, false, 0.90f, 126, "verified", 700) == LiveBest.NONE);
        check("conf: about as sure (-0.01): 15 % sharper wins", c.offer("X", true, false, 0.90f, 133, "verified", 800) == LiveBest.BETTER);
        check("conf: grade still comes first (Verified 2 at 0.60 beats Verified 1 at 0.95)", first("G", false, 0.95f, 900)
                .offer("G", true, false, 0.60f, 100, "verified", 1_000) == LiveBest.BETTER);
        check("conf: a blurry reading never beats a sharp Verified one, whatever its confidence", first("H", false, 0.50f, 900)
                .offer("H", true, true, 0.99f, 5_000, "verified", 1_000) == LiveBest.NONE);
        LiveBest n = new LiveBest();                        // same grade (other readings): only sharpness can decide
        n.offer("N", false, false, Float.NaN, 1000, "likely", 0);
        check("conf: unknown confidence falls back to sharpness", n.offer("N", false, false, Float.NaN, 1100, "likely", 1) == LiveBest.NONE
                && n.offer("N", false, false, Float.NaN, 1150, "likely", 2) == LiveBest.BETTER
                && n.offer("N", false, false, 0.99f, 1200, "likely", 3) == LiveBest.NONE     // kept one unknown: sharpness
                && n.offer("N", false, false, 0.99f, 1323, "likely", 4) == LiveBest.BETTER);
        check("conf: better() order", LiveBest.better(2, 0.1f, 1, rec(1, 0.99f, 1e9)) && !LiveBest.better(1, 0.99f, 1e9, rec(2, 0.1f, 1))
                && LiveBest.better(3, 0.9f, 1, rec(3, 0.8f, 1e9)) && !LiveBest.better(3, 0.8f, 1e9, rec(3, 0.9f, 1))
                && LiveBest.better(3, 0.9f, 1150, rec(3, 0.9f, 1000)) && !LiveBest.better(3, 0.9f, 1149, rec(3, 0.9f, 1000)));
    }

    /** a LiveBest with one Verified reading of key at time 0 */
    static LiveBest first(String key, boolean blurry, float conf, double sharp) {
        LiveBest b = new LiveBest();
        b.offer(key, true, blurry, conf, sharp, "verified", 0);
        return b;
    }

    static LiveBest.Rec rec(int grade, float conf, double sharp) {
        LiveBest.Rec r = new LiveBest.Rec("k", 0);
        r.grade = grade; r.conf = conf; r.sharp = sharp;
        return r;
    }

    // ------------------------------------------------------------------------------------------ TrialRules
    static void rules() {
        long exp = 1_000;
        String[] names = {"blocked", "off", "expired", "full"};
        int all = 0, ok = 0;
        for (int mask = 0; mask < 16; mask++) for (boolean registered : new boolean[]{true, false}) {
            boolean blocked = (mask & 1) != 0, off = (mask & 2) != 0, expired = (mask & 4) != 0, full = (mask & 8) != 0;
            TrialRules.Config c = new TrialRules.Config(!off, false, exp, false, 5);
            Long now = registered ? (expired ? exp : exp - 1) : null;        // a phone not registered wrote nothing
            long count = full ? 5 : 4;
            String want = registered && blocked ? TrialRules.BLOCKED : off ? TrialRules.INACTIVE
                    : registered && expired ? TrialRules.EXPIRED : !registered && full ? TrialRules.LIMIT_FULL : TrialRules.OK;
            all++;
            if (want.equals(TrialRules.decide(c, registered, blocked, now, count))) ok++;
            else System.out.println("  rules case " + mask + " registered=" + registered + " " + java.util.Arrays.toString(names));
        }
        check("rules: all 32 cases follow blocked > off > expired > limit full", ok == all);
        TrialRules.Config c = new TrialRules.Config(true, false, 1_000, false, 2);
        check("rules: expiry at exactly the server time = expired", TrialRules.EXPIRED.equals(TrialRules.decide(c, true, false, 1_000L, -1))
                && TrialRules.OK.equals(TrialRules.decide(c, true, false, 999L, -1)));
        check("rules: lifetime ignores the expiry", TrialRules.OK.equals(TrialRules.decide(new TrialRules.Config(true, true, 1, false, 2), true, false, 9_999_999L, -1)));
        check("rules: a registered phone keeps working when the limit is lowered", TrialRules.OK.equals(TrialRules.decide(new TrialRules.Config(true, false, 1_000, false, 0), true, false, 5L, 9)));
        check("rules: unlimited = never full", TrialRules.OK.equals(TrialRules.decide(new TrialRules.Config(true, false, 1_000, true, 0), false, false, null, 99)));
        check("rules: max 0 (not unlimited) = full for a new phone", TrialRules.LIMIT_FULL.equals(TrialRules.decide(new TrialRules.Config(true, false, 1_000, false, 0), false, false, null, 0)));
        check("rules: no server time = expiry not judged", TrialRules.OK.equals(TrialRules.decide(new TrialRules.Config(true, false, 0, true, 1), false, false, null, 0)));
        check("rules: locks()", TrialRules.locks(TrialRules.BLOCKED) && TrialRules.locks(TrialRules.INACTIVE) && TrialRules.locks(TrialRules.EXPIRED)
                && TrialRules.locks(TrialRules.LIMIT_FULL) && !TrialRules.locks(TrialRules.OK) && !TrialRules.locks(null) && !TrialRules.locks(""));
        check("config: a good document", TrialRules.Config.of(cfg(true, false, 5L, false, 3L)) != null);
        check("config: extra fields are ignored", TrialRules.Config.of(with(cfg(true, false, 5L, false, 3L), "updated_at", 7L)) != null);
        check("config: bad data = no settings", TrialRules.Config.of(null) == null
                && TrialRules.Config.of(with(cfg(true, false, 5L, false, 3L), "is_active", "yes")) == null
                && TrialRules.Config.of(with(cfg(true, false, 5L, false, 3L), "max_devices", 2.0)) == null
                && TrialRules.Config.of(with(cfg(true, false, 5L, false, 3L), "max_devices", -1L)) == null
                && TrialRules.Config.of(with(cfg(true, false, 5L, false, 3L), "expires_at", "2027-01-01")) == null
                && TrialRules.Config.of(without(cfg(true, false, 5L, false, 3L), "lifetime")) == null
                && TrialRules.Config.of(without(cfg(true, false, 5L, false, 3L), "unlimited_devices")) == null);
    }

    static Map<String, Object> with(Map<String, Object> m, String k, Object v) { m.put(k, v); return m; }
    static Map<String, Object> without(Map<String, Object> m, String k) { m.remove(k); return m; }

    // ------------------------------------------------------------------------------------------ TrialFlow
    static void flow() {
        Fake f = new Fake();
        TrialFlow.Outcome o = go(f);
        check("flow: a new phone registers (room left) and is open", is(o, TrialRules.OK) && f.devices.containsKey("uid-A")
                && (Long) f.stats.get("count") == 1 && o.serverNow == 500 * DAY);
        check("flow: new phone steps = sign in, config, own document, counter, register, read back",
                f.calls.equals(List.of("signIn", "config", "device", "stats", "register", "device")));
        check("flow: it sends ANDROID_ID, model and app version only (no plate, photo or place)",
                f.devices.get("uid-A").keySet().equals(java.util.Set.of("device_id", "model", "app_version", "first_seen", "last_seen"))
                        && "a1b2c3d4e5f60718".equals(f.devices.get("uid-A").get("device_id")));

        Fake g = new Fake().registered(null);
        o = go(g);
        check("flow: a registered phone reports in (last seen = server time) and is open", is(o, TrialRules.OK)
                && g.calls.equals(List.of("signIn", "config", "device", "touch", "device")) && (Long) g.devices.get("uid-A").get("last_seen") == 500 * DAY);
        check("flow: the report-in updates app version and model", "1.3 (V5 engine)".equals(g.devices.get("uid-A").get("app_version"))
                && "Google Pixel 7".equals(g.devices.get("uid-A").get("model")));
        check("flow: a registered phone does not read or change the counter", (Long) g.stats.get("count") == 1 && !g.calls.contains("stats"));

        check("flow: blocked = locked (blocked)", is(go(new Fake().registered(true)), TrialRules.BLOCKED));
        check("flow: is_blocked false = open", is(go(new Fake().registered(false)), TrialRules.OK));
        Fake h = new Fake().registered(true);
        h.config = cfg(false, false, 1, false, 2);
        check("flow: blocked + switched off + expired = blocked (first in order)", is(go(h), TrialRules.BLOCKED));
        Fake i = new Fake().registered(null);
        i.config = cfg(false, false, 1, false, 2);
        check("flow: switched off (+ expired) = locked (switched off)", is(go(i), TrialRules.INACTIVE));
        Fake j = new Fake().registered(null);
        j.config = cfg(true, false, 500 * DAY, false, 2);
        check("flow: expiry = the server time of this check -> expired", is(go(j), TrialRules.EXPIRED));
        j.config = cfg(true, false, 500 * DAY + 1, false, 2);
        check("flow: 1 ms before the expiry = open", is(go(j), TrialRules.OK));
        Fake k = new Fake().registered(null);
        k.config = cfg(true, true, 1, false, 2);
        check("flow: lifetime = open after the expiry date", is(go(k), TrialRules.OK));

        long phone = System.currentTimeMillis();
        Fake p1 = new Fake().registered(null);
        p1.config = cfg(true, false, phone + 10 * DAY, false, 2);       // the phone clock says 10 days left...
        p1.serverNow = phone + 10 * DAY + 1;                             // ...the server says it is over
        Fake p2 = new Fake().registered(null);
        p2.config = cfg(true, false, phone - 10 * DAY, false, 2);       // the phone clock says over (e.g. set ahead)...
        p2.serverNow = phone - 10 * DAY - 1;                             // ...the server says not yet
        check("flow: the server's time decides, not the phone clock", is(go(p1), TrialRules.EXPIRED) && is(go(p2), TrialRules.OK));

        Fake full = new Fake();
        full.stats = map("count", 2L);
        o = go(full);
        check("flow: limit full (2 of 2) and not registered = locked (limit full), nothing written", is(o, TrialRules.LIMIT_FULL)
                && !full.calls.contains("register") && o.serverNow == null && o.count == 2 && !full.devices.containsKey("uid-A"));
        Fake fullOff = new Fake();
        fullOff.stats = map("count", 2L);
        fullOff.config = cfg(false, false, 1_000 * DAY, false, 2);
        check("flow: limit full + switched off = switched off", is(go(fullOff), TrialRules.INACTIVE));
        Fake fullReg = new Fake().registered(null);
        fullReg.stats = map("count", 2L);
        check("flow: limit full but this phone registered = open", is(go(fullReg), TrialRules.OK));
        Fake unl = new Fake();
        unl.stats = map("count", 7L);
        unl.config = cfg(true, false, 1_000 * DAY, true, 2);
        check("flow: unlimited devices = registers past max", is(go(unl), TrialRules.OK) && (Long) unl.stats.get("count") == 8);
        Fake zero = new Fake();
        zero.config = cfg(true, false, 1_000 * DAY, false, 0);
        check("flow: max 0 = a new phone is locked (limit full)", is(go(zero), TrialRules.LIMIT_FULL));
        Fake back = new Fake();
        back.stats = map("count", 1L);                                   // the admin removed this phone (count -1)
        check("flow: a removed phone registers again when there is room", is(go(back), TrialRules.OK) && (Long) back.stats.get("count") == 2);

        String[] steps = {"signIn", "config", "device", "stats", "register", "device2"};
        boolean allNo = true;
        for (String s : steps) { Fake e = new Fake(); e.failAt = s; if (go(e).answered) allNo = false; }
        for (String s : new String[]{"signIn", "config", "device", "touch", "device2"}) { Fake e = new Fake().registered(true); e.failAt = s; if (go(e).answered) allNo = false; }
        check("flow: an error at any step (new or registered phone) = no answer (never a lock)", allNo);
        Fake e1 = new Fake();
        e1.failAt = "device2";
        TrialFlow.Outcome eo = go(e1);
        check("flow: no answer says why (for the log)", !eo.answered && eo.error != null && eo.error.contains("IOException") && eo.decision == null);
        Fake noCfg = new Fake();
        noCfg.config = null;
        check("flow: not seeded (no config) = no answer", !go(noCfg).answered);
        Fake badCfg = new Fake();
        badCfg.config.put("max_devices", "ten");
        check("flow: bad config = no answer", !go(badCfg).answered);
        Fake noStats = new Fake();
        noStats.stats = null;
        check("flow: no counter (new phone) = no answer", !go(noStats).answered);
        Fake badStats = new Fake();
        badStats.stats = map("count", -1L);
        Fake badStats2 = new Fake();
        badStats2.stats = map("count", "3");
        check("flow: bad counter = no answer", !go(badStats).answered && !go(badStats2).answered);
        Fake race = new Fake();
        race.stats = map("count", 1L);
        race.config = cfg(true, false, 1_000 * DAY, false, 2);
        TrialFlow.Server raced = new TrialFlow.Server() {                 // another phone took the last place meanwhile
            public String signIn() throws Exception { return race.signIn(); }
            public Map<String, Object> config() throws Exception { return race.config(); }
            public Map<String, Object> device(String u) throws Exception { return race.device(u); }
            public Map<String, Object> stats() throws Exception { return race.stats(); }
            public void register(String u, Map<String, Object> f2) throws Exception { race.stats.put("count", 2L); race.register(u, f2); }
            public void touch(String u, Map<String, Object> f2) throws Exception { race.touch(u, f2); }
        };
        check("flow: registration refused by the rules (race for the last place) = no answer, not a lock",
                !TrialFlow.run(raced, "x", "m", "v").answered);
        Fake gone = new Fake().registered(null);
        TrialFlow.Server vanish = new TrialFlow.Server() {                // the admin removed it between report-in and read-back
            public String signIn() throws Exception { return gone.signIn(); }
            public Map<String, Object> config() throws Exception { return gone.config(); }
            public Map<String, Object> device(String u) throws Exception { Map<String, Object> d = gone.device(u); if (gone.deviceReads > 1) return null; return d; }
            public Map<String, Object> stats() throws Exception { return gone.stats(); }
            public void register(String u, Map<String, Object> f2) throws Exception { gone.register(u, f2); }
            public void touch(String u, Map<String, Object> f2) throws Exception { gone.touch(u, f2); }
        };
        check("flow: own document gone after the write = no answer", !TrialFlow.run(vanish, "x", "m", "v").answered);
        Fake noTime = new Fake().registered(null);
        TrialFlow.Server dropTime = new TrialFlow.Server() {
            public String signIn() throws Exception { return noTime.signIn(); }
            public Map<String, Object> config() throws Exception { return noTime.config(); }
            public Map<String, Object> device(String u) throws Exception { Map<String, Object> d = noTime.device(u); if (noTime.deviceReads > 1) d.remove("last_seen"); return d; }
            public Map<String, Object> stats() throws Exception { return noTime.stats(); }
            public void register(String u, Map<String, Object> f2) throws Exception { noTime.register(u, f2); }
            public void touch(String u, Map<String, Object> f2) throws Exception { noTime.touch(u, f2); }
        };
        check("flow: no server time in the answer = no answer", !TrialFlow.run(dropTime, "x", "m", "v").answered);
        Fake oddBlock = new Fake().registered(null);
        oddBlock.devices.get("uid-A").put("is_blocked", "true");
        check("flow: is_blocked not true/false = no answer (bad data never locks)", !go(oddBlock).answered);
        Fake noUid = new Fake();
        noUid.uid = "";
        check("flow: no user id = no answer", !go(noUid).answered);
    }

    // ------------------------------------------------------------------------------------------ TrialState
    static void state() {
        TrialState s = TrialState.NEW;
        check("state: a new install is open", !s.locked && s.reason.isEmpty());
        TrialFlow.Outcome none = TrialFlow.Outcome.noAnswer("IOException");
        check("state: no answer changes nothing (open stays open)", s.after(none, 1) == s && s.after(null, 1) == s);
        TrialRules.Config c = new TrialRules.Config(true, false, 900, false, 2);
        TrialState locked = s.after(TrialFlow.Outcome.answer(TrialRules.BLOCKED, 777L, c, -1), 1234);
        check("state: an answer 'blocked' locks", locked.locked && locked.reason.equals(TrialRules.BLOCKED) && locked.serverTime == 777 && locked.answeredAt == 1234);
        TrialState t = locked;
        for (int n = 0; n < 10; n++) t = t.after(none, 2000 + n);
        check("state: offline for 10 checks: still locked (the lock persists offline)", t == locked && t.locked);
        TrialState open = t.after(TrialFlow.Outcome.answer(TrialRules.OK, 888L, c, -1), 3000);
        check("state: the admin re-enables: the next answer unlocks", !open.locked && open.reason.equals(TrialRules.OK) && open.serverTime == 888);
        TrialState full = open.after(TrialFlow.Outcome.answer(TrialRules.LIMIT_FULL, null, c, 2), 4000);
        check("state: limit full (no server time) keeps the last server time and the counts", full.locked && full.serverTime == 888 && full.count == 2 && full.max == 2);
        for (String d : new String[]{TrialRules.INACTIVE, TrialRules.EXPIRED, TrialRules.LIMIT_FULL, TrialRules.BLOCKED})
            if (!s.after(TrialFlow.Outcome.answer(d, 1L, c, 0), 1).locked) check("state: " + d + " locks", false);
        check("state: each lock answer locks", true);
        TrialState back = TrialState.fromMap(locked.toMap());
        check("state: kept and read back (a restart) = the same", back.locked == locked.locked && back.reason.equals(locked.reason)
                && back.serverTime == locked.serverTime && back.answeredAt == locked.answeredAt && back.expiresAt == locked.expiresAt
                && back.lifetime == locked.lifetime && back.unlimited == locked.unlimited && back.count == locked.count && back.max == locked.max);
        check("state: an empty store = open", !TrialState.fromMap(new HashMap<>()).locked && !TrialState.fromMap(null).locked);
        Map<String, Object> odd = new HashMap<>();
        odd.put("locked", "yes"); odd.put("reason", 5); odd.put("count", 3); odd.put("server_time", "x");
        TrialState o = TrialState.fromMap(odd);
        check("state: odd stored values = defaults (never locked by a broken file)", !o.locked && o.reason.isEmpty() && o.count == 3 && o.serverTime == 0);
    }

    // ------------------------------------------------------------------------------------------ TrialPacer
    static void pacer() {
        long H = 60 * 60_000L;
        TrialPacer p = new TrialPacer(H, 30_000);
        check("pacer: the launch check runs", p.begin(TrialPacer.LAUNCH, 1_000));
        check("pacer: one check at a time", !p.begin(TrialPacer.MANUAL, 1_100) && !p.begin(TrialPacer.NETWORK, 99_000) && p.running());
        p.end();
        check("pacer: network back within 30 s: no second check", !p.begin(TrialPacer.NETWORK, 30_999));
        check("pacer: network back after 30 s: check", p.begin(TrialPacer.NETWORK, 31_000));
        p.end();
        check("pacer: the timer waits 60 min after the last check", !p.begin(TrialPacer.TIMER, 31_000 + H - 2_000));
        check("pacer: the timer at 60 min", p.begin(TrialPacer.TIMER, 31_000 + H - 1_000));
        p.end();
        check("pacer: next timer in 60 min", p.untilNext(31_000 + H - 1_000) == H && p.untilNext(31_000 + 3 * H) == 0);
        check("pacer: Check again always runs", p.begin(TrialPacer.MANUAL, 31_000 + H));
        p.end();
        check("pacer: unknown reason = no check", !p.begin("other", 99 * H));
        TrialPacer q = new TrialPacer(H, 30_000);
        check("pacer: before any check the timer and network may run", q.untilNext(5) == 0 && q.begin(TrialPacer.NETWORK, 5));
        q.end();
        TrialPacer r = new TrialPacer(2 * 60_000L, 30_000);
        check("pacer: the emulator test build checks every 2 min", r.begin(TrialPacer.LAUNCH, 0) && r.untilNext(0) == 120_000);
    }
}
