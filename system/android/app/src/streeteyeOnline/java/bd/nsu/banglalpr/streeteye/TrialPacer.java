package bd.nsu.banglalpr.streeteye;

/**
 * Street Eye 1.3 (16 Dec 2026): when the trial check runs. On launch and on "Check again" always; by the timer once per
 * period (60 min) after the last check; when the network comes back at most once per minGapMs (30 s), so a flapping
 * network cannot start a storm of checks. One check at a time. Times: SystemClock.elapsedRealtime (not the phone clock,
 * which the user can change). Plain Java (PC-tested).
 */
final class TrialPacer {
    static final String LAUNCH = "launch", MANUAL = "manual", NETWORK = "network", TIMER = "timer";

    final long everyMs, minGapMs;
    private boolean running;
    private long lastStart = Long.MIN_VALUE;

    TrialPacer(long everyMs, long minGapMs) { this.everyMs = everyMs; this.minGapMs = minGapMs; }

    /** true = start a check now (then call {@link #end}) */
    synchronized boolean begin(String why, long now) {
        if (running) return false;
        boolean never = lastStart == Long.MIN_VALUE, go;
        if (LAUNCH.equals(why) || MANUAL.equals(why)) go = true;
        else if (NETWORK.equals(why)) go = never || now - lastStart >= minGapMs;
        else if (TIMER.equals(why)) go = never || now - lastStart >= everyMs - 1000;   // 1 s early is fine (timer jitter)
        else go = false;
        if (go) { running = true; lastStart = now; }
        return go;
    }

    synchronized void end() { running = false; }

    synchronized boolean running() { return running; }

    /** ms until the timer's next check */
    synchronized long untilNext(long now) {
        return lastStart == Long.MIN_VALUE ? 0 : Math.max(0, lastStart + everyMs - now);
    }
}
