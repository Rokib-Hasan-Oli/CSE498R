import bd.nsu.banglalpr.core.FrameVote;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** PC test of the Live scan multi-frame vote (app/src/main/java/bd/nsu/banglalpr/core/FrameVote.java).
 *  Build and run from PowerShell in desktop-test (javac/java of D:/498R/_android/jdk17):
 *    javac -d out/fv ../app/src/main/java/bd/nsu/banglalpr/core/FrameVote.java src/FrameVoteTest.java
 *    java -cp out/fv FrameVoteTest
 *  Scripted frame sequences, not camera data: it checks the rule, not the accuracy. */
public class FrameVoteTest {
    static int fails = 0;

    static FrameVote.Obs<String> ob(float x, String text, boolean valid) {
        return new FrameVote.Obs<>(x, 100, x + 200, 160, valid, text, text, text);
    }

    @SafeVarargs
    static List<FrameVote.Obs<String>> frame(FrameVote.Obs<String>... o) { return new ArrayList<>(Arrays.asList(o)); }

    static void check(String name, boolean ok) {
        System.out.println((ok ? "PASS  " : "FAIL  ") + name);
        if (!ok) fails++;
    }

    /** feed a sequence of single-plate frames (text per frame, "" = invalid reading); returns the confirmed texts. */
    static List<String> run(FrameVote<String> v, long stepMs, String... texts) {
        List<String> got = new ArrayList<>();
        long t = 1000;
        for (String s : texts) {
            for (FrameVote.Done<String> d : v.update(frame(ob(300, s, !s.isEmpty())), t)) got.add(d.text + "@" + (t - 1000) / stepMs);
            t += stepMs;
        }
        return got;
    }

    public static void main(String[] a) {
        // 1. clean plate: confirmed on the 3rd frame, only once
        List<String> g = run(new FrameVote<>(), 100, "A", "A", "A", "A", "A", "A");
        check("same text 3 times -> saved once, on frame 3: " + g, g.equals(List.of("A@2")));
        // 2. noisy night frames: A B A C A -> A on frame 5 (3 votes, more than any other)
        g = run(new FrameVote<>(), 800, "A", "B", "A", "C", "A");
        check("noisy frames A B A C A -> A on frame 5: " + g, g.equals(List.of("A@4")));
        // 3. a wrong text seen twice never wins against nothing: B B then A A A -> A (B never reached 3)
        g = run(new FrameVote<>(), 300, "B", "B", "A", "A", "A");
        check("B B A A A -> A, B never saved: " + g, g.equals(List.of("A@4")));
        // 4. invalid readings do not vote
        g = run(new FrameVote<>(), 300, "", "A", "", "A", "", "A");
        check("invalid readings ignored -> A on frame 6: " + g, g.equals(List.of("A@5")));
        // 5. alternating readings: A reaches 3 votes on frame 5 while B has 2 -> A (the first clear majority)
        g = run(new FrameVote<>(), 300, "A", "B", "A", "B", "A", "B", "B");
        check("A B A B A B B -> A on frame 5: " + g, g.equals(List.of("A@4")));
        // 5b. a real tie is not saved: window 6, A B A B A B ... A and B both 3 -> nothing until one leads
        FrameVote<String> v5 = new FrameVote<>(3, 6, 2000, 0.3f);
        g = run(v5, 300, "B", "A", "B", "A", "C", "C");
        check("B A B A C C -> no text has 3 votes, nothing saved: " + g, g.isEmpty());
        // 6. window of 8: old readings fall out
        FrameVote<String> v6 = new FrameVote<>(3, 4, 2000, 0.3f);
        g = run(v6, 100, "A", "B", "C", "D", "A", "E", "A");
        check("window 4: A A only twice in any 4 readings -> not saved: " + g, g.isEmpty());
        // 7. two plates in one frame -> two tracks, both saved
        FrameVote<String> v7 = new FrameVote<>();
        List<String> got7 = new ArrayList<>();
        for (int i = 0; i < 3; i++)
            for (FrameVote.Done<String> d : v7.update(frame(ob(50, "L", true), ob(700, "R", true)), 1000 + 100L * i)) got7.add(d.text);
        check("two plates side by side -> both saved: " + got7, got7.size() == 2 && got7.contains("L") && got7.contains("R") && v7.trackCount() == 2);
        // 8. a moving plate (box shifts 40 px per frame) stays one track
        FrameVote<String> v8 = new FrameVote<>();
        List<String> got8 = new ArrayList<>();
        for (int i = 0; i < 4; i++)
            for (FrameVote.Done<String> d : v8.update(frame(ob(300 + 40 * i, "M", true)), 1000 + 200L * i)) got8.add(d.text);
        check("moving plate keeps one track and is saved once: " + got8, got8.equals(List.of("M")) && v8.trackCount() == 1);
        // 9. two different plates read one after the other at the same spot within 2 s share a track
        g = run(new FrameVote<>(), 200, "P", "P", "P", "Q", "Q", "Q", "Q");
        check("same spot, plate P then plate Q quickly -> P saved, then Q after its own 3 frames: " + g, g.equals(List.of("P@2", "Q@5")));
        // 9b. after P is saved, one noisy frame (X) and then P again: P is not reported a second time
        g = run(new FrameVote<>(), 200, "P", "P", "P", "X", "P", "P", "P", "P");
        check("P P P X P P P P -> P once, X never: " + g, g.equals(List.of("P@2")));
        // 10. plate leaves for more than 2 s and comes back -> new track, can be saved again (the app's 10 s rule decides)
        FrameVote<String> v10 = new FrameVote<>();
        int saves = 0;
        long t = 1000;
        for (int i = 0; i < 3; i++, t += 100) saves += v10.update(frame(ob(300, "Z", true)), t).size();
        t += 2500;
        v10.update(frame(), t);
        for (int i = 0; i < 3; i++, t += 100) saves += v10.update(frame(ob(300, "Z", true)), t).size();
        check("plate gone > 2 s then back -> confirmed again (2 confirmations): " + saves, saves == 2);
        // 11. progress shown on the label: agree/needed
        FrameVote<String> v11 = new FrameVote<>();
        FrameVote.Obs<String> o1 = ob(300, "A", true), o2 = ob(300, "A", true);
        v11.update(frame(o1), 1000);
        v11.update(frame(o2), 1100);
        check("label progress 1/3 then 2/3: " + o1.agree + "/" + o1.needed + ", " + o2.agree + "/" + o2.needed,
                o1.agree == 1 && o2.agree == 2 && o2.needed == 3 && !o2.confirmed);
        System.out.println(fails == 0 ? "ALL PASS" : fails + " FAILED");
        System.exit(fails == 0 ? 0 : 1);
    }
}
