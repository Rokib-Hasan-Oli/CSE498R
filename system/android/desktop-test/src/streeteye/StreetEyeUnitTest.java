package bd.nsu.banglalpr.streeteye;

/** Street Eye unit tests on the PC (10 Dec 2026): the landscape box mapping (Rot) and the CSV writer (PlateStore.q,
 *  formula injection and quoting). PlateStore is compiled against the Android SDK jar; q() uses no Android code.
 *    javac -encoding UTF-8 -nowarn -cp "D:/498R/_android/sdk/platforms/android-34/android.jar;D:/498R/_android/dl/onnxruntime-1.20.0.jar"
 *          -sourcepath "../app/src/main/java;../app/src/streeteye/java" -d out/ut
 *          ../app/src/streeteye/java/bd/nsu/banglalpr/streeteye/Rot.java src/streeteye/StreetEyeUnitTest.java
 *    java -cp "out/ut;D:/498R/_android/sdk/platforms/android-34/android.jar" bd.nsu.banglalpr.streeteye.StreetEyeUnitTest
 *  Run 10 Dec 2026: unit_streeteye.txt */
public class StreetEyeUnitTest {
    static int run, failed;

    static void check(String name, boolean ok) {
        run++;
        if (!ok) { failed++; System.out.println("FAIL " + name); }
    }

    static boolean near(float[] a, float... b) {
        for (int i = 0; i < b.length; i++) if (Math.abs(a[i] - b[i]) > 1e-3) return false;
        return true;
    }

    public static void main(String[] args) {
        // Rot.deg / fromOrientation
        check("deg 0..3", Rot.deg(0) == 0 && Rot.deg(1) == 90 && Rot.deg(2) == 180 && Rot.deg(3) == 270);
        check("unknown orientation", Rot.fromOrientation(-1) == -1);
        check("upright", Rot.fromOrientation(0) == 0 && Rot.fromOrientation(44) == 0 && Rot.fromOrientation(315) == 0 && Rot.fromOrientation(359) == 0);
        check("turned right = ROTATION_270", Rot.fromOrientation(45) == 3 && Rot.fromOrientation(90) == 3 && Rot.fromOrientation(134) == 3);
        check("upside down = ROTATION_180", Rot.fromOrientation(135) == 2 && Rot.fromOrientation(180) == 2 && Rot.fromOrientation(224) == 2);
        check("turned left = ROTATION_90", Rot.fromOrientation(225) == 1 && Rot.fromOrientation(270) == 1 && Rot.fromOrientation(314) == 1);
        // Rot.box: a 1280x720 landscape frame, box (100, 200)-(300, 260)
        check("box 0", near(Rot.box(100, 200, 300, 260, 1280, 720, 0), 100, 200, 300, 260, 1280, 720));
        check("box 90", near(Rot.box(100, 200, 300, 260, 1280, 720, 90), 460, 100, 520, 300, 720, 1280));
        check("box 180", near(Rot.box(100, 200, 300, 260, 1280, 720, 180), 980, 460, 1180, 520, 1280, 720));
        check("box 270", near(Rot.box(100, 200, 300, 260, 1280, 720, 270), 200, 980, 260, 1180, 720, 1280));
        check("box -90 = 270", near(Rot.box(100, 200, 300, 260, 1280, 720, -90), 200, 980, 260, 1180, 720, 1280));
        for (int k = 0; k < 360; k += 90) {                     // turning by k and back by 360-k gives the same box
            float[] b = Rot.box(100, 200, 300, 260, 1280, 720, k);
            float[] c = Rot.box(b[0], b[1], b[2], b[3], (int) b[4], (int) b[5], 360 - k);
            check("round trip " + k, near(c, 100, 200, 300, 260, 1280, 720));
        }
        check("box keeps area", Math.abs(area(Rot.box(10, 20, 110, 70, 640, 480, 90)) - 100 * 50) < 1e-3);
        // Rot.frameToScreen: screen and frame the same -> 0; frame turned 90 more than the screen -> 270
        check("frameToScreen same", Rot.frameToScreen(90, 90) == 0);
        check("frameToScreen 90/0", Rot.frameToScreen(90, 0) == 270);
        check("frameToScreen 0/90", Rot.frameToScreen(0, 90) == 90);
        check("frameToScreen 270/90", Rot.frameToScreen(270, 90) == 180);

        // PlateStore.q: CSV cells
        check("plain", "Dhaka Metro-Ga 35-0944".equals(PlateStore.q("Dhaka Metro-Ga 35-0944")));
        check("null", "".equals(PlateStore.q(null)));
        check("empty", "".equals(PlateStore.q("")));
        check("= formula", "'=HYPERLINK(\"x\")".replace("\"", "\"\"").length() > 0
                && PlateStore.q("=HYPERLINK(\"x\")").equals("\"'=HYPERLINK(\"\"x\"\")\""));
        check("+ formula", PlateStore.q("+1+1").equals("'+1+1"));
        check("- formula", PlateStore.q("-2+3").equals("'-2+3"));
        check("@ formula", PlateStore.q("@SUM(A1)").equals("'@SUM(A1)"));
        check("tab start", PlateStore.q("\t=1").equals("'\t=1"));
        check("CR start", PlateStore.q("\r=1").equals("\"'\r=1\""));
        check("comma quoted", PlateStore.q("a,b").equals("\"a,b\""));
        check("quote doubled", PlateStore.q("a\"b").equals("\"a\"\"b\""));
        check("newline quoted", PlateStore.q("a\nb").equals("\"a\nb\""));
        check("bangla kept", PlateStore.q("ঢাকা মেট্রো-গ ৩৫-০৯৪৪").equals("ঢাকা মেট্রো-গ ৩৫-০৯৪৪"));
        check("minus inside kept", PlateStore.q("35-0944").equals("35-0944"));

        // PlateStore.esc / html: the results.html page in the export zip (10 Dec 2026)
        check("esc", PlateStore.esc("<a href=\"x\">&'").equals("&lt;a href=&quot;x&quot;&gt;&amp;&#39;"));
        check("esc null", PlateStore.esc(null).isEmpty());
        java.util.List<PlateStore.Row> rows = new java.util.ArrayList<>();
        PlateStore.Row r1 = new PlateStore.Row(); r1.id = 7; r1.ts = 0; r1.text = "ঢাকা মেট্রো-গ ৩৫-০৯৪৪"; r1.english = "Dhaka Metro-Ga 35-0944";
        PlateStore.Row r2 = new PlateStore.Row(); r2.id = 8; r2.ts = 0; r2.text = "<script>x</script>"; r2.english = null;
        rows.add(r1); rows.add(r2);
        String page = PlateStore.html(rows, java.util.Arrays.asList("plate_images/000007_A.jpg", null),
                java.util.Arrays.asList("original_images/20261210_1.jpg", null), 0);
        check("html columns", page.contains("<th>No</th><th>Date</th><th>Time</th><th>Full image</th><th>LP image</th><th>LP text</th>"));
        check("html row + pictures", page.contains("<td>7</td>") && page.contains("src=\"original_images/20261210_1.jpg\"")
                && page.contains("src=\"plate_images/000007_A.jpg\"") && page.contains("ঢাকা মেট্রো-গ ৩৫-০৯৪৪"));
        check("html escapes text", !page.contains("<script>") && page.contains("&lt;script&gt;"));
        check("html missing picture", page.contains("no picture"));
        check("html count", page.contains("2 plates"));
        if (args.length > 0) sample(args[0]);

        System.out.println("Street Eye unit tests: " + (run - failed) + " of " + run + " passed");
        if (failed > 0) System.exit(1);
    }

    /** a sample results.html for a look in a browser: <dir> holds original_images/ and plate_images/ (made on the PC
     *  from val pictures); the texts are sample texts, not readings */
    static void sample(String dir) {
        java.io.File[] o = new java.io.File(dir, "original_images").listFiles(), c = new java.io.File(dir, "plate_images").listFiles();
        java.util.Arrays.sort(o); java.util.Arrays.sort(c);
        String[] t = {"ঢাকা মেট্রো-গ ৩৫-০৯৪৪", "চট্ট মেট্রো-হ ১১-২২৩৩", "ঢাকা মেট্রো-ব ১২-৪৮৩৫"}, e = {"Dhaka Metro-Ga 35-0944", "Chatta Metro-Ha 11-2233", "Dhaka Metro-Ba 12-4835"};
        java.util.List<PlateStore.Row> rows = new java.util.ArrayList<>();
        java.util.List<String> crops = new java.util.ArrayList<>(), origs = new java.util.ArrayList<>();
        for (int i = 0; i < Math.min(o.length, 3); i++) {
            PlateStore.Row r = new PlateStore.Row(); r.id = i + 1; r.ts = 1797000000000L + i * 61000L; r.text = t[i]; r.english = e[i];
            rows.add(r); origs.add("original_images/" + o[i].getName()); crops.add("plate_images/" + c[i].getName());
        }
        try (java.io.Writer w = new java.io.OutputStreamWriter(new java.io.FileOutputStream(new java.io.File(dir, "results.html")), "UTF-8")) {
            w.write(PlateStore.html(rows, crops, origs, 1797000300000L));
        } catch (Exception x) { throw new RuntimeException(x); }
    }

    static float area(float[] b) { return (b[2] - b[0]) * (b[3] - b[1]); }
}
