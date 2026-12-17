package bd.nsu.banglalpr.streeteye;

/** Street Eye unit tests on the PC (10 Dec 2026; LiveBest + Shutter added 11 Dec 2026; place + note 16 Dec 2026): the landscape box mapping (Rot) and the CSV writer (PlateStore.q,
 *  formula injection and quoting). PlateStore is compiled against the Android SDK jar; q() uses no Android code.
 *  Since 1.2 PlateStore reads BuildConfig.LOCATION_NOTES: build the app once (any streeteye task), then compile with
 *  Street Eye's generated BuildConfig on the source path:
 *    javac -encoding UTF-8 -nowarn -cp "D:/498R/_android/sdk/platforms/android-34/android.jar;D:/498R/_android/dl/onnxruntime-1.20.0.jar"
 *          -sourcepath "../app/src/main/java;../app/src/streeteye/java;../app/build/generated/source/buildConfig/streeteye/release" -d out/ut
 *          ../app/src/streeteye/java/bd/nsu/banglalpr/streeteye/Rot.java src/streeteye/StreetEyeUnitTest.java
 *    java -cp "out/ut;D:/498R/_android/sdk/platforms/android-34/android.jar" bd.nsu.banglalpr.streeteye.StreetEyeUnitTest
 *  Run 10 Dec 2026: unit_streeteye.txt. 16 Dec 2026 (1.3): the LiveBest cases follow the 45 s rule with its confidence step;
 *  the 1.3 cases (45 s key, confidence, online trial check, database version 5) are in OnlineUnitTest. */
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
        // LiveChecks: every Verified Live reading saved as check 1, 2, 3 of its plate (10 Dec 2026)
        LiveChecks lc = new LiveChecks();
        check("checks 1 2 3", lc.next("A", 0) == 1 && lc.next("A", 300) == 2 && lc.next("A", 600) == 3);
        check("no 4th check", lc.next("A", 900) == 0 && lc.saved("A", 900) == 3);
        check("still in view: no new pass", lc.next("A", 9_000) == 0 && lc.next("A", 18_000) == 0);
        check("gone 10 s: check 1 again", lc.next("A", 28_001) == 1 && lc.saved("A", 28_001) == 1);
        check("plates counted apart", lc.next("B", 28_100) == 1 && lc.saved("A", 28_100) == 1);
        check("saved 0 after the gap", lc.saved("B", 38_101) == 0 && lc.saved("Z", 0) == 0);
        PlateStore.Row k = new PlateStore.Row(); k.status = "verified"; k.checks = 2; k.blurry = true;
        check("kind word", PlateStore.kindWord(k).equals("Verified · check 2 of 3 · blurry"));
        k.status = "likely"; k.checks = 0; k.blurry = false;
        check("kind word likely", PlateStore.kindWord(k).equals("Likely"));
        k.id = 3; k.ts = 0; k.text = "x"; k.english = "x"; k.status = "verified"; k.checks = 3;
        String[] cells11 = PlateStore.csvLine(k, null, null).trim().split(",", -1);
        check("csv check column", cells11.length == PlateStore.COLS.length && cells11[PlateStore.COLS_1_1.length - 1].equals("3 of 3"));
        check("csv header", PlateStore.header().trim().contains(",Blurry,Verified check"));
        check("html kind", PlateStore.html(java.util.Collections.singletonList(k), java.util.Collections.singletonList((String) null),
                java.util.Collections.singletonList((String) null), 0).contains("<div class=\"kind\">Verified · check 3 of 3</div>"));
        // LiveZoom: zoom by hand, + / − steps (10 Dec 2026, no auto zoom)
        check("zoom + from 1x", LiveZoom.next(1f, +1) == 1.5f && LiveZoom.next(1.5f, +1) == 2f);
        check("zoom − from 2x", LiveZoom.next(2f, -1) == 1.5f && LiveZoom.next(1f, -1) == 1f);
        check("zoom + after pinch 2.3x", LiveZoom.next(2.3f, +1) == 3f && LiveZoom.next(2.3f, -1) == 2f);
        check("zoom top step", LiveZoom.next(10f, +1) == 10f);
        check("zoom kept in camera range", LiveZoom.clamp(8f, 1f, 5f) == 5f && LiveZoom.clamp(0.5f, 0.6f, 10f) == 1f);
        check("zoom at most 10x", LiveZoom.clamp(30f, 1f, 50f) == 10f && LiveZoom.highest(1f, 1f) == 1f);
        // LiveZoom on the 1.5 zoom bar: a log scale, the ends exact, 0.1x steps, a camera without zoom (17 Dec 2026)
        check("zoom bar ends", LiveZoom.toPos(1f, 1f, 10f) == 0f && LiveZoom.toPos(10f, 1f, 10f) == 1f
                && LiveZoom.fromPos(0f, 1f, 10f) == 1f && LiveZoom.fromPos(1f, 1f, 10f) == 10f);
        check("zoom bar log scale", Math.abs(LiveZoom.toPos((float) Math.sqrt(10), 1f, 10f) - 0.5f) < 0.001f
                && LiveZoom.fromPos(0.5f, 1f, 10f) == 3.2f && Math.abs(LiveZoom.toPos(2f, 1f, 4f) - 0.5f) < 0.001f);
        check("zoom bar outside", LiveZoom.toPos(0.5f, 1f, 10f) == 0f && LiveZoom.toPos(20f, 1f, 10f) == 1f
                && LiveZoom.fromPos(-0.3f, 1f, 10f) == 1f && LiveZoom.fromPos(1.4f, 1f, 8f) == 8f);
        check("zoom bar no zoom", LiveZoom.toPos(1f, 1f, 1f) == 0f && LiveZoom.fromPos(0.7f, 1f, 1f) == 1f);
        boolean round = true;
        for (int i = 0; i <= 100; i++) {                                         // every place: 0.1x, and back to it
            float z = LiveZoom.fromPos(i / 100f, 1f, 8f);
            if (Math.abs(z * 10 - Math.round(z * 10)) > 1e-4 || Math.abs(LiveZoom.fromPos(LiveZoom.toPos(z, 1f, 8f), 1f, 8f) - z) > 1e-4) round = false;
        }
        check("zoom bar 0.1x and round trip", round);
        // Rot.exifOrientation: a no-plate Photo-tab JPEG in the gallery stands upright (17 Dec 2026)
        check("exif orientation", Rot.exifOrientation(0) == 1 && Rot.exifOrientation(90) == 6 && Rot.exifOrientation(180) == 3
                && Rot.exifOrientation(270) == 8 && Rot.exifOrientation(-90) == 8 && Rot.exifOrientation(450) == 6 && Rot.exifOrientation(45) == 1);
        // LiveFps: 10, 15, 30, 45, 60 FPS on the camera ranges it offers (10 Dec 2026)
        int[] lo = {15, 7, 15, 30}, hi = {15, 30, 30, 30};                       // a phone that tops out at 30
        check("fps 30 -> 30-30", LiveFps.pick(lo, hi, 30) == 3 && LiveFps.pick(lo, hi, 60) == 3 && LiveFps.pick(lo, hi, 45) == 3);
        check("fps 10, 15 -> 15-15", LiveFps.pick(lo, hi, 10) == 0 && LiveFps.pick(lo, hi, 15) == 0);
        int[] lo2 = {30, 60}, hi2 = {30, 60};
        check("fps 45 tie -> 60", LiveFps.pick(lo2, hi2, 45) == 1 && LiveFps.pick(new int[0], new int[0], 30) == -1);
        check("fps read limit", LiveFps.gapMs(10) == 100 && LiveFps.gapMs(15) == 66 && LiveFps.gapMs(0) == 0);
        check("fps saved choice", LiveFps.parse("45") == 45 && LiveFps.parse("30-30") == 30 && LiveFps.parse("") == 0 && LiveFps.parse("24") == 24 && LiveFps.parse("500") == 0);
        check("fps list + phone rates", java.util.Arrays.equals(LiveFps.steps(new int[]{30, 24, 30, 120, 240}),
                new int[]{10, 15, 24, 30, 45, 60, 120}));
        // AutoPhoto: Street Eye Auto takes a full photo when Live cannot verify a plate (10 Dec 2026)
        check("auto: unverified plate box", AutoPhoto.wants(false, 0.8f, 0) && !AutoPhoto.wants(true, 0.8f, 0));
        check("auto: not a sign, not saved", !AutoPhoto.wants(false, 0.3f, 0) && !AutoPhoto.wants(false, 0.8f, 1));
        check("auto: due", AutoPhoto.due(true, true, false, true, 10_000, 6_999) && !AutoPhoto.due(true, true, false, true, 10_000, 7_001));
        check("auto: off / busy / no photo stream", !AutoPhoto.due(false, true, false, true, 9_000, 0)
                && !AutoPhoto.due(true, true, true, true, 9_000, 0) && !AutoPhoto.due(true, true, false, false, 9_000, 0));
        check("auto: keep valid, new", AutoPhoto.keep(true, 0, null, 0) && !AutoPhoto.keep(false, 0, null, 0));
        check("auto: not again in 10 s", !AutoPhoto.keep(true, 0, 5_000L, 14_999) && AutoPhoto.keep(true, 0, 5_000L, 15_000)
                && !AutoPhoto.keep(true, 2, null, 0));
        check("auto: source word", PlateStore.sourceWord("auto").equals("Auto photo"));
        // LiveBest: Street Eye Live, one record per plate per window, the best reading kept (11 Dec 2026; 1.3, 16 Dec 2026:
        // 45 s window, confidence step; the old cases below keep one confidence, 0.9, so the sharpness step decides as before)
        LiveBest b = new LiveBest();
        check("best: first reading = new record", b.offer("A", true, false, 0.9f, 900, "verified", 0) == LiveBest.NEW
                && b.rec("A", 0).grade == 1 && b.verified("A", 0) == 1);
        check("best: Verified 2 beats Verified 1", b.offer("A", true, false, 0.9f, 700, "verified", 1_000) == LiveBest.BETTER
                && b.rec("A", 1_000).grade == 2 && b.rec("A", 1_000).prevGrade == 1);
        check("best: Verified 3, then the cap", b.offer("A", true, false, 0.9f, 700, "verified", 2_000) == LiveBest.BETTER
                && b.offer("A", true, false, 0.9f, 700, "verified", 3_000) == LiveBest.NONE && b.rec("A", 3_000).grade == 3);
        check("best: same grade, 15 % sharper wins", b.offer("A", true, false, 0.9f, 810, "verified", 4_000) == LiveBest.BETTER
                && b.offer("A", true, false, 0.9f, 900, "verified", 5_000) == LiveBest.NONE);         // 810 x 1.15 = 931.5
        check("best: blurry or other readings never beat Verified 3", b.offer("A", true, true, 0.9f, 5_000, "verified", 6_000) == LiveBest.NONE
                && b.offer("A", false, false, 0.9f, 5_000, "likely", 7_000) == LiveBest.NONE);
        check("best: window 45 s from the first reading", b.offer("A", true, false, 0.9f, 900, "verified", 44_999) == LiveBest.NONE
                && b.offer("A", true, true, 0.9f, 300, "verified", 45_000) == LiveBest.NEW && b.rec("A", 45_000).grade == LiveBest.BLURRY);
        check("best: blurry < Verified 1 (after a blurry one the next sharp reading is Verified 2)",
                b.offer("A", true, false, 0.9f, 900, "verified", 46_000) == LiveBest.BETTER && b.rec("A", 46_000).grade == 2
                && b.rec("A", 46_000).prevGrade == LiveBest.BLURRY);
        check("best: other reading, then Verified", b.offer("B", false, false, 0.9f, 900, "likely", 0) == LiveBest.NEW
                && b.rec("B", 0).grade == LiveBest.NOT_VERIFIED && b.offer("B", true, true, 0.9f, 100, "verified", 1_000) == LiveBest.BETTER
                && b.rec("B", 1_000).prevStatus.equals("likely"));
        check("best: plates kept apart", b.verified("C", 0) == 0 && b.rec("C", 0) == null && b.offer("C", true, false, 0.9f, 1, "verified", 0) == LiveBest.NEW);
        check("best: record check number", LiveBest.checks(3) == 3 && LiveBest.checks(LiveBest.BLURRY) == 0 && LiveBest.checks(LiveBest.NOT_VERIFIED) == 0);
        // Shutter: Moving cars, 1/500 s with a higher ISO (11 Dec 2026); a camera with 1/100000..1/2 s and ISO 100..3200
        long eMin = 10_000, eMax = 500_000_000;
        long[] m = Shutter.pick(16_666_666.0 * 100, eMin, eMax, 100, 3200);               // 1/60 s at ISO 100
        check("shutter: 1/60 s ISO 100 -> 1/500 s ISO 833", m != null && m[0] == Shutter.FAST_NS && m[1] == 833);
        m = Shutter.pick(33_333_333.0 * 400, eMin, eMax, 100, 3200);                      // 1/30 s at ISO 400 (dim room)
        check("shutter: dim -> highest ISO, 1/240 s", m != null && m[1] == 3200 && Math.abs(Shutter.oneOver(m[0]) - 240) <= 1);
        check("shutter: too dark for 1/125 s -> auto", Shutter.pick(33_333_333.0 * 1600, eMin, eMax, 100, 3200) == null);
        m = Shutter.pick(1_000_000.0 * 50, eMin, eMax, 50, 3200);                          // sunlight: 1/1000 s at ISO 50
        check("shutter: very bright -> lowest ISO, shorter", m != null && m[1] == 50 && m[0] == 1_000_000);
        check("shutter: worth it", Shutter.worth(16_666_666) && !Shutter.worth(2_000_000) && !Shutter.worth(1_000_000));
        check("shutter: grey wanted 80..140", Shutter.want(30) == 80f && Shutter.want(200) == 140f && Shutter.want(100) == 100f);
        check("shutter: feedback", Shutter.adjust(1000, 100, 104) == 1000 && Math.abs(Shutter.adjust(1000, 50, 100) - 1400) < 1e-6
                && Math.abs(Shutter.adjust(1000, 200, 100) - 700) < 1e-6 && Math.abs(Shutter.adjust(1000, 0, 100) - 1400) < 1e-6);
        check("shutter: 1/n", Shutter.oneOver(2_000_000) == 500 && Shutter.oneOver(8_000_000) == 125 && Shutter.oneOver(0) == 0);
        // Street Eye 1.2 (16 Dec 2026): the place and the note on a record
        check("place: 10 s newer wins", Where.better(10_001, 60f, 5f) && !Where.better(-10_001, 5f, 60f));
        check("place: more accurate wins", Where.better(-2_000, 5f, 30f) && !Where.better(-2_000, 30f, 5f));
        check("place: newer, a little less accurate", Where.better(2_000, 20f, 8f) && !Where.better(2_000, 40f, 8f) && !Where.better(0, 8f, 8f));
        java.util.Locale was = java.util.Locale.getDefault();
        java.util.Locale.setDefault(new java.util.Locale("bn", "BD"));          // Bangla phone: still dots and Latin digits
        check("place: coords", Where.coords(23.8151, 90.4255).equals("23.815100, 90.425500"));
        check("place: maps link", Where.mapsUrl(23.8151, 90.4255).equals("https://www.google.com/maps/search/?api=1&query=23.815100,90.425500"));
        check("place: south/west", Where.coords(-33.5, -70.25).equals("-33.500000, -70.250000"));
        java.util.Locale.setDefault(was);
        check("place+note: 25 columns", PlateStore.COLS.length == 25 && PlateStore.COLS_1_1.length == 17);
        check("place+note: header", PlateStore.header().trim().endsWith(",Verified check,Latitude,Longitude,Location accuracy (m),"
                + "Location time,Location address,Google Maps link,Note,Note time"));
        PlateStore.Row g = new PlateStore.Row(); g.id = 9; g.ts = 0; g.text = "ঢাকা মেট্রো-গ ১২-৩৪৫৬"; g.english = "Dhaka Metro-Ga 12-3456"; g.status = "verified";
        String noPlace = PlateStore.csvLine(g, null, null).trim();
        check("no place, no note: empty cells", noPlace.endsWith(",,,,,,,,") && noPlace.split(",", -1).length == 25);
        g.lat = 23.8151; g.lon = 90.4255; g.acc = 7.6f; g.locTs = 0; g.address = "Road 11, Banani, Dhaka 1213, Bangladesh";
        g.note = "=parked, on the footpath\nengine on"; g.noteTs = 60_000;
        String line = PlateStore.csvLine(g, null, null);
        check("place cells", line.contains(",23.815100,90.425500,8,"));
        check("address quoted", line.contains(",\"Road 11, Banani, Dhaka 1213, Bangladesh\","));
        check("maps link cell (quoted: it has a comma)", line.contains(",\"https://www.google.com/maps/search/?api=1&query=23.815100,90.425500\","));
        check("note: formula guard + quoted", line.contains(",\"'=parked, on the footpath\nengine on\","));
        check("note time", line.trim().endsWith(PlateStore.placeNoteCells(g)[7]) && PlateStore.placeNoteCells(g)[7].length() == 19);
        g.note = null;
        check("no note: empty cells", PlateStore.placeNoteCells(g)[6].isEmpty() && PlateStore.placeNoteCells(g)[7].isEmpty());
        g.note = "<img src=x onerror=alert(1)> & \"x\"";
        g.address = "<b>Road</b>";
        String pg = PlateStore.html(java.util.Collections.singletonList(g), java.util.Collections.singletonList((String) null),
                java.util.Collections.singletonList((String) null), 0);
        check("html: place + note columns", pg.contains("<th>Location</th><th>Note</th>"));
        check("html: note escaped", pg.contains("&lt;img src=x onerror=alert(1)&gt; &amp; &quot;x&quot;") && !pg.contains("<img src=x"));
        check("html: address escaped", pg.contains("&lt;b&gt;Road&lt;/b&gt;") && !pg.contains("<b>Road"));
        check("html: maps link", pg.contains("href=\"https://www.google.com/maps/search/?api=1&amp;query=23.815100,90.425500\""));
        check("html: accuracy", pg.contains("about 8 m"));
        PlateStore.Row h = new PlateStore.Row(); h.id = 10; h.text = "x"; h.status = "review";
        String pg2 = PlateStore.html(java.util.Collections.singletonList(h), java.util.Collections.singletonList((String) null),
                java.util.Collections.singletonList((String) null), 0);
        check("html: no place", pg2.contains("no location") && !h.hasPlace());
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
            r.status = "verified"; r.checks = i + 1; r.blurry = i == 1;
            if (i != 1) { r.lat = 23.7940 + i * 0.01; r.lon = 90.4043 + i * 0.01; r.acc = 6 + i; r.locTs = r.ts; r.address = "Sample address " + (i + 1) + ", Dhaka"; }
            if (i == 0) { r.note = "Sample note: parked on the footpath"; r.noteTs = r.ts + 60_000; }
            rows.add(r); origs.add("original_images/" + o[i].getName()); crops.add("plate_images/" + c[i].getName());
        }
        try (java.io.Writer w = new java.io.OutputStreamWriter(new java.io.FileOutputStream(new java.io.File(dir, "results.html")), "UTF-8")) {
            w.write(PlateStore.html(rows, crops, origs, 1797000300000L));
        } catch (Exception x) { throw new RuntimeException(x); }
    }

    static float area(float[] b) { return (b[2] - b[0]) * (b[3] - b[1]); }
}
