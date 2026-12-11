package bd.nsu.banglalpr.streeteye;

import bd.nsu.banglalpr.core.FrameVote;
import bd.nsu.banglalpr.core.Img;
import bd.nsu.banglalpr.core.Pipeline;
import bd.nsu.banglalpr.core.Vocab;

import javax.imageio.ImageIO;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.*;

/**
 * Street Eye Live, 11 Dec 2026: a PC test of the three Live changes on moving plates made from VAL pictures only (no
 * test picture, never T1-T3). A plate crop with its typed text (dataset/ocr/val.csv, daylight sources) is pasted into a
 * val photo with no plate (dataset/detection/images/val, n_objects 0), at 1920x1080, then:
 *   - motion blur of a moving car: horizontal, length = image speed x shutter time;
 *   - sensor noise: a shorter shutter needs a higher ISO for the same brightness, so the noise grows as
 *     1/sqrt(shutter time): sigma 2.0 grey at 1/60 s, 5.8 at 1/500 s (no phone noise reduction modelled: a worst case);
 *   - frame size: read the 1920x1080 frame (new Live) or the same frame scaled to 1280x720 (old Live).
 * Part 1, one frame: read right = some plate's text equals the typed text; Verified right = also Verified.
 * Part 2, a passing car: 14 frames 150 ms apart, the plate grows from 100 to 230 px wide and moves 853 px/s; the
 * readings go through the old Live rule (every Verified reading saved, up to 3 checks; others after 3 frames, once per
 * 10 s) and the new one (LiveBest: one record per plate per 20 s, the best reading kept). Counted: records per plate,
 * plates with a right record, records with a wrong text.
 *   javac -encoding UTF-8 -nowarn -cp "D:/498R/_android/dl/onnxruntime-1.20.0.jar;D:/498R/_android/sdk/platforms/android-34/android.jar"
 *         -sourcepath "../app/src/main/java;../app/src/streeteye/java" -d out/mb src/streeteye/MovingBench.java
 *   java -cp "out/mb;D:/498R/_android/dl/onnxruntime-1.20.0.jar;D:/498R/_android/sdk/platforms/android-34/android.jar"
 *        bd.nsu.banglalpr.streeteye.MovingBench ../onnx D:/498R/dataset 120 80 > moving_bench.txt
 *   still plates only: java -Dspeeds=0 ... MovingBench ../onnx D:/498R/dataset 120 0 > moving_bench_still.txt
 */
public class MovingBench {
    static final double MIN_SHARP = 641.7;                       // Engine.MIN_SHARP
    static final long[] SHUT = {16_666_667, 8_000_000, 4_000_000, 2_000_000};
    static final String[] SHUT_N = {"1/60", "1/125", "1/250", "1/500"};
    /** image speed, px/s on a 1920 px wide frame (-Dspeeds=0 for still plates: does the higher ISO noise hurt them?) */
    static final int[] SPEED = java.util.Arrays.stream(System.getProperty("speeds", "600,1200,2400").split(","))
            .mapToInt(Integer::parseInt).toArray();
    static final int[] SIZE = {110, 160, 230};                   // plate width, px on a 1920 px wide frame
    static final int W = 1920, H = 1080;

    static float[] noise;

    static double sigma(long shutNs) { return 2.0 * Math.sqrt(16_666_667.0 / shutNs); }

    static BufferedImage cover(BufferedImage b, int w, int h) {
        double s = Math.max((double) w / b.getWidth(), (double) h / b.getHeight());
        int sw = (int) Math.ceil(b.getWidth() * s), sh = (int) Math.ceil(b.getHeight() * s);
        BufferedImage o = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = o.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(b, (w - sw) / 2, (h - sh) / 2, sw, sh, null);
        g.dispose();
        return o;
    }

    static BufferedImage scale(BufferedImage b, int w, int h) {
        BufferedImage o = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = o.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_QUALITY);
        g.drawImage(b, 0, 0, w, h, null);
        g.dispose();
        return o;
    }

    /** the 1920x1080 frame (ARGB): bg + the plate (width pw, centre cx, cy), motion blur of len px, noise sigma */
    static int[] frame(BufferedImage bg, BufferedImage plate, int pw, int cx, int cy, double len, double sig, Random rnd) {
        int ph = Math.max(8, Math.round((float) pw * plate.getHeight() / plate.getWidth()));
        BufferedImage f = new BufferedImage(W, H, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = f.createGraphics();
        g.drawImage(bg, 0, 0, null);
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_QUALITY);
        int x0 = cx - pw / 2, y0 = cy - ph / 2;
        g.drawImage(plate, x0, y0, pw, ph, null);
        g.dispose();
        int[] px = f.getRGB(0, 0, W, H, null, 0, W);
        int L = (int) Math.round(len);
        if (L >= 2) {                                              // horizontal box blur over the plate rows (and the car around it)
            int a = Math.max(0, x0 - L), b = Math.min(W - 1, x0 + pw + L);
            int[] row = new int[W];
            for (int y = Math.max(0, y0 - 2); y < Math.min(H, y0 + ph + 2); y++) {
                System.arraycopy(px, y * W, row, 0, W);
                for (int x = a; x <= b; x++) {
                    int r = 0, gg = 0, bb = 0, n = 0;
                    for (int k = x - L / 2; k < x - L / 2 + L; k++) {
                        int c = row[Math.max(0, Math.min(W - 1, k))];
                        r += (c >> 16) & 255; gg += (c >> 8) & 255; bb += c & 255; n++;
                    }
                    px[y * W + x] = 0xff000000 | ((r / n) << 16) | ((gg / n) << 8) | (bb / n);
                }
            }
        }
        int off = rnd.nextInt(noise.length - 3 * W * H);
        for (int i = 0; i < W * H; i++) {
            int c = px[i], o = off + 3 * i;
            int r = clamp(((c >> 16) & 255) + sig * noise[o]), gg = clamp(((c >> 8) & 255) + sig * noise[o + 1]),
                    bb = clamp((c & 255) + sig * noise[o + 2]);
            px[i] = 0xff000000 | (r << 16) | (gg << 8) | bb;
        }
        return px;
    }

    static int clamp(double v) { return v < 0 ? 0 : v > 255 ? 255 : (int) Math.round(v); }

    /** the frame as the engine gets it: 1920x1080 as is, or scaled to 1280x720 (old Live). {result, ms incl. conversion} */
    static Object[] read(Pipeline p, int[] px, boolean full) throws Exception {
        int[] in = px; int w = W, h = H;
        if (!full) {                                               // the camera gives 1280x720 itself: scaling not timed
            BufferedImage b = new BufferedImage(W, H, BufferedImage.TYPE_INT_RGB);
            b.setRGB(0, 0, W, H, px, 0, W);
            in = scale(b, 1280, 720).getRGB(0, 0, 1280, 720, null, 0, 1280); w = 1280; h = 720;
        }
        long t0 = System.nanoTime();
        Img img = Img.fromArgb(in, w, h);
        Pipeline.Result r = p.process(img, false, false, true);
        return new Object[]{r, (System.nanoTime() - t0) / 1e6};
    }

    static Pipeline.Plate find(Pipeline.Result r, String lab) {
        for (Pipeline.Plate x : r.plates) if (Vocab.normText(x.text).equals(lab)) return x;
        return null;
    }

    static boolean verified(Pipeline.Plate p) { return p.valid && "verified".equals(p.status); }

    public static void main(String[] a) throws Exception {
        String onnx = a[0], ds = a[1];
        int nPlates = Integer.parseInt(a[2]), nSeq = Integer.parseInt(a[3]);
        PrintStream out = new PrintStream(System.out, true, "UTF-8");
        Pipeline p = new Pipeline("v5", name -> Files.readAllBytes(Paths.get(onnx, name)));
        p.enableDarkZoom("v5_det60_v8n_576_s1.onnx", 576, 0.5f, 60f);

        // val backgrounds with no plate
        List<File> bgs = new ArrayList<>();
        List<String> man = Files.readAllLines(Paths.get(ds, "manifest.csv"), StandardCharsets.UTF_8);
        String[] head = man.get(0).split(",");
        for (String l : man.subList(1, man.size())) {
            List<String> f = csv(l);
            if (f.size() < head.length) continue;
            Map<String, String> m = new HashMap<>();
            for (int i = 0; i < head.length; i++) m.put(head[i], f.get(i));
            if ("det".equals(m.get("task")) && "val".equals(m.get("split")) && "0".equals(m.get("n_objects"))
                    && Integer.parseInt(m.get("width")) >= 1000) bgs.add(new File(ds, m.get("file")));
        }
        Collections.sort(bgs);
        // val plate crops with typed texts, daylight sources, >= 150 px wide, plate-like shape
        List<String[]> plates = new ArrayList<>();
        for (String l : Files.readAllLines(Paths.get(ds, "ocr", "val.csv"), StandardCharsets.UTF_8)) {
            List<String> f = csv(l);
            if (f.size() < 4 || f.get(0).equals("file") || f.get(3).equals("nightlpbd") || f.get(1).isEmpty()) continue;
            plates.add(new String[]{f.get(0), Vocab.normText(f.get(1)), f.get(3)});
        }
        Collections.shuffle(plates, new Random(498));
        List<String[]> use = new ArrayList<>();
        List<BufferedImage> crops = new ArrayList<>();
        for (String[] pl : plates) {
            if (use.size() >= Math.max(nPlates, nSeq)) break;
            BufferedImage c = ImageIO.read(new File(ds, "ocr/images/val/" + pl[0]));
            if (c == null || c.getWidth() < 150) continue;
            double asp = (double) c.getWidth() / c.getHeight();
            if (asp < 1.3 || asp > 4.5) continue;
            use.add(pl); crops.add(c);
        }
        Random nr = new Random(11);
        noise = new float[3 * W * H + 3 * W * 64];
        for (int i = 0; i < noise.length; i++) noise[i] = (float) nr.nextGaussian();
        out.printf(Locale.US, "Street Eye moving-plate bench, %s; val only: %d plate crops (of %d daylight val crops), %d val backgrounds with no plate%n",
                new java.util.Date(), use.size(), plates.size(), bgs.size());
        Map<String, Integer> src = new TreeMap<>();
        for (String[] u : use) src.merge(u[2], 1, Integer::sum);
        out.println("plate sources: " + src);
        { BufferedImage bg0 = cover(ImageIO.read(bgs.get(0)), W, H); int[] w0 = frame(bg0, crops.get(0), 160, 960, 600, 0, 2, new Random(1));
          read(p, w0, true); read(p, w0, false); }                 // warm up

        // ---------------------------------------------------------------- part 1: one frame
        int nS = SIZE.length, nV = SPEED.length, nT = SHUT.length;
        int[][][][] right = new int[2][nS][nV][nT], ver = new int[2][nS][nV][nT], blur = new int[2][nS][nV][nT];
        double[] ms = new double[2]; int[] frames = new int[2];
        int n1 = Math.min(nPlates, use.size());
        Random rnd = new Random(7);
        for (int i = 0; i < n1; i++) {
            BufferedImage bg = cover(ImageIO.read(bgs.get(i % bgs.size())), W, H);
            int cx = 500 + rnd.nextInt(920), cy = 420 + rnd.nextInt(360);
            for (int s = 0; s < nS; s++) for (int v = 0; v < nV; v++) for (int t = 0; t < nT; t++) {
                double len = SPEED[v] * SHUT[t] / 1e9;
                int[] px = frame(bg, crops.get(i), SIZE[s], cx, cy, len, sigma(SHUT[t]), rnd);
                String dump = System.getProperty("dump");
                if (dump != null && i < 3 && s == 1 && v == 1) {           // a look at the made frames (plate +- 200 px)
                    BufferedImage b = new BufferedImage(W, H, BufferedImage.TYPE_INT_RGB);
                    b.setRGB(0, 0, W, H, px, 0, W);
                    int x0 = Math.max(0, cx - 200), y0 = Math.max(0, cy - 120);
                    ImageIO.write(b.getSubimage(x0, y0, Math.min(400, W - x0), Math.min(240, H - y0)), "png",
                            new File(dump, "p" + i + "_" + SHUT_N[t].replace('/', '_') + ".png"));
                }
                for (int fu = 0; fu < 2; fu++) {
                    Object[] o = read(p, px, fu == 1);
                    Pipeline.Plate x = find((Pipeline.Result) o[0], use.get(i)[1]);
                    ms[fu] += (Double) o[1]; frames[fu]++;
                    if (x != null) { right[fu][s][v][t]++; if (verified(x)) ver[fu][s][v][t]++; if (x.sharpness < MIN_SHARP) blur[fu][s][v][t]++; }
                }
            }
            out.printf(Locale.US, "part 1: plate %d of %d done%n", i + 1, n1);
        }
        out.printf(Locale.US, "%nPART 1, one frame, %d plates: read right %% (Verified right %%) [right but marked blurry]%n", n1);
        out.printf(Locale.US, "plate width = px on the 1920 px frame (x 2/3 on 1280x720); blur px = speed x shutter on the 1920 px frame%n");
        for (int s = 0; s < nS; s++) for (int v = 0; v < nV; v++) {
            StringBuilder sb = new StringBuilder(String.format(Locale.US, "plate %3d px, speed %4d px/s |", SIZE[s], SPEED[v]));
            for (int t = 0; t < nT; t++) for (int fu = 1; fu >= 0; fu--)
                sb.append(String.format(Locale.US, " %s %s %5.1f (%5.1f) [%2d] |", SHUT_N[t], fu == 1 ? "1080" : " 720",
                        100.0 * right[fu][s][v][t] / n1, 100.0 * ver[fu][s][v][t] / n1, blur[fu][s][v][t]));
            out.println(sb);
        }
        out.printf(Locale.US, "%nSummary over all plate sizes and speeds (%d frames each): read right %% / Verified right %%%n", n1 * nS * nV);
        for (int t = 0; t < nT; t++) {
            int[] r2 = new int[2], v2 = new int[2];
            for (int fu = 0; fu < 2; fu++) for (int s = 0; s < nS; s++) for (int v = 0; v < nV; v++) { r2[fu] += right[fu][s][v][t]; v2[fu] += ver[fu][s][v][t]; }
            double d = n1 * nS * nV / 100.0;
            out.printf(Locale.US, "shutter %-5s (blur at 1200 px/s %4.1f px, noise sigma %.1f): 720p %5.1f / %5.1f   1080p %5.1f / %5.1f%n",
                    SHUT_N[t], 1200 * SHUT[t] / 1e9, sigma(SHUT[t]), r2[0] / d, v2[0] / d, r2[1] / d, v2[1] / d);
        }
        out.printf(Locale.US, "time per frame (frame to Img + V5 Live read, PC CPU): 720p %.0f ms, 1080p %.0f ms%n", ms[0] / frames[0], ms[1] / frames[1]);

        // ---------------------------------------------------------------- part 2: a passing car, old rule vs new
        int n2 = Math.min(nSeq, use.size());
        String[] armN = {"old Live (720p, auto shutter 1/60 s)", "new Live (1080p, Moving cars 1/500 s)",
                "720p, 1/500 s", "1080p, 1/60 s"};
        boolean[] armFull = {false, true, false, true};
        int[] armT = {0, 3, 3, 0};
        out.printf(Locale.US, "%nPART 2, a passing car: %d plates, 14 frames 150 ms apart, 853 px/s, plate 100 -> 230 px wide%n", n2);
        for (int arm = 0; arm < armN.length; arm++) {
            int[] oldRec = new int[1], oldWrong = new int[1], oldRight = new int[1], newRec = new int[1], newWrong = new int[1],
                    newRight = new int[1], newUp = new int[1], newFinalRight = new int[1], anyRead = new int[1];
            double ams = 0; int af = 0;
            Random r2 = new Random(21);
            for (int i = 0; i < n2; i++) {
                BufferedImage bg = cover(ImageIO.read(bgs.get((i + 7) % bgs.size())), W, H);
                String lab = use.get(i)[1];
                FrameVote<Pipeline.Plate> vote = new FrameVote<>(3, 8, 2000, 0.3f);
                LiveChecks checks = new LiveChecks();
                Map<String, Long> recent = new HashMap<>();
                LiveBest best = new LiveBest();
                Set<String> oldKeys = new HashSet<>(), newKeys = new HashSet<>();
                Map<String, Integer> oldN = new HashMap<>();
                boolean read = false;
                int cy = 500 + r2.nextInt(200);
                for (int k = 0; k < 14; k++) {
                    long now = 1_000_000L * i + 150L * k;
                    int pw = 100 + 10 * k, cx = 130 + 128 * k;            // 128 px per 150 ms = 853 px/s
                    int[] px = frame(bg, crops.get(i), pw, cx, cy, 853 * SHUT[armT[arm]] / 1e9, sigma(SHUT[armT[arm]]), r2);
                    Object[] o = read(p, px, armFull[arm]);
                    Pipeline.Result res = (Pipeline.Result) o[0];
                    ams += (Double) o[1]; af++;
                    if (find(res, lab) != null) read = true;
                    List<FrameVote.Obs<Pipeline.Plate>> obs = new ArrayList<>();
                    for (Pipeline.Plate x : res.plates)
                        obs.add(new FrameVote.Obs<>(x.x1, x.y1, x.x2, x.y2, x.valid && x.sharpness >= MIN_SHARP, Vocab.normText(x.text), x.text, x));
                    List<FrameVote.Done<Pipeline.Plate>> done = vote.update(obs, now);
                    // old rule (CameraScreen before 11 Dec; Street Eye Auto today)
                    Set<String> thisFrame = new HashSet<>();
                    for (FrameVote.Obs<Pipeline.Plate> ob : obs) {
                        if (!verified(ob.payload) || !thisFrame.add(ob.key)) continue;
                        if (checks.next(ob.key, now) > 0) { oldRec[0]++; oldKeys.add(ob.key); if (!ob.key.equals(lab)) oldWrong[0]++; }
                    }
                    for (FrameVote.Done<Pipeline.Plate> d : done) {
                        if (checks.saved(d.key, now) > 0 || thisFrame.contains(d.key)) continue;
                        Long prev = recent.get(d.key);
                        if (prev != null && now - prev < 10_000) continue;
                        recent.put(d.key, now);
                        oldRec[0]++; oldKeys.add(d.key); if (!d.key.equals(lab)) oldWrong[0]++;
                    }
                    // new rule (Street Eye, LIVE_V2: CameraScreen.bestHits)
                    Set<String> seen = new HashSet<>();
                    for (FrameVote.Obs<Pipeline.Plate> ob : obs) {
                        Pipeline.Plate x = ob.payload;
                        if (!verified(x) || !seen.add(ob.key)) continue;
                        int d = best.offer(ob.key, true, x.sharpness < MIN_SHARP, x.sharpness, x.status, now);
                        if (d == LiveBest.NEW) { newRec[0]++; newKeys.add(ob.key); if (!ob.key.equals(lab)) newWrong[0]++; }
                        if (d == LiveBest.BETTER) newUp[0]++;
                    }
                    for (FrameVote.Done<Pipeline.Plate> dn : done) {
                        if (seen.contains(dn.key)) continue;
                        Pipeline.Plate x = dn.best;
                        for (FrameVote.Obs<Pipeline.Plate> ob : obs) if (ob.confirmed && ob.key.equals(dn.key)) x = ob.payload;
                        int d = best.offer(dn.key, false, false, x.sharpness, x.status, now);
                        if (d == LiveBest.NEW) { newRec[0]++; newKeys.add(dn.key); if (!dn.key.equals(lab)) newWrong[0]++; }
                        if (d == LiveBest.BETTER) newUp[0]++;
                    }
                }
                if (read) anyRead[0]++;
                if (oldKeys.contains(lab)) oldRight[0]++;
                if (newKeys.contains(lab)) newRight[0]++;
                LiveBest.Rec fin = best.rec(lab, 1_000_000L * i + 150L * 13);
                if (fin != null && fin.grade > 0) newFinalRight[0]++;
            }
            out.printf(Locale.US, "%-40s read right in >= 1 frame %2d/%d | OLD rule: %3d records (%.2f per plate), %2d plates with a right record, %2d records with a wrong text"
                            + " | NEW rule: %3d records (%.2f per plate), %2d plates with a right record (%2d of them sharp Verified), %2d wrong-text records, %3d upgrades | %.0f ms per frame%n",
                    armN[arm], anyRead[0], n2, oldRec[0], (double) oldRec[0] / n2, oldRight[0], oldWrong[0],
                    newRec[0], (double) newRec[0] / n2, newRight[0], newFinalRight[0], newWrong[0], newUp[0], ams / af);
        }
    }

    /** one CSV line (quotes allowed) */
    static List<String> csv(String l) {
        List<String> f = new ArrayList<>();
        StringBuilder sb = new StringBuilder();
        boolean q = false;
        for (int i = 0; i < l.length(); i++) {
            char c = l.charAt(i);
            if (q) { if (c == '"') { if (i + 1 < l.length() && l.charAt(i + 1) == '"') { sb.append('"'); i++; } else q = false; } else sb.append(c); }
            else if (c == '"') q = true;
            else if (c == ',') { f.add(sb.toString()); sb.setLength(0); }
            else sb.append(c);
        }
        f.add(sb.toString());
        return f;
    }
}
