import bd.nsu.banglalpr.core.Img;
import bd.nsu.banglalpr.core.Pipeline;
import bd.nsu.banglalpr.core.Vocab;

import javax.imageio.ImageIO;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.File;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.Locale;

/** Street Eye Live camera speed (9 Dec 2026): the V5 engine on Live-sized frames (long side 1280, as the 1280x720
 *  camera frames) on the PC, three ways:
 *    A  as the app reads Live frames between 18:00 and 06:00 (night = vote10 reading, a second detector on empty frames)
 *    B  the day reading rule (the two V5 char readers, helpers only when they disagree), second detector on empty frames
 *    C  B without the second detector on empty frames (Pipeline.process(img, night, false))
 *    D  C, and the three helper readers only when one of the two first readings is a valid plate
 *       (Pipeline.process(img, false, false, true); added 9 Dec 2026 evening after the USB camera test in BlueStacks)
 *  "plate" frames = the photos; "empty" frames = the top quarter of each photo stretched to 1280x720 (sky, walls).
 *  Same plates and texts are counted too (C against A, D against C). Run 9 Dec 2026 evening (PC CPU, BlueStacks running): livebench_teammate.txt
 *    javac -encoding UTF-8 -cp D:/498R/_android/dl/onnxruntime-1.20.0.jar -d out/lb ../app/src/main/java/bd/nsu/banglalpr/core/*.java src/LiveBench.java
 *    java -cp "out/lb;D:/498R/_android/dl/onnxruntime-1.20.0.jar" LiveBench ../onnx "D:/498R/New Dataset From Teammat" 30
 *  Optional 4th argument: labels.csv (photo,file,plate_text,...; D:/498R/V5_Night_Work/6_Teammate_test/labels.csv):
 *  a labelled photo counts as read right when one of its plates has the label's text (Vocab.normText). */
public class LiveBench {
    static Img img(BufferedImage b) {
        int w = b.getWidth(), h = b.getHeight();
        int[] px = b.getRGB(0, 0, w, h, null, 0, w);
        return Img.fromArgb(px, w, h);
    }

    static int has(Pipeline.Result r, String lab) {
        for (Pipeline.Plate x : r.plates) if (Vocab.normText(x.text).equals(lab)) return 1;
        return 0;
    }

    static BufferedImage fit(BufferedImage in, int w, int h) {
        BufferedImage o = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = o.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(in, 0, 0, w, h, null);
        g.dispose();
        return o;
    }

    public static void main(String[] a) throws Exception {
        String onnx = a[0];
        Pipeline p = new Pipeline("v5", name -> Files.readAllBytes(Paths.get(onnx, name)));
        p.enableDarkZoom("v5_det60_v8n_576_s1.onnx", 576, 0.5f, 60f);
        File[] fs = new File(a[1]).listFiles((d, n) -> n.toLowerCase().endsWith(".jpg") || n.toLowerCase().endsWith(".png"));
        Arrays.sort(fs);
        int max = Math.min(fs.length, Integer.parseInt(a[2]));
        double[] tA = new double[2], tB = new double[2], tC = new double[2], tD = new double[2];   // [plate frames, empty frames]
        int platesD = 0, rightD = 0, helpC = 0, helpD = 0, sameCD = 0;
        int[] nA = new int[2], nC = new int[2];
        int frames = 0, empties = 0, sameText = 0, platesA = 0, platesC = 0, labelled = 0, rightA = 0, rightB = 0, rightC = 0;
        java.util.Map<String, String> labels = new java.util.HashMap<>();
        if (a.length > 3)
            for (String l : Files.readAllLines(Paths.get(a[3]), java.nio.charset.StandardCharsets.UTF_8)) {
                String[] f = l.split(",", -1);
                if (f.length > 2 && f[1].endsWith(".jpg") && !f[2].trim().isEmpty()) labels.put(f[1], Vocab.normText(f[2].trim()));
            }
        for (int i = 0; i < max; i++) {
            BufferedImage b = ImageIO.read(fs[i]);
            if (b == null) continue;
            int w = b.getWidth(), h = b.getHeight();
            float s = 1280f / Math.max(w, h);
            Img frame = img(fit(b, Math.round(w * s), Math.round(h * s)));
            Img empty = img(fit(b.getSubimage(0, 0, w, Math.max(1, h / 4)), 1280, 720));
            if (i == 0) { p.process(frame, true); p.process(frame, false); }       // warm up
            Pipeline.Result ra = p.process(frame, true);
            Pipeline.Result rb = p.process(frame, false);
            Pipeline.Result rc = p.process(frame, false, false);
            Pipeline.Result rd = p.process(frame, false, false, true);
            tA[0] += ra.msTotal; tB[0] += rb.msTotal; tC[0] += rc.msTotal; tD[0] += rd.msTotal; frames++;
            platesD += rd.plates.size();
            for (Pipeline.Plate x : rc.plates) if (x.readers.size() > 2) helpC++;
            for (Pipeline.Plate x : rd.plates) if (x.readers.size() > 2) helpD++;
            for (Pipeline.Plate x : rc.plates) for (Pipeline.Plate y : rd.plates)
                if (Math.abs(x.x1 - y.x1) < 1 && Math.abs(x.y1 - y.y1) < 1 && x.text.equals(y.text) && x.status.equals(y.status)) { sameCD++; break; }
            platesA += ra.plates.size(); platesC += rc.plates.size();
            for (Pipeline.Plate x : ra.plates) for (Pipeline.Plate y : rc.plates)
                if (Math.abs(x.x1 - y.x1) < 4 && Math.abs(x.y1 - y.y1) < 4 && x.text.equals(y.text)) { sameText++; break; }
            String lab = labels.get(fs[i].getName());
            if (lab != null) { labelled++; rightA += has(ra, lab); rightB += has(rb, lab); rightC += has(rc, lab); rightD += has(rd, lab); }
            Pipeline.Result ea = p.process(empty, true), eb = p.process(empty, false), ec = p.process(empty, false, false),
                    ed = p.process(empty, false, false, true);
            tA[1] += ea.msTotal; tB[1] += eb.msTotal; tC[1] += ec.msTotal; tD[1] += ed.msTotal; empties++;
            nA[1] += ea.plates.size(); nC[1] += ec.plates.size();
            System.out.printf(Locale.US, "%-40s plates %d/%d  A %6.0f  B %6.0f  C %6.0f  D %6.0f ms | empty A %6.0f  B %6.0f  C %6.0f  D %6.0f ms%n",
                    fs[i].getName(), ra.plates.size(), rc.plates.size(), ra.msTotal, rb.msTotal, rc.msTotal, rd.msTotal,
                    ea.msTotal, eb.msTotal, ec.msTotal, ed.msTotal);
        }
        System.out.printf(Locale.US, "%nframes with the photo (%d): A %.0f ms, B %.0f ms, C %.0f ms per frame; plates A %d, C %d, same box + text %d%n",
                frames, tA[0] / frames, tB[0] / frames, tC[0] / frames, platesA, platesC, sameText);
        System.out.printf(Locale.US, "D: %.0f ms per frame with the photo, %.0f ms per empty frame; plates C %d, D %d; helpers ran on C %d, D %d plates; same box + text + status C/D %d%n",
                tD[0] / frames, tD[1] / empties, platesC, platesD, helpC, helpD, sameCD);
        if (labelled > 0) System.out.printf(Locale.US, "labelled photos %d: read right A %d, B %d, C %d, D %d%n", labelled, rightA, rightB, rightC, rightD);
        System.out.printf(Locale.US, "empty frames (%d): A %.0f ms, B %.0f ms, C %.0f ms per frame; boxes found A %d, C %d%n",
                empties, tA[1] / empties, tB[1] / empties, tC[1] / empties, nA[1], nC[1]);
    }
}
