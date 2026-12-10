import bd.nsu.banglalpr.core.Img;
import bd.nsu.banglalpr.core.Pipeline;
import bd.nsu.banglalpr.core.Vocab;

import javax.imageio.IIOImage;
import javax.imageio.ImageIO;
import javax.imageio.ImageWriteParam;
import javax.imageio.ImageWriter;
import javax.imageio.stream.MemoryCacheImageOutputStream;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.AffineTransform;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.*;

/** Street Eye worst-case test (10 Dec 2026): the V5 engine (unchanged models) on degraded copies of VAL pictures only
 *  (dataset/detection/images/val; never the T1-T3 test sets). Each picture is first read clean, as the app reads a
 *  gallery photo (long side 1600, day reading). A condition keeps a plate when the same text (Vocab.normText) is read
 *  again from the degraded copy. "rotN + upright" turns the picture as a phone held sideways would, then turns it back
 *  as the app does (CameraX rotationDegrees / EXIF), so it must equal the clean reading.
 *  Then app edge cases on the engine: no plate, many plates, tiny, huge, corrupt bytes.
 *    javac -encoding UTF-8 -cp D:/498R/_android/dl/onnxruntime-1.20.0.jar -d out/db ../app/src/main/java/bd/nsu/banglalpr/core/*.java src/DegradeBench.java
 *    java -Xmx6g -cp "out/db;D:/498R/_android/dl/onnxruntime-1.20.0.jar" DegradeBench ../onnx D:/498R/dataset/detection/images/val 150 */
public class DegradeBench {
    static Pipeline p;
    static final Random R = new Random(498);

    static Img img(BufferedImage b) {
        int w = b.getWidth(), h = b.getHeight();
        return Img.fromArgb(b.getRGB(0, 0, w, h, null, 0, w), w, h);
    }

    static BufferedImage rgb(int w, int h) { return new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB); }

    static BufferedImage fit(BufferedImage in, int max) {
        int w = in.getWidth(), h = in.getHeight();
        double s = Math.min(1.0, (double) max / Math.max(w, h));
        if (s >= 1.0 && in.getType() == BufferedImage.TYPE_INT_RGB) return in;
        int nw = Math.max(1, (int) Math.round(w * s)), nh = Math.max(1, (int) Math.round(h * s));
        BufferedImage o = rgb(nw, nh);
        Graphics2D g = o.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        g.drawImage(in, 0, 0, nw, nh, null);
        g.dispose();
        return o;
    }

    static Set<String> read(BufferedImage b) throws Exception {
        Pipeline.Result r = p.process(img(fit(b, 1600)), false);
        Set<String> s = new HashSet<>();
        for (Pipeline.Plate x : r.plates) if (x.valid) s.add(Vocab.normText(x.text));
        return s;
    }

    // ---------------------------------------------------------------- degradations
    static int clamp(double v) { return v < 0 ? 0 : v > 255 ? 255 : (int) v; }

    /** low light: exposure x0.3 then gamma 1.6 (darker mid-tones), optional sensor noise */
    static BufferedImage dark(BufferedImage in, double noise) {
        int w = in.getWidth(), h = in.getHeight();
        BufferedImage o = rgb(w, h);
        Random r = new Random(7);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int c = in.getRGB(x, y), out = 0;
            for (int k = 16; k >= 0; k -= 8) {
                double v = ((c >> k) & 255) / 255.0;
                v = Math.pow(v * 0.3, 1.6) * 255 + (noise > 0 ? r.nextGaussian() * noise : 0);
                out |= clamp(v) << k;
            }
            o.setRGB(x, y, out);
        }
        return o;
    }

    /** box kernel along x (motion) or a square (defocus), separable running sums */
    static BufferedImage blur(BufferedImage in, int rx, int ry) {
        int w = in.getWidth(), h = in.getHeight();
        int[] a = in.getRGB(0, 0, w, h, null, 0, w), b = new int[w * h];
        pass(a, b, w, h, rx, true);
        pass(b, a, w, h, ry, false);
        BufferedImage o = rgb(w, h);
        o.setRGB(0, 0, w, h, a, 0, w);
        return o;
    }

    static void pass(int[] src, int[] dst, int w, int h, int r, boolean horiz) {
        if (r <= 0) { System.arraycopy(src, 0, dst, 0, src.length); return; }
        int n = horiz ? w : h, lines = horiz ? h : w;
        for (int l = 0; l < lines; l++) {
            for (int i = 0; i < n; i++) {
                int sr = 0, sg = 0, sb = 0, cnt = 0;
                for (int k = Math.max(0, i - r); k <= Math.min(n - 1, i + r); k++) {
                    int c = src[horiz ? l * w + k : k * w + l];
                    sr += (c >> 16) & 255; sg += (c >> 8) & 255; sb += c & 255; cnt++;
                }
                dst[horiz ? l * w + i : i * w + l] = (sr / cnt) << 16 | (sg / cnt) << 8 | (sb / cnt);
            }
        }
    }

    /** turned by deg about the centre, canvas grown so nothing is cut (grey fill) */
    static BufferedImage rotate(BufferedImage in, double deg) {
        double t = Math.toRadians(deg), c = Math.abs(Math.cos(t)), s = Math.abs(Math.sin(t));
        int w = in.getWidth(), h = in.getHeight();
        int nw = (int) Math.round(w * c + h * s), nh = (int) Math.round(w * s + h * c);
        BufferedImage o = rgb(nw, nh);
        Graphics2D g = o.createGraphics();
        g.setColor(new Color(110, 110, 110));
        g.fillRect(0, 0, nw, nh);
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        AffineTransform at = new AffineTransform();
        at.translate(nw / 2.0, nh / 2.0);
        at.rotate(t);
        at.translate(-w / 2.0, -h / 2.0);
        g.drawImage(in, at, null);
        g.dispose();
        return o;
    }

    /** exact quarter turn (what a sideways phone delivers), no resampling */
    static BufferedImage quarter(BufferedImage in, int deg) {
        int w = in.getWidth(), h = in.getHeight();
        boolean swap = deg % 180 != 0;
        BufferedImage o = rgb(swap ? h : w, swap ? w : h);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int c = in.getRGB(x, y);
            if (deg == 90) o.setRGB(h - 1 - y, x, c);
            else if (deg == 180) o.setRGB(w - 1 - x, h - 1 - y, c);
            else if (deg == 270) o.setRGB(y, w - 1 - x, c);
            else o.setRGB(x, y, c);
        }
        return o;
    }

    /** an angled shot: the right side is k times shorter than the left (keystone), inverse-mapped, bilinear-free */
    static BufferedImage keystone(BufferedImage in, double k) {
        int w = in.getWidth(), h = in.getHeight();
        BufferedImage o = rgb(w, h);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            double f = 1.0 - (1.0 - k) * x / (double) w;               // column height factor
            double sy = h / 2.0 + (y - h / 2.0) / f;
            int iy = (int) Math.round(sy);
            o.setRGB(x, y, iy >= 0 && iy < h ? in.getRGB(x, iy) : 0x6E6E6E);
        }
        return o;
    }

    /** far away: shrunk to s and put in the middle of a grey canvas of the same size */
    static BufferedImage far(BufferedImage in, double s) {
        int w = in.getWidth(), h = in.getHeight();
        BufferedImage small = fit(in, (int) Math.round(Math.max(w, h) * s));
        BufferedImage o = rgb(w, h);
        Graphics2D g = o.createGraphics();
        g.setColor(new Color(110, 110, 110));
        g.fillRect(0, 0, w, h);
        g.drawImage(small, (w - small.getWidth()) / 2, (h - small.getHeight()) / 2, null);
        g.dispose();
        return o;
    }

    static BufferedImage jpeg(BufferedImage in, float q) throws Exception {
        ImageWriter wr = ImageIO.getImageWritersByFormatName("jpg").next();
        ByteArrayOutputStream bo = new ByteArrayOutputStream();
        ImageWriteParam pa = wr.getDefaultWriteParam();
        pa.setCompressionMode(ImageWriteParam.MODE_EXPLICIT);
        pa.setCompressionQuality(q);
        wr.setOutput(new MemoryCacheImageOutputStream(bo));
        wr.write(null, new IIOImage(in, null, null), pa);
        wr.dispose();
        return ImageIO.read(new ByteArrayInputStream(bo.toByteArray()));
    }

    interface Deg { BufferedImage apply(BufferedImage b) throws Exception; }

    public static void main(String[] a) throws Exception {
        String onnx = a[0];
        p = new Pipeline("v5", name -> Files.readAllBytes(Paths.get(onnx, name)));
        p.enableDarkZoom("v5_det60_v8n_576_s1.onnx", 576, 0.5f, 60f);
        File[] fs = new File(a[1]).listFiles((d, n) -> n.toLowerCase().endsWith(".jpg") || n.toLowerCase().endsWith(".png"));
        Arrays.sort(fs);
        int max = Math.min(fs.length, Integer.parseInt(a[2]));

        LinkedHashMap<String, Deg> cond = new LinkedHashMap<>();
        cond.put("low light (x0.3, gamma 1.6)", b -> dark(b, 0));
        cond.put("low light + noise (sigma 12)", b -> dark(b, 12));
        cond.put("motion blur (15 px)", b -> blur(b, 7, 0));
        cond.put("motion blur (31 px)", b -> blur(b, 15, 0));
        cond.put("defocus blur (9 px box)", b -> blur(b, 4, 4));
        cond.put("tilted +15 deg", b -> rotate(b, 15));
        cond.put("tilted -15 deg", b -> rotate(b, -15));
        cond.put("tilted +30 deg", b -> rotate(b, 30));
        cond.put("tilted -30 deg", b -> rotate(b, -30));
        cond.put("sideways 90 (not turned back)", b -> quarter(b, 90));
        cond.put("upside down 180 (not turned back)", b -> quarter(b, 180));
        cond.put("sideways 270 (not turned back)", b -> quarter(b, 270));
        cond.put("sideways 90 + app upright", b -> quarter(quarter(b, 90), 270));
        cond.put("upside down 180 + app upright", b -> quarter(quarter(b, 180), 180));
        cond.put("sideways 270 + app upright", b -> quarter(quarter(b, 270), 90));
        cond.put("angled shot (keystone 0.7)", b -> keystone(b, 0.7));
        cond.put("angled shot (keystone 0.5)", b -> keystone(b, 0.5));
        cond.put("far away (half size)", b -> far(b, 0.5));
        cond.put("far away (quarter size)", b -> far(b, 0.25));
        cond.put("JPEG quality 30", b -> jpeg(b, 0.30f));
        cond.put("JPEG quality 10", b -> jpeg(b, 0.10f));

        int[] kept = new int[cond.size()];
        int cleanPlates = 0, cleanPics = 0;
        long t0 = System.currentTimeMillis();
        List<BufferedImage> withPlate = new ArrayList<>();
        for (int i = 0; i < max; i++) {
            BufferedImage b0 = ImageIO.read(fs[i]);
            if (b0 == null) continue;
            BufferedImage b = fit(b0, 1600);
            Set<String> clean = read(b);
            if (clean.isEmpty()) continue;
            cleanPics++;
            cleanPlates += clean.size();
            if (withPlate.size() < 4) withPlate.add(b);
            int k = 0;
            for (Deg d : cond.values()) {
                Set<String> got = read(d.apply(b));
                for (String t : clean) if (got.contains(t)) kept[k]++;
                k++;
            }
            if (cleanPics % 10 == 0) System.err.printf("%d pictures, %.0f s%n", cleanPics, (System.currentTimeMillis() - t0) / 1000.0);
        }
        System.out.printf("Street Eye degraded-picture test (%s): first %d val pictures of %s; %d had a valid plate read clean (%d plates).%n",
                new java.text.SimpleDateFormat("d MMM yyyy").format(new Date()), max, a[1], cleanPics, cleanPlates);
        System.out.println("Read again exactly (same text as clean), per condition:");
        int k = 0;
        for (String n : cond.keySet()) { System.out.printf(Locale.US, "  %-36s %4d / %d  (%5.1f %%)%n", n, kept[k], cleanPlates, 100.0 * kept[k] / cleanPlates); k++; }

        System.out.println("Edge cases (engine on the PC; must not crash):");
        edge("no plate: flat grey 1280x720", () -> { BufferedImage g = rgb(1280, 720); fill(g, 0x808080); return p.process(img(g), false).plates.size() + " plates"; });
        edge("no plate: black 1600x1200", () -> p.process(img(rgb(1600, 1200)), false).plates.size() + " plates");
        edge("no plate: random noise 1280x720", () -> { BufferedImage g = rgb(1280, 720); for (int y = 0; y < 720; y++) for (int x = 0; x < 1280; x++) g.setRGB(x, y, R.nextInt(0xFFFFFF)); return p.process(img(g), false).plates.size() + " plates"; });
        edge("many plates: 4 val pictures in a 2x2 grid", () -> {
            int cw = 800, ch = 600; BufferedImage g = rgb(cw * 2, ch * 2); Graphics2D gg = g.createGraphics();
            for (int i = 0; i < withPlate.size(); i++) gg.drawImage(withPlate.get(i), (i % 2) * cw, (i / 2) * ch, cw, ch, null);
            gg.dispose(); Pipeline.Result r = p.process(img(g), false); return r.plates.size() + " plates (" + withPlate.size() + " pictures)"; });
        edge("tiny picture 32x24", () -> p.process(img(fit(withPlate.get(0), 32)), false).plates.size() + " plates");
        edge("tiny picture 1x1", () -> p.process(img(rgb(1, 1)), false).plates.size() + " plates");
        edge("huge picture 8000x6000, app-capped to 1600", () -> { BufferedImage g = rgb(8000, 6000); Graphics2D gg = g.createGraphics(); gg.drawImage(withPlate.get(0), 0, 0, 8000, 6000, null); gg.dispose(); return read(g).size() + " plates"; });
        edge("huge picture 6000x4000 sent to the engine uncapped", () -> { BufferedImage g = rgb(6000, 4000); Graphics2D gg = g.createGraphics(); gg.drawImage(withPlate.get(0), 0, 0, 6000, 4000, null); gg.dispose(); return p.process(img(g), false).plates.size() + " plates"; });
        edge("panorama 4000x300", () -> p.process(img(fit(rgb(4000, 300), 1600)), false).plates.size() + " plates");
        edge("corrupt file: JPEG cut in half", () -> {
            byte[] all = Files.readAllBytes(fs[0].toPath()); byte[] half = Arrays.copyOf(all, all.length / 2);
            BufferedImage g = null; try { g = ImageIO.read(new ByteArrayInputStream(half)); } catch (Exception e) { return "decoder refused (" + e.getClass().getSimpleName() + ")"; }
            return g == null ? "decoder returned nothing" : "decoded the top part, " + p.process(img(fit(g, 1600)), false).plates.size() + " plates"; });
        edge("corrupt file: random bytes", () -> { byte[] r = new byte[50000]; R.nextBytes(r); BufferedImage g = ImageIO.read(new ByteArrayInputStream(r)); return g == null ? "decoder returned nothing (app shows an error)" : "decoded?"; });
    }

    static void fill(BufferedImage g, int c) { Graphics2D gg = g.createGraphics(); gg.setColor(new Color(c)); gg.fillRect(0, 0, g.getWidth(), g.getHeight()); gg.dispose(); }

    interface Case { String run() throws Exception; }
    static void edge(String n, Case c) {
        long t = System.currentTimeMillis();
        try { System.out.printf("  %-50s OK: %s, %d ms%n", n, c.run(), System.currentTimeMillis() - t); }
        catch (Throwable e) { System.out.printf("  %-50s FAILED: %s%n", n, e); }
    }
}
