import bd.nsu.banglalpr.core.Img;
import bd.nsu.banglalpr.core.Pipeline;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;

/** V5 (6 Dec 2026): does the phone engine (Pipeline.readCrop, normal and night) give the same text as the Python V5
 *  engine on the same VALIDATION crops? Reference: V5/tools/android_ref_v5.py writes read_ref_python_v5.tsv
 *  (crop path, true text, python normal, python night or empty).
 *    java -cp "out/rp;D:/498R/_android/dl/onnxruntime-1.20.0.jar" ReadParity ../onnx read_ref_python_v5.tsv v5 */
public class ReadParity {
    static String norm(String s) { return s == null ? "" : java.text.Normalizer.normalize(s, java.text.Normalizer.Form.NFC).replaceAll("[\\s\\-.:,_–—]", ""); }

    public static void main(String[] a) throws Exception {
        String onnx = a[0];
        Pipeline p = new Pipeline(a.length > 2 ? a[2] : "v5", name -> Files.readAllBytes(Paths.get(onnx, name)));
        int n = 0, same = 0, jRight = 0, pyRight = 0, nn = 0, sameN = 0, jRightN = 0, pyRightN = 0;
        long t = 0, tn = 0;
        for (String line : Files.readAllLines(Paths.get(a[1]), StandardCharsets.UTF_8)) {
            if (line.isEmpty()) continue;
            String[] f = line.split("\t", -1);
            BufferedImage bi = ImageIO.read(new File(f[0]));
            Img img = Img.fromArgb(bi.getRGB(0, 0, bi.getWidth(), bi.getHeight(), null, 0, bi.getWidth()), bi.getWidth(), bi.getHeight());
            long t0 = System.nanoTime();
            String j = p.readCrop(img, false).text;
            t += System.nanoTime() - t0;
            n++;
            if (norm(j).equals(norm(f[2]))) same++;
            else System.out.printf("normal differs: %s python %s / java %s%n", new File(f[0]).getName(), f[2], j);
            if (norm(j).equals(norm(f[1]))) jRight++;
            if (norm(f[2]).equals(norm(f[1]))) pyRight++;
            if (!f[3].isEmpty()) {
                t0 = System.nanoTime();
                String jn = p.readCrop(img, true).text;
                tn += System.nanoTime() - t0;
                nn++;
                if (norm(jn).equals(norm(f[3]))) sameN++;
                else System.out.printf("night differs: %s python %s / java %s%n", new File(f[0]).getName(), f[3], jn);
                if (norm(jn).equals(norm(f[1]))) jRightN++;
                if (norm(f[3]).equals(norm(f[1]))) pyRightN++;
            }
        }
        System.out.printf("normal: %d val crops, same text as python %d (%.2f %%); exact right java %d (%.2f %%) / python %d (%.2f %%); %.1f ms per crop (PC CPU)%n",
                n, same, 100.0 * same / n, jRight, 100.0 * jRight / n, pyRight, 100.0 * pyRight / n, t / 1e6 / n);
        System.out.printf("night: %d night val crops, same text as python %d (%.2f %%); exact right java %d (%.2f %%) / python %d (%.2f %%); %.1f ms per crop (PC CPU)%n",
                nn, sameN, 100.0 * sameN / Math.max(1, nn), jRightN, 100.0 * jRightN / Math.max(1, nn), pyRightN, 100.0 * pyRightN / Math.max(1, nn), tn / 1e6 / Math.max(1, nn));
    }
}
