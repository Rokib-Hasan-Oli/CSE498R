import bd.nsu.banglalpr.core.Img;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;

/** V4 "skip blurry frames": does Img.sharpness (phone) give the same score and the same skip decision as
 *  V4/lpr/pipeline.py sharpness on the 766 OCR val crops? Reference: V4/tools/sharpness_ref.py.
 *    java -cp "out/sp;D:/498R/_android/dl/onnxruntime-1.20.0.jar" SharpParity sharpness_ref_python.tsv 641.7 */
public class SharpParity {
    public static void main(String[] a) throws Exception {
        double t = Double.parseDouble(a[1]);
        int n = 0, same = 0, close = 0;
        double maxRel = 0;
        for (String line : Files.readAllLines(Paths.get(a[0]), StandardCharsets.UTF_8)) {
            if (line.isEmpty()) continue;
            String[] f = line.split("\t");
            BufferedImage bi = ImageIO.read(new File(f[0]));
            Img img = Img.fromArgb(bi.getRGB(0, 0, bi.getWidth(), bi.getHeight(), null, 0, bi.getWidth()), bi.getWidth(), bi.getHeight());
            double j = img.sharpness(), p = Double.parseDouble(f[1]);
            boolean js = j < t, ps = f[2].equals("1");
            n++;
            if (js == ps) same++;
            else System.out.printf("skip decision differs: %s python %.2f java %.2f%n", new File(f[0]).getName(), p, j);
            double rel = Math.abs(j - p) / Math.max(1, p);
            maxRel = Math.max(maxRel, rel);
            if (rel < 0.01) close++;
        }
        System.out.printf("crops %d: same skip decision %d (%.2f %%), score within 1 %% %d (%.2f %%), largest difference %.2f %%%n",
                n, same, 100.0 * same / n, close, 100.0 * close / n, 100 * maxRel);
    }
}
