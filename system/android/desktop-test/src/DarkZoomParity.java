import bd.nsu.banglalpr.core.Img;
import bd.nsu.banglalpr.core.Pipeline;
import bd.nsu.banglalpr.core.Yolo;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

/** V4 dark zoom: does the phone engine (Pipeline.detect with enableDarkZoom) find the same plate boxes as
 *  V4/lpr/pipeline.py LPRSystem.detect on the same photos? Reference: V4/tools/dark_zoom_ref.py writes
 *  dark_zoom_ref_python.tsv (photo, scene light, zoom ran, boxes "x1,y1,x2,y2,conf;...").
 *    java -cp "out/dz;D:/498R/_android/dl/onnxruntime-1.20.0.jar" DarkZoomParity ../onnx dark_zoom_ref_python.tsv
 *  V5: ... DarkZoomParity ../onnx dark_zoom_ref_python_v5.tsv 576 0.5 v5 v5_det60_v8n_576_s1.onnx (7 Dec 2026; 6 Dec: v5_det_v8n_576_s2.onnx) (ref: V5/tools/dark_zoom_ref.py) */
public class DarkZoomParity {
    static float iou(float[] a, Yolo.Box b) {
        float ix = Math.max(0, Math.min(a[2], b.x2) - Math.max(a[0], b.x1)) * Math.max(0, Math.min(a[3], b.y2) - Math.max(a[1], b.y1));
        float u = (a[2] - a[0]) * (a[3] - a[1]) + (b.x2 - b.x1) * (b.y2 - b.y1) - ix;
        return u > 0 ? ix / u : 0;
    }

    public static void main(String[] a) throws Exception {
        String onnx = a[0];
        // V5 (6 Dec 2026): optional engine version (a[4], default v2) and dark-zoom detector file (a[5], default p18)
        Pipeline p = new Pipeline(a.length > 4 ? a[4] : "v2", name -> Files.readAllBytes(Paths.get(onnx, name)));
        p.enableDarkZoom(a.length > 5 ? a[5] : "p18_v8n_576.onnx", Integer.parseInt(a.length > 2 ? a[2] : "960"),
                Float.parseFloat(a.length > 3 ? a[3] : "0.5"), 60f);
        int n = 0, sameRan = 0, sameBoxes = 0, pyBoxes = 0, jBoxes = 0, darkPhotos = 0;
        long t = 0, tDark = 0;
        for (String line : Files.readAllLines(Paths.get(a[1]), StandardCharsets.UTF_8)) {
            if (line.isEmpty()) continue;
            String[] f = line.split("\t", -1);
            List<float[]> py = new ArrayList<>();
            if (!f[3].isEmpty())
                for (String b : f[3].split(";")) {
                    String[] v = b.split(",");
                    py.add(new float[]{Float.parseFloat(v[0]), Float.parseFloat(v[1]), Float.parseFloat(v[2]), Float.parseFloat(v[3])});
                }
            BufferedImage bi = ImageIO.read(new File(f[0]));
            Img img = Img.fromArgb(bi.getRGB(0, 0, bi.getWidth(), bi.getHeight(), null, 0, bi.getWidth()), bi.getWidth(), bi.getHeight());
            Pipeline.Result r = new Pipeline.Result();
            long t0 = System.nanoTime();
            List<Yolo.Box> j = p.detect(img, false, r);
            long dt = System.nanoTime() - t0;
            t += dt;
            boolean pyRan = f[2].equals("1");
            if (pyRan) { darkPhotos++; tDark += dt; }
            n++;
            pyBoxes += py.size();
            jBoxes += j.size();
            if (pyRan == r.darkZoom) sameRan++;
            else System.out.printf("zoom ran differs: %s python %s (scene %s) / java %s (scene %.2f)%n",
                    new File(f[0]).getName(), pyRan, f[1], r.darkZoom, r.sceneLight);
            boolean same = py.size() == j.size();
            for (int i = 0; same && i < py.size(); i++) same = iou(py.get(i), j.get(i)) > 0.95f;
            if (same) sameBoxes++;
            else System.out.printf("boxes differ: %s python %d / java %d%n", new File(f[0]).getName(), py.size(), j.size());
        }
        System.out.printf("photos %d (dark zoom ran on %d): same zoom decision %d (%.2f %%), same boxes (count + IoU > 0.95 in order) %d (%.2f %%)%n",
                n, darkPhotos, sameRan, 100.0 * sameRan / n, sameBoxes, 100.0 * sameBoxes / n);
        System.out.printf("boxes: python %d, java %d; java plate finding %.1f ms per photo, %.1f ms per dark photo (PC CPU)%n",
                pyBoxes, jBoxes, t / 1e6 / n, darkPhotos == 0 ? 0 : tDark / 1e6 / darkPhotos);
    }
}
