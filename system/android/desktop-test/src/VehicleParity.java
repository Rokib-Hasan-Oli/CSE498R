import bd.nsu.banglalpr.core.Img;
import bd.nsu.banglalpr.core.Net;
import bd.nsu.banglalpr.core.Vehicles;
import bd.nsu.banglalpr.core.Yolo;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Same vehicle as the PC? The Android Vehicles class (desktop ONNX Runtime, coco_yolov8s.onnx) against V3/lpr/vehicles.py
 *  on val photos. Reference file: vehicle_ref_python.tsv (photo, plate box, python type, python vehicle box).
 *    java -cp "out/vp;D:/498R/_android/dl/onnxruntime-1.20.0.jar" VehicleParity ../onnx vehicle_ref_python.tsv */
public class VehicleParity {
    static float iou(float[] a, float[] b) {
        float ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
        float u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix;
        return u > 0 ? ix / u : 0;
    }

    public static void main(String[] a) throws Exception {
        String onnx = a[0];
        Vehicles v = new Vehicles(name -> Files.readAllBytes(Paths.get(onnx, name)));
        List<String> lines = Files.readAllLines(Paths.get(a[1]), StandardCharsets.UTF_8);
        Map<String, List<Yolo.Box>> cache = new HashMap<>();
        int n = 0, sameType = 0, sameBox = 0, pyFound = 0, jFound = 0;
        long t = 0;
        for (String line : lines) {
            if (line.isEmpty()) continue;
            String[] f = line.split("\t", -1);
            float[] p = {Float.parseFloat(f[1]), Float.parseFloat(f[2]), Float.parseFloat(f[3]), Float.parseFloat(f[4])};
            List<Yolo.Box> vs = cache.get(f[0]);
            if (vs == null) {
                BufferedImage bi = ImageIO.read(new File(f[0]));
                Img img = Img.fromArgb(bi.getRGB(0, 0, bi.getWidth(), bi.getHeight(), null, 0, bi.getWidth()), bi.getWidth(), bi.getHeight());
                long t0 = System.nanoTime();
                vs = v.detect(img);
                t += System.nanoTime() - t0;
                cache.put(f[0], vs);
            }
            Yolo.Box j = v.attach(p[0], p[1], p[2], p[3], vs);
            String jt = j == null ? "not found" : Vehicles.typeOf(j.cls);
            n++;
            if (!f[5].equals("not found")) pyFound++;
            if (j != null) jFound++;
            if (jt.equals(f[5])) {
                sameType++;
                if (j == null || iou(new float[]{j.x1, j.y1, j.x2, j.y2},
                        new float[]{Float.parseFloat(f[6]), Float.parseFloat(f[7]), Float.parseFloat(f[8]), Float.parseFloat(f[9])}) > 0.95f) sameBox++;
            } else {
                System.out.println("differs: " + new File(f[0]).getName() + " python " + f[5] + " / java " + jt);
            }
        }
        System.out.printf("plates %d: same vehicle type %d (%.2f %%), same type and box (IoU > 0.95) %d (%.2f %%)%n",
                n, sameType, 100.0 * sameType / n, sameBox, 100.0 * sameBox / n);
        System.out.printf("vehicle found: python %d, java %d; java detector %.1f ms per photo (PC CPU, %d photos)%n",
                pyFound, jFound, t / 1e6 / cache.size(), cache.size());
    }
}
