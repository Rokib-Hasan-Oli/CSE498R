package bd.nsu.banglalpr.streeteye;

import java.awt.image.BufferedImage;
import java.io.File;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import javax.imageio.ImageIO;

import bd.nsu.banglalpr.core.Img;
import bd.nsu.banglalpr.core.Net;
import bd.nsu.banglalpr.core.Pipeline;

/**
 * Street Eye 1.3 check (16 Dec 2026): the reading engine must give exactly the same results before and after the
 * 1.3 changes (online trial check, 45 s Live rule, new database columns, R8 build). Runs the engine as the app sets it
 * up (Engine.load: Pipeline("v5") + the V5 dark zoom, the model files packed in the APK: app/src/v5/assets first, then
 * app/src/v2/assets) on a fixed list of val photos (every 11th, sorted; never the T1-T3 test sets) and the 5 USB
 * camera test plates, in the three ways the app reads: Photo / gallery by day, the same at night (V5 night vote), and a
 * Live camera frame (no night vote, no retry detector, helper readers only for plates). Every number is printed in
 * full (Float.toString), so two runs can be compared with a plain diff.
 *   java ... bd.nsu.banglalpr.streeteye.DetectBaseline <app/src folder> <val folder> <camera plates folder> > out.txt
 */
public class DetectBaseline {
    public static void main(String[] args) throws Exception {
        Path src = Paths.get(args[0]);
        Net.threads = 4;                     // fixed, so both runs use the same settings (the app: 2-4 by phone)
        Net.xnnpack = false;                 // as Engine.load
        Pipeline p = new Pipeline("v5", name -> {
            Path a = src.resolve("v5/assets").resolve(name), b = src.resolve("v2/assets").resolve(name);
            return Files.readAllBytes(Files.exists(a) ? a : b);
        });
        p.enableDarkZoom("v5_det60_v8n_576_s1.onnx", 576, 0.5f, 60f);   // Engine.DARK_ZOOM_*
        List<File> photos = new ArrayList<>();
        File[] val = new File(args[1]).listFiles((d, n) -> n.toLowerCase().endsWith(".jpg") || n.toLowerCase().endsWith(".png"));
        Arrays.sort(val);
        for (int i = 0; i < val.length; i += 11) photos.add(val[i]);
        File[] cam = new File(args[2]).listFiles((d, n) -> n.toLowerCase().endsWith(".png") || n.toLowerCase().endsWith(".jpg"));
        Arrays.sort(cam);
        photos.addAll(Arrays.asList(cam));
        PrintStream out = new PrintStream(System.out, true, StandardCharsets.UTF_8);
        out.println("Street Eye engine results, " + photos.size() + " photos (val every 11th + camera test plates)");
        int plates = 0;
        for (File f : photos) {
            BufferedImage b = ImageIO.read(f);
            int w = b.getWidth(), h = b.getHeight();
            int[] px = b.getRGB(0, 0, w, h, null, 0, w);
            String[] modes = {"photo-day", "photo-night", "live"};
            for (String m : modes) {
                Img img = Img.fromArgb(px, w, h);
                Pipeline.Result r = m.equals("live") ? p.process(img, false, false, true) : p.process(img, m.equals("photo-night"));
                out.println(f.getName() + " " + m + " plates=" + r.plates.size() + " night=" + r.night + " darkZoom=" + r.darkZoom
                        + " added=" + r.darkZoomAdded + " light=" + r.sceneLight + " retry=" + r.retry);
                for (Pipeline.Plate q : r.plates) {
                    plates++;
                    out.println("  box=" + q.x1 + "," + q.y1 + "," + q.x2 + "," + q.y2 + " det=" + q.detConf + " text=" + q.text
                            + " en=" + q.english + " status=" + q.status + " valid=" + q.valid + " conf=" + q.conf
                            + " agree=" + q.charAgreement + " sharp=" + q.sharpness + " up=" + q.upscaled + " readers=" + q.readers);
                }
            }
        }
        out.println("plates in all modes: " + plates);
    }
}
