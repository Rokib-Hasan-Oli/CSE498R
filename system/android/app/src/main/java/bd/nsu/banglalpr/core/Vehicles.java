package bd.nsu.banglalpr.core;

import java.util.ArrayList;
import java.util.List;

/** The vehicle of each plate (27 Nov 2026), the same rule as the PC engine (V3/lpr/vehicles.py):
 *  a COCO YOLOv8s (coco_yolov8s.onnx, 640 px, confidence 0.15) finds bicycles, cars, motorcycles, buses and trucks; a
 *  plate belongs to the smallest vehicle box that holds the plate's centre and at least 60 % of its area. When no box
 *  holds it, the picture is the area around the plate and the type is "not found". COCO has no CNG / rickshaw class,
 *  so the type is rough. Used only for the saved vehicle picture: plate finding and reading do not change.
 *  Checked against the PC on val photos: desktop-test/src/VehicleParity.java. */
public final class Vehicles {
    final Yolo yolo;
    public float conf = 0.15f, minInside = 0.6f;

    public Vehicles(Net.Source src) throws Exception { yolo = new Yolo(src, "coco_yolov8s.onnx", 640, true); }

    public static String typeOf(int cocoClass) {
        switch (cocoClass) {
            case 1: return "bicycle / rickshaw";
            case 2: return "car";
            case 3: return "motorcycle";
            case 5: return "bus";
            case 7: return "truck";
            default: return null;
        }
    }

    /** vehicle boxes of a photo (only the five vehicle classes) */
    public List<Yolo.Box> detect(Img img) throws Exception {
        List<Yolo.Box> out = new ArrayList<>();
        for (Yolo.Box b : yolo.predict(img, conf)) if (typeOf(b.cls) != null) out.add(b);
        return out;
    }

    static float insideShare(float px1, float py1, float px2, float py2, Yolo.Box v) {
        float ix = Math.max(0, Math.min(px2, v.x2) - Math.max(px1, v.x1)) * Math.max(0, Math.min(py2, v.y2) - Math.max(py1, v.y1));
        return ix / Math.max(1e-6f, (px2 - px1) * (py2 - py1));
    }

    /** the vehicle that holds this plate box, or null */
    public Yolo.Box attach(float px1, float py1, float px2, float py2, List<Yolo.Box> vehicles) {
        float cx = (px1 + px2) / 2, cy = (py1 + py2) / 2;
        Yolo.Box best = null;
        float bestArea = Float.MAX_VALUE;
        for (Yolo.Box v : vehicles) {
            if (cx < v.x1 || cx > v.x2 || cy < v.y1 || cy > v.y2) continue;
            if (insideShare(px1, py1, px2, py2, v) < minInside) continue;
            float a = (v.x2 - v.x1) * (v.y2 - v.y1);
            if (a < bestArea) { bestArea = a; best = v; }
        }
        return best;
    }

    /** picture of the vehicle (box + 4 %), or the area around the plate (3 plate widths each side, 5 heights up,
     *  1.5 down); long side at most 960 px */
    public static Img crop(Img img, float px1, float py1, float px2, float py2, Yolo.Box v) {
        float x1, y1, x2, y2, mx, my;
        if (v != null) {
            x1 = v.x1; y1 = v.y1; x2 = v.x2; y2 = v.y2; mx = 0.04f * (x2 - x1); my = 0.04f * (y2 - y1);
        } else {
            float pw = px2 - px1, ph = py2 - py1;
            x1 = px1 - 3 * pw; x2 = px2 + 3 * pw; y1 = py1 - 5 * ph; y2 = py2 + 1.5f * ph; mx = my = 0;
        }
        int a = (int) Math.max(0, x1 - mx), b = (int) Math.max(0, y1 - my);
        int c = (int) Math.min(img.w, x2 + mx), d = (int) Math.min(img.h, y2 + my);
        if (c <= a || d <= b) return null;
        Img out = img.crop(a, b, c, d);
        float s = 960f / Math.max(out.w, out.h);
        if (s < 1) out = out.resizeLinear(Math.max(1, Math.round(out.w * s)), Math.max(1, Math.round(out.h * s)));
        return out;
    }

    /** fill p.vehicleType / vehicleConf / vehicleCrop for every plate of one photo (one detector run) */
    public void fill(Img img, List<Pipeline.Plate> plates) throws Exception {
        if (plates.isEmpty()) return;
        List<Yolo.Box> vs = detect(img);
        for (Pipeline.Plate p : plates) {
            Yolo.Box v = attach(p.x1, p.y1, p.x2, p.y2, vs);
            p.vehicleType = v == null ? "not found" : typeOf(v.cls);
            p.vehicleConf = v == null ? 0 : v.conf;
            p.vehicleCrop = crop(img, p.x1, p.y1, p.x2, p.y2, v);
        }
    }
}
