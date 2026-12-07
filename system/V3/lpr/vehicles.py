"""Vehicle of each plate (added 27 Nov 2026): a COCO YOLOv8s finds cars, motorcycles, buses, trucks and bicycles; each
plate is given the vehicle box that holds it, and the vehicle picture is saved next to the plate picture.

COCO has no class for a CNG auto-rickshaw, a rickshaw or a leguna: they come out as car / truck / motorcycle /
bicycle or are not found. When no vehicle box holds the plate, the area around the plate is saved instead (type
"not found"), so every record still shows the vehicle. Settings chosen on VAL photos (27 Nov 2026, plates that fall
inside a vehicle box): YOLOv8s 640 conf 0.15 = our val day 90.3 %, our val night 81.2 %, NightLPD-BD val 69.8 %
(YOLOv8n 640 0.25: 84.8 / 58.8 / 55.6; YOLOv8s 640 0.25: 88.4 / 76.2 / 65.1; 960 px was worse).
"""
import cv2

COCO_VEHICLES = {1: 'bicycle / rickshaw', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}


def inside_share(p, v):
    """share of plate box p that lies inside box v"""
    ix = max(0.0, min(p[2], v[2]) - max(p[0], v[0])) * max(0.0, min(p[3], v[3]) - max(p[1], v[1]))
    return ix / max(1e-6, (p[2] - p[0]) * (p[3] - p[1]))


class VehicleFinder:
    def __init__(self, cfg, device=None, wdir=None):
        from ultralytics import YOLO
        from .readers import pick_device, weight
        self.model = YOLO(weight(cfg['file'], wdir))
        self.imgsz = cfg.get('imgsz', 640)
        self.conf = cfg.get('conf', 0.15)
        self.min_inside = cfg.get('min_inside', 0.6)
        self.device = pick_device(device)

    def detect(self, img):
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, classes=list(COCO_VEHICLES), device=self.device,
                               verbose=False)[0]
        return [(*b.tolist(), float(c), COCO_VEHICLES.get(int(k), 'vehicle'))
                for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())]

    def attach(self, plate_boxes, vehicles):
        """for each plate box: the vehicle (x1, y1, x2, y2, conf, type) that holds it, or None. A vehicle that holds
        the plate's centre and at least min_inside of its area; among those the smallest box (the nearest vehicle)."""
        out = []
        for p in plate_boxes:
            cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
            ok = [v for v in vehicles if v[0] <= cx <= v[2] and v[1] <= cy <= v[3] and inside_share(p, v) >= self.min_inside]
            out.append(min(ok, key=lambda v: (v[2] - v[0]) * (v[3] - v[1])) if ok else None)
        return out


def vehicle_crop(img, plate_box, veh):
    """picture of the vehicle (box + 4 % margin), or, with no vehicle box, the area around the plate (about a car's
    rear: 3 plate widths to each side, 5 plate heights up, 1.5 down)."""
    h, w = img.shape[:2]
    if veh is not None:
        x1, y1, x2, y2 = veh[:4]
        mx, my = 0.04 * (x2 - x1), 0.04 * (y2 - y1)
    else:
        x1, y1, x2, y2 = plate_box[:4]
        pw, ph = x2 - x1, y2 - y1
        x1, x2, y1, y2 = x1 - 3 * pw, x2 + 3 * pw, y1 - 5 * ph, y2 + 1.5 * ph
        mx = my = 0
    a, b = int(max(0, x1 - mx)), int(max(0, y1 - my))
    c, d = int(min(w, x2 + mx)), int(min(h, y2 + my))
    crop = img[b:d, a:c]
    # keep files small: long side at most 960 px
    s = 960 / max(crop.shape[:2]) if crop.size else 1
    if s < 1:
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return crop
