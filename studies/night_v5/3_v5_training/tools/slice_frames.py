"""Cut boxed 4K frames into 640 px slices for detector training (and run a detector on slices, for pre-boxing).

Plates in a 3840x2160 frame are often 60-150 px wide. The app's detector looks at the whole picture at 576 px, where
such a plate becomes 9-23 px: too small to learn from. On 640 px slices of the full frame the plate keeps its pixels
(the team's SAHI study: slice fine-tuning SF gave +11.8 small-plate mAP50).

  python slice_frames.py <root with images/<split> + labels/<split>> <split> <out root> [--size 640] [--overlap 0.2]

Rules for a slice:
  - a plate box counts in the slice when at least 60 % of its area is inside; it is clipped to the slice;
  - a slice that cuts a plate badly (5-60 % inside) is DROPPED, so no half plate is learnt as background;
  - slices with plates are all kept; of the plate-free slices, 1 per frame is kept (random, seed 498) as background.
"""
import argparse
import os
import random

import cv2
import numpy as np

KEEP_IN, CUT_LO = 0.60, 0.05


def windows(w, h, size=640, overlap=0.2):
    step = int(size * (1 - overlap))
    xs = list(range(0, max(1, w - size) + 1, step))
    ys = list(range(0, max(1, h - size) + 1, step))
    if xs[-1] + size < w:
        xs.append(w - size)
    if ys[-1] + size < h:
        ys.append(h - size)
    return [(x, y, min(size, w), min(size, h)) for y in ys for x in xs]


def read_yolo(p, w, h):
    out = []
    if os.path.exists(p):
        for line in open(p, encoding='utf-8'):
            t = line.split()
            if len(t) >= 5:
                cx, cy, bw, bh = (float(v) for v in t[1:5])
                out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def slice_folder(root, split, out, size=640, overlap=0.2, seed=498):
    rng = random.Random(seed)
    idir, ldir = os.path.join(root, 'images', split), os.path.join(root, 'labels', split)
    oi, ol = os.path.join(out, 'images', split), os.path.join(out, 'labels', split)
    os.makedirs(oi, exist_ok=True)
    os.makedirs(ol, exist_ok=True)
    n_pos = n_bg = n_drop = n_box = 0
    for f in sorted(os.listdir(idir)):
        img = cv2.imdecode(np.fromfile(os.path.join(idir, f), np.uint8), 1)
        h, w = img.shape[:2]
        boxes = read_yolo(os.path.join(ldir, os.path.splitext(f)[0] + '.txt'), w, h)
        pos, bg = [], []
        for x, y, sw, sh in windows(w, h, size, overlap):
            keep, bad = [], False
            for b in boxes:
                ix1, iy1, ix2, iy2 = max(b[0], x), max(b[1], y), min(b[2], x + sw), min(b[3], y + sh)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                frac = inter / max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
                if frac >= KEEP_IN:
                    keep.append((ix1 - x, iy1 - y, ix2 - x, iy2 - y))
                elif frac > CUT_LO:
                    bad = True
            if bad:
                n_drop += 1
            elif keep:
                pos.append((x, y, sw, sh, keep))
            else:
                bg.append((x, y, sw, sh, []))
        chosen = pos + (rng.sample(bg, 1) if bg else [])
        for x, y, sw, sh, keep in chosen:
            name = f'{os.path.splitext(f)[0]}_x{x}_y{y}'
            cv2.imwrite(os.path.join(oi, name + '.jpg'), img[y:y + sh, x:x + sw], [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(os.path.join(ol, name + '.txt'), 'w') as fh:
                for x1, y1, x2, y2 in keep:
                    fh.write(f'0 {(x1 + x2) / 2 / sw:.6f} {(y1 + y2) / 2 / sh:.6f} {(x2 - x1) / sw:.6f} {(y2 - y1) / sh:.6f}\n')
            n_box += len(keep)
            n_pos += bool(keep)
            n_bg += not keep
    return f'{n_pos} slices with plates ({n_box} boxes), {n_bg} background slices, {n_drop} dropped (plate cut)'


def nms(boxes, thr=0.5):
    """boxes [(x1, y1, x2, y2, conf)] -> kept; overlap = intersection over the SMALLER box (a slice may see only part)"""
    boxes = sorted(boxes, key=lambda b: -b[4])
    out = []
    for b in boxes:
        ok = True
        for k in out:
            ix = max(0, min(b[2], k[2]) - max(b[0], k[0])) * max(0, min(b[3], k[3]) - max(b[1], k[1]))
            small = min((b[2] - b[0]) * (b[3] - b[1]), (k[2] - k[0]) * (k[3] - k[1]))
            if small > 0 and ix / small > thr:
                ok = False
                break
        if ok:
            out.append(b)
    return out


def predict_slices(model, img, size=640, overlap=0.2, conf=0.25, device=None):
    """Ultralytics model on every slice -> boxes in frame pixels [(x1, y1, x2, y2, conf)]"""
    h, w = img.shape[:2]
    wins = windows(w, h, size, overlap)
    out = []
    for k in range(0, len(wins), 16):
        part = wins[k:k + 16]
        res = model.predict([img[y:y + sh, x:x + sw] for x, y, sw, sh in part], imgsz=size, conf=conf, verbose=False,
                            device=device)
        for (x, y, _, _), r in zip(part, res):
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                out.append((x1 + x, y1 + y, x2 + x, y2 + y, c))
    return nms(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('split')
    ap.add_argument('out')
    ap.add_argument('--size', type=int, default=640)
    ap.add_argument('--overlap', type=float, default=0.2)
    a = ap.parse_args()
    print(slice_folder(a.root, a.split, a.out, a.size, a.overlap))
