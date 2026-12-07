"""Which plate detector finds the most night plates in 4K video frames?

Test frames: the 401 NightLPD-BD night photos (Dhaka, labelled boxes, never used to train any of our models) resized to
540 x 540 and tiled 7 x 4 into 3840 x 2160 frames, so a plate is about as many pixels as in the 4K YouTube videos
(NightLPD-BD median plate 229 px at 1024 -> ~121 px; Gulshan video median 115 px). 15 frames, 436 boxed plates.
Found = a detector box with IoU >= 0.5 with the authors' box. Extra = boxes that match no labelled plate (some are
real plates the authors did not box). Every setup sees the same frames.

  python compare_detectors.py [--out results]       (needs ultralytics + a GPU; ~5 min)
"""
import argparse
import json
import os
import random
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

NLPD = 'D:/498R/_cache/NightLPD-BD/yolo'
W4 = 'D:/498R/BanglaLPR_System/V4/models/weights'
P = 'D:/498R/docs/Rokib Hasna'
WEIGHTS = {
    'p18_v8n_576': f'{W4}/p18_v8n_576.pt',
    'p06_det_v8s': f'{W4}/p06_det_v8s.pt',
    'p35_det_v8s': f'{P}/new5/35_HVI - A New Color Space for Low-light Image Enhancement/After Train/github_upload/weights/paper35/MD.Rokib.Hasan.Oli/best_det_v8s.pt',
    'p02_lpd_v12s': f'{P}/2_Cascaded YOLO-based approach for Bangladeshi license plate identification and number recognition/After train/github_upload/weights/paper02/MD.Rokib.Hasan.Oli/best_lpd_v12s.pt',
    'p33_y26s': f'{P}/new5/33_YOLO26 - Key Architectural Enhancements and Performance Benchmarking/After Train/github_upload/weights/paper33/MD.Rokib.Hasan.Oli/best_y26s.pt',
    'p33_y26n_p2': f'{P}/new5/33_YOLO26 - Key Architectural Enhancements and Performance Benchmarking/After Train/github_upload/weights/paper33/MD.Rokib.Hasan.Oli/best_y26n_p2.pt',
    'p36_v8s_1280': f'{P}/new5/36_SAHI - Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection/After Train/github_upload/weights/paper36/MD.Rokib.Hasan.Oli/best_det_v8s_1280.pt',
    'p36_v8s_sf': f'{P}/new5/36_SAHI - Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection/After Train/github_upload/weights/paper36/MD.Rokib.Hasan.Oli/best_det_v8s_sf.pt',
}
CELL, COLS, ROWS, FW, FH = 540, 7, 4, 3840, 2160


def make_frames(seed=0):
    ims = []
    for sp in ('train', 'val', 'test'):
        d = f'{NLPD}/images/{sp}'
        ims += [(os.path.join(d, f), f'{NLPD}/labels/{sp}/' + os.path.splitext(f)[0] + '.txt') for f in sorted(os.listdir(d))]
    random.Random(seed).shuffle(ims)
    frames = []
    per = COLS * ROWS
    for s in range(0, len(ims), per):
        canvas = np.zeros((FH, FW, 3), np.uint8)
        gt = []
        for k, (ip, lp) in enumerate(ims[s:s + per]):
            x0, y0 = (k % COLS) * CELL, (k // COLS) * CELL
            canvas[y0:y0 + CELL, x0:x0 + CELL] = cv2.resize(cv2.imread(ip), (CELL, CELL), interpolation=cv2.INTER_AREA)
            for l in open(lp).read().split('\n'):
                v = l.split()
                if len(v) >= 5:
                    cx, cy, w, h = map(float, v[1:5])
                    gt.append([x0 + (cx - w / 2) * CELL, y0 + (cy - h / 2) * CELL, x0 + (cx + w / 2) * CELL, y0 + (cy + h / 2) * CELL])
        frames.append((canvas, np.array(gt)))
    return frames


def iou(a, b):
    ix = np.maximum(0, np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]))
    iy = np.maximum(0, np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]))
    inter = ix * iy
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-9)


def ios(a, b):
    """intersection / smaller box (the tile-pass rule of the Kaggle notebook)"""
    ix = np.maximum(0, np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]))
    iy = np.maximum(0, np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]))
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return ix * iy / (np.minimum(ar(a)[:, None], ar(b)[None, :]) + 1e-9)


class Det:
    def __init__(self, name, imgsz, conf=0.25):
        self.m, self.imgsz, self.conf = YOLO(WEIGHTS[name]), imgsz, conf

    def __call__(self, img, ox=0, oy=0):
        r = self.m.predict(img, imgsz=self.imgsz, conf=self.conf, device=0, verbose=False)[0]
        b = r.boxes.xyxy.cpu().numpy().reshape(-1, 4) + [ox, oy, ox, oy]
        return np.hstack([b, r.boxes.conf.cpu().numpy().reshape(-1, 1)])


def merge(base, extra, thr=0.5):
    """add boxes of `extra` that overlap no kept box (intersection / smaller box < thr), highest score first"""
    keep = list(base)
    for b in sorted(extra, key=lambda x: -x[4]):
        if not keep or ios(np.array([b[:4]]), np.array(keep)[:, :4]).max() < thr:
            keep.append(b)
    return np.array(keep).reshape(-1, 5)


def tiles(img, n_x, n_y, overlap=0.0):
    H, W = img.shape[:2]
    tw, th = W / n_x, H / n_y
    ow, oh = tw * overlap, th * overlap
    for j in range(n_y):
        for i in range(n_x):
            x1, y1 = int(max(0, i * tw - ow)), int(max(0, j * th - oh))
            x2, y2 = int(min(W, (i + 1) * tw + ow)), int(min(H, (j + 1) * th + oh))
            yield img[y1:y2, x1:x2], x1, y1


def slices(img, size=640, overlap=0.2):
    H, W = img.shape[:2]
    step = int(size * (1 - overlap))
    xs = list(range(0, max(1, W - size), step)) + [W - size]
    ys = list(range(0, max(1, H - size), step)) + [H - size]
    for y in sorted(set(ys)):
        for x in sorted(set(xs)):
            yield img[y:y + size, x:x + size], x, y


def setups(D):
    """name -> function(frame) -> boxes [x1 y1 x2 y2 conf]"""
    def v4_whole(f):          # V4: p18 @576 + dark zoom (p18 @960 when mean grey < 60)
        b = D['p18'](f)
        if cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean() < 60:
            b = merge(b, D['p18_960'](f))
        return b

    def v4_tiles(f):          # what the Kaggle notebook ran: V4 + 2x2 tiles with p18 @960
        b = v4_whole(f)
        for t, x, y in tiles(f, 2, 2):
            b = merge(b, D['p18_960'](t, x, y))
        return b

    def tiles_with(key, nx, ny, ov=0.0):
        def fn(f):
            b = v4_whole(f)
            for t, x, y in tiles(f, nx, ny, ov):
                b = merge(b, D[key](t, x, y))
            return b
        return fn

    def sahi_sf(f):           # SAHI paper: slice-fine-tuned model on 640 px slices (20 % overlap) + full frame
        b = v4_whole(f)
        for t, x, y in slices(f, 640, 0.2):
            b = merge(b, D['p36sf'](t, x, y))
        return b

    def sahi_sf_edge(f):      # J, but drop slice boxes cut by an inner slice edge (another slice holds the whole plate)
        b = v4_whole(f)
        H, W = f.shape[:2]
        for t, x, y in slices(f, 640, 0.2):
            s = D['p36sf'](t, x, y)
            if len(s):
                cut = (((s[:, 0] - x) < 3) & (x > 0)) | (((x + 640 - s[:, 2]) < 3) & (x + 640 < W)) | \
                      (((s[:, 1] - y) < 3) & (y > 0)) | (((y + 640 - s[:, 3]) < 3) & (y + 640 < H))
                s = s[~cut]
            b = merge(b, s)
        return b

    def union(*fns):
        def fn(f):
            b = np.zeros((0, 5))
            for g in fns:
                b = merge(b, g(f))
            return b
        return fn

    S = {
        'A  V4 whole frame (p18 @576 + dark zoom)': v4_whole,
        'B  V4 + 2x2 tiles p18 @960 (Kaggle run 1)': v4_tiles,
        'C  V4 + 3x3 tiles p18 @960 (10 % overlap)': tiles_with('p18_960', 3, 3, 0.1),
        'D  V4 + 2x2 tiles p06 v8s @960': tiles_with('p06_960', 2, 2),
        'E  V4 + 2x2 tiles p35 v8s @960': tiles_with('p35_960', 2, 2),
        'F  V4 + 2x2 tiles p02 v12s @960': tiles_with('p02_960', 2, 2),
        'G  V4 + 2x2 tiles p33 YOLO26s @960': tiles_with('y26s_960', 2, 2),
        'H  V4 + 2x2 tiles p33 YOLO26n-P2 @960': tiles_with('y26p2_960', 2, 2),
        'I  V4 + 2x2 tiles p36 v8s-1280 @1280': tiles_with('p36_1280', 2, 2),
        'J  V4 + SAHI slices 640 p36 v8s-SF': sahi_sf,
        'K  J + 2x2 tiles p33 YOLO26n-P2 @960': union(sahi_sf, tiles_with('y26p2_960', 2, 2)),
        'L  J + 2x2 tiles p18 @960 (J + Kaggle run 1)': union(sahi_sf, v4_tiles),
        'N  J with cut-off slice boxes dropped': sahi_sf_edge,
        'M  V4 + SAHI slices 640 p18 (no SF model)': lambda f: merge(v4_whole(f), np.vstack([D['p18_640'](t, x, y) for t, x, y in slices(f, 640, 0.2)])),
    }
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))
    ap.add_argument('--only', default='', help='comma list of setup letters')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    frames = make_frames()
    n_gt = sum(len(g) for _, g in frames)
    print(f'{len(frames)} frames 3840x2160, {n_gt} labelled plates', flush=True)
    D = {'p18': Det('p18_v8n_576', 576), 'p18_960': Det('p18_v8n_576', 960), 'p06_960': Det('p06_det_v8s', 960),
         'p35_960': Det('p35_det_v8s', 960), 'p02_960': Det('p02_lpd_v12s', 960), 'y26s_960': Det('p33_y26s', 960),
         'y26p2_960': Det('p33_y26n_p2', 960), 'p36_1280': Det('p36_v8s_1280', 1280), 'p36sf': Det('p36_v8s_sf', 640),
         'p18_640': Det('p18_v8n_576', 640)}
    for d in D.values():           # warm up
        d(frames[0][0][:640, :640])
    S = setups(D)
    keys = [k for k in S if not a.only or k[0] in a.only.split(',')]
    res = {}
    found_sets = {}
    for k in keys:
        fn = S[k]
        hit, hit_small, n_small, extra, nbox, t = 0, 0, 0, 0, 0, 0.0
        found = []
        for fi, (f, g) in enumerate(frames):
            torch.cuda.synchronize()
            t0 = time.time()
            b = fn(f)
            torch.cuda.synchronize()
            t += time.time() - t0
            nbox += len(b)
            m = iou(g, b[:, :4]) if len(b) else np.zeros((len(g), 0))
            ok = (m.max(1) >= 0.5) if len(b) else np.zeros(len(g), bool)
            small = (g[:, 2] - g[:, 0]) < 100
            hit += ok.sum(); hit_small += (ok & small).sum(); n_small += small.sum()
            extra += int((m.max(0) < 0.3).sum()) if len(b) else 0
            found += [f'{fi}:{j}' for j in np.where(ok)[0]]
        found_sets[k] = set(found)
        res[k] = {'found': int(hit), 'of': n_gt, 'found_pct': round(100 * hit / n_gt, 2),
                  'small_found': int(hit_small), 'small_of': int(n_small),
                  'small_pct': round(100 * hit_small / max(1, n_small), 2), 'extra_boxes': extra,
                  'ms_per_4k_frame': round(1000 * t / len(frames), 1)}
        print(f'{k:45s} found {hit:3d}/{n_gt} ({100*hit/n_gt:5.1f} %)  small {hit_small}/{n_small} '
              f'({100*hit_small/max(1,n_small):5.1f} %)  extra {extra:3d}  {1000*t/len(frames):6.0f} ms/frame', flush=True)
    # paired comparison against B (the run-1 setup)
    base = next((k for k in keys if k.startswith('B')), None)
    if base:
        for k in keys:
            if k != base:
                res[k]['vs_B_only_this'] = len(found_sets[k] - found_sets[base])
                res[k]['vs_B_only_B'] = len(found_sets[base] - found_sets[k])
    info = {'date': time.strftime('%Y-%m-%d %H:%M'), 'gpu': torch.cuda.get_device_name(0), 'frames': len(frames),
            'plates': n_gt, 'small_rule': 'box width < 100 px in the 3840 px frame', 'found_rule': 'IoU >= 0.5',
            'extra_rule': 'detector box with IoU < 0.3 to every labelled plate', 'results': res}
    json.dump(info, open(os.path.join(a.out, 'detector_compare.json'), 'w'), indent=1)
    cv2.imwrite(os.path.join(a.out, 'example_test_frame.jpg'), cv2.resize(frames[0][0], (1920, 1080)))


if __name__ == '__main__':
    main()
