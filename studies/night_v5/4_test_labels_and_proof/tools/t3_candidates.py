"""T3 done by Claude (user's request, 7 Dec 2026): candidate plate boxes for the 150 test frames, from NEUTRAL detectors.

  python t3_candidates.py [--root ../2_T3_detection_frames] [--conf 0.10]

Fairness rule: the systems under test are V2, V4 and V5. They find plates with p18_v8n_576 (all three) and the V5
night detectors v5_det60 / v5_det (V5). None of those models is used here, so no tested system proposes its own
ground truth. The proposers are detectors from other papers of the team's study that no app version uses:
  SF   SAHI study slice fine-tuned YOLOv8s (best_det_v8s_sf.pt), on 640 px slices
  p02  YOLO12s plate detector (p02_lpd_v12s.pt)
  p21  YOLOv9s (p21_v9s.pt)
  p27  YOLOv10s (p27_v10s.pt)
  p35  YOLOv8s (p35_det_v8s.pt)
Each runs on 640 px slices (overlap 0.3; a box that touches an inner slice edge is dropped, another slice holds the
whole plate) and SF/p02/p35 also on the whole frame at 1280 px (large near plates).
Boxes of all detectors are grouped (intersection over the smaller box > 0.5). A group's box is the per-coordinate
median of each detector's best box in it, so no single detector sets the geometry. Every group is a candidate for the
eye check; the eye check, not the vote, decides. A full-frame eye search for plates no detector proposed follows.
Writes <root>/claude_check/candidates.csv and sheets/C_###.jpg (one tile per candidate: box in green, context around).
"""
import argparse
import csv
import os
import statistics
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pick_train_frames import SF  # noqa: E402
from slice_frames import windows  # noqa: E402

W = 'D:/498R/BanglaLPR_System/models/weights/'
DETS = {'SF': SF, 'p02': W + 'p02_lpd_v12s.pt', 'p21': W + 'p21_v9s.pt', 'p27': W + 'p27_v10s.pt',
        'p35': W + 'p35_det_v8s.pt'}
FULL = ('SF', 'p02', 'p35')
TW, TH, COLS, ROWS = 300, 190, 4, 5


def ios(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    s = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix / s if s > 0 else 0.0


def run_slices(model, img, conf, size=640, overlap=0.3):
    h, w = img.shape[:2]
    wins = windows(w, h, size, overlap)
    out = []
    for k in range(0, len(wins), 16):
        part = wins[k:k + 16]
        res = model.predict([img[y:y + sh, x:x + sw] for x, y, sw, sh in part], imgsz=size, conf=conf, verbose=False,
                            device=0)
        for (x, y, sw, sh), r in zip(part, res):
            for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                inner = ((x1 < 3 and x > 0) or (y1 < 3 and y > 0) or (x2 > sw - 3 and x + sw < w) or
                         (y2 > sh - 3 and y + sh < h))
                if not inner:
                    out.append([x1 + x, y1 + y, x2 + x, y2 + y, c])
    return out


def group(boxes):
    """boxes [(x1,y1,x2,y2,conf,det)] -> list of groups (list of boxes), greedy by confidence"""
    groups = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        for g in groups:
            if ios(b, g[0]) > 0.5:
                g.append(b)
                break
        else:
            groups.append([b])
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(HERE, '..', '2_T3_detection_frames'))
    ap.add_argument('--conf', type=float, default=0.10)
    a = ap.parse_args()
    from ultralytics import YOLO
    root = os.path.abspath(a.root)
    out = os.path.join(root, 'claude_check')
    os.makedirs(os.path.join(out, 'sheets'), exist_ok=True)
    models = {k: YOLO(p) for k, p in DETS.items()}
    for k, m in models.items():
        print(k, m.names)
    frames = sorted(f for f in os.listdir(os.path.join(root, 'images')) if f.endswith('.jpg'))
    rows, t0 = [], time.time()
    for n, f in enumerate(frames, 1):
        img = cv2.imdecode(np.fromfile(os.path.join(root, 'images', f), np.uint8), 1)
        h, w = img.shape[:2]
        boxes = []
        for k, m in models.items():
            for b in run_slices(m, img, a.conf):
                boxes.append(b + [k])
            if k in FULL:
                r = m.predict(img, imgsz=1280, conf=a.conf, verbose=False, device=0)[0]
                for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                    boxes.append([x1, y1, x2, y2, c, k])
        for gi, g in enumerate(group(boxes), 1):
            best = {}
            for b in g:
                if b[5] not in best or b[4] > best[b[5]][4]:
                    best[b[5]] = b
            bb = list(best.values())
            box = [statistics.median(b[i] for b in bb) for i in range(4)]
            rows.append({'cand': f'{os.path.splitext(f)[0]}_c{gi:02d}', 'frame': f,
                         'x1': round(box[0]), 'y1': round(box[1]), 'x2': round(box[2]), 'y2': round(box[3]),
                         'w': round(box[2] - box[0]), 'votes': len(bb), 'max_conf': round(max(b[4] for b in bb), 3),
                         'dets': '+'.join(sorted(best))})
        if n % 10 == 0:
            print(f'{n}/{len(frames)} frames, {len(rows)} candidates, {time.time() - t0:.0f} s', flush=True)
    with open(os.path.join(out, 'candidates.csv'), 'w', encoding='utf-8', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    # sheets: one tile per candidate, sorted by frame
    cache, tiles = {}, []
    for r in rows:
        if r['frame'] not in cache:
            cache.clear()
            cache[r['frame']] = cv2.imdecode(np.fromfile(os.path.join(root, 'images', r['frame']), np.uint8), 1)
        img = cache[r['frame']]
        h, w = img.shape[:2]
        x1, y1, x2, y2 = r['x1'], r['y1'], r['x2'], r['y2']
        bw, bh = max(8, x2 - x1), max(6, y2 - y1)
        pad_x, pad_y = max(bw * 1.2, 60), max(bh * 1.5, 40)
        cx1, cy1 = int(max(0, x1 - pad_x)), int(max(0, y1 - pad_y))
        cx2, cy2 = int(min(w, x2 + pad_x)), int(min(h, y2 + pad_y))
        crop = img[cy1:cy2, cx1:cx2].copy()
        s = min(TW / crop.shape[1], (TH - 22) / crop.shape[0])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))),
                          interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        bx1, by1 = int((x1 - cx1) * s), int((y1 - cy1) * s)
        bx2, by2 = int((x2 - cx1) * s), int((y2 - cy1) * s)
        cv2.rectangle(crop, (bx1 - 2, by1 - 2), (bx2 + 2, by2 + 2), (0, 255, 0), 1)
        tile = np.full((TH, TW, 3), 255, np.uint8)
        tile[22:22 + crop.shape[0], :crop.shape[1]] = crop
        cv2.putText(tile, f"{r['cand'][-12:]} w{r['w']} v{r['votes']}", (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1)
        tiles.append(tile)
    per = COLS * ROWS
    for k in range(0, len(tiles), per):
        part = tiles[k:k + per] + [np.full((TH, TW, 3), 230, np.uint8)] * (per - len(tiles[k:k + per]))
        grid = np.vstack([np.hstack([np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=160)
                                     for t in part[r * COLS:(r + 1) * COLS]]) for r in range(ROWS)])
        cv2.imwrite(os.path.join(out, 'sheets', f'C_{k // per + 1:03d}.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print('done', len(rows), 'candidates,', (len(tiles) + per - 1) // per, 'sheets ->', out)


if __name__ == '__main__':
    main()
