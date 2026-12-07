"""Job D done by Claude (user's request, 5 Dec 2026): candidate plate boxes of the 350 train frames + eye-check sheets.

  python jobD_candidates.py [--root ../4_Train_frames_to_box] [--conf 0.10]

Candidates = the pre-boxes (labels_prebox/, group A) plus every extra box that a more sensitive pass finds (group B):
  p18_v8n_576 at 576 and at 1280 px on the whole frame, and the SAHI study's slice model (best_det_v8s_sf.pt) on 640 px
  slices, all at conf `--conf`, merged by NMS (intersection over the smaller box > 0.5); a box that overlaps a pre-box
  that way is not a new candidate.
Writes <root>/claude_check/candidates.csv and sheets/A_###.jpg, B_###.jpg: one tile per candidate (the box in green
with context around it, its id on top). The marks go to claude_check/marks.txt; jobD_finish.py writes labels/.
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pick_train_frames import P18, SF  # noqa: E402
from slice_frames import nms, predict_slices, read_yolo  # noqa: E402

TW, TH, COLS, ROWS = 230, 150, 7, 6


def overlap_small(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    s = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix / s if s > 0 else 0


def tile(img, b, cid):
    h, w = img.shape[:2]
    bw, bh = b[2] - b[0], b[3] - b[1]
    px, py = max(bw, 90), max(1.2 * bh, 45)
    x1, y1 = int(max(0, b[0] - px)), int(max(0, b[1] - py))
    x2, y2 = int(min(w, b[2] + px)), int(min(h, b[3] + py))
    c = img[y1:y2, x1:x2].copy()
    s = min(TW / max(1, c.shape[1]), (TH - 18) / max(1, c.shape[0]))
    c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))), interpolation=cv2.INTER_AREA)
    bx = [int((b[0] - x1) * s), int((b[1] - y1) * s), int((b[2] - x1) * s), int((b[3] - y1) * s)]
    cv2.rectangle(c, (bx[0] - 2, bx[1] - 2), (bx[2] + 2, bx[3] + 2), (0, 255, 0), 1)
    t = np.zeros((TH, TW, 3), np.uint8)
    t[18:18 + c.shape[0], :c.shape[1]] = c
    cv2.putText(t, f'{cid}  {int(bw)}px', (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(os.path.dirname(HERE), '4_Train_frames_to_box'))
    ap.add_argument('--conf', type=float, default=0.10)
    a = ap.parse_args()
    from ultralytics import YOLO
    p18, sf = YOLO(P18), YOLO(SF)
    out = os.path.join(a.root, 'claude_check')
    os.makedirs(os.path.join(out, 'sheets'), exist_ok=True)
    rows = []
    frames = sorted(os.listdir(os.path.join(a.root, 'images')))
    for k, f in enumerate(frames):
        img = cv2.imdecode(np.fromfile(os.path.join(a.root, 'images', f), np.uint8), 1)
        h, w = img.shape[:2]
        pre = read_yolo(os.path.join(a.root, 'labels_prebox', f[:-4] + '.txt'), w, h)
        cand = []
        for sz in (576, 1280):
            r = p18.predict(img, imgsz=sz, conf=a.conf, verbose=False)[0]
            cand += [tuple(b) + (c,) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        cand += predict_slices(sf, img, conf=a.conf)
        extra = [b for b in nms(cand) if not any(overlap_small(b, p) > 0.5 for p in pre)]
        for i, b in enumerate(pre):
            rows.append({'cid': '', 'group': 'A', 'file': f, 'x1': b[0], 'y1': b[1], 'x2': b[2], 'y2': b[3], 'conf': ''})
        for b in extra:
            rows.append({'cid': '', 'group': 'B', 'file': f, 'x1': b[0], 'y1': b[1], 'x2': b[2], 'y2': b[3],
                         'conf': round(b[4], 3)})
        if k % 50 == 0:
            print(k, f, len(pre), 'pre-boxes', len(extra), 'extra', flush=True)
    for g in ('A', 'B'):
        sel = [r for r in rows if r['group'] == g]
        for i, r in enumerate(sel):
            r['cid'] = f'{g}{i + 1:04d}'
    rows.sort(key=lambda r: r['cid'])
    with open(os.path.join(out, 'candidates.csv'), 'w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()})
    per = COLS * ROWS
    cache = {}
    for g in ('A', 'B'):
        sel = [r for r in rows if r['group'] == g]
        for s in range(0, len(sel), per):
            tiles = []
            for r in sel[s:s + per]:
                if r['file'] not in cache:
                    cache.clear()
                    cache[r['file']] = cv2.imdecode(np.fromfile(os.path.join(a.root, 'images', r['file']), np.uint8), 1)
                tiles.append(tile(cache[r['file']], [r['x1'], r['y1'], r['x2'], r['y2']], r['cid']))
            tiles += [np.zeros((TH, TW, 3), np.uint8)] * (per - len(tiles))
            sheet = np.vstack([np.hstack(tiles[i:i + COLS]) for i in range(0, per, COLS)])
            cv2.imwrite(os.path.join(out, 'sheets', f'{g}_{s // per + 1:03d}.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print('candidates: A (pre-boxes)', sum(r['group'] == 'A' for r in rows), '| B (extra)', sum(r['group'] == 'B' for r in rows),
          '->', out)


if __name__ == '__main__':
    main()
