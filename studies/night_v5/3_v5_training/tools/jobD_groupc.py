"""Job D, third pass (Claude, 6 Dec 2026): group C candidates, from the miss audit.

The whole-frame audit (jobD_audit.py, 29 random frames) found 9 plates that neither the pre-boxes (group A) nor the
sensitive pass of jobD_candidates.py (group B) proposed. A test on those 9 showed that p18_v8n_576 run on 640 px slices
(native resolution, conf 0.10) or on the whole frame at 1920 px (conf 0.05) proposes 6 of them. This pass runs both on
all 350 frames and keeps the boxes that
  - look like a plate box: width 12-600 px, width/height 0.7-3.5, top edge below 38 % of the frame height
    (every kept box so far: width 12-900, ratio 0.5-4.7, top below 40.6 %), and
  - overlap no group A/B candidate and no hand box (intersection over the smaller box <= 0.3).
They are appended to claude_check/candidates.csv as group C (C0001 ...; dropped unless marked P, like group B) and drawn
on sheets/C_###.jpg.   python jobD_groupc.py
"""
import csv
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from jobD_candidates import COLS, ROWS, TH, TW, overlap_small, tile  # noqa: E402
from pick_train_frames import P18  # noqa: E402
from slice_frames import nms, predict_slices  # noqa: E402

ROOT = os.path.join(os.path.dirname(HERE), '4_Train_frames_to_box')


def plate_like(b, h):
    w, hh = b[2] - b[0], b[3] - b[1]
    return 12 <= w <= 600 and hh > 0 and 0.7 <= w / hh <= 3.5 and b[1] >= 0.38 * h


def main():
    from ultralytics import YOLO
    p18 = YOLO(P18)
    cc = os.path.join(ROOT, 'claude_check')
    path = os.path.join(cc, 'candidates.csv')
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    if any(r['group'] == 'C' for r in rows):
        raise SystemExit('candidates.csv already has group C rows')
    old = {}
    for r in rows:
        old.setdefault(r['file'], []).append([float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')])
    for r in csv.DictReader(open(os.path.join(cc, 'added.csv'), encoding='utf-8')):
        old.setdefault(r['file'], []).append([float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')])
    new = []
    frames = sorted(os.listdir(os.path.join(ROOT, 'images')))
    for k, f in enumerate(frames):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, 'images', f), np.uint8), 1)
        h = img.shape[0]
        cand = list(predict_slices(p18, img, conf=0.10))
        r = p18.predict(img, imgsz=1920, conf=0.05, verbose=False)[0]
        cand += [tuple(b) + (c,) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        for b in nms(cand):
            if plate_like(b, h) and not any(overlap_small(b, o) > 0.3 for o in old.get(f, [])):
                new.append({'cid': '', 'group': 'C', 'file': f, 'x1': round(b[0], 1), 'y1': round(b[1], 1),
                            'x2': round(b[2], 1), 'y2': round(b[3], 1), 'conf': round(b[4], 3)})
        if k % 50 == 0:
            print(k, f, len(new), 'group C so far', flush=True)
    for i, r in enumerate(new):
        r['cid'] = f'C{i + 1:04d}'
    with open(path, 'a', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, list(rows[0]))
        for r in new:
            wr.writerow(r)
    per = COLS * ROWS
    cache = {}
    for s in range(0, len(new), per):
        tiles = []
        for r in new[s:s + per]:
            if r['file'] not in cache:
                cache.clear()
                cache[r['file']] = cv2.imdecode(np.fromfile(os.path.join(ROOT, 'images', r['file']), np.uint8), 1)
            tiles.append(tile(cache[r['file']], [r['x1'], r['y1'], r['x2'], r['y2']], r['cid']))
        tiles += [np.zeros((TH, TW, 3), np.uint8)] * (per - len(tiles))
        sheet = np.vstack([np.hstack(tiles[i:i + COLS]) for i in range(0, per, COLS)])
        cv2.imwrite(os.path.join(cc, 'sheets', f'C_{s // per + 1:03d}.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print('group C:', len(new), 'candidates in', len({r['file'] for r in new}), 'frames')


if __name__ == '__main__':
    main()
