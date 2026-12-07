"""T3 miss search, step 2 (Claude, 7 Dec 2026): zoom sheets for the "spot x y" places written in claude_check/marks.txt.

  python t3_spots.py [--video v05]     -> claude_check/spots.csv, spots_redet.csv, spot_sheets/S_<video>_###.jpg

For each spot: a 320x200 px window of the frame around (x, y), shown at 2.5x with a pixel grid (ticks every 10 px,
labels every 50 px, in FRAME pixels), CLAHE on. The neutral detectors of t3_candidates.py (SF, p02, p35; never a
model of V2/V4/V5) run again on that window upscaled 3x at conf 0.05: their boxes are drawn in orange as r1, r2 ...
(spots_redet.csv) so a plate found by eye can take a detector-made box. Candidates already in candidates.csv are drawn
in green. The decision per spot goes to claude_check/spot_decisions.csv: R <r#> (take that box), H x1 y1 x2 y2 (hand
box in frame pixels), or N (no plate / not sure).
"""
import argparse
import csv
import os
import re
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from t3_candidates import DETS, ios  # noqa: E402
from t3_cards import clahe  # noqa: E402

ROOT = os.path.join(HERE, '..', '2_T3_detection_frames')
WW, WH, S, UP = 320, 200, 2.5, 3


def spots_of(marks):
    out = []
    for line in open(marks, encoding='utf-8'):
        line = line.split('#')[0]
        if not line.strip():
            continue
        frame = line.split()[0]
        for m in re.finditer(r'spot\s+(\d+)\s+(\d+)', line):
            out.append((frame, int(m.group(1)), int(m.group(2))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default='')
    a = ap.parse_args()
    from ultralytics import YOLO
    root = os.path.abspath(ROOT)
    cc = os.path.join(root, 'claude_check')
    cands = {}
    for r in csv.DictReader(open(os.path.join(cc, 'candidates.csv'), encoding='utf-8')):
        cands.setdefault(r['frame'], []).append([int(r[k]) for k in ('x1', 'y1', 'x2', 'y2')] + [r['cand'][-3:]])
    spots = [s for s in spots_of(os.path.join(cc, 'marks.txt')) if s[0].startswith(a.video)]
    models = {k: YOLO(DETS[k]) for k in ('SF', 'p02', 'p35')}
    od = os.path.join(cc, 'spot_sheets')
    os.makedirs(od, exist_ok=True)
    old = {}
    sp_csv = os.path.join(cc, 'spots.csv')
    if os.path.exists(sp_csv):
        for r in csv.DictReader(open(sp_csv, encoding='utf-8')):
            old[(r['frame'], int(r['x']), int(r['y']))] = r['spot']
    n0 = len(old)
    spot_rows, redet_rows, tiles = [], [], []
    for frame, x, y in spots:
        sid = old.get((frame, x, y)) or f'S{n0 + len(spot_rows) + 1:03d}'
        if (frame, x, y) not in old:
            spot_rows.append({'spot': sid, 'frame': frame, 'x': x, 'y': y})
        img = cv2.imdecode(np.fromfile(os.path.join(root, 'images', frame + '.jpg'), np.uint8), 1)
        h, w = img.shape[:2]
        x1, y1 = max(0, min(w - WW, x - WW // 2)), max(0, min(h - WH, y - WH // 2))
        win = img[y1:y1 + WH, x1:x1 + WW]
        up = cv2.resize(win, (WW * UP, WH * UP), interpolation=cv2.INTER_CUBIC)
        boxes = []
        for k, m in models.items():
            r = m.predict(up, imgsz=960, conf=0.05, verbose=False, device=0)[0]
            for (bx1, by1, bx2, by2), c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                boxes.append([x1 + bx1 / UP, y1 + by1 / UP, x1 + bx2 / UP, y1 + by2 / UP, c, k])
        kept = []
        for b in sorted(boxes, key=lambda b: -b[4]):
            if all(ios(b, k) <= 0.5 for k in kept):
                kept.append(b)
        kept = kept[:6]
        v = clahe(cv2.resize(win, (int(WW * S), int(WH * S)), interpolation=cv2.INTER_CUBIC))
        for gx in range((x1 // 10 + 1) * 10, x1 + WW, 10):
            X = int((gx - x1) * S)
            cv2.line(v, (X, 0), (X, 14 if gx % 50 == 0 else 6), (0, 160, 255), 1)
            if gx % 50 == 0:
                cv2.putText(v, str(gx), (X + 2, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
        for gy in range((y1 // 10 + 1) * 10, y1 + WH, 10):
            Y = int((gy - y1) * S)
            cv2.line(v, (0, Y), (14 if gy % 50 == 0 else 6, Y), (0, 160, 255), 1)
            if gy % 50 == 0:
                cv2.putText(v, str(gy), (16, Y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
        for c in cands.get(frame + '.jpg', []):
            if c[2] > x1 and c[0] < x1 + WW and c[3] > y1 and c[1] < y1 + WH:
                p = [int((c[0] - x1) * S), int((c[1] - y1) * S), int((c[2] - x1) * S), int((c[3] - y1) * S)]
                cv2.rectangle(v, (p[0], p[1]), (p[2], p[3]), (0, 255, 0), 1)
                cv2.putText(v, c[4], (p[0], max(10, p[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        for i, b in enumerate(kept, 1):
            redet_rows.append({'spot': sid, 'r': f'r{i}', 'x1': round(b[0]), 'y1': round(b[1]), 'x2': round(b[2]),
                               'y2': round(b[3]), 'conf': round(b[4], 3), 'det': b[5]})
            p = [int((b[0] - x1) * S), int((b[1] - y1) * S), int((b[2] - x1) * S), int((b[3] - y1) * S)]
            cv2.rectangle(v, (p[0], p[1]), (p[2], p[3]), (0, 140, 255), 1)
            cv2.putText(v, f'r{i} {b[4]:.2f}', (p[0], min(v.shape[0] - 3, p[3] + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (0, 140, 255), 1)
        cv2.drawMarker(v, (int((x - x1) * S), int((y - y1) * S)), (255, 0, 255), cv2.MARKER_CROSS, 10, 1)
        head = np.full((20, v.shape[1], 3), 255, np.uint8)
        cv2.putText(head, f'{sid} {frame} ({x},{y})', (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        tiles.append(np.pad(np.vstack([head, v]), ((2, 2), (2, 2), (0, 0)), constant_values=120))
    for k in range(0, len(tiles), 4):
        part = tiles[k:k + 4] + [np.full_like(tiles[0], 255)] * (4 - len(tiles[k:k + 4]))
        sheet = np.vstack([np.hstack(part[0:2]), np.hstack(part[2:4])])
        cv2.imwrite(os.path.join(od, f'S_{a.video or "all"}_{k // 4 + 1:03d}.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(sp_csv, 'a' if old else 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['spot', 'frame', 'x', 'y'])
        if not old:
            wr.writeheader()
        wr.writerows(spot_rows)
    rp = os.path.join(cc, 'spots_redet.csv')
    have = os.path.exists(rp)
    prev = {r['spot'] for r in csv.DictReader(open(rp, encoding='utf-8'))} if have else set()
    with open(rp, 'a' if have else 'w', encoding='utf-8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['spot', 'r', 'x1', 'y1', 'x2', 'y2', 'conf', 'det'])
        if not have:
            wr.writeheader()
        wr.writerows([r for r in redet_rows if r['spot'] not in prev])
    print(len(spots), 'spots,', (len(tiles) + 3) // 4, 'sheets ->', od)


if __name__ == '__main__':
    main()
