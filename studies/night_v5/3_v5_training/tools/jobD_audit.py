"""Job D miss audit (Claude, Dec 2026): look at whole frames, not candidate crops, to find plates that no detector
proposed. A seeded random sample, stratified by video and pick kind (run / random), so the miss rate is an honest
estimate for all 350 frames.

  python jobD_audit.py [--n 30] [--seed 498]

Writes <root>/claude_check/audit/<frame>_L.jpg and _R.jpg: the left and right half of the frame (2000 px each, they
overlap by 160 px), rows 36-100 % of the height (every final box lies below 40 %), 1560 px wide, the final labels in green,
and audit_frames.csv (the sample). Misses go to claude_check/added.csv and audit_result.csv (frame, missed, note).
"""
import argparse
import csv
import os
import random

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '4_Train_frames_to_box')
Y0, Y1, HALF, OUT_W = 0.36, 1.0, 2000, 1560


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--seed', type=int, default=498)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(ROOT, 'frames.csv'), encoding='utf-8')))
    groups = {}
    for r in rows:
        groups.setdefault((r['file'][:3], r['kind']), []).append(r['file'])
    rng = random.Random(a.seed)
    pick = []
    for k in sorted(groups):                    # proportional share per group, at least 2
        share = max(2, round(a.n * len(groups[k]) / len(rows)))
        pick += rng.sample(sorted(groups[k]), min(share, len(groups[k])))
    out = os.path.join(ROOT, 'claude_check', 'audit')
    os.makedirs(out, exist_ok=True)
    for f in pick:
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, 'images', f), np.uint8), 1)
        h, w = img.shape[:2]
        for ln in open(os.path.join(ROOT, 'labels', f[:-4] + '.txt')):
            _, cx, cy, bw, bh = map(float, ln.split())
            p1 = int((cx - bw / 2) * w) - 3, int((cy - bh / 2) * h) - 3
            p2 = int((cx + bw / 2) * w) + 3, int((cy + bh / 2) * h) + 3
            cv2.rectangle(img, p1, p2, (0, 255, 0), 2)
        y0, y1 = int(Y0 * h), int(Y1 * h)
        for side, x0 in (('L', 0), ('R', w - HALF)):
            part = img[y0:y1, x0:x0 + HALF]
            s = OUT_W / part.shape[1]
            part = cv2.resize(part, (OUT_W, int(part.shape[0] * s)), interpolation=cv2.INTER_AREA)
            for gx in range(0, HALF, 200):       # frame x every 200 px, to place a missed plate for jobD_crop.py
                X = int(gx * s)
                cv2.putText(part, str(x0 + gx), (X + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                cv2.line(part, (X, 0), (X, 8), (0, 255, 255), 1)
            for gy in range(((y0 // 200) + 1) * 200, y1, 200):
                Y = int((gy - y0) * s)
                cv2.putText(part, str(gy), (2, Y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                cv2.line(part, (0, Y), (8, Y), (0, 255, 255), 1)
            cv2.imwrite(os.path.join(out, f'{f[:-4]}_{side}.jpg'), part, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(os.path.join(out, 'audit_frames.csv'), 'w', newline='', encoding='utf-8') as fh:
        wr = csv.writer(fh)
        wr.writerow(['file', 'boxes'])
        for f in pick:
            wr.writerow([f, sum(1 for _ in open(os.path.join(ROOT, 'labels', f[:-4] + '.txt')))])
    print(len(pick), 'frames ->', out)
    print(' '.join(pick))


if __name__ == '__main__':
    main()
