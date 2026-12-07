"""Job D eye check: bigger views of unsure candidates.  python jobD_zoom.py <out name> <cid> [<cid> ...]
Each tile: the candidate box (green) with wide context, 3 columns, 400x300 px tiles -> claude_check/zoom/<name>.jpg"""
import csv
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '4_Train_frames_to_box')
TW, TH, COLS = 520, 330, 3


def main():
    name, ids = sys.argv[1], sys.argv[2:]
    cands = {c['cid']: c for c in csv.DictReader(open(os.path.join(ROOT, 'claude_check', 'candidates.csv'), encoding='utf-8'))}
    tiles = []
    for cid in ids:
        c = cands[cid]
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, 'images', c['file']), np.uint8), 1)
        h, w = img.shape[:2]
        b = [float(c[k]) for k in ('x1', 'y1', 'x2', 'y2')]
        bw, bh = b[2] - b[0], b[3] - b[1]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        half_w = max(2.2 * bw, 160)
        half_h = half_w * (TH - 20) / TW
        x1, y1 = int(max(0, cx - half_w)), int(max(0, cy - half_h))
        x2, y2 = int(min(w, cx + half_w)), int(min(h, cy + half_h))
        crop = img[y1:y2, x1:x2].copy()
        s = min(TW / crop.shape[1], (TH - 20) / crop.shape[0])
        crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(crop, (int((b[0] - x1) * s) - 3, int((b[1] - y1) * s) - 3), (int((b[2] - x1) * s) + 3, int((b[3] - y1) * s) + 3),
                      (0, 255, 0), 1)
        t = np.zeros((TH, TW, 3), np.uint8)
        t[20:20 + crop.shape[0], :crop.shape[1]] = crop
        cv2.putText(t, f'{cid} {c["file"]} {int(bw)}px', (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(t)
    tiles += [np.zeros((TH, TW, 3), np.uint8)] * (-len(tiles) % COLS)
    sheet = np.vstack([np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)])
    os.makedirs(os.path.join(ROOT, 'claude_check', 'zoom'), exist_ok=True)
    out = os.path.join(ROOT, 'claude_check', 'zoom', name + '.jpg')
    cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(out)


if __name__ == '__main__':
    main()
