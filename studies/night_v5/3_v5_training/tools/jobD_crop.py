"""Job D eye check: a big view of one frame region with a pixel grid, to read box corners for claude_check/added.csv.
  python jobD_crop.py <frame.jpg> <x1> <y1> <x2> <y2> [<step px>]
Writes claude_check/zoom/crop.jpg (the region scaled to about 1500 px wide, grid lines + labels every <step> frame px,
the existing candidate boxes drawn in green with their ids)."""
import csv
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '4_Train_frames_to_box')


def main():
    f = sys.argv[1]
    x1, y1, x2, y2 = (int(float(v)) for v in sys.argv[2:6])
    step = int(sys.argv[6]) if len(sys.argv) > 6 else 20
    img = cv2.imdecode(np.fromfile(os.path.join(ROOT, 'images', f), np.uint8), 1)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    crop = img[y1:y2, x1:x2].copy()
    s = min(1500 / crop.shape[1], 1000 / crop.shape[0])
    crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
    for c in csv.DictReader(open(os.path.join(ROOT, 'claude_check', 'candidates.csv'), encoding='utf-8')):
        if c['file'] == f:
            b = [float(c[k]) for k in ('x1', 'y1', 'x2', 'y2')]
            p = (int((b[0] - x1) * s), int((b[1] - y1) * s)), (int((b[2] - x1) * s), int((b[3] - y1) * s))
            cv2.rectangle(crop, p[0], p[1], (0, 255, 0), 1)
            cv2.putText(crop, c['cid'], (p[0][0], max(12, p[0][1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    for gx in range((x1 // step + 1) * step, x2, step):
        X = int((gx - x1) * s)
        cv2.line(crop, (X, 0), (X, crop.shape[0]), (0, 200, 255), 1)
        cv2.putText(crop, str(gx), (X + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
    for gy in range((y1 // step + 1) * step, y2, step):
        Y = int((gy - y1) * s)
        cv2.line(crop, (0, Y), (crop.shape[1], Y), (0, 200, 255), 1)
        cv2.putText(crop, str(gy), (2, Y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
    out = os.path.join(ROOT, 'claude_check', 'zoom', 'crop.jpg')
    cv2.imwrite(out, crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(out, f'{w}x{h}', 'scale', round(s, 2))


if __name__ == '__main__':
    main()
