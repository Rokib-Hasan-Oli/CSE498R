"""T3 eye check (Claude, 7 Dec 2026): one card per test frame = the whole frame (CLAHE, 1400 px wide, a grid labelled
in frame pixels, every candidate box numbered) + a zoomed tile of every candidate. The card serves both the candidate
decision (plate or not) and the search for plates that no detector proposed.

  python t3_cards.py [--root ../2_T3_detection_frames]   -> claude_check/cards/NNN_<frame>.jpg
"""
import argparse
import csv
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OW, TW, TH, PER_ROW = 1400, 278, 176, 5


def clahe(img, clip=2.5):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def tile(img, r):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(r[k]) for k in ('x1', 'y1', 'x2', 'y2'))
    bw, bh = max(8, x2 - x1), max(6, y2 - y1)
    px, py = max(bw * 1.0, 50), max(bh * 1.3, 34)
    cx1, cy1, cx2, cy2 = int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(w, x2 + px)), int(min(h, y2 + py))
    crop = clahe(img[cy1:cy2, cx1:cx2], 2.0)
    s = min(TW / crop.shape[1], (TH - 18) / crop.shape[0])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))),
                      interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    b = [int((x1 - cx1) * s) - 2, int((y1 - cy1) * s) - 2, int((x2 - cx1) * s) + 2, int((y2 - cy1) * s) + 2]
    cv2.rectangle(crop, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 1)
    t = np.full((TH, TW, 3), 255, np.uint8)
    t[18:18 + crop.shape[0], :crop.shape[1]] = crop
    cv2.putText(t, f"{r['cand'][-3:]}  w{r['w']} v{r['votes']}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return np.pad(t, ((1, 1), (1, 1), (0, 0)), constant_values=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(HERE, '..', '2_T3_detection_frames'))
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    C = {}
    for r in csv.DictReader(open(os.path.join(root, 'claude_check', 'candidates.csv'), encoding='utf-8')):
        C.setdefault(r['frame'], []).append(r)
    od = os.path.join(root, 'claude_check', 'cards')
    os.makedirs(od, exist_ok=True)
    frames = sorted(f for f in os.listdir(os.path.join(root, 'images')) if f.endswith('.jpg'))
    for n, f in enumerate(frames, 1):
        img = cv2.imdecode(np.fromfile(os.path.join(root, 'images', f), np.uint8), 1)
        h, w = img.shape[:2]
        s = OW / w
        v = clahe(cv2.resize(img, (OW, int(h * s)), interpolation=cv2.INTER_AREA))
        for k in range(1, 10):
            x, y = int(w * k / 10 * s), int(h * k / 10 * s)
            cv2.line(v, (x, 0), (x, v.shape[0]), (80, 80, 80), 1)
            cv2.line(v, (0, y), (OW, y), (80, 80, 80), 1)
            cv2.putText(v, str(int(w * k / 10)), (x + 2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1)
            cv2.putText(v, str(int(h * k / 10)), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1)
        cs = C.get(f, [])
        for r in cs:
            x1, y1, x2, y2 = (int(int(r[k]) * s) for k in ('x1', 'y1', 'x2', 'y2'))
            cv2.rectangle(v, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (0, 255, 0), 1)
            cv2.putText(v, r['cand'][-2:], (x1, max(10, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        grey = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        head = np.full((22, OW, 3), 255, np.uint8)
        cv2.putText(head, f'{n:03d}  {f}  grey {grey:.0f}  {len(cs)} candidates', (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1)
        parts = [head, v]
        tiles = [tile(img, r) for r in cs]
        for k in range(0, len(tiles), PER_ROW):
            row = tiles[k:k + PER_ROW]
            row += [np.full_like(tiles[0], 255)] * (PER_ROW - len(row))
            line = np.hstack(row)
            parts.append(np.pad(line, ((0, 0), (0, OW - line.shape[1]), (0, 0)), constant_values=255))
        cv2.imwrite(os.path.join(od, f'{n:03d}_{f}'), np.vstack(parts), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print('cards ->', od, len(frames))


if __name__ == '__main__':
    main()
