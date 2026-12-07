"""Job D, second pass (Claude, Dec 2026): kept boxes that may be cut by a 640 px slice edge.

The step 2 pre-boxes and the group B extras partly came from the SAHI slice model (640 px slices, step 512, see
slice_frames.windows). A plate that crosses a slice edge can come out as a box cut at that edge, or as two boxes.
This lists every KEPT box (the jobD_finish.py rule: A not marked N, B or C marked P, added.csv) that
  - has an edge within 1.5 px of a slice edge (not the frame border), or
  - overlaps another kept box of the same frame (intersection over the smaller box > 0.2),
and draws them with wide context on claude_check/zoom/edge_###.jpg (12 per sheet, the box in green, the other kept
boxes of the frame in blue).   python jobD_edges.py
"""
import csv
import os
import re

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '4_Train_frames_to_box')
W, H, SIZE, STEP = 3840, 2160, 640, 512
XS = sorted(set(list(range(0, W - SIZE + 1, STEP)) + [W - SIZE]))
YS = sorted(set(list(range(0, H - SIZE + 1, STEP)) + [H - SIZE]))
LEFT, RIGHT = {x for x in XS if x > 0}, {x + SIZE for x in XS if x + SIZE < W}
TOP, BOTTOM = {y for y in YS if y > 0}, {y + SIZE for y in YS if y + SIZE < H}
TW, TH, COLS = 520, 330, 3


def near(v, lines, tol=1.5):
    return any(abs(v - L) <= tol for L in lines)


def kept_boxes():
    cc = os.path.join(ROOT, 'claude_check')
    marks = {'N': set(), 'P': set()}
    for line in open(os.path.join(cc, 'marks.txt'), encoding='utf-8'):
        line = line.split('#', 1)[0].strip()
        m = re.match(r'^[ABC]_\d+\s*:\s*([NP])\s*(.*)$', line)
        if m:
            marks[m.group(1)] |= set(m.group(2).split())
    out = []
    for c in csv.DictReader(open(os.path.join(cc, 'candidates.csv'), encoding='utf-8')):
        if (c['group'] == 'A' and c['cid'] not in marks['N']) or (c['group'] in 'BC' and c['cid'] in marks['P']):
            out.append((c['cid'], c['file'], [float(c[k]) for k in ('x1', 'y1', 'x2', 'y2')]))
    for i, r in enumerate(csv.DictReader(open(os.path.join(cc, 'added.csv'), encoding='utf-8'))):
        out.append((f'H{i + 1:03d}', r['file'], [float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')]))
    return out


def ios(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    s = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix / s if s > 0 else 0


def main():
    kept = kept_boxes()
    by_file = {}
    for k in kept:
        by_file.setdefault(k[1], []).append(k)
    flag = []
    for cid, f, b in kept:
        why = [n for n, v, L in (('left', b[0], LEFT), ('right', b[2], RIGHT), ('top', b[1], TOP), ('bottom', b[3], BOTTOM))
               if near(v, L)]
        why += ['overlaps ' + o for o, _, ob in by_file[f] if o != cid and ios(b, ob) > 0.2]
        if why:
            flag.append((cid, f, b, why))
    print(len(kept), 'kept boxes,', len(flag), 'flagged')
    for cid, f, b, why in flag:
        print(cid, f, [round(v) for v in b], ', '.join(why))
    tiles = []
    for cid, f, b, why in flag:
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, 'images', f), np.uint8), 1)
        bw = b[2] - b[0]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        hw = max(1.6 * bw, 150)
        hh = hw * (TH - 20) / TW
        x1, y1, x2, y2 = int(max(0, cx - hw)), int(max(0, cy - hh)), int(min(W, cx + hw)), int(min(H, cy + hh))
        crop = img[y1:y2, x1:x2].copy()
        s = min(TW / crop.shape[1], (TH - 20) / crop.shape[0])
        crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
        for o, _, ob in by_file[f]:
            col = (0, 255, 0) if o == cid else (255, 128, 0)
            cv2.rectangle(crop, (int((ob[0] - x1) * s), int((ob[1] - y1) * s)), (int((ob[2] - x1) * s), int((ob[3] - y1) * s)),
                          col, 1)
        t = np.zeros((TH, TW, 3), np.uint8)
        t[20:20 + crop.shape[0], :crop.shape[1]] = crop
        cv2.putText(t, f'{cid} {f[:-4]} {"/".join(w.split()[0] for w in why)}', (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 255), 1)
        tiles.append(t)
    for k in range(0, len(tiles), 12):
        part = tiles[k:k + 12]
        part += [np.zeros((TH, TW, 3), np.uint8)] * (-len(part) % COLS)
        sheet = np.vstack([np.hstack(part[i:i + COLS]) for i in range(0, len(part), COLS)])
        cv2.imwrite(os.path.join(ROOT, 'claude_check', 'zoom', f'edge_{k // 12 + 1:03d}.jpg'), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == '__main__':
    main()
