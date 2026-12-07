"""Job D, second pass (Claude, Dec 2026): re-detect the plates whose kept box may be cut by a slice edge.

  python jobD_refit.py        (after jobD_edges.py; uses the same flag rule)

For every flagged box: a square window centred on it (640 px, or 2.4 x the box when that is bigger), so no slice edge
cuts the plate; the SAHI slice model (best_det_v8s_sf.pt) and p18 both predict on it at 640 (conf 0.05). The new box =
the prediction with the largest intersection with the flagged box (over the smaller box > 0.3), best confidence first.
Boxes of one frame that get the same new box are merged. Writes claude_check/refit.csv (old ids, old box, new box,
conf) and zoom/refit_###.jpg (old box red, new box green), 9 per sheet, for the eye check.
"""
import csv
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from jobD_edges import BOTTOM, LEFT, RIGHT, ROOT, TOP, ios, kept_boxes, near  # noqa: E402
from pick_train_frames import P18, SF  # noqa: E402

W, H, TW, TH, COLS = 3840, 2160, 520, 330, 3


def main():
    from ultralytics import YOLO
    sf, p18 = YOLO(SF), YOLO(P18)
    kept = kept_boxes()
    by_file = {}
    for k in kept:
        by_file.setdefault(k[1], []).append(k)
    flag = [(cid, f, b) for cid, f, b in kept
            if any(near(v, L) for v, L in ((b[0], LEFT), (b[2], RIGHT), (b[1], TOP), (b[3], BOTTOM)))
            or any(o != cid and ios(b, ob) > 0.2 for o, _, ob in by_file[f])]
    rows = []
    for cid, f, b in flag:
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, 'images', f), np.uint8), 1)
        side = int(max(640, 2.4 * max(b[2] - b[0], b[3] - b[1])))
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        x0 = int(min(max(0, cx - side / 2), W - side))
        y0 = int(min(max(0, cy - side / 2), H - side)) if side <= H else 0
        crop = img[y0:y0 + side, x0:x0 + side]
        preds = []
        for m in (sf, p18):
            r = m.predict(crop, imgsz=640, conf=0.05, verbose=False)[0]
            preds += [[x1 + x0, y1 + y0, x2 + x0, y2 + y0, c] for (x1, y1, x2, y2), c in
                      zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        best = max((p for p in preds if ios(b, p) > 0.3), key=lambda p: (round(ios(b, p), 1), p[4]), default=None)
        rows.append({'cid': cid, 'file': f, 'old': [round(v, 1) for v in b],
                     'new': [round(v, 1) for v in best[:4]] if best else None, 'conf': round(best[4], 3) if best else ''})
    # merge: boxes of one frame whose new boxes overlap (> 0.5 over the smaller) -> one row, the larger new box
    merged = []
    for r in rows:
        twin = next((m for m in merged if m['file'] == r['file'] and m['new'] and r['new'] and ios(m['new'], r['new']) > 0.5),
                    None)
        if twin:
            twin['cid'] += ' ' + r['cid']
            area = lambda q: (q[2] - q[0]) * (q[3] - q[1])  # noqa: E731
            if area(r['new']) > area(twin['new']):
                twin['new'], twin['conf'] = r['new'], r['conf']
        else:
            merged.append(dict(r))
    with open(os.path.join(ROOT, 'claude_check', 'refit.csv'), 'w', newline='', encoding='utf-8') as fh:
        wr = csv.writer(fh)
        wr.writerow(['old_ids', 'file', 'old_x1', 'old_y1', 'old_x2', 'old_y2', 'new_x1', 'new_y1', 'new_x2', 'new_y2', 'conf'])
        for m in merged:
            wr.writerow([m['cid'], m['file']] + m['old'] + (m['new'] or ['', '', '', '']) + [m['conf']])
    tiles = []
    for i, m in enumerate(merged):
        img = cv2.imdecode(np.fromfile(os.path.join(ROOT, 'images', m['file']), np.uint8), 1)
        bs = [m['old']] + ([m['new']] if m['new'] else [])
        ux1, uy1 = min(q[0] for q in bs), min(q[1] for q in bs)
        ux2, uy2 = max(q[2] for q in bs), max(q[3] for q in bs)
        hw = max(0.9 * (ux2 - ux1), 120)
        cx, cy = (ux1 + ux2) / 2, (uy1 + uy2) / 2
        hh = hw * (TH - 20) / TW
        x1, y1, x2, y2 = int(max(0, cx - hw)), int(max(0, cy - hh)), int(min(W, cx + hw)), int(min(H, cy + hh))
        crop = img[y1:y2, x1:x2].copy()
        s = min(TW / crop.shape[1], (TH - 20) / crop.shape[0])
        crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
        for q, col, d in ((m['old'], (0, 0, 255), 3), (m['new'], (0, 255, 0), 0)):
            if q:
                cv2.rectangle(crop, (int((q[0] - x1) * s) - d, int((q[1] - y1) * s) - d),
                              (int((q[2] - x1) * s) + d, int((q[3] - y1) * s) + d), col, 1)
        t = np.zeros((TH, TW, 3), np.uint8)
        t[20:20 + crop.shape[0], :crop.shape[1]] = crop
        cv2.putText(t, f'R{i + 1:02d} {m["cid"]} conf {m["conf"]}', (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(t)
    for k in range(0, len(tiles), 9):
        part = tiles[k:k + 9]
        part += [np.zeros((TH, TW, 3), np.uint8)] * (-len(part) % COLS)
        sheet = np.vstack([np.hstack(part[j:j + COLS]) for j in range(0, len(part), COLS)])
        cv2.imwrite(os.path.join(ROOT, 'claude_check', 'zoom', f'refit_{k // 9 + 1:03d}.jpg'), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(len(flag), 'flagged ->', len(merged), 'rows,', sum(1 for m in merged if not m['new']), 'without a new box')


if __name__ == '__main__':
    main()
