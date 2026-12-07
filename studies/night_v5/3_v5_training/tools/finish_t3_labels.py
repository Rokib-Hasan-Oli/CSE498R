"""T3 of the V5 night proof: check the hand boxes of the 150 test frames and draw them for the second checker.

  python finish_t3_labels.py              report: frames boxed / not boxed, plates, box sizes; draws check/*.jpg
  python finish_t3_labels.py --all-done   the same, and writes an EMPTY label file for every frame that has none
                                          (= "this frame has no plate"). Use it only when every frame was looked at:
                                          the scorer counts a frame only when its label file exists.

Labels: ../2_T3_detection_frames/labels/<frame>.txt, YOLO format "0 cx cy w h" (normalised), one class "plate".
check/<frame>.jpg = the frame with the boxes in green, numbered, 1920 px wide: the second person looks at every one
and writes missing plates / wrong boxes into check_notes.csv.
"""
import argparse
import csv
import os

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '2_T3_detection_frames')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all-done', action='store_true')
    ap.add_argument('--root', default=ROOT)
    a = ap.parse_args()
    imgs = sorted(f for f in os.listdir(os.path.join(a.root, 'images')) if f.lower().endswith('.jpg'))
    lab = os.path.join(a.root, 'labels')
    chk = os.path.join(a.root, 'check')
    os.makedirs(lab, exist_ok=True)
    os.makedirs(chk, exist_ok=True)
    boxed, empty, plates, small, bad = 0, 0, 0, 0, []
    for f in imgs:
        p = os.path.join(lab, os.path.splitext(f)[0] + '.txt')
        if not os.path.exists(p):
            if a.all_done:
                open(p, 'w').close()
            else:
                continue
        lines = [l.split() for l in open(p, encoding='utf-8') if l.strip()]
        boxed += 1
        empty += not lines
        img = cv2.imdecode(np.fromfile(os.path.join(a.root, 'images', f), np.uint8), 1)
        h, w = img.shape[:2]
        for i, t in enumerate(lines, 1):
            if len(t) != 5 or t[0] != '0' or not all(0 <= float(x) <= 1 for x in t[1:]):
                bad.append(f'{f} line {i}: {" ".join(t)}')
                continue
            cx, cy, bw, bh = (float(x) for x in t[1:])
            x1, y1, x2, y2 = int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            plates += 1
            small += (x2 - x1) < 100
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 4)
            cv2.putText(img, str(i), (x1, max(30, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)
        cv2.imwrite(os.path.join(chk, f), cv2.resize(img, (1920, int(h * 1920 / w))), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f'{boxed} of {len(imgs)} frames have a label file ({empty} with no plate); {plates} plates, '
          f'{small} narrower than 100 px')
    if bad:
        print('BAD LINES (fix them):', *bad[:20], sep='\n  ')
    notes = os.path.join(a.root, 'check_notes.csv')
    if not os.path.exists(notes):
        with open(notes, 'w', newline='', encoding='utf-8-sig') as fh:
            csv.writer(fh).writerow(['frame', 'problem (missed plate / box too big / not a plate ...)', 'checked_by'])
    print('second check: look at every picture in', chk, '-> write problems into', notes)


if __name__ == '__main__':
    main()
