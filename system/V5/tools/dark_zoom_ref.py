"""V5 copy (6 Dec 2026, writes dark_zoom_ref_python_v5.tsv with the V5 engine). Reference boxes for the Android parity check of the V4 dark zoom (android/desktop-test/src/DarkZoomParity.java).

  D:/498R/_dataset_build/venv/Scripts/python.exe tools/dark_zoom_ref.py [--n 120] [--cpu]

Takes val photos (all NightLPD-BD val + our val photos with a NightLPBD name or mean grey < 60, + 20 day photos so the
"not dark" path is checked too) and writes android/desktop-test/dark_zoom_ref_python.tsv:
photo path, scene light, dark zoom ran (1/0), boxes "x1,y1,x2,y2,conf;..." as LPRSystem.detect returns them.
"""
import argparse
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.dirname(HERE)
sys.path.insert(0, V4)
from lpr.pipeline import LPRSystem, scene_light  # noqa: E402

DATA = 'D:/498R/dataset/detection/images/val'
NLPD = 'D:/498R/_cache/NightLPD-BD/License_Plate_Detection/images/val'
OUT = os.path.join(os.path.dirname(V4), 'android', 'desktop-test', 'dark_zoom_ref_python_v5.tsv')   # V5 copy (6 Dec 2026): V4 = this V5 folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()
    s = LPRSystem(V4, device='cpu' if a.cpu else None)
    paths = [os.path.join(NLPD, f) for f in sorted(os.listdir(NLPD))]
    day = 0
    for k, f in enumerate(sorted(os.listdir(DATA))):
        p = os.path.join(DATA, f)
        if f.startswith('nightlpbd'):
            paths.append(p)
            continue
        g = scene_light(cv2.imread(p))
        if g < 60:
            paths.append(p)
        elif day < 20 and k % 40 == 0:                  # a few day photos: the zoom must NOT run there
            paths.append(p)
            day += 1
    with open(OUT, 'w', encoding='utf-8', newline='\n') as fo:
        for p in paths:
            img = cv2.imread(p)
            boxes = s.detect(img)
            fo.write('\t'.join([p.replace('\\', '/'), f'{s._scene:.2f}', '1' if s._zoom_ran else '0',
                                ';'.join(','.join(f'{v:.2f}' for v in b[:5]) for b in boxes)]) + '\n')
    print('wrote', OUT, len(paths), 'photos')


if __name__ == '__main__':
    main()
