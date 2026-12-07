"""Python references for the Android V5 parity check (6 Dec 2026), on VALIDATION data only (no test set is read).

  D:/498R/_dataset_build/venv/Scripts/python.exe tools/android_ref_v5.py

Writes into android/desktop-test/:
  read_ref_python_v5.tsv   crop path, true text, V5 normal reading, V5 night reading (night crops only, else empty);
                           the main OCR val 766 crops + the YouTube val 118 crops (the crops of tools/v5_val_check.py)
Then run tools/dark_zoom_ref.py (V5 copy) for the photo boxes (dark_zoom_ref_python_v5.tsv)."""
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
V5 = os.path.dirname(HERE)
sys.path.insert(0, V5)
sys.path.insert(0, HERE)
from lpr.pipeline import LPRSystem  # noqa: E402
import v5_val_check as vc  # noqa: E402

OUT = os.path.join(os.path.dirname(V5), 'android', 'desktop-test', 'read_ref_python_v5.tsv')
s = LPRSystem(V5)
rows = vc.crops()
with open(OUT, 'w', encoding='utf-8', newline='\n') as fo:
    for kind, f, p, t, night in rows:
        im = cv2.imread(p)
        a = s.read_crops([im])[0]['text']
        b = s.read_crops([im], night=True)[0]['text'] if night else ''
        fo.write('\t'.join([p.replace('\\', '/'), t, a, b]) + '\n')
print('wrote', OUT, len(rows), 'crops')
