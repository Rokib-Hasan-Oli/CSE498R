"""Reference sharpness for the Android parity check (android/desktop-test/src/SharpParity.java): every OCR val crop,
its lpr.pipeline.sharpness and whether it is under the V4 threshold (config "skip_blurry").

  D:/498R/_dataset_build/venv/Scripts/python.exe tools/sharpness_ref.py
"""
import csv
import json
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.dirname(HERE)
sys.path.insert(0, V4)
from lpr.pipeline import sharpness  # noqa: E402

DATA = 'D:/498R/dataset/ocr'
OUT = os.path.join(os.path.dirname(V4), 'android', 'desktop-test', 'sharpness_ref_python.tsv')
t = json.load(open(os.path.join(V4, 'models', 'config.json'), encoding='utf-8'))['skip_blurry']['min_sharpness']
rows = list(csv.DictReader(open(os.path.join(DATA, 'val.csv'), encoding='utf-8')))
with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
    for r in rows:
        p = os.path.join(DATA, 'images', 'val', r['file']).replace('\\', '/')
        s = sharpness(cv2.imread(p))
        f.write(f'{p}\t{s:.4f}\t{1 if s < t else 0}\n')
print('wrote', OUT, len(rows), 'crops; threshold', t)
