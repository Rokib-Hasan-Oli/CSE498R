"""Step 2 of the V5 night plan: prove that no TEST image (T1, T2, T3) is in the V5 training / val data.

  python check_leaks.py [--data ../3_Training_data/V5_night_data] [--frames ../4_Train_frames_to_box]

Same near-copy rule as the All-in-One build and the NightLPD-BD check of 25 Nov 2026:
  exact   = same md5
  near    = 64-bit difference hash (dHash) Hamming distance <= 10 AND normalised cross-correlation of the 64x64 grey
            pictures >= 0.90 (both must hold)
Compared: reader crops vs T1 test crops + NightLPD-BD test plate crops; detector photos / frames vs NightLPD-BD test
photos + T3 frames. Also: no plate NUMBER of the reader training/val data is a T1 test number.
Writes ../3_Training_data/LEAK_CHECK.md. Exit code 1 if anything leaks.
"""
import argparse
import csv
import glob
import hashlib
import os
import sys
import time
import unicodedata

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
T1 = 'D:/498R/Google YT Video/Night dataset collector/training_set_v1'
NLPD = 'D:/498R/_cache/NightLPD-BD/License_Plate_Detection'
NLPD_CROPS = 'D:/498R/Last one week Task/3_NightLPD-BD_dataset/plates_to_label'
T3 = os.path.join(WORK, '2_T3_detection_frames', 'images')
IMG = ('.jpg', '.jpeg', '.png')


def feats(p):
    raw = open(p, 'rb').read()
    g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    d = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (d[:, 1:] > d[:, :-1]).ravel()
    h = int(''.join('1' if b else '0' for b in bits), 2)
    s = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    s = (s - s.mean()) / (s.std() + 1e-6)
    return hashlib.md5(raw).hexdigest(), h, s


def compare(name, train_files, test_files):
    t0 = time.time()
    te = [(f,) + feats(f) for f in test_files]
    md5s = {m: f for f, m, _, _ in te}
    th = np.array([h for _, _, h, _ in te], dtype=np.uint64)
    ts = np.stack([s for _, _, _, s in te]) if te else None
    exact, near = [], []
    for f in train_files:
        m, h, s = feats(f)
        if m in md5s:
            exact.append((f, md5s[m]))
            continue
        x = np.bitwise_xor(th, np.uint64(h))
        ham = np.array([bin(int(v)).count('1') for v in x])
        for i in np.where(ham <= 10)[0]:
            ncc = float(ts[i] @ s / len(s))
            if ncc >= 0.90:
                near.append((f, te[i][0], int(ham[i]), round(ncc, 3)))
    print(f'{name}: {len(train_files)} train/val vs {len(test_files)} test -> exact {len(exact)}, near {len(near)} '
          f'({time.time() - t0:.0f} s)', flush=True)
    return {'name': name, 'n_train': len(train_files), 'n_test': len(test_files), 'exact': exact, 'near': near}


def norm(t):
    t = unicodedata.normalize('NFC', t or '')
    return ''.join(ch for ch in t if not ch.isspace() and ch not in '-–')


def files(*patterns):
    out = []
    for p in patterns:
        out += [f for f in glob.glob(p, recursive=True) if f.lower().endswith(IMG)]
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(WORK, '3_Training_data', 'V5_night_data'))
    ap.add_argument('--frames', default=os.path.join(WORK, '4_Train_frames_to_box'))
    a = ap.parse_args()
    t1 = files(os.path.join(T1, 'ocr', 'images', 'test', '*'))
    t2_photos = files(os.path.join(NLPD, 'images', 'test', '*'))
    t2_crops = files(os.path.join(NLPD_CROPS, 'test_*'))
    t3 = files(os.path.join(T3, '*'))
    reader = files(os.path.join(a.data, 'reader', '**', '*'))
    det = files(os.path.join(a.data, 'detector', 'nlpd', '**', '*'), os.path.join(a.data, 'detector', 'yt_frames', 'full', '**', '*'),
                os.path.join(a.frames, 'images', '*'))
    res = [compare('reader crops vs T1 test crops + T2 test plate crops', reader, t1 + t2_crops),
           compare('detector photos/frames vs T2 test photos + T3 test frames', det, t2_photos + t3)]
    test_nums = {norm(r['text']) for r in csv.DictReader(open(os.path.join(T1, 'ocr', 'test.csv'), encoding='utf-8-sig'))}
    shared = set()
    for c in glob.glob(os.path.join(a.data, 'reader', 'ocr', '*.csv')):
        shared |= {r['text'] for r in csv.DictReader(open(c, encoding='utf-8-sig')) if norm(r['text']) in test_nums}
    leak = any(r['exact'] or r['near'] for r in res) or bool(shared)
    L = [f'# Leak check of the V5 night training data ({time.strftime("%Y-%m-%d %H:%M")})', '',
         'Rule: exact = same md5; near-copy = dHash Hamming <= 10 and 64x64 NCC >= 0.90.', '',
         '| Compared | train/val files | test files | exact | near-copy |', '|---|---|---|---|---|']
    for r in res:
        L.append(f"| {r['name']} | {r['n_train']} | {r['n_test']} | {len(r['exact'])} | {len(r['near'])} |")
    L += ['', f'Reader plate numbers that are also T1 test numbers: {len(shared)}' + (f' {sorted(shared)}' if shared else ''),
          '', '**Result: ' + ('LEAK FOUND, see below.**' if leak else 'no test image and no test plate number is in the '
                              'training / val data.**')]
    for r in res:
        for x in r['exact'] + r['near']:
            L.append(f'- {r["name"]}: {x}')
    dst = os.path.join(WORK, '3_Training_data', 'LEAK_CHECK.md')
    open(dst, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L[4:]), '\n->', dst)
    sys.exit(1 if leak else 0)


if __name__ == '__main__':
    main()
