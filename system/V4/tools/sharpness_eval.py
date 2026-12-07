"""Two V4 checks on the OCR plate crops (choices on val, test once):

  D:/498R/_dataset_build/venv/Scripts/python.exe tools/sharpness_eval.py

A. Skip blurry frames: sharpness = variance of the Laplacian of the plate crop in grey, resized to 64 px high
   (lpr.pipeline.sharpness; the Android app computes the same, core/Img.sharpness). Threshold rule, fixed before
   looking: the largest threshold that skips at most 5 % of the val crops V4 reads right. Then: how often are the
   skipped crops read right, against the kept ones (val and test)? Also on a blurred copy of the val crops (motion blur,
   9 px horizontal) to see that the score does catch blur.
B. IR / grey camera: an IR gate camera gives grey pictures. The same readers on a grey copy of every crop
   (grey -> 3 channels) against the colour crop, val and test. (A grey copy is not a real IR picture: plates and paint
   reflect IR differently. It only says whether the readers need colour.)
Writes results/sharpness_ir.json and results/SHARPNESS_IR_RESULTS.md.
"""
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.dirname(HERE)
sys.path.insert(0, V4)
from lpr import vocab  # noqa: E402
from lpr.metrics import mcnemar_exact  # noqa: E402
from lpr.pipeline import LPRSystem, sharpness  # noqa: E402

DATA = 'D:/498R/dataset/ocr'
OUT = os.path.join(V4, 'results')
MAX_SKIP_RIGHT = 0.05


def load(split):
    rows = list(csv.DictReader(open(os.path.join(DATA, f'{split}.csv'), encoding='utf-8')))
    return rows, [cv2.imread(os.path.join(DATA, 'images', split, r['file'])) for r in rows]


def right(pred, truth):
    return vocab.norm_text(pred or '') == vocab.norm_text(truth)


def read(s, imgs):
    out = []
    for i in range(0, len(imgs), 32):
        out += s.read_crops(imgs[i:i + 32])
    return out


def motion(img, k=9):
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, ker)


def pct(k, n):
    return round(100 * k / n, 2) if n else None


def split_stats(ok, sh, t):
    skip = [i for i in range(len(ok)) if sh[i] < t]
    keep = [i for i in range(len(ok)) if sh[i] >= t]
    return {'crops': len(ok), 'skipped': len(skip), 'skipped_%': pct(len(skip), len(ok)),
            'skipped_read_right_%': pct(sum(ok[i] for i in skip), len(skip)),
            'kept_read_right_%': pct(sum(ok[i] for i in keep), len(keep)),
            'all_read_right_%': pct(sum(ok), len(ok)),
            'right_crops_skipped_%': pct(sum(ok[i] for i in skip), sum(ok))}


def main():
    s = LPRSystem(V4)
    res = {'date': time.strftime('%Y-%m-%d'), 'rule': f'largest threshold skipping at most {int(MAX_SKIP_RIGHT * 100)} % of the val crops read right'}
    data = {}
    for sp in ('val', 'test'):
        rows, imgs = load(sp)
        reads = read(s, imgs)
        ok = [right(r['text'], x['text']) for r, x in zip(reads, rows)]
        sh = [sharpness(im) for im in imgs]
        grey = [cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) for im in imgs]
        gok = [right(r['text'], x['text']) for r, x in zip(read(s, grey), rows)]
        data[sp] = (ok, sh)
        res[f'ir_grey_{sp}'] = {'crops': len(ok), 'colour_right_%': pct(sum(ok), len(ok)), 'grey_right_%': pct(sum(gok), len(ok)),
                                'only_colour_right': sum(a and not b for a, b in zip(ok, gok)),
                                'only_grey_right': sum(b and not a for a, b in zip(ok, gok)),
                                'p_mcnemar': mcnemar_exact(sum(a and not b for a, b in zip(ok, gok)), sum(b and not a for a, b in zip(ok, gok)))}
        print(sp, 'grey', res[f'ir_grey_{sp}'], flush=True)
        if sp == 'val':
            bl = [motion(im) for im in imgs]
            data['val_blur'] = ([right(r['text'], x['text']) for r, x in zip(read(s, bl), rows)], [sharpness(im) for im in bl])
    ok, sh = data['val']
    right_sh = sorted(v for v, o in zip(sh, ok) if o)
    t = right_sh[int(MAX_SKIP_RIGHT * len(right_sh))] if right_sh else 0.0
    res['threshold_picked_on_val'] = round(float(t), 1)
    res['sharpness_val_percentiles'] = {p: round(float(np.percentile(sh, p)), 1) for p in (1, 5, 10, 25, 50, 75)}
    for k in ('val', 'val_blur', 'test'):
        res[f'skip_{k}'] = split_stats(*data[k], t)
        print(k, res[f'skip_{k}'], flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, 'sharpness_ir.json'), 'w', encoding='utf-8'), indent=1)
    a, b, c = res['skip_val'], res['skip_val_blur'], res['skip_test']
    g1, g2 = res['ir_grey_val'], res['ir_grey_test']
    md = [f"# V4 checks: blurry plates and grey (IR-style) plates ({res['date']})", '',
          'Made by `tools/sharpness_eval.py` on the dataset v1.1 OCR plate crops; choices on val, test once.', '',
          '## Skip blurry frames', '',
          'Sharpness = variance of the Laplacian of the plate crop (grey, resized to 64 px high). '
          f"Rule fixed before looking: {res['rule']}. **Threshold picked on val: {res['threshold_picked_on_val']}.**", '',
          '| Crops | Skipped | Skipped crops read right | Kept crops read right | All crops read right |', '|---|---|---|---|---|',
          f"| Val ({a['crops']}) | {a['skipped']} ({a['skipped_%']} %) | {a['skipped_read_right_%']} % | {a['kept_read_right_%']} % | {a['all_read_right_%']} % |",
          f"| Val with 9 px motion blur ({b['crops']}) | {b['skipped']} ({b['skipped_%']} %) | {b['skipped_read_right_%']} % | {b['kept_read_right_%']} % | {b['all_read_right_%']} % |",
          f"| **Test ({c['crops']})** | {c['skipped']} ({c['skipped_%']} %) | {c['skipped_read_right_%']} % | {c['kept_read_right_%']} % | {c['all_read_right_%']} % |", '',
          'In the app, a skipped plate is still shown (marked blurry) but is not saved and does not count as a vote; '
          'the next sharp frame is used. On stored crops this cannot show the gain of waiting for a sharper frame; '
          'that needs the phone.', '',
          '## Grey pictures (an IR gate camera gives grey pictures)', '',
          '| Crops | Colour read right | Grey read right | Only colour right | Only grey right | McNemar p |', '|---|---|---|---|---|---|',
          f"| Val ({g1['crops']}) | {g1['colour_right_%']} % | {g1['grey_right_%']} % | {g1['only_colour_right']} | {g1['only_grey_right']} | {g1['p_mcnemar']} |",
          f"| **Test ({g2['crops']})** | {g2['colour_right_%']} % | {g2['grey_right_%']} % | {g2['only_colour_right']} | {g2['only_grey_right']} | {g2['p_mcnemar']} |", '',
          'A grey copy is not a real IR picture (paint and plates reflect IR differently), so this only says whether the '
          'readers need colour. Real IR photos from the gate camera must be tested before use.']
    open(os.path.join(OUT, 'SHARPNESS_IR_RESULTS.md'), 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
