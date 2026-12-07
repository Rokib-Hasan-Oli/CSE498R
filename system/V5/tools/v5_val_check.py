"""V5 step 4: choose how V5 uses the night-trained weights, on VALIDATION only, against V4 (no test set is read).

  D:/498R/_dataset_build/venv/Scripts/python.exe tools/v5_val_check.py

Written 6 Dec 2026, BEFORE any number of this script was seen. The rules below are fixed here.

A. Detection (val photos: our dataset v1.1 detection val 896 photos + NightLPD-BD val 60 photos).
   night = a NightLPD-BD photo, a NightLPBD photo of ours, or mean grey < 60 (the rule of the Kaggle kit);
   "dark" (what the app sees, switches dark zoom) = mean grey < 60. Found = a box with IoU >= 0.5; extra box = a box
   with IoU < 0.3 to every plate (counted on OUR photos only: on NightLPD-BD most extra boxes are unlabelled plates).
   Candidates (all can be written in models/config.json, the engine needs no change):
     V4          p18 @576 conf 0.25 -> on a miss p06, p06 + CLAHE -> on a dark photo p18 @960 (0.25) added
     B c         the V5 detector in the place of p18 everywhere (main @576 and dark zoom @960), conf c
     C c         the V5 detector as main @576, conf c, no dark zoom
     D576 c      V4's p18 as main (day photos read exactly as V4), on a dark photo the V5 detector @576 (conf c) added
     D960 c      the same with the V5 detector @960
     c in 0.25, 0.30, 0.35, 0.40, 0.50; the retry chain (p06, p06 + CLAHE) as in V4 for all.
   Rule: eligible = day val plates found >= V4's - 7 (at most 1.0 point of the 770 day plates) AND extra boxes on
   our 896 val photos <= V4's + 5. The eligible candidate with the most night val plates found (143) wins; ties ->
   fewer extra boxes, then the higher conf, then D before B before C. V5 uses the new detector only if the winner
   finds MORE night val plates than V4; otherwise V5 keeps V4's detection.

B. Reading (val crops: the main OCR val 766 = 720 day + 46 night, night flags as in the Kaggle kit; and the YouTube
   val 118 crops of v01 / v03 / v04). Each crop read alone (as the app does), exact = same normalised text.
     V4 readers (p11 + p27 + helpers) against V5 readers (v5_chars_v8n_s1 / s2 in their places, same helpers + rule).
   Rule: V5 takes the new readers if they read more night val crops (164) exactly right AND the day val (720) drops by
   at most 1.0 point. Reported also with the night reading (vote10) on the night crops.

C. Skip blurry: the V4 rule again with the V5 readers: the largest sharpness threshold that skips at most 5 % of the
   main OCR val crops read right.

Writes results/v5_val_check.json and results/V5_VAL_RESULTS.md.
"""
import csv
import json
import os
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
V5 = os.path.dirname(HERE)
V4 = os.path.join(os.path.dirname(V5), 'V4')
sys.path.insert(0, V5)
from lpr import vocab  # noqa: E402
from lpr.metrics import mcnemar_exact  # noqa: E402
from lpr.pipeline import LPRSystem, PlateDetector, clahe, nms_boxes, scene_light, sharpness  # noqa: E402

DATA = os.environ.get('DATASET_ROOT', 'D:/498R/dataset')
NLPD = 'D:/498R/_cache/NightLPD-BD/License_Plate_Detection'
PACK = 'D:/498R/V5_Night_Work/3_Training_data/V5_night_data'
PREP = 'D:/498R/V5_Night_Work/5_Kaggle_training/kaggle/After Train/reader/v5_prep_rec.json'
OUT = os.path.join(V5, 'results')
DARK, SMALL = 60, 100
CONFS = (0.25, 0.30, 0.35, 0.40, 0.50)
# the V5 detector under test. 6 Dec 2026: v5_det_v8n_576_s2.pt (Kaggle arm v5 seed 2, stopped at the 3 h cap after 27
# of 60 epochs; results kept as results/*_2026-12-06_det27ep.*). 7 Dec 2026: the 60-epoch re-run (STEP3B_60EP_GUIDE.md),
# seed 1 = the best seed by the kit's rule. The rules below are unchanged; only this file changes.
NEW = os.environ.get('V5_NEW_DET', 'v5_det60_v8n_576_s1.pt')
DAY_DROP, MAX_EXTRA, MAX_SKIP_RIGHT = 7, 5, 0.05


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix
    return ix / u if u > 0 else 0.0


def yolo_boxes(lab, w, h):
    out = []
    if os.path.exists(lab):
        for line in open(lab, encoding='utf-8'):
            t = line.split()
            if len(t) >= 5:
                cx, cy, bw, bh = [float(x) for x in t[1:5]]
                out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def val_photos():
    out = []
    d = os.path.join(DATA, 'detection', 'images', 'val')
    for f in sorted(os.listdir(d)):
        out.append(('ours', f, os.path.join(d, f), os.path.join(DATA, 'detection', 'labels', 'val', os.path.splitext(f)[0] + '.txt')))
    d = os.path.join(NLPD, 'images', 'val')
    for f in sorted(os.listdir(d)):
        out.append(('nlpd', f, os.path.join(d, f), os.path.join(NLPD, 'labels', 'yolo26-detection', 'val', os.path.splitext(f)[0] + '.txt')))
    return out


def keep(boxes, c):
    return [b for b in boxes if b[4] >= c]


def system(spec, r, dark):
    """spec = (main key, main conf, zoom key or None, zoom conf): the engine's detect() on stored low-conf runs"""
    main, mc, zoom, zc = spec
    b = keep(r[main], mc)
    if not b:
        b = keep(r['p06'], 0.25)
    if not b:
        b = keep(r['p06c'], 0.35)
    if zoom and dark:
        b = nms_boxes(list(b) + keep(r[zoom], zc), 0.5)
    return b


def candidates():
    out = {'V4': ('p18', 0.25, 'p18z', 0.25)}
    for c in CONFS:
        out[f'B {c:.2f}'] = ('v5', c, 'v5z', c)
        out[f'C {c:.2f}'] = ('v5', c, None, None)
        out[f'D576 {c:.2f}'] = ('p18', 0.25, 'v5', c)
        out[f'D960 {c:.2f}'] = ('p18', 0.25, 'v5z', c)
    return out


def detection():
    dets = {'p18': PlateDetector('p18_v8n_576.pt', 576, wdir=os.path.join(V5, 'models', 'weights')),
            'p18z': PlateDetector('p18_v8n_576.pt', 960, wdir=os.path.join(V5, 'models', 'weights')),
            'p06': PlateDetector('p06_det_v8s.pt', 640, wdir=os.path.join(V5, 'models', 'weights')),
            'v5': PlateDetector(NEW, 576, wdir=os.path.join(V5, 'models', 'weights')),
            'v5z': PlateDetector(NEW, 960, wdir=os.path.join(V5, 'models', 'weights'))}
    items, t0 = [], time.time()
    ph = val_photos()
    for k, (s, f, p, lab) in enumerate(ph, 1):
        img = cv2.imread(p)
        h, w = img.shape[:2]
        g = scene_light(img)
        r = {key: d.detect(img, conf=0.1) for key, d in dets.items() if key != 'p06'}
        r['p06'] = dets['p06'].detect(img, conf=0.1)
        r['p06c'] = dets['p06'].detect(clahe(img), conf=0.1)
        items.append({'set': s, 'file': f, 'dark': g < DARK, 'night': s == 'nlpd' or f.startswith('nightlpbd') or g < DARK,
                      'gt': yolo_boxes(lab, w, h), 'r': r})
        if k % 200 == 0:
            print(f'  detection: {k}/{len(ph)} photos, {time.time() - t0:.0f} s', flush=True)
    res, per = {}, {}
    for name, spec in candidates().items():
        sc = {'night_found': 0, 'night_plates': 0, 'day_found': 0, 'day_plates': 0, 'extra_ours': 0, 'extra_nlpd': 0,
              'nlpd_found': 0, 'nlpd_plates': 0, 'small_found': 0, 'small_plates': 0, 'ours_night_found': 0}
        hits = {}
        for it in items:
            boxes = system(spec, it['r'], it['dark'])
            found = [any(iou(g, b) >= 0.5 for b in boxes) for g in it['gt']]
            extra = sum(all(iou(g, b) < 0.3 for g in it['gt']) for b in boxes)
            for j, fnd in enumerate(found):
                hits[(it['set'], it['file'], j)] = fnd
            if it['night']:
                sc['night_found'] += sum(found)
                sc['night_plates'] += len(found)
                for g, fnd in zip(it['gt'], found):
                    if g[2] - g[0] < SMALL:
                        sc['small_plates'] += 1
                        sc['small_found'] += fnd
            else:
                sc['day_found'] += sum(found)
                sc['day_plates'] += len(found)
            if it['set'] == 'ours':
                sc['extra_ours'] += extra
                if it['night']:
                    sc['ours_night_found'] += sum(found)
            else:
                sc['extra_nlpd'] += extra
                sc['nlpd_found'] += sum(found)
                sc['nlpd_plates'] += len(found)
        res[name], per[name] = sc, hits
    v4 = res['V4']
    order = {'D': 0, 'B': 1, 'C': 2}
    for name, sc in res.items():
        sc['eligible'] = sc['day_found'] >= v4['day_found'] - DAY_DROP and sc['extra_ours'] <= v4['extra_ours'] + MAX_EXTRA
        sc['night_only_this'] = sum(1 for it in items if it['night'] for j in range(len(it['gt']))
                                    if per[name][(it['set'], it['file'], j)] and not per['V4'][(it['set'], it['file'], j)])
        sc['night_only_v4'] = sum(1 for it in items if it['night'] for j in range(len(it['gt']))
                                  if per['V4'][(it['set'], it['file'], j)] and not per[name][(it['set'], it['file'], j)])
        sc['p_night_vs_v4'] = mcnemar_exact(sc['night_only_this'], sc['night_only_v4'])
    elig = [n for n in res if n != 'V4' and res[n]['eligible']]
    best = max(elig, key=lambda n: (res[n]['night_found'], -res[n]['extra_ours'], float(n.split()[1]), -order[n[0]]),
               default=None)
    pick = best if best and res[best]['night_found'] > v4['night_found'] else 'V4'
    return {'photos': {'ours': sum(it['set'] == 'ours' for it in items), 'nlpd': sum(it['set'] == 'nlpd' for it in items),
                       'dark': sum(it['dark'] for it in items)},
            'candidates': res, 'best_eligible': best, 'picked': pick, 'spec': candidates()[pick]}


def crops():
    flags = json.load(open(PREP, encoding='utf-8'))['val_sets']['main_val']['night']
    rows = []
    for r in csv.DictReader(open(os.path.join(DATA, 'ocr', 'val.csv'), encoding='utf-8')):
        rows.append(('main', r['file'], os.path.join(DATA, 'ocr', 'images', 'val', r['file']), r['text'], bool(flags[r['file']])))
    for r in csv.DictReader(open(os.path.join(PACK, 'reader', 'ocr', 'val.csv'), encoding='utf-8-sig')):
        rows.append(('yt', r['file'], os.path.join(PACK, 'reader', 'ocr', 'images', 'val', r['file']), r['text'], True))
    return rows


def reading():
    rows = crops()
    imgs = [cv2.imread(p) for _, _, p, _, _ in rows]
    ok = lambda p_, t: vocab.norm_text(p_ or '') == vocab.norm_text(t)  # noqa: E731
    out, right = {}, {}
    for name, folder in (('V4', V4), ('V5', V5)):
        s = LPRSystem(folder)
        s.read_crops(imgs[:4])
        norm = [s.read_crops([im])[0]['text'] for im in imgs]
        nightr = [s.read_crops([im], night=True)[0]['text'] if n else None for im, (_, _, _, _, n) in zip(imgs, rows)]
        right[name] = {'normal': [ok(p, t) for p, (_, _, _, t, _) in zip(norm, rows)],
                       'night': [ok(p, t) if p is not None else None for p, (_, _, _, t, _) in zip(nightr, rows)]}
        print(f'  reading: {name} done', flush=True)
    sub = {'night val (164)': [i for i, r in enumerate(rows) if r[4]],
           'YouTube val (118)': [i for i, r in enumerate(rows) if r[0] == 'yt'],
           'main val night (46)': [i for i, r in enumerate(rows) if r[0] == 'main' and r[4]],
           'day val (720)': [i for i, r in enumerate(rows) if r[0] == 'main' and not r[4]],
           'main val all (766)': [i for i, r in enumerate(rows) if r[0] == 'main']}
    for mode in ('normal', 'night'):
        for k, idx in sub.items():
            if mode == 'night' and not k.startswith(('night', 'YouTube', 'main val night')):
                continue
            a, b = right['V4'][mode], right['V5'][mode]
            only5 = sum(1 for i in idx if b[i] and not a[i])
            only4 = sum(1 for i in idx if a[i] and not b[i])
            out[f'{mode} | {k}'] = {'crops': len(idx), 'V4_%': round(100 * sum(a[i] for i in idx) / len(idx), 2),
                                    'V5_%': round(100 * sum(b[i] for i in idx) / len(idx), 2), 'only_V5': only5,
                                    'only_V4': only4, 'p': mcnemar_exact(only5, only4)}
    n, d = out['normal | night val (164)'], out['normal | day val (720)']
    take = n['V5_%'] > n['V4_%'] and d['V5_%'] >= d['V4_%'] - 1.0
    main = [i for i, r in enumerate(rows) if r[0] == 'main']
    sh = [sharpness(imgs[i]) for i in main]
    ok5 = [right['V5' if take else 'V4']['normal'][i] for i in main]
    rs = sorted(v for v, o in zip(sh, ok5) if o)
    thr = round(float(rs[int(MAX_SKIP_RIGHT * len(rs))]), 1) if rs else 0.0
    skipped = [i for i, v in enumerate(sh) if v < thr]
    return {'table': out, 'take_v5_readers': take,
            'skip_blurry': {'threshold': thr, 'readers': 'V5' if take else 'V4', 'val_crops': len(main),
                            'skipped': len(skipped), 'skipped_read_right': sum(ok5[i] for i in skipped),
                            'kept_read_right_%': round(100 * sum(ok5[i] for i in range(len(main)) if i not in set(skipped)) /
                                                       max(1, len(main) - len(skipped)), 2)}}


def report(res):
    det, rd = res['detection'], res['reading']
    L = ['# V5 step 4: settings chosen on validation against V4', '',
         f"Made {res['made']} by `tools/v5_val_check.py` (rules in its docstring, written before the run). Validation "
         'only: no test set was read. The proof (V5 against V2 on T1-T4) is step 5, run once.', '',
         f"V5 detector tested: `{res.get('v5_detector_file', '?')}`.", '',
         '## A. Detection (our val 896 photos + NightLPD-BD val 60)', '',
         '| Candidate | Night val found (143) | p vs V4 (night) | Day val found (770) | Extra boxes, our 896 photos | NightLPD-BD (63) | Small night plates | Eligible |',
         '|---|---|---|---|---|---|---|---|']
    for n, s in det['candidates'].items():
        vs = '' if n == 'V4' else '+%d / -%d, p %.3g' % (s['night_only_this'], s['night_only_v4'], s['p_night_vs_v4'])
        L.append(f"| {'**' + n + '**' if n == det['picked'] else n} | {s['night_found']} ({100 * s['night_found'] / s['night_plates']:.2f} %) | "
                 f"{vs} | "
                 f"{s['day_found']} ({100 * s['day_found'] / s['day_plates']:.2f} %) | {s['extra_ours']} | {s['nlpd_found']} | "
                 f"{s['small_found']} / {s['small_plates']} | {'yes' if s['eligible'] else 'no'} |")
    L += ['', f"Best eligible: **{det['best_eligible']}**. Picked: **{det['picked']}** (spec main, conf, zoom, conf = "
          f"{det['spec']}).", '', '## B. Reading (each crop alone, exact text)', '',
          '| Mode | Set | Crops | V4 readers | V5 readers | only V5 right | only V4 right | p |', '|---|---|---|---|---|---|---|---|']
    for k, s in rd['table'].items():
        L.append(f"| {k} | {s['crops']} | {s['V4_%']} % | {s['V5_%']} % | {s['only_V5']} | {s['only_V4']} | {s['p']:.3g} |")
    sb = rd['skip_blurry']
    L += ['', f"V5 takes the new readers: **{'yes' if rd['take_v5_readers'] else 'no'}**.", '',
          '## C. Skip blurry', '',
          f"Threshold with the {sb['readers']} readers: **{sb['threshold']}** (V4: 641.7). It skips {sb['skipped']} of "
          f"{sb['val_crops']} main val crops ({sb['skipped_read_right']} of them read right); kept crops read right "
          f"{sb['kept_read_right_%']} %.", '']
    open(os.path.join(OUT, 'V5_VAL_RESULTS.md'), 'w', encoding='utf-8').write('\n'.join(L))


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {'made': time.strftime('%Y-%m-%d %H:%M'), 'v5_detector_file': NEW, 'detection': detection()}
    print('detection picked', res['detection']['picked'], flush=True)
    res['reading'] = reading()
    json.dump(res, open(os.path.join(OUT, 'v5_val_check.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False,
              default=str)
    report(res)
    print(open(os.path.join(OUT, 'V5_VAL_RESULTS.md'), encoding='utf-8').read())


if __name__ == '__main__':
    main()
