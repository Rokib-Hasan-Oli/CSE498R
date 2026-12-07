"""V4 dark-photo plate finding: which extra step helps the model FIND plates in dark photos?
Every choice on VAL photos, then the chosen step is run on TEST once.

  D:/498R/_dataset_build/venv/Scripts/python.exe tools/lowlight_eval.py            # val: all candidates
  D:/498R/_dataset_build/venv/Scripts/python.exe tools/lowlight_eval.py --test     # test: V3 vs the picked one

Photo sets (boxes from the dataset; no plate text is needed here):
  ours   our dataset v1.1 detection photos (D:/498R/dataset/detection); night = a NightLPBD photo or mean grey < 60
  nlpd   NightLPD-BD (Dhaka night photos from another team, not in our dataset; tools/night_test.py extracts it)
"Dark" (what switches a step on) = what the app can see: mean grey of the photo < 60 (lpr.pipeline.scene_light).
Plates are scored on NIGHT photos (ours night + NightLPD-BD); a night photo lit by a flash is not "dark", so the step
does not run there, exactly as in the app.
Found = one of the system's boxes has IoU >= 0.5 with the plate box. Extra box = a box with IoU < 0.3 to every plate box
(on NightLPD-BD most "extra" boxes are unlabelled plates, checked by eye on 26 Nov 2026, so the extra-box limit is
counted on OUR photos only).

Candidates (each runs only on DARK photos, or only when nothing was found; day photos are never changed):
  V3            p18 YOLOv8n @576 -> on a miss p06 YOLOv8s @640 -> on a miss p06 on a CLAHE copy (V3 as is)
  +gamma        a brightened copy (auto gamma: mean grey -> 0.45) through p18, boxes added (NMS)
  +zoom<s>      p18 at a bigger input size s (960 / 1152) so far, small plates keep more pixels, boxes added
  +zoomgamma    zoom on the brightened copy
  +tiles        p18 on 2 x 2 overlapping tiles of the photo (SAHI-style), boxes added
  ...on miss    the same, but only when V3 found nothing
Rule fixed before looking: most plates found on val night photos (ours night + NightLPD-BD val together), while adding at most 5
extra boxes on our 896 val photos; ties -> the cheaper step.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.dirname(HERE)
sys.path.insert(0, V4)
from lpr.pipeline import PlateDetector, clahe, lowlight, scene_light  # noqa: E402

DATA = os.environ.get('DATASET_ROOT', 'D:/498R/dataset')
NLPD = 'D:/498R/_cache/NightLPD-BD/License_Plate_Detection'
OUT = os.path.join(V4, 'results')
DARK = 60
SMALL = 100
CONF = {'p18': 0.25, 'p06': 0.25, 'p06c': 0.35}
MAX_EXTRA = 5


def grey(img):
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix
    return ix / u if u > 0 else 0.0


def nms(boxes, thr=0.5):
    out = []
    for b in sorted(boxes, key=lambda x: -x[4]):
        if all(iou(b, o) < thr for o in out):
            out.append(b)
    return out


def yolo_boxes(lab, w, h):
    out = []
    if os.path.exists(lab):
        for line in open(lab, encoding='utf-8'):
            t = line.split()
            if len(t) >= 5:
                cx, cy, bw, bh = [float(x) for x in t[1:5]]
                out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def photos(split):
    """[(set, file, path, gt boxes)] for our photos + NightLPD-BD of this split"""
    out = []
    d = os.path.join(DATA, 'detection', 'images', split)
    for f in sorted(os.listdir(d)):
        out.append(('ours', f, os.path.join(d, f), os.path.join(DATA, 'detection', 'labels', split, os.path.splitext(f)[0] + '.txt')))
    d = os.path.join(NLPD, 'images', split)
    if not os.path.isdir(d):
        sys.exit('NightLPD-BD not extracted: run tools/night_test.py nlpd once (V3 or V4)')
    for f in sorted(os.listdir(d)):
        out.append(('nlpd', f, os.path.join(d, f), os.path.join(NLPD, 'labels', 'yolo26-detection', split, os.path.splitext(f)[0] + '.txt')))
    return out


def tiles(det, img, conf):
    """2 x 2 tiles with 25 % overlap, each at the detector size; boxes back in photo coordinates, NMS."""
    h, w = img.shape[:2]
    tw, th = int(w * 0.625), int(h * 0.625)
    boxes = []
    for x0 in (0, w - tw):
        for y0 in (0, h - th):
            for b in det.detect(img[y0:y0 + th, x0:x0 + tw], conf=conf):
                boxes.append((b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0, b[4]))
    return nms(boxes)


def raw_runs(img, d18, d06, d18z, d18zz):
    """every detector run once at a low confidence; strategies filter and combine them offline"""
    g = lowlight(img)
    r = {'p18': d18.detect(img, conf=0.1), 'p06': d06.detect(img, conf=0.1), 'p06c': d06.detect(clahe(img), conf=0.1),
         'p18g': d18.detect(g, conf=0.1), 'p06g': d06.detect(g, conf=0.1),
         'z960': d18z.detect(img, conf=0.1), 'z960g': d18z.detect(g, conf=0.1),
         'z1152': d18zz.detect(img, conf=0.1), 'tiles': tiles(d18, img, 0.1), 'tilesg': tiles(d18, g, 0.1)}
    return r


def keep(boxes, c):
    return [b for b in boxes if b[4] >= c]


def v3(r):
    b = keep(r['p18'], CONF['p18'])
    if not b:
        b = keep(r['p06'], CONF['p06'])
    if not b:
        b = keep(r['p06c'], CONF['p06c'])
    return b


ADD = {'gamma': ['p18g'], 'gamma2': ['p18g', 'p06g'], 'zoom960': ['z960'], 'zoom1152': ['z1152'],
       'zoomgamma': ['z960g'], 'zoom+gamma': ['z960', 'p18g'], 'tiles': ['tiles'], 'tilesgamma': ['tilesg']}
COST = {'gamma': 1, 'gamma2': 2, 'zoom960': 2, 'zoom1152': 3, 'zoomgamma': 2.5, 'zoom+gamma': 3, 'tiles': 4,
        'tilesgamma': 4.5}


def strategies():
    out = {'V3': None}
    for k in ADD:
        for when in ('dark', 'miss', 'darkmiss'):
            for c in (0.25, 0.35, 0.5):
                out[f'+{k}|{when}|{c}'] = (k, when, c)
    return out


def apply(spec, r, dark):
    b = v3(r)
    if spec is None:
        return b
    k, when, c = spec
    fire = (when == 'dark' and dark) or (when == 'miss' and not b) or (when == 'darkmiss' and dark and not b)
    if not fire:
        return b
    extra = [x for key in ADD[k] for x in keep(r[key], c)]
    return nms(b + extra)


def score(items, spec):
    res = {}
    for sub in ('ours_night', 'ours_all', 'nlpd', 'nlpd_small', 'night_dark', 'night_lit'):
        res[sub] = {'plates': 0, 'found': 0, 'extra': 0, 'photos': 0}
    for it in items:
        boxes = apply(spec, it['r'], it['dark'])
        subs = ['ours_all'] + (['ours_night'] if it['night'] else []) if it['set'] == 'ours' else ['nlpd']
        if it['night']:
            subs.append('night_dark' if it['dark'] else 'night_lit')
        found = [any(iou(g, b) >= 0.5 for b in boxes) for g in it['gt']]
        extra = sum(all(iou(g, b) < 0.3 for g in it['gt']) for b in boxes)
        for s in subs:
            res[s]['photos'] += 1
            res[s]['plates'] += len(it['gt'])
            res[s]['found'] += sum(found)
            res[s]['extra'] += extra
        if it['set'] == 'nlpd':
            sm = [f for g, f in zip(it['gt'], found) if g[2] - g[0] < SMALL]
            res['nlpd_small']['plates'] += len(sm)
            res['nlpd_small']['found'] += sum(sm)
    for v in res.values():
        v['found_%'] = round(100 * v['found'] / v['plates'], 2) if v['plates'] else None
    res['night_found'] = res['ours_night']['found'] + res['nlpd']['found']
    res['night_plates'] = res['ours_night']['plates'] + res['nlpd']['plates']
    return res


def collect(split, device):
    d18 = PlateDetector('p18_v8n_576.pt', 576, device=device)
    d06 = PlateDetector('p06_det_v8s.pt', 640, device=device)
    d18z = PlateDetector('p18_v8n_576.pt', 960, device=device)
    d18zz = PlateDetector('p18_v8n_576.pt', 1152, device=device)
    items, t0 = [], time.time()
    ph = photos(split)
    for k, (s, f, p, lab) in enumerate(ph, 1):
        img = cv2.imread(p)
        h, w = img.shape[:2]
        gm = scene_light(img)
        dark = gm < DARK                                    # the app's trigger
        night = s == 'nlpd' or f.startswith('nightlpbd') or gm < DARK
        items.append({'set': s, 'file': f, 'dark': dark, 'night': night, 'grey': gm, 'gt': yolo_boxes(lab, w, h),
                      'r': raw_runs(img, d18, d06, d18z, d18zz)})
        if k % 100 == 0:
            print(f'  {split}: {k}/{len(ph)} photos, {time.time() - t0:.0f} s', flush=True)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', action='store_true', help='run V3 and the step picked on val on the test photos (once)')
    ap.add_argument('--device', default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jf = os.path.join(OUT, 'lowlight_eval.json')
    if not a.test:
        items = collect('val', a.device)
        res = {name: score(items, spec) for name, spec in strategies().items()}
        base = res['V3']
        ok = {n: r for n, r in res.items() if r['ours_all']['extra'] - base['ours_all']['extra'] <= MAX_EXTRA}
        spec_of = strategies()
        pick = max(ok, key=lambda n: (ok[n]['night_found'], -(COST[spec_of[n][0]] if spec_of[n] else 0),
                                      -ok[n]['ours_all']['extra']))
        out = {'what': __doc__.strip().split('\n')[0], 'date': time.strftime('%Y-%m-%d'),
               'val_photos': {'ours': sum(i['set'] == 'ours' for i in items),
                              'ours_night': sum(i['set'] == 'ours' and i['night'] for i in items),
                              'nlpd': sum(i['set'] == 'nlpd' for i in items),
                              'dark_trigger': sum(i['dark'] for i in items),
                              'day_dark_trigger': sum(i['dark'] and not i['night'] for i in items)},
               'rule': f'most plates found on val night photos (ours night + NightLPD-BD), at most {MAX_EXTRA} more extra boxes on our val photos than V3',
               'picked_on_val': pick, 'val': res}
        json.dump(out, open(jf, 'w', encoding='utf-8'), indent=1)
        top = sorted(res, key=lambda n: -res[n]['night_found'])[:15]
        print(f"V3 val: night found {base['night_found']}/{base['night_plates']}, ours night {base['ours_night']['found_%']} %,"
              f" nlpd {base['nlpd']['found_%']} % (small {base['nlpd_small']['found_%']} %), extra ours {base['ours_all']['extra']}")
        for n in top:
            r = res[n]
            print(f"{n:28s} night {r['night_found']:4d}  ours_night {r['ours_night']['found_%']:6.2f}  night_dark {r['night_dark']['found_%']:6.2f}  nlpd {r['nlpd']['found_%']:6.2f}"
                  f"  small {r['nlpd_small']['found_%']:6.2f}  ours_all {r['ours_all']['found_%']:6.2f}  extra ours {r['ours_all']['extra']:3d}"
                  f"  nlpd {r['nlpd']['extra']:3d}", flush=True)
        print('picked on val:', pick)
    else:
        out = json.load(open(jf, encoding='utf-8'))
        pick = out['picked_on_val']
        items = collect('test', a.device)
        spec = strategies()[pick]
        from lpr.metrics import mcnemar_exact
        res = {'V3': score(items, None), pick: score(items, spec)}
        # paired plate-level test on the night test plates (ours night + NightLPD-BD); the step runs only on dark ones
        a_ok, b_ok = [], []
        for it in items:
            if not it['night']:
                continue
            bp, bv = apply(spec, it['r'], it['dark']), v3(it['r'])
            for g in it['gt']:
                a_ok.append(any(iou(g, b) >= 0.5 for b in bp))
                b_ok.append(any(iou(g, b) >= 0.5 for b in bv))
        oa = sum(x and not y for x, y in zip(a_ok, b_ok))
        ob = sum(y and not x for x, y in zip(a_ok, b_ok))
        res['paired_night_test'] = {'plates': len(a_ok), 'only_v4_found': oa, 'only_v3_found': ob, 'p_mcnemar': mcnemar_exact(oa, ob)}
        out['test'] = res
        out['test_date'] = time.strftime('%Y-%m-%d')
        json.dump(out, open(jf, 'w', encoding='utf-8'), indent=1)
        print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
