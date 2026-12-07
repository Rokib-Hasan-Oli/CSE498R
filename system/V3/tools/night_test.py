"""Night test: score BanglaLPR systems on NightLPD-BD (new Dhaka night photos, not in our dataset) and on the team's
own night photo walks. Nothing here is tuned: it only measures.

  python tools/night_test.py nlpd [--splits val,test] [--labels NightLPD-BD_labels_final.csv] [--systems V3,V3+night] [--name before]
  python tools/night_test.py walk --photos <folder> --labels walk2_labels_final.csv [--log night_field_log.csv] [--name walk2]
  python tools/night_test.py map  --weights models/weights/p18_v8n_576.pt [--imgsz 576] [--splits val,test]
  python tools/night_test.py frames [--frames D:/498R/V5_Night_Work/2_T3_detection_frames] [--systems V2,...] [--name T3_before]
         (added 5 Dec 2026: plate finding on hand-boxed 4K test frames = T3; frames without a label file are skipped)
  python tools/night_test.py crops [--split test] [--labels T1_labels_final.csv] [--systems V2,V3+night,...] [--name T1_before]
         (added 5 Dec 2026: night YouTube crops of the collector's training_set_v1 = T1 of the V5 proof; readers only;
          without --labels the collector's Claude labels are used and the summary says so; MAIN row = crops checked on
          the sheets, without the 13 "propagated" crops that were kept only when the model read them right)

Systems (--systems, comma separated; the FIRST one is the baseline of every paired test):
  V3            the V2 engine as V3 runs it with Night off
  V3+night      the same with Night on (vote10 reading, models/config.json "night_mode")
  variants/<n>  a model folder made by tools/make_variant.py (e.g. night-trained weights); add +night for Night on
nlpd   Photos and the authors' plate boxes come from the NightLPD-BD zip (extracted once to D:/498R/_cache/NightLPD-BD).
       Without --labels only plate FINDING is scored, and no plate text is written anywhere (the typing of the plate
       texts stays blind). With the final label file from merge_labels.py it also scores READING:
         whole photo : the system's own box (IoU >= 0.3 with the authors' box) carries exactly the typed text
         crop        : the readers alone on the authors' box (8 % padding, as the pipeline crops)
       Plates typed as "No" (unreadable to a person) are not scored for reading; "Partly" plates are scored and also
       shown alone. Found = IoU >= 0.5 (also >= 0.3, since the authors' boxes may be drawn looser or tighter).
walk   Team photos have no boxes: a typed plate counts as read right when one of the system's plates in that photo has
       exactly that text; system plates that match no typed plate are "extra readings" (false or wrong reads).
       --log (the photo-walk CSV) adds light / place breakdowns and the light off vs on pairs (column "pair id").
map    Ultralytics val() mAP50 / mAP50-95 of ONE detector on NightLPD-BD (model level; the pipeline adds a retry).
Output: results/night_test/<name>/ summary.json, summary.md, per_plate.csv (+ errors.html when labels are given).
Numbers: % with a 95 % Wilson interval; paired exact McNemar test against the first system on the same plates.
"""
import argparse
import base64
import csv
import hashlib
import html
import json
import math
import os
import sys
import time
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(HERE)
sys.path.insert(0, V3)
from lpr import vocab  # noqa: E402
from lpr.metrics import is_valid_plate, mcnemar_exact  # noqa: E402

NLPD_ZIP = 'D:/498R/Last one week Task/3_NightLPD-BD_dataset/License_Plate_Detection.zip'
NLPD_SHA = '7643143030f314e60b6d748ca51fb5db80bdc21e36a7e22ea90324db22fe2518'
CACHE = 'D:/498R/_cache/NightLPD-BD'
OUT = os.path.join(V3, 'results', 'night_test')
DARK = 60                       # the dataset's night rule: mean grey < 60
SMALL = 100                     # plate box narrower than this (px, in the 1024 px NightLPD-BD photos) = small / far plate
NLPD_NOTE = ('Checked by eye (26 Nov 2026): 9 of the 10 NightLPD-BD photos without an authors\' box DO show a plate '
             '(the authors did not box it), so "extra boxes" here are mostly unlabelled plates, not false alarms.')
MATCH_IOU, FOUND_IOU = 0.3, 0.5
PHOTO = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


# ------------------------------------------------------------------------------------------------ small helpers
def norm(t):
    return vocab.norm_text(t or '')


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def rate(flags):
    k, n = int(sum(flags)), len(flags)
    return {'n': n, 'k': k, 'pct': round(100 * k / n, 2) if n else None, 'ci95': wilson(k, n)}


def paired(a, b):
    """a = this system, b = baseline, both lists of bools on the same plates."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    return {'only_this_right': int(only_a), 'only_baseline_right': int(only_b), 'p_mcnemar': mcnemar_exact(only_a, only_b)}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix
    return ix / u if u > 0 else 0.0


def match(gt, pred):
    """greedy one-to-one matching by IoU (>= MATCH_IOU): {gt index: (pred index, iou)}"""
    pairs = sorted(((iou(g, p), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)), reverse=True)
    used_g, used_p, out = set(), set(), {}
    for v, i, j in pairs:
        if v < MATCH_IOU:
            break
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            out[i] = (j, v)
    return out


def thumb_b64(img, width=260):
    if img is None or not img.size:
        return ''
    h, w = img.shape[:2]
    s = min(1.0, width / w)
    t = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img
    ok, buf = cv2.imencode('.jpg', t, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode() if ok else ''


def load_systems(specs, device):
    from lpr.pipeline import LPRSystem
    cache, out = {}, []
    for s in specs:
        night = s.endswith('+night')
        base = s[:-len('+night')] if night else s
        if base not in cache:
            # 'V2' = the frozen V2 folder (its own config + weights; same weight files as V3, checked 5 Dec 2026)
            path = (V3 if base.upper() == 'V3' else os.path.join(os.path.dirname(V3), 'V2') if base.upper() == 'V2'
                    else base if os.path.isabs(base) else os.path.join(V3, base))
            if not os.path.exists(os.path.join(path, 'models', 'config.json')):
                sys.exit(f'system {s}: no models/config.json in {path} (make one with tools/make_variant.py)')
            sysobj = LPRSystem(path, device=device)
            sysobj.process(np.full((720, 1280, 3), 127, np.uint8))            # warm-up
            cache[base] = sysobj
        out.append((s, cache[base], night))
    return out


def read_labels(path):
    """final labels CSV of merge_labels.py -> {item_id: [(text, readable), ...]} (readable 'none' -> empty list)."""
    out = {}
    for r in csv.DictReader(open(path, encoding='utf-8-sig')):
        lst = out.setdefault(r['item_id'], [])
        if r.get('readable') != 'none':
            lst.append((vocab.N(r.get('text', '').strip()), r.get('readable', '')))
    return out


# ------------------------------------------------------------------------------------------------ NightLPD-BD
def nlpd_root(root=None):
    if root:
        return root
    r = os.path.join(CACHE, 'License_Plate_Detection')
    if os.path.isdir(os.path.join(r, 'images')):
        return r
    if not os.path.exists(NLPD_ZIP):
        sys.exit('NightLPD-BD zip not found: ' + NLPD_ZIP)
    h = hashlib.sha256()
    with open(NLPD_ZIP, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    if h.hexdigest() != NLPD_SHA:
        print('WARNING: the zip SHA-256 differs from the Mendeley one', flush=True)
    os.makedirs(CACHE, exist_ok=True)
    zipfile.ZipFile(NLPD_ZIP).extractall(CACHE)
    print('extracted NightLPD-BD to', CACHE, flush=True)
    return r


def nlpd_photos(root, splits):
    """[(split, file, base, img path, [gt boxes sorted like make_label_sheet], [plate ids])]"""
    out = []
    for sp in splits:
        idir = os.path.join(root, 'images', sp)
        for f in sorted(os.listdir(idir), key=lambda x: int(x.split('_')[0]) if x.split('_')[0].isdigit() else 10**9):
            base = f.split('_jpg.rf.')[0]
            lab = os.path.join(root, 'labels', 'yolo26-detection', sp, os.path.splitext(f)[0] + '.txt')
            out.append((sp, f, base, os.path.join(idir, f), lab))
    return out


def gt_boxes(lab, w, h):
    boxes = []
    if os.path.exists(lab):
        for line in open(lab, encoding='utf-8'):
            t = line.split()
            if len(t) >= 5:
                cx, cy, bw, bh = [float(x) for x in t[1:5]]
                boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    boxes.sort(key=lambda b: (b[0], b[1]))
    return boxes


def run_nlpd(a):
    from lpr.pipeline import crop as pcrop
    root = nlpd_root(a.root)
    splits = [s.strip() for s in a.splits.split(',') if s.strip()]
    labels = read_labels(a.labels) if a.labels else None
    systems = load_systems([s.strip() for s in a.systems.split(',') if s.strip()], a.device)
    names = [s for s, _, _ in systems]
    photos = nlpd_photos(root, splits)[:a.limit or None]
    plates, photo_rows = [], []
    t0 = time.time()
    for k, (sp, f, base, path, lab) in enumerate(photos, 1):
        img = cv2.imread(path)
        h, w = img.shape[:2]
        grey = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        gts = gt_boxes(lab, w, h)
        ids = [f'{sp}_{base}_p{i}' for i in range(1, len(gts) + 1)]
        rec = [{'plate_id': pid, 'split': sp, 'photo': f, 'grey': round(grey, 1), 'dark': grey < DARK,
                'box': [round(v) for v in g], 'box_w': round(g[2] - g[0]), 'sys': {}} for pid, g in zip(ids, gts)]
        if labels is not None:
            for r in rec:
                lab_ = labels.get(r['plate_id'])
                r['text'], r['readable'] = (lab_[0] if lab_ else ('', 'missing'))
        crops = [pcrop(img, g) for g in gts]
        prow = {'photo': f, 'split': sp, 'grey': round(grey, 1), 'plates': len(gts), 'sys': {}}
        for name, s, night in systems:
            res = s.process(img, night=night, vehicles=False)
            pred = [p['box'] for p in res['plates']]
            m = match(gts, pred)
            extra = len(pred) - len(m)
            prow['sys'][name] = {'pred': len(pred), 'extra': extra, 'ms': res['ms']['total'], 'retry': res.get('retry_used'),
                                 'boxes': [[round(v) for v in b] + [p['det_conf']] for b, p in zip(pred, res['plates'])]}
            cr = None
            if labels is not None and crops:
                cc = []
                for c in crops:
                    if s.up_h and c.shape[0] < s.up_h:
                        c = s.sr(c)[0] if s.sr else cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                    cc.append(c)
                cr = s.read_crops(cc, night=night)
            for i, r in enumerate(rec):
                j, v = m.get(i, (None, 0.0))
                d = {'iou': round(v, 3), 'found': v >= FOUND_IOU, 'found_loose': j is not None}
                if labels is not None:
                    pt = res['plates'][j]['text'] if j is not None else ''
                    d.update({'e2e_text': pt, 'e2e_right': bool(r['text']) and norm(pt) == norm(r['text']),
                              'crop_text': cr[i]['text'], 'crop_right': bool(r['text']) and norm(cr[i]['text']) == norm(r['text']),
                              'status': res['plates'][j]['status'] if j is not None else 'none'})
                r['sys'][name] = d
        plates += rec
        photo_rows.append(prow)
        if k % 50 == 0 or k == len(photos):
            print(f'  {k}/{len(photos)} photos, {time.time() - t0:.0f} s', flush=True)
    return summarise_nlpd(a, names, plates, photo_rows, labels is not None, root)


def summarise_nlpd(a, names, plates, photos, labelled, root):
    S = {'kind': 'nlpd', 'date': time.strftime('%Y-%m-%d %H:%M'), 'splits': a.splits, 'systems': names,
         'labels': os.path.abspath(a.labels) if a.labels else None, 'photos': len(photos), 'plates': len(plates),
         'photos_without_plate': sum(p['plates'] == 0 for p in photos), 'match_iou': MATCH_IOU, 'found_iou': FOUND_IOU,
         'detection': {}, 'reading': {}}
    base = names[0]
    groups = {'all': lambda r: True, 'dark (grey < 60)': lambda r: r['dark'], 'lit (grey >= 60)': lambda r: not r['dark'],
              'small plate (< 100 px wide)': lambda r: r['box_w'] < SMALL, 'plate >= 100 px wide': lambda r: r['box_w'] >= SMALL}
    for sp in sorted({r['split'] for r in plates}):
        groups['split ' + sp] = (lambda s: lambda r: r['split'] == s)(sp)
    for n in names:
        det = {}
        for g, sel in groups.items():
            rr = [r for r in plates if sel(r)]
            if not rr:
                continue
            det[g] = {'found_iou50': rate([r['sys'][n]['found'] for r in rr]),
                      'found_iou30': rate([r['sys'][n]['found_loose'] for r in rr])}
            if n != base:
                det[g]['paired_found_iou50'] = paired([r['sys'][n]['found'] for r in rr], [r['sys'][base]['found'] for r in rr])
        ph = [p['sys'][n] for p in photos]
        det['extra_boxes'] = int(sum(p['extra'] for p in ph))
        det['extra_boxes_on_plate_free_photos'] = int(sum(p['sys'][n]['extra'] for p in photos if p['plates'] == 0))
        det['photos_with_plates_where_nothing_found'] = int(sum(p['plates'] > 0 and p['sys'][n]['pred'] == 0 for p in photos))
        det['ms_per_photo_mean'] = round(float(np.mean([p['ms'] for p in ph])), 1) if ph else None
        det['retry_used_photos'] = int(sum(bool(p['retry']) for p in ph))
        S['detection'][n] = det
    if labelled:
        lab = [r for r in plates if r.get('readable') in ('yes', 'partly')]
        S['labelled_plates'] = {k: sum(r.get('readable') == k for r in plates) for k in ('yes', 'partly', 'no', 'missing')}
        g2 = dict(groups)
        g2['readable yes only'] = lambda r: r['readable'] == 'yes'
        g2['readable partly only'] = lambda r: r['readable'] == 'partly'
        for n in names:
            rd = {}
            for g, sel in g2.items():
                rr = [r for r in lab if sel(r)]
                if not rr:
                    continue
                rd[g] = {'whole_photo': rate([r['sys'][n]['e2e_right'] for r in rr]),
                         'crop_reader_only': rate([r['sys'][n]['crop_right'] for r in rr])}
                if n != base:
                    rd[g]['paired_whole_photo'] = paired([r['sys'][n]['e2e_right'] for r in rr], [r['sys'][base]['e2e_right'] for r in rr])
                    rd[g]['paired_crop'] = paired([r['sys'][n]['crop_right'] for r in rr], [r['sys'][base]['crop_right'] for r in rr])
            ver = [r for r in lab if r['sys'][n]['status'] == 'verified']
            rd['verified_share_%'] = round(100 * len(ver) / max(1, len(lab)), 1)
            rd['verified_right'] = rate([r['sys'][n]['e2e_right'] for r in ver])
            rd['readings_not_brta_layout'] = int(sum(bool(r['sys'][n]['e2e_text']) and not is_valid_plate(r['sys'][n]['e2e_text']) for r in lab))
            S['reading'][n] = rd
    return S, plates, photos


# ------------------------------------------------------------------------------------------------ walk photos
def log_rows(path):
    if not path:
        return {}
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    col = lambda r, pre: next((v for k, v in r.items() if k and k.lower().startswith(pre)), '')
    return {col(r, 'file').strip(): {'light': col(r, 'light').strip().lower(), 'place': col(r, 'place (').strip() or col(r, 'place').strip(),
                                    'pair': col(r, 'pair').strip()} for r in rows if col(r, 'file').strip()}


def run_walk(a):
    labels = read_labels(a.labels)
    log = log_rows(a.log)
    systems = load_systems([s.strip() for s in a.systems.split(',') if s.strip()], a.device)
    names = [s for s, _, _ in systems]
    files = sorted(f for f in os.listdir(a.photos) if f.lower().endswith(PHOTO) and f in labels)
    nolab = sorted(f for f in os.listdir(a.photos) if f.lower().endswith(PHOTO) and f not in labels)
    files = files[:a.limit or None]
    plates, photos = [], []
    for k, f in enumerate(files, 1):
        img = cv2.imread(os.path.join(a.photos, f))
        if img is None:
            print('cannot read', f)
            continue
        grey = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        gt = [(t, r) for t, r in labels[f] if r in ('yes', 'partly')]
        meta = log.get(f, {})
        rec = [{'plate_id': f'{f}#p{i}', 'photo': f, 'text': t, 'readable': r, 'grey': round(grey, 1), 'dark': grey < DARK,
                'light': meta.get('light', ''), 'place': meta.get('place', ''), 'pair': meta.get('pair', ''), 'sys': {}}
               for i, (t, r) in enumerate(gt, 1)]
        prow = {'photo': f, 'plates': len(gt), 'unreadable_plates': sum(r == 'no' for _, r in labels[f]), 'sys': {}}
        for name, s, night in systems:
            res = s.process(img, night=night, vehicles=False)
            texts = [p['text'] for p in res['plates']]
            pool = [norm(t) for t in texts]
            for r in rec:
                hit = norm(r['text']) in pool
                if hit:
                    pool.remove(norm(r['text']))
                r['sys'][name] = {'right': hit, 'status': next((p['status'] for p in res['plates'] if norm(p['text']) == norm(r['text'])), '')}
            prow['sys'][name] = {'pred': len(texts), 'extra_readings': len(pool), 'texts': texts, 'ms': res['ms']['total']}
        plates += rec
        photos.append(prow)
        if k % 25 == 0 or k == len(files):
            print(f'  {k}/{len(files)} photos', flush=True)
    S = {'kind': 'walk', 'date': time.strftime('%Y-%m-%d %H:%M'), 'photos_folder': os.path.abspath(a.photos),
         'labels': os.path.abspath(a.labels), 'systems': names, 'photos': len(photos), 'photos_not_labelled': len(nolab),
         'plates_scored': len(plates), 'reading': {}}
    base = names[0]
    groups = {'all': lambda r: True, 'dark (grey < 60)': lambda r: r['dark'], 'lit (grey >= 60)': lambda r: not r['dark'],
              'readable yes only': lambda r: r['readable'] == 'yes'}
    for lv in sorted({r['light'] for r in plates if r['light']}):
        groups['light: ' + lv] = (lambda v: lambda r: r['light'] == v)(lv)
    for pl in sorted({r['place'] for r in plates if r['place']}):
        groups['place: ' + pl] = (lambda v: lambda r: r['place'] == v)(pl)
    for n in names:
        rd = {}
        for g, sel in groups.items():
            rr = [r for r in plates if sel(r)]
            if rr:
                rd[g] = {'read_right': rate([r['sys'][n]['right'] for r in rr])}
                if n != base:
                    rd[g]['paired'] = paired([r['sys'][n]['right'] for r in rr], [r['sys'][base]['right'] for r in rr])
        rd['extra_readings'] = int(sum(p['sys'][n]['extra_readings'] for p in photos))
        rd['photos_with_a_plate_where_nothing_was_read'] = int(sum(p['plates'] > 0 and p['sys'][n]['pred'] == 0 for p in photos))
        rd['ms_per_photo_mean'] = round(float(np.mean([p['sys'][n]['ms'] for p in photos])), 1) if photos else None
        # light off vs on: two photos of one vehicle share a pair id; the same typed plate must be in both
        pairs = {}
        for r in plates:
            if r['pair']:
                pairs.setdefault(r['pair'], []).append(r)
        on, off = [], []
        for pid, rr in pairs.items():
            lit = [r for r in rr if 'phone light on' in r['light']]
            dim = [r for r in rr if 'phone light on' not in r['light']]
            for r in lit:
                twin = next((x for x in dim if norm(x['text']) == norm(r['text'])), None)
                if twin:
                    on.append(r['sys'][n]['right'])
                    off.append(twin['sys'][n]['right'])
        if on:
            rd['light_pairs'] = {'pairs': len(on), 'light_on': rate(on), 'light_off': rate(off), 'paired_on_vs_off': paired(on, off)}
        S['reading'][n] = rd
    return S, plates, photos


# ------------------------------------------------------------------------------------------------ mAP of one detector
def run_map(a):
    from ultralytics import YOLO
    root = nlpd_root(a.root)
    ydir = os.path.join(CACHE, 'yolo')
    out = {'kind': 'map', 'date': time.strftime('%Y-%m-%d %H:%M'), 'weights': os.path.abspath(a.weights), 'imgsz': a.imgsz, 'splits': {}}
    for sp in [s.strip() for s in a.splits.split(',') if s.strip()]:
        for kind, src in (('images', os.path.join(root, 'images', sp)), ('labels', os.path.join(root, 'labels', 'yolo26-detection', sp))):
            dst = os.path.join(ydir, kind, sp)
            os.makedirs(dst, exist_ok=True)
            for f in os.listdir(src):
                if not os.path.exists(os.path.join(dst, f)):
                    try:
                        os.link(os.path.join(src, f), os.path.join(dst, f))
                    except OSError:
                        import shutil
                        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
        yml = os.path.join(ydir, f'nlpd_{sp}.yaml')
        with open(yml, 'w', encoding='utf-8') as f:
            f.write(f"path: {ydir.replace(os.sep, '/')}\ntrain: images/{sp}\nval: images/{sp}\nnames:\n  0: plate\n")
        m = YOLO(a.weights).val(data=yml, imgsz=a.imgsz, batch=16, plots=False, verbose=False, device=a.device or None, workers=0)
        out['splits'][sp] = {'mAP50': round(100 * float(m.box.map50), 2), 'mAP50_95': round(100 * float(m.box.map), 2),
                             'P': round(100 * float(m.box.mp), 2), 'R': round(100 * float(m.box.mr), 2),
                             'images': len(os.listdir(os.path.join(ydir, 'images', sp)))}
        print(f'[map] {sp}:', json.dumps(out['splits'][sp]), flush=True)
    return out


# ------------------------------------------------------------------------------------------------ reports
def pct(x):
    if not x or x.get('pct') is None:
        return '–'
    ci = x.get('ci95')
    return f"{x['pct']:.1f} % ({x['k']}/{x['n']})" + (f" [{ci[0]}–{ci[1]}]" if ci else '')


def pair_txt(p):
    return f"+{p['only_this_right']} / −{p['only_baseline_right']}, p = {p['p_mcnemar']}" if p else ''


def write_md(S, path):
    L = [f"# Night test ({S['kind']}) — {S['date']}", '']
    if S['kind'] == 'nlpd':
        L += [f"NightLPD-BD splits **{S['splits']}**: {S['photos']} photos, {S['plates']} plates "
              f"({S['photos_without_plate']} photos without a plate). Found = IoU ≥ {S['found_iou']} with the authors' box; "
              f"reading uses the system box with IoU ≥ {S['match_iou']}. First system = baseline of the paired tests "
              f"(+ plates only this system gets right / − only the baseline, exact McNemar p).", '',
              '## Plates found', '', '| System | Group | Found (IoU ≥ 0.5) [95 % CI] | Found (IoU ≥ 0.3) | vs baseline |', '|---|---|---|---|---|']
        for n, det in S['detection'].items():
            for g, d in det.items():
                if isinstance(d, dict) and 'found_iou50' in d:
                    L.append(f"| {n} | {g} | {pct(d['found_iou50'])} | {pct(d['found_iou30'])} | {pair_txt(d.get('paired_found_iou50'))} |")
        L += ['', '| System | Extra boxes (all photos) | Extra boxes on plate-free photos | Photos with plates, nothing found | Retry used | ms per photo |', '|---|---|---|---|---|---|']
        for n, det in S['detection'].items():
            L.append(f"| {n} | {det['extra_boxes']} | {det['extra_boxes_on_plate_free_photos']} | "
                     f"{det['photos_with_plates_where_nothing_found']} | {det['retry_used_photos']} | {det['ms_per_photo_mean']} |")
        L += ['', NLPD_NOTE]
        if S['reading']:
            lp = S['labelled_plates']
            L += ['', '## Plates read fully right', '',
                  f"Typed plates: {lp['yes']} Yes + {lp['partly']} Partly are scored; {lp['no']} unreadable to a person and "
                  f"{lp['missing']} without a label are not.", '',
                  '| System | Group | Whole photo [95 % CI] | vs baseline | Crop, reader only | vs baseline |', '|---|---|---|---|---|---|']
            for n, rd in S['reading'].items():
                for g, d in rd.items():
                    if isinstance(d, dict) and 'whole_photo' in d:
                        L.append(f"| {n} | {g} | {pct(d['whole_photo'])} | {pair_txt(d.get('paired_whole_photo'))} | "
                                 f"{pct(d['crop_reader_only'])} | {pair_txt(d.get('paired_crop'))} |")
            L += ['', '| System | Verified share | Verified plates right | Readings not in BRTA layout |', '|---|---|---|---|']
            for n, rd in S['reading'].items():
                L.append(f"| {n} | {rd['verified_share_%']} % | {pct(rd['verified_right'])} | {rd['readings_not_brta_layout']} |")
    elif S['kind'] == 'walk':
        L += [f"{S['photos']} labelled photos ({S['photos_not_labelled']} photos in the folder have no label), "
              f"{S['plates_scored']} typed plates (Yes + Partly). A plate is right when the system reads exactly its text "
              "somewhere in that photo.", '',
              '| System | Group | Read right [95 % CI] | vs baseline |', '|---|---|---|---|']
        for n, rd in S['reading'].items():
            for g, d in rd.items():
                if isinstance(d, dict) and 'read_right' in d:
                    L.append(f"| {n} | {g} | {pct(d['read_right'])} | {pair_txt(d.get('paired'))} |")
        L += ['', '| System | Extra readings | Photos with a plate, nothing read | ms per photo | Light on vs off (same vehicle) |', '|---|---|---|---|---|']
        for n, rd in S['reading'].items():
            lp = rd.get('light_pairs')
            lt = f"on {pct(lp['light_on'])} vs off {pct(lp['light_off'])} ({pair_txt(lp['paired_on_vs_off'])})" if lp else '–'
            L.append(f"| {n} | {rd['extra_readings']} | {rd['photos_with_a_plate_where_nothing_was_read']} | {rd['ms_per_photo_mean']} | {lt} |")
    open(path, 'w', encoding='utf-8').write('\n'.join(L) + '\n')


def write_plate_csv(S, plates, path):
    names = S['systems']
    labelled = S['kind'] == 'walk' or bool(S.get('reading'))
    head = ['plate_id', 'photo', 'split', 'grey', 'box_w', 'readable', 'text'] if labelled else ['plate_id', 'photo', 'split', 'grey', 'box_w']
    cols = []
    for n in names:
        if S['kind'] == 'nlpd':
            cols += [f'{n}|iou', f'{n}|found']
            if labelled:
                cols += [f'{n}|whole_photo_text', f'{n}|whole_photo_right', f'{n}|crop_text', f'{n}|crop_right']
        else:
            cols += [f'{n}|right']
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(head + cols)
        for r in plates:
            row = [r.get(k, '') for k in head]
            for n in names:
                d = r['sys'][n]
                if S['kind'] == 'nlpd':
                    row += [d['iou'], int(d['found'])]
                    if labelled:
                        row += [d['e2e_text'], int(d['e2e_right']), d['crop_text'], int(d['crop_right'])]
                else:
                    row += [int(d['right'])]
            w.writerow(row)


def write_photo_csv(S, photos, path):
    """one row per photo (no plate text): plates, system boxes, extra boxes, time."""
    names = S['systems']
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['photo', 'split', 'grey', 'plates'] + [f'{n}|{k}' for n in names for k in ('boxes', 'extra', 'ms', 'retry')])
        for p in photos:
            row = [p['photo'], p.get('split', ''), p.get('grey', ''), p['plates']]
            for n in names:
                d = p['sys'][n]
                row += [json.dumps(d.get('boxes', [])), d.get('extra', d.get('extra_readings', '')), d['ms'], d.get('retry') or '']
            w.writerow(row)


def write_errors_html(S, plates, photos, path, root=None, photo_dir=None):
    names = S['systems']
    rows = []
    for r in plates:
        if S['kind'] == 'nlpd':
            if r.get('readable') not in ('yes', 'partly') or all(r['sys'][n]['e2e_right'] and r['sys'][n]['crop_right'] for n in names):
                continue
            img = cv2.imread(os.path.join(root, 'images', r['split'], r['photo']))
            x1, y1, x2, y2 = r['box']
            pic = img[max(0, y1 - 8):y2 + 8, max(0, x1 - 8):x2 + 8]
            cells = ''.join(f"<td class='{'ok' if r['sys'][n]['e2e_right'] else 'bad'}'>{html.escape(r['sys'][n]['e2e_text'] or '(none)')}</td>"
                            f"<td class='{'ok' if r['sys'][n]['crop_right'] else 'bad'}'>{html.escape(r['sys'][n]['crop_text'] or '')}</td>" for n in names)
        else:
            if all(r['sys'][n]['right'] for n in names):
                continue
            pic = cv2.imread(os.path.join(photo_dir, r['photo']))
            pr = {p['photo']: p for p in photos}[r['photo']]
            cells = ''.join(f"<td class='{'ok' if r['sys'][n]['right'] else 'bad'}'>{html.escape(' | '.join(pr['sys'][n]['texts']) or '(none)')}</td>" for n in names)
        rows.append(f"<tr><td><img src='data:image/jpeg;base64,{thumb_b64(pic, 300 if S['kind'] == 'nlpd' else 420)}'></td>"
                    f"<td class='gt'>{html.escape(r['text'])}<br><small>{r['plate_id']} · {r['readable']} · grey {r['grey']}</small></td>{cells}</tr>")
    if S['kind'] == 'nlpd':
        head = ''.join(f'<th>{html.escape(n)}<br>whole photo</th><th>{html.escape(n)}<br>crop</th>' for n in names)
    else:
        head = ''.join(f'<th>{html.escape(n)}<br>plates read in the photo</th>' for n in names)
    doc = (f"<!doctype html><meta charset='utf-8'><title>Night test errors</title><style>body{{font-family:'Segoe UI','Nirmala UI',sans-serif;margin:16px}}"
           f"table{{border-collapse:collapse}}td,th{{border:1px solid #ccd;padding:4px 6px;vertical-align:middle;font-size:15px}}"
           f".ok{{background:#e8f5e9}}.bad{{background:#fdecea}}.gt{{font-size:17px}}small{{color:#667;font-size:11px}}img{{display:block}}</style>"
           f"<h2>Plates that at least one system got wrong ({len(rows)})</h2><p>{html.escape(S['kind'])} · {S['date']} · green = right, red = wrong</p>"
           f"<table><tr><th>plate</th><th>typed text</th>{head}</tr>{''.join(rows)}</table>")
    open(path, 'w', encoding='utf-8').write(doc)


# ------------------------------------------------------------------------------------------------ crops (5 Dec 2026)
COLLECTOR = 'D:/498R/Google YT Video/Night dataset collector'


def run_crops(a):
    """Night YouTube plate crops (T1 of the V5 proof): readers only, on crops cut by the Kaggle run's detector."""
    import glob as _glob
    from collections import defaultdict
    ts = a.crops or os.path.join(COLLECTOR, 'training_set_v1')
    rows = list(csv.DictReader(open(os.path.join(ts, 'ocr', a.split + '.csv'), encoding='utf-8-sig')))
    man = {r['file']: r for r in csv.DictReader(open(os.path.join(ts, 'manifest.csv'), encoding='utf-8'))}
    notes = {}
    for f in _glob.glob(os.path.join(COLLECTOR, 'checks', '*__claude_checks.json')):
        j = json.load(open(f, encoding='utf-8'))
        notes[j['video_id']] = j['notes']
    cap = set()
    cap_csv = os.path.join(COLLECTOR, 'training_set_v1_cap4', 'ocr', a.split + '.csv')
    if os.path.exists(cap_csv):
        cap = {r['file'] for r in csv.DictReader(open(cap_csv, encoding='utf-8-sig'))}
    team = None
    if a.labels:                                    # final file of merge_labels.py: item_id = crop file name
        team = {}
        for r in csv.DictReader(open(a.labels, encoding='utf-8-sig')):
            team[r['item_id']] = (r.get('text', '').strip(), r.get('readable', ''))
    systems = load_systems([s.strip() for s in a.systems.split(',') if s.strip()], a.device)
    names = [s for s, _, _ in systems]
    recs = []
    for r in rows[:a.limit or None]:
        m = man[r['file']]
        n = notes.get(m['video_id'], {}).get(m['plate_id'], {})
        label, readable = r['text'], 'claude'
        if team is not None:
            t = team.get(r['file'])
            label, readable = (t if t else ('', 'missing'))
            if readable != 'yes':           # T1 holds clear crops: a crop the team is not sure of is not scored
                label = ''
        recs.append({'file': r['file'], 'video_id': m['video_id'], 'plate_id': m['plate_id'], 'width': int(m['plate_w_px']),
                     'label': vocab.N(label) if label else '', 'readable': readable, 'claude_label': r['text'],
                     'propagated': 'propagation sheet' in n.get('note', ''), 'in_cap4': r['file'] in cap, 'sys': {}})
    imgs = [cv2.imdecode(np.fromfile(os.path.join(ts, 'ocr', 'images', a.split, x['file']), np.uint8), 1) for x in recs]
    for name, s, night in systems:
        t0 = time.time()
        cc = []
        for c in imgs:
            if s.up_h and c.shape[0] < s.up_h:
                c = s.sr(c)[0] if s.sr else cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            cc.append(c)
        out = []
        for k in range(0, len(cc), 32):
            out += s.read_crops(cc[k:k + 32], night=night)
        ms = (time.time() - t0) * 1000 / max(1, len(cc))
        for x, o in zip(recs, out):
            x['sys'][name] = {'text': o['text'], 'status': o.get('status', ''),
                              'right': bool(x['label']) and norm(o['text']) == norm(x['label'])}
        print(f'  {name}: {len(cc)} crops, {ms:.1f} ms/crop', flush=True)
    scored = [x for x in recs if x['label']]
    base = names[0]
    groups = {'all labelled crops': lambda x: True,
              'MAIN: checked on the sheets (not propagated)': lambda x: not x['propagated'],
              'cap4 (max 4 crops per car)': lambda x: x['in_cap4'],
              'small crop (< 100 px wide)': lambda x: x['width'] < SMALL,
              'crop >= 100 px wide': lambda x: x['width'] >= SMALL}
    for v in sorted({x['video_id'] for x in scored}):
        groups[v] = (lambda v_: (lambda x: x['video_id'] == v_))(v)
    S = {'kind': 'crops', 'date': time.strftime('%Y-%m-%d %H:%M'), 'set': ts, 'split': a.split, 'systems': names,
         'labels': os.path.abspath(a.labels) if a.labels else 'Claude eye-check labels of the collector (provisional)',
         'crops': len(recs), 'scored': len(scored), 'reading': {}, 'per_car': {}}
    for g, f in groups.items():
        sel = [x for x in scored if f(x)]
        if not sel:
            continue
        S['reading'][g] = {}
        for nm in names:
            fl = [x['sys'][nm]['right'] for x in sel]
            d = rate(fl)
            if nm != base:
                d['vs_' + base] = paired(fl, [x['sys'][base]['right'] for x in sel])
            S['reading'][g][nm] = d
    cars = defaultdict(list)                      # a car counts as read right when MORE than half its crops are right
    for x in scored:
        if not x['propagated']:
            cars[(x['video_id'], norm(x['label']))].append(x)
    for nm in names:
        fl = [sum(y['sys'][nm]['right'] for y in xs) * 2 > len(xs) for xs in cars.values()]
        d = rate(fl)
        if nm != base:
            d['vs_' + base] = paired(fl, [sum(y['sys'][base]['right'] for y in xs) * 2 > len(xs) for xs in cars.values()])
        S['per_car'][nm] = d
    return S, recs


def write_crops_out(S, recs, out):
    json.dump(S, open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    names = S['systems']
    L = [f"# Night crop reading test ({S['date']})", '',
         f"Set: `{S['set']}` split **{S['split']}**, {S['crops']} crops, {S['scored']} with a label.",
         f"Labels: {S['labels']}.", '',
         'Plate exact = the whole plate text equals the label. 95 % Wilson interval in brackets. McNemar = exact paired '
         f'test against {names[0]} on the same crops.', '',
         '| Crops | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for g, d in S['reading'].items():
        cells = []
        for nm in names:
            x = d[nm]
            c = f"{x['pct']:.2f} % ({x['k']}/{x['n']}) [{x['ci95'][0]}-{x['ci95'][1]}]"
            p = x.get('vs_' + names[0])
            if p:
                c += f"; +{p['only_this_right']}/-{p['only_baseline_right']}, p = {p['p_mcnemar']:.3g}"
            cells.append(c)
        L.append(f'| {g} | ' + ' | '.join(cells) + ' |')
    L += ['', 'Per car (crops checked on the sheets; a car is right when more than half of its crops are read right):', '']
    for nm in names:
        x = S['per_car'][nm]
        p = x.get('vs_' + names[0])
        L.append(f"- {nm}: {x['pct']:.2f} % of {x['n']} cars [{x['ci95'][0]}-{x['ci95'][1]}]" +
                 (f"; +{p['only_this_right']}/-{p['only_baseline_right']}, p = {p['p_mcnemar']:.3g}" if p else ''))
    open(os.path.join(out, 'summary.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    with open(os.path.join(out, 'per_crop.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['file', 'video_id', 'plate_id', 'width', 'propagated', 'in_cap4', 'label', 'readable'] +
                   [c for nm in names for c in (nm + ' text', nm + ' status', nm + ' right')])
        for x in recs:
            w.writerow([x['file'], x['video_id'], x['plate_id'], x['width'], int(x['propagated']), int(x['in_cap4']),
                        x['label'], x['readable']] +
                       [v for nm in names for v in (x['sys'][nm]['text'], x['sys'][nm]['status'], int(x['sys'][nm]['right']))])


def run_frames(a):
    """T3 of the V5 proof: plate FINDING on hand-boxed 4K video frames (images/ + labels/ in YOLO format, one class)."""
    root = a.frames
    imgs = sorted(f for f in os.listdir(os.path.join(root, 'images')) if f.lower().endswith(PHOTO))
    lab_dir = os.path.join(root, 'labels')
    todo = [f for f in imgs if os.path.exists(os.path.join(lab_dir, os.path.splitext(f)[0] + '.txt'))]
    if len(todo) < len(imgs):
        print(f'NOTE: {len(imgs) - len(todo)} of {len(imgs)} frames have no label file yet (not boxed) and are left out')
    if not todo:
        sys.exit('no boxed frames: put the YOLO .txt files in ' + lab_dir)
    systems = load_systems([s.strip() for s in a.systems.split(',') if s.strip()], a.device)
    names = [s for s, _, _ in systems]
    plates, frames = [], []
    for k, f in enumerate(todo[:a.limit or None], 1):
        img = cv2.imdecode(np.fromfile(os.path.join(root, 'images', f), np.uint8), 1)
        h, w = img.shape[:2]
        grey = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        gts = gt_boxes(os.path.join(lab_dir, os.path.splitext(f)[0] + '.txt'), w, h)
        rec = [{'plate_id': f'{os.path.splitext(f)[0]}_p{i}', 'frame': f, 'dark': grey < DARK,
                'box': [round(v) for v in g], 'box_w': round(g[2] - g[0]), 'sys': {}} for i, g in enumerate(gts, 1)]
        fr = {'frame': f, 'grey': round(grey, 1), 'plates': len(gts), 'sys': {}}
        for name, s, night in systems:
            res = s.process(img, night=night, vehicles=False)
            pred = [p['box'] for p in res['plates']]
            m = match(gts, pred)
            fr['sys'][name] = {'pred': len(pred), 'extra': len(pred) - len(m), 'ms': res['ms']['total']}
            for i, r in enumerate(rec):
                j, v = m.get(i, (None, 0.0))
                r['sys'][name] = {'iou': round(v, 3), 'found': v >= FOUND_IOU, 'found_loose': j is not None,
                                  'text': res['plates'][j]['text'] if j is not None else ''}
        plates += rec
        frames.append(fr)
        if k % 25 == 0:
            print(f'  {k}/{len(todo)} frames', flush=True)
    base = names[0]
    groups = {'all plates': lambda r: True, 'dark frames (grey < 60)': lambda r: r['dark'],
              'small plate (< 100 px wide in 4K)': lambda r: r['box_w'] < SMALL,
              'plate >= 100 px wide': lambda r: r['box_w'] >= SMALL}
    S = {'kind': 'frames', 'date': time.strftime('%Y-%m-%d %H:%M'), 'frames_dir': os.path.abspath(root),
         'systems': names, 'frames': len(frames), 'plates': len(plates), 'found_iou': FOUND_IOU, 'detection': {},
         'extra_boxes_per_frame': {nm: round(sum(fr['sys'][nm]['extra'] for fr in frames) / len(frames), 3) for nm in names},
         'ms_per_frame': {nm: round(sum(fr['sys'][nm]['ms'] for fr in frames) / len(frames), 1) for nm in names}}
    for g, fn in groups.items():
        sel = [r for r in plates if fn(r)]
        if not sel:
            continue
        S['detection'][g] = {}
        for nm in names:
            fl = [r['sys'][nm]['found'] for r in sel]
            d = rate(fl)
            if nm != base:
                d['vs_' + base] = paired(fl, [r['sys'][base]['found'] for r in sel])
            S['detection'][g][nm] = d
    return S, plates


def write_frames_out(S, plates, out):
    json.dump(S, open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    names = S['systems']
    L = [f"# Night frame detection test ({S['date']})", '', f"{S['frames']} hand-boxed frames, {S['plates']} plates "
         f"(`{S['frames_dir']}`). Found = the system's box has IoU >= {S['found_iou']} with the hand box. "
         f'McNemar = exact paired test against {names[0]} on the same plates.', '',
         '| Plates found | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for g, d in S['detection'].items():
        cells = []
        for nm in names:
            x = d[nm]
            c = f"{x['pct']:.2f} % ({x['k']}/{x['n']}) [{x['ci95'][0]}-{x['ci95'][1]}]"
            p = x.get('vs_' + names[0])
            if p:
                c += f"; +{p['only_this_right']}/-{p['only_baseline_right']}, p = {p['p_mcnemar']:.3g}"
            cells.append(c)
        L.append(f'| {g} | ' + ' | '.join(cells) + ' |')
    L.append('| boxes that match no hand box, per frame | ' + ' | '.join(str(S['extra_boxes_per_frame'][n]) for n in names) + ' |')
    L.append('| ms per 4K frame | ' + ' | '.join(str(S['ms_per_frame'][n]) for n in names) + ' |')
    open(os.path.join(out, 'summary.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    with open(os.path.join(out, 'per_plate.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['plate_id', 'frame', 'dark', 'box', 'box_w'] + [c for n in names for c in (n + ' iou', n + ' found', n + ' text')])
        for r in plates:
            w.writerow([r['plate_id'], r['frame'], int(r['dark']), ' '.join(map(str, r['box'])), r['box_w']] +
                       [v for n in names for v in (r['sys'][n]['iou'], int(r['sys'][n]['found']), r['sys'][n]['text'])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('kind', choices=['nlpd', 'walk', 'map', 'crops', 'frames'])
    ap.add_argument('--frames', default='D:/498R/V5_Night_Work/2_T3_detection_frames',
                    help='frames: folder with images/ and labels/ (YOLO, one class "plate")')
    ap.add_argument('--crops', help='crops: a training_set folder of the night collector (default training_set_v1)')
    ap.add_argument('--split', default='test', help='crops: test or val')
    ap.add_argument('--systems', default='V3,V3+night')
    ap.add_argument('--splits', default='train,val,test', help='nlpd / map: NightLPD-BD splits (default: all 401 photos)')
    ap.add_argument('--labels', help='final label CSV from merge_labels.py (nlpd: optional; walk: needed)')
    ap.add_argument('--photos', help='walk: folder with the ORIGINAL walk photos')
    ap.add_argument('--log', help='walk: the photo-walk log CSV (light, place, pair id)')
    ap.add_argument('--weights', help='map: detector weights (.pt)')
    ap.add_argument('--imgsz', type=int, default=576)
    ap.add_argument('--root', help='NightLPD-BD folder with images/ and labels/ (default: the zip, extracted to the cache)')
    ap.add_argument('--name', help='results/night_test/<name>/ (default: kind + time)')
    ap.add_argument('--device', default=None, help='cpu or 0 (default: GPU if there is one)')
    ap.add_argument('--limit', type=int, default=0, help='only the first N photos (quick check)')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    out = os.path.join(OUT, a.name or f"{a.kind}_{time.strftime('%Y%m%d_%H%M')}")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    if a.kind == 'frames':
        S, plates = run_frames(a)
        S['minutes'] = round((time.time() - t0) / 60, 1)
        S['command'] = ' '.join(sys.argv)
        write_frames_out(S, plates, out)
        print(open(os.path.join(out, 'summary.md'), encoding='utf-8').read())
        print('saved', out)
        return
    if a.kind == 'crops':
        S, recs = run_crops(a)
        S['minutes'] = round((time.time() - t0) / 60, 1)
        S['command'] = ' '.join(sys.argv)
        write_crops_out(S, recs, out)
        print(open(os.path.join(out, 'summary.md'), encoding='utf-8').read())
        print('saved', out)
        return
    if a.kind == 'map':
        if not a.weights:
            sys.exit('map needs --weights')
        S = run_map(a)
        json.dump(S, open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8'), indent=1)
        print('saved', out)
        return
    if a.kind == 'walk' and not (a.photos and a.labels):
        sys.exit('walk needs --photos and --labels')
    if a.kind == 'nlpd':
        S, plates, photos = run_nlpd(a)
    else:
        S, plates, photos = run_walk(a)
    S['minutes'] = round((time.time() - t0) / 60, 1)
    S['command'] = ' '.join(sys.argv)
    json.dump(S, open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    write_md(S, os.path.join(out, 'summary.md'))
    write_plate_csv(S, plates, os.path.join(out, 'per_plate.csv'))
    if S['kind'] == 'nlpd':
        write_photo_csv(S, photos, os.path.join(out, 'per_photo.csv'))
    if S['kind'] == 'walk' or S.get('reading'):
        write_errors_html(S, plates, photos, os.path.join(out, 'errors.html'),
                          root=nlpd_root(a.root) if S['kind'] == 'nlpd' else None, photo_dir=a.photos)
    print(open(os.path.join(out, 'summary.md'), encoding='utf-8').read())
    print('saved', out)


if __name__ == '__main__':
    main()
