"""BanglaLPR V5 night training (step 3 of D:/498R/V5_NIGHT_PLAN.md, written 5 Dec 2026).

Trains the V2 recipes again with more night data and compares the arms on VALIDATION ONLY. No test set (T1-T4 of
the V5 plan) is scored here: det.py / rec.py run with --no-test, and the night val sets are the NightLPD-BD val split
and the YouTube val videos (v01, v03, v04). The test sets are run once, in step 5, after V5 is fixed.

  python v5_night.py prep --part det|rec --out yaml_dir [--copies 3] [--allow-no-frames]
  python v5_night.py train --part det|rec --arm ARM --prep yaml_dir/v5_prep_<part>.json [--p 0.4] [--score-max N]
                     -- <det.py / rec.py arguments>
  python v5_night.py analyse --part det|rec --runs RUNS --prep yaml_dir/v5_prep_<part>.json --out file_stem

Arms (one seed = the same start weights, data order and Ultralytics augmentation in every arm):
  base    the V2 recipe and the main training set (All-in-One v1.1)
  night   + 3 extra copies of every real night image of the main training set + synthetic night (NightAug, p 0.4):
          the 35night kit's `night` arm, no new data
  v5      night + the new real night data of the V5 pack (V5_night_data.zip, built and leak-checked 5 Dec 2026):
            detector: NightLPD-BD train photos (280, x4) + the team-boxed 4K YouTube train frames, as full frames and
                      as 640 px slices
            reader:   YouTube train crops (v02, v06; max 4 per car; with character boxes) x4
  v5hard  (reader only) v5 + the YouTube "hard" crops x4

Decision rule, fixed BEFORE any run (also in STEP3_KAGGLE_GUIDE.md):
  an arm passes when, in EVERY seed, it gets more NIGHT VAL items right than `base` of the same seed, and the DAY
  VAL result (mean over seeds) drops by at most 1.0 point. Night val = detector: plates of NightLPD-BD val + plates
  on the night photos of the main val; reader: YouTube val crops + night crops of the main OCR val. Day val = the
  rest of the main val. Of the arms that pass, the one with the largest mean night gain is taken; when a simpler arm
  (night < v5 < v5hard) is within 1.0 point of it, the simpler arm is taken.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
import p35_night as pn

IMG = pn.IMG
PACK_ROOT = os.environ.get('V5_PACK_ROOT') or pn.PACK_ROOT        # /tmp on Kaggle: sorts before the dataset
PREFIX = '0_v5_'
PACK_NAME = 'V5_night_data'
DL_DIR = '/tmp/v5_night' if os.path.exists('/kaggle') else os.path.join(common.DOWNLOAD_DIR, 'v5_night')
ARMS = {'det': ('base', 'night', 'v5'), 'rec': ('base', 'night', 'v5', 'v5hard')}
SIMPLE = {'base': 0, 'night': 1, 'v5': 2, 'v5hard': 3}
SMALL_PX = 100                                   # "small plate": narrower than 100 px in the original photo


# ================================================================================================ the V5 pack
def _drive_id(link):
    link = (link or '').strip()
    m = re.search(r'/d/([\w-]{20,})', link) or re.search(r'[?&]id=([\w-]{20,})', link)
    return m.group(1) if m else (link if re.fullmatch(r'[\w-]{20,}', link) else None)


def _download(file_id):
    import urllib.request
    os.makedirs(DL_DIR, exist_ok=True)
    z = os.path.join(DL_DIR, PACK_NAME + '.zip')
    url = f'https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t'
    print('V5 pack not attached -> downloading it from Google Drive', flush=True)
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64)'})
            with urllib.request.urlopen(req, timeout=120) as r, open(z, 'wb') as f:
                if 'text/html' in r.headers.get('Content-Type', ''):
                    raise OSError('Google Drive sent a web page instead of the zip: is the file shared as '
                                  '"Anyone with the link"?')
                shutil.copyfileobj(r, f, 1 << 22)
            break
        except OSError as e:
            print(f'  download try {attempt + 1} failed: {e}', flush=True)
    else:
        raise FileNotFoundError('could not download the V5 pack: attach it as a Kaggle dataset instead')
    with zipfile.ZipFile(z) as f:
        f.extractall(DL_DIR)
    os.remove(z)


def find_pack(link=None):
    """folder V5_night_data (with MANIFEST.csv): $V5_DATA, an attached Kaggle input, an earlier download, else the
    Google Drive link / file id given in the notebook (V5_DATA_LINK)."""
    env = os.environ.get('V5_DATA')
    if env and os.path.exists(os.path.join(env, 'MANIFEST.csv')):
        return env
    for base in ('/kaggle/input', DL_DIR):
        hits = sorted(glob.glob(os.path.join(base, '**', PACK_NAME, 'MANIFEST.csv'), recursive=True), key=len)
        if hits:
            return os.path.dirname(hits[0])
    fid = _drive_id(link or os.environ.get('V5_DATA_LINK'))
    if fid:
        _download(fid)
        hits = sorted(glob.glob(os.path.join(DL_DIR, '**', PACK_NAME, 'MANIFEST.csv'), recursive=True), key=len)
        if hits:
            return os.path.dirname(hits[0])
    raise FileNotFoundError(f'{PACK_NAME} not found. Attach V5_night_data.zip as a Kaggle dataset (Add Input), or paste '
                            'its Google Drive link into V5_DATA_LINK in the cell above.')


def verify_pack(root):
    """every file of MANIFEST.csv is there with the same md5 (the pack the leak check passed)."""
    rows = list(csv.DictReader(open(os.path.join(root, 'MANIFEST.csv'), encoding='utf-8')))
    bad = []
    for r in rows:
        p = os.path.join(root, r['file'])
        if not os.path.exists(p) or hashlib.md5(open(p, 'rb').read()).hexdigest() != r['md5']:
            bad.append(r['file'])
    if bad:
        raise ValueError(f'{len(bad)} of {len(rows)} files of the V5 pack are missing or changed, e.g. {bad[:5]}: '
                         'rebuild it with build_night_data.py and upload it again')
    by = {}
    for r in rows:
        by[r['source']] = by.get(r['source'], 0) + 1
    return {'files': len(rows), 'by_source': by}


# ================================================================================================ arm lists
def label_of(img):
    img = str(img).replace('\\', '/')
    d, f = img.rsplit('/', 1)
    i = d.rfind('/images')
    return Path(d[:i] + '/labels' + d[i + len('/images'):]) / (os.path.splitext(f)[0] + '.txt')


def images(d):
    return sorted(os.path.join(d, x).replace('\\', '/') for x in os.listdir(d) if x.lower().endswith(IMG)) \
        if os.path.isdir(d) else []


def copy_group(files, times, prefix, pack):
    """`times` copies of every image (+ its label; an image without a label gets an empty one = background)."""
    out = []
    for f in files:
        lab = label_of(f)
        for k in range(times):
            name = f'{prefix}{k}_{os.path.basename(f)}'
            dst = os.path.join(pack, 'images', name)
            shutil.copy(f, dst)
            ldst = os.path.join(pack, 'labels', os.path.splitext(name)[0] + '.txt')
            if lab.exists():
                shutil.copy(lab, ldst)
            else:
                open(ldst, 'w').close()
            out.append(dst.replace('\\', '/'))
    return out


def make_arm(tag, part_root, src_yaml, groups, out):
    """groups: [(name, files, times, prefix)] -> pack folder /tmp/0_v5_<tag>, training list (pack + the normal train
    images), yaml that keeps the main val (and test key, never used here)."""
    pack = os.path.join(PACK_ROOT, PREFIX + tag)
    shutil.rmtree(pack, ignore_errors=True)
    os.makedirs(os.path.join(pack, 'images'), exist_ok=True)
    os.makedirs(os.path.join(pack, 'labels'), exist_ok=True)
    extra, counts = [], {}
    for name, files, times, prefix in groups:
        got = copy_group(files, times, prefix, pack)
        extra += got
        counts[name] = {'images': len(files), 'times': times, 'in_list': len(got)}
    train = images(os.path.join(part_root, 'images', 'train'))
    lst = os.path.join(out, f'{tag}_train.txt')
    open(lst, 'w', encoding='utf-8').write('\n'.join(extra + train) + '\n')
    src = [l for l in open(src_yaml, encoding='utf-8').read().splitlines() if not l.startswith(('path:', '#', 'train:'))]
    yml = os.path.join(out, f'{tag}.yaml')
    open(yml, 'w', encoding='utf-8').write(f'path: {part_root}\ntrain: {lst}\n' + '\n'.join(src) + '\n')
    return {'yaml': yml, 'groups': counts, 'main_train': len(train), 'train_list': len(extra) + len(train)}


def prep(a):
    root = common.find_dataset()
    pack = find_pack(a.link)
    os.makedirs(a.out, exist_ok=True)
    print('V5 pack:', pack, flush=True)
    info = {'part': a.part, 'pack': pack, 'pack_check': verify_pack(pack), 'copies': a.copies,
            'night_rule': f'mean grey < {pn.DARK} or NightLPBD', 'made': time.strftime('%Y-%m-%d %H:%M')}
    print('pack check: every file has its MANIFEST md5 ->', json.dumps(info['pack_check']), flush=True)
    t = 1 + a.copies
    if a.part == 'det':
        proot = os.path.join(root, 'detection')
        src_yaml = common.data_yaml('detection', 'all', a.out)
        train = images(os.path.join(proot, 'images', 'train'))
        nf = [f for f in train if pn.is_night(f)]
        nl = images(os.path.join(pack, 'detector', 'nlpd', 'images', 'train'))
        full = images(os.path.join(pack, 'detector', 'yt_frames', 'full', 'images', 'train'))
        slices = images(os.path.join(pack, 'detector', 'yt_frames', 'slices', 'images', 'train'))
        if not full and not a.allow_no_frames:
            raise SystemExit('The V5 pack has no boxed YouTube train frames (detector/yt_frames): the team has not finished '
                             'job D yet. Finish it and rebuild the pack, or set ALLOW_NO_FRAMES = True to train the v5 '
                             'arm with NightLPD-BD only.')
        info['main_train_photos'], info['main_night_train_photos'] = len(train), len(nf)
        info['arms'] = {'base': {'yaml': src_yaml, 'train_list': len(train)},
                        'night': make_arm('det_night', proot, src_yaml, [('main night photos', nf, a.copies, 'n')], a.out),
                        'v5': make_arm('det_v5', proot, src_yaml, [
                            ('main night photos', nf, a.copies, 'n'), ('NightLPD-BD train', nl, t, 'L'),
                            ('YouTube train frames (full)', full, 1, 'F'), ('YouTube train frames (640 slices)', slices, 1, 'S')],
                            a.out)}
        info['yt_frames'] = len(full)
        ny = os.path.join(a.out, 'nlpd_val.yaml')
        nroot = os.path.join(pack, 'detector', 'nlpd').replace('\\', '/')
        open(ny, 'w', encoding='utf-8').write(f'path: {nroot}\ntrain: images/val\nval: images/val\nnc: 1\nnames:\n  0: "plate"\n')
        vd = os.path.join(proot, 'images', 'val')
        info['val_sets'] = {'main_val': {'yaml': src_yaml, 'dir': vd.replace('\\', '/'),
                                         'night': {os.path.basename(f): int(pn.is_night(f)) for f in images(vd)}},
                            'nlpd_val': {'yaml': ny, 'dir': nroot + '/images/val'}}
        info['main_val_night_photos'] = sum(info['val_sets']['main_val']['night'].values())
    else:
        proot = os.path.join(root, 'recognition')
        src_yaml = common.data_yaml('recognition', 'all', a.out)
        train = images(os.path.join(proot, 'images', 'train'))
        nf = [f for f in train if pn.is_night(f)]
        rec = lambda sp: images(os.path.join(pack, 'reader', 'recognition', 'images', sp))
        yt, hard = rec('train'), rec('train_hard')
        base_groups = [('main night crops', nf, a.copies, 'n')]
        info['main_train_crops'], info['main_night_train_crops'] = len(train), len(nf)
        info['arms'] = {'base': {'yaml': src_yaml, 'train_list': len(train)},
                        'night': make_arm('rec_night', proot, src_yaml, base_groups, a.out),
                        'v5': make_arm('rec_v5', proot, src_yaml, base_groups + [('YouTube train crops', yt, t, 'Y')], a.out),
                        'v5hard': make_arm('rec_v5hard', proot, src_yaml, base_groups + [
                            ('YouTube train crops', yt, t, 'Y'), ('YouTube hard crops', hard, t, 'H')], a.out)}
        od = os.path.join(root, 'ocr', 'images', 'val')
        vrows = list(csv.DictReader(open(os.path.join(root, 'ocr', 'val.csv'), encoding='utf-8')))
        info['val_sets'] = {'main_val': {'night': {r['file']: int(pn.is_night(os.path.join(od, r['file']))) for r in vrows}},
                            'yt_val': {'csv': os.path.join(pack, 'reader', 'ocr', 'val.csv').replace('\\', '/'),
                                       'dir': os.path.join(pack, 'reader', 'ocr', 'images', 'val').replace('\\', '/')}}
        info['main_val_night_crops'] = sum(info['val_sets']['main_val']['night'].values())
        info['yt_val_crops'] = len(list(csv.DictReader(open(info['val_sets']['yt_val']['csv'], encoding='utf-8-sig'))))
    for arm, x in info['arms'].items():
        print(f"arm {arm:7s}: training list {x['train_list']:6d}", json.dumps(x.get('groups', {}), ensure_ascii=False))
    dst = os.path.join(a.out, f'v5_prep_{a.part}.json')
    common.save_json(info, dst)
    print({k: v for k, v in info.items() if k not in ('arms', 'val_sets')})
    print('V5 READY', dst)


# ================================================================================================ val scoring
def score_det_val(run, info, max_images=None):
    """per plate (found at conf 0.25, IoU >= 0.5) and per photo (boxes that match no plate) on the main val and on
    NightLPD-BD val; mAP50 of NightLPD-BD val. One photo at a time (stride-32 rect letterbox, as the app runs; a mixed
    batch would be squared) and each true plate takes its best unused box: the rule of BanglaLPR_System
    eval/detector_combo.py, so p18_v8n_576 gives V2's val numbers (checked 5 Dec 2026: 96.35 % main val, NightLPD-BD
    val mAP50 0.8796)."""
    import torch
    from ultralytics import YOLO
    import det
    run = Path(run)
    res = json.loads((run / 'results.json').read_text(encoding='utf-8'))
    imgsz = int(res.get('settings', {}).get('imgsz', 576))
    dev = '0' if torch.cuda.is_available() else 'cpu'
    model = YOLO(str(run / 'weights' / 'best.pt'))
    plates, photos = [], []
    for vs in ('main_val', 'nlpd_val'):
        v = info['val_sets'][vs]
        for f in images(v['dir'])[:max_images]:
            r = model.predict(f, imgsz=imgsz, conf=0.25, device=dev, verbose=False)[0]
            h, w = r.orig_shape
            g, _ = det.gt_boxes(label_of(r.path), w, h)
            p = r.boxes.xyxy.cpu().numpy()
            m = det.iou_matrix(g, p)                      # true plates x boxes
            used, found = set(), set()
            for j in range(len(g)):
                best = max(((m[j, i], i) for i in range(len(p)) if i not in used), default=(0, None))
                if best[0] >= 0.5:
                    used.add(best[1])
                    found.add(j)
            name = os.path.basename(f)
            night = 1 if vs == 'nlpd_val' else int(v['night'].get(name, 0))
            for j in range(len(g)):
                plates.append({'set': vs, 'file': name, 'plate': j, 'night': night,
                               'width_px': round(float(g[j][2] - g[j][0]), 1),
                               'small': int(g[j][2] - g[j][0] < SMALL_PX), 'found': int(j in found)})
            photos.append({'set': vs, 'file': name, 'night': night, 'plates': len(g), 'boxes': len(p),
                           'false_boxes': len(p) - len(used)})
    for fn, rows in (('per_plate_val.csv', plates), ('per_photo_val.csv', photos)):
        with open(run / fn, 'w', newline='', encoding='utf-8') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    summ = det_summary(plates, photos)
    summ['main_val_mAP50'] = res.get('val', {}).get('mAP50')
    summ['nlpd_val_mAP50'] = det.val_metrics(model, info['val_sets']['nlpd_val']['yaml'], 'val', imgsz, dev,
                                             run / 'eval_nlpd').get('mAP50')
    (run / 'v5_val_scores.json').write_text(json.dumps(summ, indent=1), encoding='utf-8')
    res.setdefault('v5_exp', {})['val_scores'] = summ
    (run / 'results.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    print('[v5] val', run.name, json.dumps(summ))


def det_summary(plates, photos):
    def rate(rows):
        return {'plates': len(rows), 'found': sum(r['found'] for r in rows),
                'found_%': round(100 * sum(r['found'] for r in rows) / max(1, len(rows)), 2)}
    def fb(rows):
        return {'photos': len(rows), 'false_boxes_per_photo': round(sum(r['false_boxes'] for r in rows) / max(1, len(rows)), 3)}
    night = [p for p in plates if p['night']]
    return {'night_val': rate(night), 'day_val': rate([p for p in plates if not p['night']]),
            'nlpd_val': rate([p for p in plates if p['set'] == 'nlpd_val']),
            'nlpd_val_small': rate([p for p in plates if p['set'] == 'nlpd_val' and p['small']]),
            'main_val_night': rate([p for p in plates if p['set'] == 'main_val' and p['night']]),
            'night_val_small': rate([p for p in night if p['small']]),
            'false_nlpd_val': fb([p for p in photos if p['set'] == 'nlpd_val']),
            'false_main_val_night': fb([p for p in photos if p['set'] == 'main_val' and p['night']]),
            'false_main_val_day': fb([p for p in photos if p['set'] == 'main_val' and not p['night']])}


def score_rec_val(run, info, max_n=None):
    """YouTube val crops read like rec.py reads the OCR crops (320 px, conf 0.10, decode at 0.25) -> ocr_preds_ytval.csv;
    the main OCR val was already read by rec.py (ocr_preds_val.csv)."""
    import torch
    from ultralytics import YOLO
    import metrics
    import rec
    import vocab
    run = Path(run)
    res = json.loads((run / 'results.json').read_text(encoding='utf-8'))
    imgsz = int(res.get('settings', {}).get('imgsz', 320))
    dev = '0' if torch.cuda.is_available() else 'cpu'
    yv = info['val_sets']['yt_val']
    rows = list(csv.DictReader(open(yv['csv'], encoding='utf-8-sig')))[:max_n]
    model = YOLO(str(run / 'weights' / 'best.pt'))
    out = []
    paths = [os.path.join(yv['dir'], r['file']) for r in rows]
    for s in range(0, len(paths), 64):
        for r, x in zip(rows[s:s + 64], model.predict(paths[s:s + 64], imgsz=imgsz, conf=0.10, device=dev, verbose=False)):
            b = x.boxes
            text, xs, ok, mc = rec.decode(model.names, b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy())
            out.append({'file': r['file'], 'true': r['text'], 'pred': text, 'valid': ok, 'conf': round(mc, 4),
                        'ok': int(vocab.norm_text(text) == vocab.norm_text(r['text']))})
    with open(run / 'ocr_preds_ytval.csv', 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    mv = list(csv.DictReader(open(run / 'ocr_preds_val.csv', encoding='utf-8')))
    tag = info['val_sets']['main_val']['night']
    mn = [(r['pred'], r['true']) for r in mv if tag.get(r['file'])]
    md = [(r['pred'], r['true']) for r in mv if not tag.get(r['file'])]
    yt = [(r['pred'], r['true']) for r in out]
    summ = {'night_val': metrics.score_rows(yt + mn), 'day_val': metrics.score_rows(md),
            'yt_val': metrics.score_rows(yt), 'main_val_night': metrics.score_rows(mn),
            'main_val_all': metrics.score_rows([(r['pred'], r['true']) for r in mv])}
    (run / 'v5_val_scores.json').write_text(json.dumps(summ, indent=1), encoding='utf-8')
    res.setdefault('v5_exp', {})['val_scores'] = summ
    (run / 'results.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    print('[v5] val', run.name, json.dumps(summ))


# ================================================================================================ analysis
def items(run, part, info):
    """{key: right?} for the night val items and the day val items of one run."""
    night, day = {}, {}
    if part == 'det':
        for p in csv.DictReader(open(os.path.join(run, 'per_plate_val.csv'), encoding='utf-8')):
            (night if p['night'] == '1' else day)[(p['set'], p['file'], p['plate'])] = p['found'] == '1'
    else:
        import vocab
        tag = info['val_sets']['main_val']['night']
        for r in csv.DictReader(open(os.path.join(run, 'ocr_preds_val.csv'), encoding='utf-8')):
            ok = vocab.norm_text(r['pred']) == vocab.norm_text(r['true'])
            (night if tag.get(r['file']) else day)[('main_val', r['file'])] = ok
        for r in csv.DictReader(open(os.path.join(run, 'ocr_preds_ytval.csv'), encoding='utf-8')):
            night[('yt_val', r['file'])] = r['ok'] == '1'
    return night, day


def analyse(a):
    info = common.load_json(a.prep)
    part = a.part
    R = {}
    for d in sorted(glob.glob(os.path.join(a.runs, f'v5_{part}_*_s*'))):
        name = os.path.basename(d)
        if not os.path.exists(os.path.join(d, 'v5_val_scores.json')):
            print(f'{name}: not finished (no v5_val_scores.json), left out')
            continue
        _, _, arm, seed = name.split('_')
        R[(arm, int(seed[1:]))] = {'name': name, 'r': common.load_json(os.path.join(d, 'results.json')),
                                   's': common.load_json(os.path.join(d, 'v5_val_scores.json')), 'it': items(d, part, info)}
    what = 'plates found' if part == 'det' else 'plate crops read exactly right'
    md = [f"# V5 night training, {'detector' if part == 'det' else 'character reader'}: arms compared on VALIDATION only",
          '', f"Made {time.strftime('%Y-%m-%d %H:%M')}. No test set was scored (det.py / rec.py --no-test); the test sets "
          'are run once in step 5 of the V5 plan.', '']
    md += ['Training lists:', '']
    for arm, x in info['arms'].items():
        g = '; '.join(f"{k} {v['images']} x {v['times']}" for k, v in x.get('groups', {}).items())
        md.append(f"- `{arm}`: {x['train_list']} images" + (f' (main train + {g})' if g else ' (main train)'))
    md.append('')
    if not R:
        md.append('**No finished run.**')
    seeds = sorted({s for _, s in R})
    if part == 'det' and R:
        md += [f'## Every run ({what}, conf 0.25, IoU 0.5)', '',
               '| Run | Epochs | Train min | Night val | NightLPD-BD val | small plates (night val) | Main val night | Day val | '
               'NightLPD-BD mAP50 | Main val mAP50 | False boxes / photo (NLPD val, main night, main day) |',
               '|---|---|---|---|---|---|---|---|---|---|---|']
        for (arm, seed), x in sorted(R.items(), key=lambda k: (SIMPLE[k[0][0]], k[0][1])):
            s, r = x['s'], x['r']
            f = lambda k: f"{s[k]['found_%']} ({s[k]['found']}/{s[k]['plates']})"
            md.append(f"| `{x['name']}` | {r.get('epochs_run')}/{r.get('epochs_planned')} | {r.get('train_minutes')} | "
                      f"{f('night_val')} | {f('nlpd_val')} | {f('night_val_small')} | {f('main_val_night')} | {f('day_val')} | "
                      f"{s.get('nlpd_val_mAP50')} | {s.get('main_val_mAP50')} | {s['false_nlpd_val']['false_boxes_per_photo']}, "
                      f"{s['false_main_val_night']['false_boxes_per_photo']}, {s['false_main_val_day']['false_boxes_per_photo']} |")
    elif R:
        md += [f'## Every run ({what})', '',
               '| Run | Epochs | Train min | Night val | YouTube val | Main val night | Day val | Night val char acc | Day val char acc |',
               '|---|---|---|---|---|---|---|---|---|']
        for (arm, seed), x in sorted(R.items(), key=lambda k: (SIMPLE[k[0][0]], k[0][1])):
            s, r = x['s'], x['r']
            f = lambda k: f"{s[k]['plate_exact_%']} (n {s[k]['plates']})"
            md.append(f"| `{x['name']}` | {r.get('epochs_run')}/{r.get('epochs_planned')} | {r.get('train_minutes')} | "
                      f"{f('night_val')} | {f('yt_val')} | {f('main_val_night')} | {f('day_val')} | "
                      f"{s['night_val']['char_acc_%']} | {s['day_val']['char_acc_%']} |")
    if getattr(a, 'table_only', False):         # 60-epoch re-run (made 6 Dec 2026): base is not in this session
        md += ['', '**Re-run session:** only the table of runs. The arm comparison and the decision are made after the '
               'run, with the `base` runs of 6 Dec 2026 (same seeds, same code), by the rule written before the runs.', '']
        text = '\n'.join(md)
        open(a.out + '.md', 'w', encoding='utf-8').write(text)
        common.save_json({'runs': {x['name']: x['s'] for x in R.values()}, 'table_only': True}, a.out + '.json')
        print(text)
        return
    md += ['', '## Each arm against `base` of the same seed (same items; exact McNemar test)', '',
           '| Arm | Seed | Subset | Items | Base % | Arm % | Diff | Only arm right | Only base right | p |',
           '|---|---|---|---|---|---|---|---|---|---|']
    out = {'runs': {x['name']: x['s'] for x in R.values()}, 'pairs': {}, 'decision': {}}
    diffs = {}
    for ref_arm in ('base', 'night'):
        for (arm, seed), x in sorted(R.items(), key=lambda k: (SIMPLE[k[0][0]], k[0][1])):
            if SIMPLE[arm] <= SIMPLE[ref_arm] or (ref_arm, seed) not in R:
                continue
            ref = R[(ref_arm, seed)]['it']
            for i, sub in ((0, 'night val'), (1, 'day val')):
                pr = pn.paired(x['it'][i], ref[i], list(x['it'][i]))
                if not pr:
                    continue
                out['pairs'][f'{arm}|vs {ref_arm}|s{seed}|{sub}'] = pr
                diffs.setdefault((arm, ref_arm, sub), {})[seed] = pr['diff']
                if ref_arm == 'base':
                    md.append(f"| {arm} | {seed} | {sub} | {pr['n']} | {pr['ref_%']} | {pr['arm_%']} | {pr['diff']:+.2f} | "
                              f"{pr['only_arm_right']} | {pr['only_ref_right']} | {pn.pv(pr['p'])} |")
    md += ['', '## Where a gain comes from: the new real night data (`v5`, `v5hard`) against `night` (same seed)', '',
           '| Arm | Subset | Diff per seed | Mean |', '|---|---|---|---|']
    for (arm, ref_arm, sub), d in sorted(diffs.items(), key=lambda k: (SIMPLE[k[0][0]], k[0][1], k[0][2])):
        if ref_arm == 'night':
            md.append(f"| {arm} | {sub} | {', '.join(f'{v:+.2f}' for _, v in sorted(d.items()))} | {np.mean(list(d.values())):+.2f} |")
    # ------------------------------------------------------------------ the rule fixed before the runs
    md += ['', '## Decision (rule fixed before the runs)', '',
           'An arm passes when it gets more night val items right than `base` in **every** seed, and the day val '
           'result drops by at most 1.0 point (mean over seeds). Of the passing arms the largest mean night gain wins; '
           'a simpler arm within 1.0 point of it is taken instead.', '',
           '| Arm | Night diff per seed | Mean night diff | Mean day diff | Seeds | Passes |', '|---|---|---|---|---|---|']
    passing = {}
    for arm in ARMS[part][1:]:
        dn, dd = diffs.get((arm, 'base', 'night val'), {}), diffs.get((arm, 'base', 'day val'), {})
        if not dn:
            md.append(f'| {arm} | not run | | | 0 | no |')
            continue
        ok = len(dn) == len(seeds) and len(seeds) >= 2 and all(v > 0 for v in dn.values()) and np.mean(list(dd.values())) >= -1.0
        why = '' if ok else (' (fewer than 2 seeds, or a seed missing)' if len(dn) != len(seeds) or len(seeds) < 2 else
                             ' (not better in every seed)' if not all(v > 0 for v in dn.values()) else ' (day drops > 1 pt)')
        out['decision'][arm] = {'night_diff': dn, 'day_diff': dd, 'passes': bool(ok)}
        if ok:
            passing[arm] = float(np.mean(list(dn.values())))
        md.append(f"| {arm} | {', '.join(f'{v:+.2f}' for _, v in sorted(dn.items()))} | {np.mean(list(dn.values())):+.2f} | "
                  f"{np.mean(list(dd.values())):+.2f} | {len(dn)} | {'**yes**' if ok else 'no' + why} |")
    if passing:
        best = max(passing, key=passing.get)
        pick = min((x for x in passing if passing[best] - passing[x] <= 1.0), key=lambda x: SIMPLE[x])
        seed_rank = sorted((s for (a2, s) in R if a2 == pick),
                           key=lambda s: (-R[(pick, s)]['s']['night_val'].get('found_%', R[(pick, s)]['s']['night_val'].get('plate_exact_%', 0)),
                                          -R[(pick, s)]['s']['day_val'].get('found_%', R[(pick, s)]['s']['day_val'].get('plate_exact_%', 0))))
        out['decision']['chosen_arm'] = pick
        out['decision']['seeds_by_night_val'] = seed_rank
        md += ['', f'**Chosen arm: `{pick}`.** Its seeds ranked by night val (then day val): '
               f"{', '.join(f'`v5_{part}_{pick}_s{s}`' for s in seed_rank)}. Step 4 of the V5 plan puts these weights into V5 "
               '(the reader: the best two seeds take the places of p11_chars_v8n and p27_chars_v8n) and tunes the '
               'thresholds on val.']
    else:
        out['decision']['chosen_arm'] = None
        md += ['', '**No arm passes.** V5 keeps the V2 weights for this part; report it as "no gain", as for the V4 '
               'brightening.']
    md += ['', '## How to read it', '',
           '- Every number here is **validation**. The claim "V5 is better than V2 at night" is made only in step 5, on '
           'the test sets, run once.',
           '- The night val sets are small (detector: NightLPD-BD val 63 plates + the main val night plates; reader: '
           f"YouTube val {info.get('yt_val_crops', '?')} crops + {info.get('main_val_night_crops', '?')} main val night crops). "
           'One or two items are about 1 point: trust a gain only when every seed agrees.',
           '- Runs that stopped early (epochs run < planned) hit the time cap: their numbers are not comparable.', '']
    text = '\n'.join(md)
    open(a.out + '.md', 'w', encoding='utf-8').write(text)
    common.save_json(out, a.out + '.json')
    print(text)


# ================================================================================================ main
def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'train':
        argv = sys.argv[2:]
        split = argv.index('--') if '--' in argv else len(argv)
        p = argparse.ArgumentParser()
        p.add_argument('--part', choices=['det', 'rec'], required=True)
        p.add_argument('--arm', choices=['base', 'night', 'v5', 'v5hard'], required=True)
        p.add_argument('--prep', required=True)
        p.add_argument('--p', type=float, default=0.4, help='share of training images made synthetic night (not base)')
        p.add_argument('--score-max', type=int, default=None)
        a = p.parse_args(argv[:split])
        args = argv[split + 1:]
        if '--no-test' not in args:
            args.append('--no-test')                     # never score a test set here
        info = common.load_json(a.prep)
        if a.arm not in info['arms']:
            raise SystemExit(f'arm {a.arm} is not prepared for {a.part}')
        if a.arm != 'base':
            pn.install_patch('photo' if a.part == 'det' else 'crop', a.p)
        sys.argv = [f'{a.part}.py'] + [str(x) for x in args]
        val = lambda k, d=None: args[args.index(k) + 1] if k in args else d
        if a.part == 'det':
            import det
            det.main()
        else:
            import rec
            rec.main()
        run = Path(val('--project')) / val('--name')
        res = json.loads((run / 'results.json').read_text(encoding='utf-8'))
        res['v5_exp'] = {**res.get('v5_exp', {}), 'part': a.part, 'arm': a.arm, 'seed': int(val('--seed', 42)),
                         'synthetic_p': 0.0 if a.arm == 'base' else a.p, 'data': val('--data'),
                         'train_list': info['arms'][a.arm]['train_list'], 'groups': info['arms'][a.arm].get('groups', {})}
        (run / 'results.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
        (score_det_val if a.part == 'det' else score_rec_val)(run, info, a.score_max)
        return
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['prep', 'analyse'])
    p.add_argument('--part', choices=['det', 'rec'], required=True)
    p.add_argument('--out', default='v5_out')
    p.add_argument('--copies', type=int, default=3)
    p.add_argument('--allow-no-frames', action='store_true')
    p.add_argument('--link', default=None, help='Google Drive link or file id of V5_night_data.zip')
    p.add_argument('--runs')
    p.add_argument('--prep')
    p.add_argument('--table-only', action='store_true', help='analyse: only the table of runs (re-run session without base)')
    a = p.parse_args()
    {'prep': prep, 'analyse': analyse}[a.cmd](a)


if __name__ == '__main__':
    main()
