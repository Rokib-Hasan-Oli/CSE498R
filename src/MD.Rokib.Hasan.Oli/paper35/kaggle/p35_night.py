"""Night follow-up to the HVI-CIDNet study (#35): enhancing night photos did not help us read plates, so this
experiment changes the TRAINING data instead. Does a detector / character reader read night plates better when it
sees (a) the real night training photos more often and (b) synthetic night versions of day photos?

  python p35_night.py preview --out night_preview            fake-night examples (photos + crops) as JPEG sheets
  python p35_night.py prep --out yaml_dir [--copies 3]       night packs, training lists / yamls, val night tags
  python p35_night.py train --part det|rec --arm base|real|night [--p 0.4] [--score-max N] -- <det.py / rec.py args>
  python p35_night.py e2e --runs RUNS --out e2e_dir [--max N]   whole-photo test: every detector x reader of a seed
  python p35_night.py analyse --runs RUNS --out night_analysis  tables + paired tests (CPU only)

Arms (one seed = the same start weights, data order and Ultralytics augmentation in every arm):
  base  : the normal recipe and training set
  real  : + the real night training images repeated (`copies` extra copies each)          (readers only)
  night : real night images repeated + synthetic night (NightAug) on a share p of all training images

"Night" uses the dataset's own rule everywhere: mean grey < 60, or a NightLPBD image. Val and test are never
changed: the night test is the real night photos / crops of the test split, nothing synthetic.
"""
import argparse
import csv
import glob
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

DARK = 60                                   # the dataset's night rule: mean grey < 60 (or a NightLPBD image)
IMG = ('.jpg', '.jpeg', '.png')
# Ultralytics sorts a training list by path and keeps its label cache next to the FIRST image's labels. "/tmp/0_..."
# sorts before the downloaded dataset ("/tmp/498r_data/..."), so each arm's cache sits in its own pack folder and two
# arms that train at the same time never write the same cache file.
PACK_ROOT = '/tmp' if os.path.exists('/kaggle') else os.path.join(common.DOWNLOAD_DIR, 'night_packs')
PACK_PREFIX = '0_night_'


# ================================================================================================ synthetic night
def _grey_mean(f):
    return float((0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]).mean())


def _darken(f, target):
    """gamma so the mean grey lands near `target` (0-1), never brightening."""
    m0 = max(_grey_mean(f), 1e-3)
    if m0 <= target:
        return f
    g = min(4.0, max(1.0, math.log(target) / math.log(m0)))
    return np.power(f, g)


def _soft_box_mask(h, w, boxes, grow=0.25):
    m = np.zeros((h, w), np.float32)
    for x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        a = int(max(0, x1 - grow * bw)), int(max(0, y1 - grow * bh))
        b = int(min(w, x2 + grow * bw)), int(min(h, y2 + grow * bh))
        if b[0] > a[0] and b[1] > a[1]:
            m[a[1]:b[1], a[0]:b[0]] = 1.0
    if m.any():
        import cv2
        k = max(3, int(0.03 * max(h, w)) | 1)
        m = cv2.GaussianBlur(m, (k, k), 0)
    return m[..., None]


def _glare(f, cx, cy, r, gain, colour):
    h, w = f.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / max(1.0, r * r)
    return f + gain * np.exp(-d2)[..., None] * np.asarray(colour, np.float32)


CASTS = {'sodium': (0.62, 0.85, 1.0), 'warm': (0.8, 0.92, 1.0), 'cool_led': (1.0, 0.96, 0.8), 'cyan': (0.95, 1.0, 0.75)}


def night(img, mode='photo', boxes=None, rnd=random):
    """img: HxWx3 uint8 BGR -> a synthetic night version (same shape, uint8). mode 'photo' (whole scene; `boxes` =
    plate boxes in pixels, xyxy) or 'crop' (a plate crop). Styles, picked at random:
      dark  : street at night, gamma-darkened; in photos the plate is often left brighter (its own headlight light)
      glare : photos: dark + headlight blooms beside the plate; crops: over-exposed retro-reflective plate (washed out)
      flat  : low-contrast haze under street lights
    then a colour cast (sodium / LED), sensor noise, sometimes motion blur, low resolution, JPEG."""
    import cv2
    h, w = img.shape[:2]
    f = img.astype(np.float32) / 255.0
    style = rnd.choices(['dark', 'glare', 'flat'], weights=[0.5, 0.3, 0.2])[0]
    boxes = [b for b in (boxes if boxes is not None else []) if b[2] - b[0] > 2 and b[3] - b[1] > 2]
    if style == 'dark':
        orig = f.copy()
        if mode == 'photo' and rnd.random() < 0.6:                    # flash / headlight: lit centre, black edges
            if boxes:
                b = rnd.choice(boxes)
                cx, cy = (b[0] + b[2]) / 2 + rnd.uniform(-0.1, 0.1) * w, (b[1] + b[3]) / 2 + rnd.uniform(-0.1, 0.1) * h
            else:
                cx, cy = rnd.uniform(0.25, 0.75) * w, rnd.uniform(0.3, 0.8) * h
            sg = rnd.uniform(0.25, 0.6) * max(h, w)
            yy, xx = np.ogrid[:h, :w]
            floor = rnd.uniform(0.02, 0.2)
            light = floor + (1 - floor) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sg * sg))
            f = _darken(f * light[..., None].astype(np.float32), rnd.uniform(0.12, 0.32))
        else:
            f = _darken(f, rnd.uniform(0.07, 0.28) if mode == 'photo' else rnd.uniform(0.18, 0.42))
        if mode == 'photo' and boxes and rnd.random() < 0.6:          # plate lit by the car's own light
            m = _soft_box_mask(h, w, boxes)
            f = f * (1 - m) + orig * rnd.uniform(0.55, 1.0) * m
    elif style == 'glare':
        if mode == 'photo':
            f = _darken(f, rnd.uniform(0.10, 0.30))
            s = min(h, w)
            spots = []
            for x1, y1, x2, y2 in (boxes[:2] if boxes else []):         # headlights left and right of a plate
                bw = x2 - x1
                for side in (-1, 1):
                    if rnd.random() < 0.7:
                        spots.append(((x1 + x2) / 2 + side * bw * rnd.uniform(0.9, 2.2), (y1 + y2) / 2 + bw * rnd.uniform(-0.4, 0.2), bw * rnd.uniform(0.25, 0.6)))
            for _ in range(rnd.randint(0 if spots else 1, 2)):          # other lights in the scene
                spots.append((rnd.uniform(0, w), rnd.uniform(0, h), s * rnd.uniform(0.03, 0.12)))
            for cx, cy, r in spots:
                f = _glare(f, cx, cy, r, rnd.uniform(0.6, 1.6), (rnd.uniform(0.8, 1.0), rnd.uniform(0.9, 1.0), 1.0))
        else:
            f = f * rnd.uniform(1.2, 1.8) + rnd.uniform(0.0, 0.08)     # over-exposed plate
            k = max(3, int(0.15 * max(h, w)) | 1)
            f = f + rnd.uniform(0.3, 0.8) * cv2.GaussianBlur(np.clip(f - 0.75, 0, None), (k, k), 0)
            if rnd.random() < 0.4:
                f = _glare(f, rnd.uniform(0, w), rnd.uniform(0, h), max(h, w) * rnd.uniform(0.15, 0.4), rnd.uniform(0.4, 1.0), (0.95, 1.0, 1.0))
    else:
        m = f.mean(axis=(0, 1), keepdims=True)
        f = m + (f - m) * rnd.uniform(0.35, 0.7)
        f = _darken(f, rnd.uniform(0.12, 0.35) if mode == 'photo' else rnd.uniform(0.2, 0.45))
    if rnd.random() < 0.75:
        c = np.asarray(CASTS[rnd.choice(list(CASTS))], np.float32)
        f = f * (c + rnd.uniform(-0.05, 0.05))
    f = np.clip(f, 0, 1)
    sig_read, sig_shot = rnd.uniform(0.008, 0.04), rnd.uniform(0.015, 0.06)
    nz = np.random.standard_normal(f.shape).astype(np.float32)
    if rnd.random() < 0.6:                                              # mostly luminance noise
        nz = 0.7 * nz[..., :1] + 0.3 * nz
    f = np.clip(f + nz * (sig_read + sig_shot * np.sqrt(f)), 0, 1)
    out = (f * 255.0 + 0.5).astype(np.uint8)
    if rnd.random() < 0.35:                                             # motion blur (slow shutter at night)
        k = rnd.randint(3, 11 if mode == 'photo' else 7)
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rnd.uniform(-30, 30), 1.0)
        ker = cv2.warpAffine(ker, rot, (k, k))
        out = cv2.filter2D(out, -1, ker / max(ker.sum(), 1e-6))
    if mode == 'crop' and rnd.random() < 0.3:                          # small, soft plate
        s = rnd.uniform(0.35, 0.8)
        small = cv2.resize(out, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rnd.random() < 0.5:
        ok, enc = cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, rnd.randint(25, 65)])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return np.ascontiguousarray(out)


class NightAug:
    """Ultralytics transform (inserted just before Format, so after mosaic / affine / HSV / flips): with
    probability p the training image becomes a synthetic night image. Labels are not changed."""

    def __init__(self, mode='photo', p=0.4):
        self.mode, self.p = mode, p

    def __call__(self, labels):
        if random.random() >= self.p:
            return labels
        img = labels['img']
        boxes = None
        if self.mode == 'photo' and labels.get('instances') is not None and len(labels['instances']):
            import copy
            ins = copy.deepcopy(labels['instances'])
            ins.convert_bbox('xyxy')
            if ins.normalized:
                ins.denormalize(img.shape[1], img.shape[0])
            boxes = ins.bboxes.tolist()
        labels['img'] = night(img, self.mode, boxes)
        return labels


def install_patch(mode, p):
    """Every TRAINING YOLODataset (augment=True) gets NightAug; val / test datasets are untouched. Patched on the
    class, so the dataset rebuilt for the last close_mosaic epochs keeps it."""
    from ultralytics.data import dataset as ds
    orig = ds.YOLODataset.build_transforms
    if getattr(orig, '_night', False):
        return

    def build_transforms(self, hyp):
        t = orig(self, hyp)
        if self.augment:
            t.insert(len(t.transforms) - 1, NightAug(mode, p))
            print(f'[p35_night] NightAug({mode}, p={p}) added to the training transforms', flush=True)
        return t
    build_transforms._night = True
    ds.YOLODataset.build_transforms = build_transforms


# ================================================================================================ data prep
def is_night(path):
    from PIL import Image, ImageStat
    if os.path.basename(path).lower().startswith('nightlpbd'):
        return True
    im = Image.open(path)
    im.draft('L', (160, 160))
    return ImageStat.Stat(im.convert('L')).mean[0] < DARK


def label_of(img_path):
    p = Path(img_path)
    return Path(str(p.parent).replace('images', 'labels', 1)) / (p.stem + '.txt')


def build_arm(part_root, src_yaml, night_files, copies, arm_tag, out):
    """pack folder with `copies` extra copies of each night training image (+ label), a training list (pack + the
    normal train images) and a yaml that keeps the dataset's val / test."""
    pack = os.path.join(PACK_ROOT, PACK_PREFIX + arm_tag)
    shutil.rmtree(pack, ignore_errors=True)
    os.makedirs(os.path.join(pack, 'images'), exist_ok=True)
    os.makedirs(os.path.join(pack, 'labels'), exist_ok=True)
    extra = []
    for f in night_files:
        lab = label_of(f)
        for k in range(1, copies + 1):
            name = f'n{k}_{os.path.basename(f)}'
            dst = os.path.join(pack, 'images', name)
            shutil.copy(f, dst)
            if lab.exists():
                shutil.copy(lab, os.path.join(pack, 'labels', os.path.splitext(name)[0] + '.txt'))
            extra.append(dst.replace('\\', '/'))
    train = sorted(os.path.join(part_root, 'images', 'train', x).replace('\\', '/')
                   for x in os.listdir(os.path.join(part_root, 'images', 'train')) if x.lower().endswith(IMG))
    lst = os.path.join(out, f'{arm_tag}_train.txt')
    open(lst, 'w', encoding='utf-8').write('\n'.join(extra + train) + '\n')
    src = [l for l in open(src_yaml, encoding='utf-8').read().splitlines() if not l.startswith(('path:', '#', 'train:'))]
    yml = os.path.join(out, f'{arm_tag}.yaml')
    open(yml, 'w', encoding='utf-8').write(f'path: {part_root}\ntrain: {lst}\n' + '\n'.join(src) + '\n')
    return yml, len(extra), len(train)


def prep(a):
    root = common.find_dataset()
    os.makedirs(a.out, exist_ok=True)
    info = {'rule': f'mean grey < {DARK} or NightLPBD', 'copies': a.copies}
    det_root, rec_root = os.path.join(root, 'detection'), os.path.join(root, 'recognition')
    for part, proot in (('det', det_root), ('rec', rec_root)):
        d = os.path.join(proot, 'images', 'train')
        files = sorted(os.path.join(d, x) for x in os.listdir(d) if x.lower().endswith(IMG))
        nf = [f for f in files if is_night(f)]
        info[f'{part}_train_images'] = len(files)
        info[f'{part}_night_train_images'] = len(nf)
        info[f'{part}_night_by_source'] = {s: sum(os.path.basename(f).split('_')[0] == s for f in nf)
                                           for s in sorted({os.path.basename(f).split('_')[0] for f in nf})}
        src_yaml = common.data_yaml('detection' if part == 'det' else 'recognition', 'all', a.out)
        for arm in (('night',) if part == 'det' else ('real', 'night')):
            yml, n_extra, n_train = build_arm(proot, src_yaml, nf, a.copies, f'{part}_{arm}', a.out)
            info[f'{part}_{arm}'] = {'yaml': yml, 'extra_copies': n_extra, 'train_list': n_extra + n_train,
                                     'night_share_%': round(100 * len(nf) * (a.copies + 1) / (n_extra + n_train), 2)}
        info[f'{part}_base_night_share_%'] = round(100 * len(nf) / max(1, len(files)), 2)
    tags = {}                                              # night tags of the OCR val / test crops (val: same rule)
    for sp in ('val', 'test'):
        rows = list(csv.DictReader(open(os.path.join(root, 'ocr', f'{sp}.csv'), encoding='utf-8')))
        if sp == 'test' and os.path.exists(os.path.join(root, 'ocr', 'test_conditions.csv')):
            tc = {r['file']: r for r in csv.DictReader(open(os.path.join(root, 'ocr', 'test_conditions.csv'), encoding='utf-8'))}
            tags[sp] = {r['file']: {k: int(tc.get(r['file'], {}).get(k, 0)) for k in ('night', 'blurry', 'clear')} for r in rows}
        else:
            tags[sp] = {r['file']: {'night': int(is_night(os.path.join(root, 'ocr', 'images', sp, r['file'])))} for r in rows}
        info[f'ocr_{sp}_night_crops'] = sum(v['night'] for v in tags[sp].values())
    common.save_json(tags, os.path.join(a.out, 'ocr_night_tags.json'))
    common.save_json(info, os.path.join(a.out, 'night_prep.json'))
    print(json.dumps(info, indent=1, ensure_ascii=False))
    print('NIGHT READY')


def preview(a):
    """JPEG sheets: day photos / crops of the val split next to three synthetic night versions, and real night
    photos / crops of the val split for comparison. For the guide and a visual check of NightAug."""
    import cv2
    root = common.find_dataset()
    os.makedirs(a.out, exist_ok=True)
    rnd = random.Random(a.seed)
    np.random.seed(a.seed)
    vd = os.path.join(root, 'detection', 'images', 'val')
    photos = sorted(x for x in os.listdir(vd) if x.lower().endswith(IMG))
    rnd.shuffle(photos)
    day = [p for p in photos[:200] if not is_night(os.path.join(vd, p))][:5]
    real = [p for p in photos if is_night(os.path.join(vd, p))][:5]
    rows = []
    for p in day:
        im = cv2.imread(os.path.join(vd, p))
        h, w = im.shape[:2]
        lab = label_of(os.path.join(vd, p))
        boxes = []
        if lab.exists():
            for l in lab.read_text().split('\n'):
                v = l.split()
                if len(v) >= 5:
                    cx, cy, bw, bh = map(float, v[1:5])
                    boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        row = [im] + [night(im, 'photo', boxes, rnd) for _ in range(3)]
        rows.append(np.hstack([cv2.resize(x, (320, 240)) for x in row]))
    cv2.imwrite(os.path.join(a.out, 'synthetic_night_photos.jpg'), np.vstack(rows))
    cv2.imwrite(os.path.join(a.out, 'real_night_photos.jpg'),
                np.hstack([cv2.resize(cv2.imread(os.path.join(vd, p)), (256, 192)) for p in real]))
    od = os.path.join(root, 'ocr', 'images', 'val')
    crops = sorted(os.listdir(od))
    rnd.shuffle(crops)
    dayc = [c for c in crops[:200] if not is_night(os.path.join(od, c))][:6]
    realc = [c for c in crops if is_night(os.path.join(od, c))][:6]
    rows = [np.hstack([cv2.resize(x, (200, 110)) for x in [im] + [night(im, 'crop', None, rnd) for _ in range(4)]])
            for im in (cv2.imread(os.path.join(od, c)) for c in dayc)]
    cv2.imwrite(os.path.join(a.out, 'synthetic_night_crops.jpg'), np.vstack(rows))
    cv2.imwrite(os.path.join(a.out, 'real_night_crops.jpg'),
                np.hstack([cv2.resize(cv2.imread(os.path.join(od, c)), (200, 110)) for c in realc]))
    print('preview written to', a.out, '(left column: original; then synthetic night versions)')


# ================================================================================================ scoring
def score_det(run, data, max_images=None, batch=32):
    """one row per test plate: found (conf 0.25, IoU 0.5, one box per plate; det.plate_counts rules) and its
    condition tags -> <run>/per_plate.csv and night_scores.json."""
    import torch
    import yaml
    from ultralytics import YOLO
    import det
    run = Path(run)
    y = yaml.safe_load(open(data, encoding='utf-8'))
    root = Path(y['path'])
    cond = json.loads((root / 'conditions.json').read_text(encoding='utf-8'))
    tags = {k: {Path(l.strip()).name for l in open(root / v['list'], encoding='utf-8') if l.strip()}
            for k, v in cond['real'].items()}
    res = json.loads((run / 'results.json').read_text())
    imgsz = int(res.get('settings', {}).get('imgsz', 640))
    dev = '0' if torch.cuda.is_available() else 'cpu'
    model = YOLO(str(run / 'weights' / 'best.pt'))
    d = root / 'images' / 'test'
    imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG)[:max_images]
    plates, photos = [], []
    for s in range(0, len(imgs), batch):
        for r in model.predict([str(p) for p in imgs[s:s + batch]], imgsz=imgsz, conf=0.25, device=dev, verbose=False):
            h, w = r.orig_shape
            g, _ = det.gt_boxes(label_of(r.path), w, h)
            p = r.boxes.xyxy.cpu().numpy()
            order = np.argsort(-r.boxes.conf.cpu().numpy())
            m = det.iou_matrix(p[order], g)
            used = set()
            for i in range(len(order)):
                j = int(np.argmax(m[i])) if m.shape[1] else -1
                if j >= 0 and m[i, j] >= 0.5:
                    used.add(j)
            name = Path(r.path).name
            for j in range(len(g)):
                plates.append({'file': name, 'plate': j, 'found': int(j in used),
                               **{k: int(name in tags.get(k, ())) for k in ('night', 'clear', 'blurry', 'small_plates')}})
            photos.append({'file': name, 'n_plates': len(g), 'boxes': len(p)})
    with open(run / 'per_plate.csv', 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(plates[0]))
        wr.writeheader()
        wr.writerows(plates)
    summ = {}
    for name, sel in (('all', lambda r: True), ('night', lambda r: r['night']), ('clear', lambda r: r['clear']),
                      ('blurry', lambda r: r['blurry'])):
        rows = [r for r in plates if sel(r)]
        summ[name] = {'plates': len(rows), 'found': sum(r['found'] for r in rows),
                      'found_%': round(100 * sum(r['found'] for r in rows) / max(1, len(rows)), 2)}
    neg = [x for x in photos if x['n_plates'] == 0]
    summ['false_alarm_photos'] = {'photos': len(neg), 'with_a_box': sum(x['boxes'] > 0 for x in neg)}
    (run / 'night_scores.json').write_text(json.dumps(summ, indent=1), encoding='utf-8')
    res.setdefault('night_exp', {})['scores'] = summ
    (run / 'results.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    print('[p35_night] scored', run.name, json.dumps(summ))


def crop(img, box, pad=0.08):
    """plate box + 8 % padding, as BanglaLPR V2 (lpr/pipeline.py)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box[:4]
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    return img[int(max(0, y1 - ph)):int(min(h, y2 + ph)), int(max(0, x1 - pw)):int(min(w, x2 + pw))]


def e2e(a):
    """Whole-photo test on e2e_test (144 BLPD day photos + 60 NightLPBD night photos, one plate text each): for every
    seed, every trained detector x every trained reader of that seed. Detector: top box at conf 0.25 (its own
    training size); reader: plate box + 8 % padding, 320 px, rec.py's decoder. Right = exact plate text."""
    import cv2
    import torch
    from ultralytics import YOLO
    import rec
    import vocab
    root = common.find_dataset()
    rows = list(csv.DictReader(open(os.path.join(root, 'e2e_test', 'e2e_test.csv'), encoding='utf-8')))
    if a.max:                                             # quick test: day and night photos both
        rows = rows[:a.max // 2] + rows[-(a.max - a.max // 2):]
    imgs = [cv2.imread(os.path.join(root, 'e2e_test', 'images', r['file'])) for r in rows]
    dev = '0' if torch.cuda.is_available() else 'cpu'
    runs = {}
    for d in sorted(glob.glob(os.path.join(a.runs, 'night_*_s*'))):
        if os.path.exists(os.path.join(d, 'weights', 'best.pt')):
            _, part, arm, seed = os.path.basename(d).split('_')
            runs[(part, arm, seed[1:])] = d
    os.makedirs(a.out, exist_ok=True)
    out, summary = [], {}
    for seed in sorted({s for _, _, s in runs}):
        dets = {arm: d for (pt, arm, s), d in runs.items() if pt == 'det' and s == seed}
        recs = {arm: d for (pt, arm, s), d in runs.items() if pt == 'rec' and s == seed}
        for darm, dd in sorted(dets.items()):
            res = common.load_json(os.path.join(dd, 'results.json'))
            dm = YOLO(os.path.join(dd, 'weights', 'best.pt'))
            boxes = []
            for im in imgs:
                r = dm.predict(im, imgsz=int(res.get('settings', {}).get('imgsz', 640)), conf=0.25, device=dev, verbose=False)[0]
                b = r.boxes
                boxes.append(b.xyxy.cpu().numpy()[int(np.argmax(b.conf.cpu().numpy()))].tolist() if len(b) else None)
            for rarm, rd in sorted(recs.items()):
                rm = YOLO(os.path.join(rd, 'weights', 'best.pt'))
                names = rm.names
                for r, im, bx in zip(rows, imgs, boxes):
                    pred = ''
                    if bx is not None:
                        c = crop(im, bx)
                        if c.size:
                            q = rm.predict(c, imgsz=320, conf=0.10, device=dev, verbose=False)[0].boxes
                            pred = rec.decode(names, q.xyxy.cpu().numpy(), q.conf.cpu().numpy(), q.cls.cpu().numpy())[0]
                    out.append({'seed': seed, 'det': darm, 'rec': rarm, 'file': r['file'], 'source': r['source'],
                                'night': int(r['source'].startswith('nightlpbd')), 'found': int(bx is not None),
                                'true': r['text'], 'pred': pred, 'ok': int(vocab.norm_text(pred) == vocab.norm_text(r['text']))})
                sel = [o for o in out if o['seed'] == seed and o['det'] == darm and o['rec'] == rarm]
                summary[f's{seed}|{darm}|{rarm}'] = {
                    k: {'photos': len(v), 'right_%': round(100 * sum(o['ok'] for o in v) / max(1, len(v)), 2),
                        'found_%': round(100 * sum(o['found'] for o in v) / max(1, len(v)), 2)}
                    for k, v in (('all', sel), ('night', [o for o in sel if o['night']]), ('day', [o for o in sel if not o['night']]))}
                print('[e2e]', f's{seed} det {darm} + reader {rarm}:', json.dumps(summary[f's{seed}|{darm}|{rarm}']), flush=True)
    if out:
        with open(os.path.join(a.out, 'e2e_preds.csv'), 'w', newline='', encoding='utf-8') as f:
            wr = csv.DictWriter(f, fieldnames=list(out[0]))
            wr.writeheader()
            wr.writerows(out)
    common.save_json(summary, os.path.join(a.out, 'e2e_summary.json'))


# ================================================================================================ analysis
def mcnemar(b, c):
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def pv(p):
    return 'p < 0.0001' if p < 0.0001 else f'p = {p:.4f}' if p < 0.01 else f'p = {p:.2f}'


def paired(a_ok, b_ok, keys):
    """a = treatment, b = reference, on the same items."""
    keys = [k for k in keys if k in a_ok and k in b_ok]
    if not keys:
        return None
    only_a = sum(a_ok[k] and not b_ok[k] for k in keys)
    only_b = sum(b_ok[k] and not a_ok[k] for k in keys)
    pa, pb = 100 * sum(a_ok[k] for k in keys) / len(keys), 100 * sum(b_ok[k] for k in keys) / len(keys)
    return {'n': len(keys), 'ref_%': round(pb, 2), 'arm_%': round(pa, 2), 'diff': round(pa - pb, 2),
            'only_arm_right': only_a, 'only_ref_right': only_b, 'p': mcnemar(only_a, only_b)}


def sign_note(d):
    if not d:
        return ''
    return ('same sign in every seed' if all(x > 0 for x in d) or all(x < 0 for x in d) else
            'no difference in any seed' if not any(d) else 'sign differs between seeds')


def analyse(a):
    runs_dir = a.runs
    work = os.path.dirname(os.path.abspath(runs_dir))
    tags = {}
    tf = os.path.join(work, 'yaml', 'ocr_night_tags.json')
    if os.path.exists(tf):
        tags = common.load_json(tf)
    prep_info = common.load_json(os.path.join(work, 'yaml', 'night_prep.json')) if os.path.exists(os.path.join(work, 'yaml', 'night_prep.json')) else {}
    md = ['# Night experiment: training with more real night images and synthetic night', '']
    if prep_info:
        md += [f"Night rule: {prep_info['rule']}. Training images that are night: detector "
               f"{prep_info['det_night_train_images']} of {prep_info['det_train_images']} "
               f"({prep_info['det_base_night_share_%']} %), reader {prep_info['rec_night_train_images']} of "
               f"{prep_info['rec_train_images']} ({prep_info['rec_base_night_share_%']} %). Arms `real` / `night` add "
               f"{prep_info['copies']} copies of each (night share then detector {prep_info['det_night']['night_share_%']} %, "
               f"reader {prep_info['rec_night']['night_share_%']} %). Night OCR crops: val {prep_info['ocr_val_night_crops']}, "
               f"test {prep_info['ocr_test_night_crops']}.", '']
    out = {'readers': {}, 'detectors': {}, 'pairs': {}, 'e2e': {}}

    # ---------------------------------------------------------------- readers
    R = {}
    for d in sorted(glob.glob(os.path.join(runs_dir, 'night_rec_*_s*'))):
        name = os.path.basename(d)
        if not os.path.exists(os.path.join(d, 'ocr_preds_test.csv')):
            md.append(f'*{name}: not finished, skipped.*')
            continue
        _, _, arm, seed = name.split('_')
        r = common.load_json(os.path.join(d, 'results.json'))
        ok = {}
        for sp in ('val', 'test'):
            import vocab
            rows = list(csv.DictReader(open(os.path.join(d, f'ocr_preds_{sp}.csv'), encoding='utf-8')))
            ok[sp] = {x['file']: vocab.norm_text(x['pred']) == vocab.norm_text(x['true']) for x in rows}
        R[(arm, seed[1:])] = {'name': name, 'r': r, 'ok': ok}
    sub = lambda sp, tag: [f for f, t in tags.get(sp, {}).items() if t.get(tag)]
    pct = lambda ok, keys: round(100 * sum(ok[k] for k in keys if k in ok) / max(1, sum(k in ok for k in keys)), 2)
    if R:
        md += ['## Character readers (YOLOv8n, 320 px): plate crops read exactly right', '',
               '| Run | Epochs | Train min | Val all | Val night | Test all | Test night | Test clear | Test blurry |',
               '|---|---|---|---|---|---|---|---|---|']
        for (arm, seed), x in sorted(R.items()):
            r, ok = x['r'], x['ok']
            row = {'val_all': pct(ok['val'], list(ok['val'])), 'val_night': pct(ok['val'], sub('val', 'night')),
                   'test_all': pct(ok['test'], list(ok['test'])), 'test_night': pct(ok['test'], sub('test', 'night')),
                   'test_clear': pct(ok['test'], sub('test', 'clear')), 'test_blurry': pct(ok['test'], sub('test', 'blurry')),
                   'epochs': f"{r.get('epochs_run')}/{r.get('epochs_planned')}", 'train_min': r.get('train_minutes')}
            out['readers'][x['name']] = row
            early = ' (stopped early)' if r.get('epochs_run') != r.get('epochs_planned') else ''
            md.append(f"| `{x['name']}` | {row['epochs']}{early} | {row['train_min']} | {row['val_all']} | {row['val_night']} | "
                      f"{row['test_all']} | {row['test_night']} | {row['test_clear']} | {row['test_blurry']} |")
        md += ['', '### Arm against `base`, same seed, same crops (exact McNemar test)', '',
               '| Arm | Seed | Subset | Crops | Base % | Arm % | Diff | Only arm right | Only base right | p |',
               '|---|---|---|---|---|---|---|---|---|---|']
        diffs = {}
        for arm in ('real', 'night'):
            for (a2, seed), x in sorted(R.items()):
                if a2 != arm or ('base', seed) not in R:
                    continue
                b = R[('base', seed)]['ok']
                for sp, tag in (('val', 'night'), ('val', None), ('test', 'night'), ('test', 'clear'), ('test', None)):
                    keys = sub(sp, tag) if tag else list(x['ok'][sp])
                    pr = paired(x['ok'][sp], b[sp], keys)
                    if pr:
                        lab = f"{sp} {tag or 'all'}"
                        out['pairs'][f'rec|{arm}|s{seed}|{lab}'] = pr
                        diffs.setdefault((arm, lab), []).append(pr['diff'])
                        md.append(f"| {arm} | {seed} | {lab} | {pr['n']} | {pr['ref_%']} | {pr['arm_%']} | {pr['diff']:+.2f} | "
                                  f"{pr['only_arm_right']} | {pr['only_ref_right']} | {pv(pr['p'])} |")
        md += ['', '### Mean difference over seeds (arm minus base, points)', '', '| Arm | Subset | Mean diff | Seeds | Consistency |', '|---|---|---|---|---|']
        for (arm, lab), d in sorted(diffs.items()):
            md.append(f'| {arm} | {lab} | {sum(d) / len(d):+.2f} | {len(d)} | {sign_note(d)} |')
            out['pairs'][f'rec|{arm}|mean|{lab}'] = round(sum(d) / len(d), 2)
        md.append('')

    # ---------------------------------------------------------------- detectors
    D = {}
    for d in sorted(glob.glob(os.path.join(runs_dir, 'night_det_*_s*'))):
        name = os.path.basename(d)
        if not os.path.exists(os.path.join(d, 'per_plate.csv')):
            md.append(f'*{name}: not finished, skipped.*')
            continue
        _, _, arm, seed = name.split('_')
        r = common.load_json(os.path.join(d, 'results.json'))
        pp = list(csv.DictReader(open(os.path.join(d, 'per_plate.csv'), encoding='utf-8')))
        D[(arm, seed[1:])] = {'name': name, 'r': r, 'pp': {(p['file'], p['plate']): p for p in pp}}
    if D:
        md += ['## Plate detectors (YOLOv8n, 576 px, the V2 detector recipe)', '',
               '| Run | Epochs | Train min | Test mAP50 | Night mAP50 | Clear mAP50 | Plates found | Night plates found | False alarms (plate-free photos) |',
               '|---|---|---|---|---|---|---|---|---|']
        for (arm, seed), x in sorted(D.items()):
            r = x['r']
            bc = r.get('test_by_condition') or {}
            m50 = lambda k: (bc.get(k) or {}).get('mAP50') if isinstance(bc.get(k), dict) else None
            sc = r.get('night_exp', {}).get('scores', {})
            row = {'epochs': f"{r.get('epochs_run')}/{r.get('epochs_planned')}", 'train_min': r.get('train_minutes'),
                   'test_mAP50': r.get('test', {}).get('mAP50'), 'night_mAP50': m50('night'), 'clear_mAP50': m50('clear'),
                   'found_%': sc.get('all', {}).get('found_%'), 'night_found': f"{sc.get('night', {}).get('found')}/{sc.get('night', {}).get('plates')}",
                   'false_alarms': f"{sc.get('false_alarm_photos', {}).get('with_a_box')}/{sc.get('false_alarm_photos', {}).get('photos')}"}
            out['detectors'][x['name']] = row
            early = ' (stopped early)' if r.get('epochs_run') != r.get('epochs_planned') else ''
            md.append(f"| `{x['name']}` | {row['epochs']}{early} | {row['train_min']} | {row['test_mAP50']} | {row['night_mAP50']} | "
                      f"{row['clear_mAP50']} | {row['found_%']} | {row['night_found']} | {row['false_alarms']} |")
        md += ['', '| Arm | Seed | Subset | Plates | Base found % | Arm found % | Diff | Only arm | Only base | p |', '|---|---|---|---|---|---|---|---|---|---|']
        for (arm, seed), x in sorted(D.items()):
            if arm == 'base' or ('base', seed) not in D:
                continue
            b = D[('base', seed)]['pp']
            for tag in ('night', 'clear', None):
                keys = [k for k, p in x['pp'].items() if not tag or p[tag] == '1']
                pr = paired({k: p['found'] == '1' for k, p in x['pp'].items()}, {k: p['found'] == '1' for k, p in b.items()}, keys)
                if pr:
                    out['pairs'][f"det|{arm}|s{seed}|{tag or 'all'}"] = pr
                    md.append(f"| {arm} | {seed} | {tag or 'all'} | {pr['n']} | {pr['ref_%']} | {pr['arm_%']} | {pr['diff']:+.2f} | "
                              f"{pr['only_arm_right']} | {pr['only_ref_right']} | {pv(pr['p'])} |")
        md.append('')

    # ---------------------------------------------------------------- whole photos
    ef = os.path.join(work, 'e2e', 'e2e_preds.csv')
    if os.path.exists(ef):
        E = list(csv.DictReader(open(ef, encoding='utf-8')))
        combos = sorted({(e['seed'], e['det'], e['rec']) for e in E})
        md += ['## Whole photos (e2e_test: 144 BLPD day photos, 60 NightLPBD night photos): detector + reader', '',
               '| Seed | Detector arm | Reader arm | All right % | Night right % | Day right % | Night plate found % |', '|---|---|---|---|---|---|---|']
        okm = {}
        for c in combos:
            sel = [e for e in E if (e['seed'], e['det'], e['rec']) == c]
            okm[c] = {e['file']: e['ok'] == '1' for e in sel}
            f = lambda rows: round(100 * sum(e['ok'] == '1' for e in rows) / max(1, len(rows)), 2)
            n = [e for e in sel if e['night'] == '1']
            dd = [e for e in sel if e['night'] != '1']
            out['e2e'][' | '.join(c)] = {'all': f(sel), 'night': f(n), 'day': f(dd)}
            md.append(f"| {c[0]} | {c[1]} | {c[2]} | {f(sel)} | {f(n)} | {f(dd)} | "
                      f"{round(100 * sum(e['found'] == '1' for e in n) / max(1, len(n)), 2)} |")
        night_files = {e['file'] for e in E if e['night'] == '1'}
        md += ['', 'Paired against base detector + base reader of the same seed:', '',
               '| Seed | Detector + reader | Subset | Photos | Base % | Arm % | Diff | Only arm right | Only base right | p |', '|---|---|---|---|---|---|---|---|---|---|']
        for c in combos:
            ref = (c[0], 'base', 'base')
            if c == ref or ref not in okm:
                continue
            for lab, keys in (('night', [k for k in okm[c] if k in night_files]), ('day', [k for k in okm[c] if k not in night_files])):
                pr = paired(okm[c], okm[ref], keys)
                if pr:
                    out['pairs'][f'e2e|{c[1]}+{c[2]}|s{c[0]}|{lab}'] = pr
                    md.append(f"| {c[0]} | {c[1]} + {c[2]} | {lab} | {pr['n']} | {pr['ref_%']} | {pr['arm_%']} | {pr['diff']:+.2f} | "
                              f"{pr['only_arm_right']} | {pr['only_ref_right']} | {pv(pr['p'])} |")
        md.append('')
    md += ['## How to read it', '',
           '- Decide on **val night** whether an arm helps the readers; test is the report. A gain is real only if it has '
           'the same sign in every seed and the per-seed tests agree; the night sets are small (val 46, test 65 crops, '
           '60 whole photos), so a few points can be noise.',
           '- **Day must not get worse**: check `test clear` / `day` next to the night rows.',
           '- Most night test images are NightLPBD, and NightLPBD photos are also among the night training images that '
           'the `real` / `night` arms repeat. A gain may partly be "more of the same camera and place". Only a new '
           'night video (another place, another phone) shows whether it carries over.',
           '- Nothing synthetic is ever scored. Runs marked "(stopped early)" hit the time cap: repeat them.', '']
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
        p.add_argument('--arm', choices=['base', 'real', 'night'], required=True)
        p.add_argument('--p', type=float, default=0.4, help='share of training images made synthetic night (arm night)')
        p.add_argument('--score-max', type=int, default=None)
        a = p.parse_args(argv[:split])
        args = argv[split + 1:]
        if a.arm == 'night':
            install_patch('photo' if a.part == 'det' else 'crop', a.p)
        sys.argv = [f'{a.part}.py'] + args
        val = lambda k, d=None: args[args.index(k) + 1] if k in args else d
        if a.part == 'det':
            import det
            det.main()
        else:
            import rec
            rec.main()
        run = Path(val('--project')) / val('--name')
        res = json.loads((run / 'results.json').read_text(encoding='utf-8'))
        res['night_exp'] = {**res.get('night_exp', {}), 'part': a.part, 'arm': a.arm, 'seed': int(val('--seed', 42)),
                            'synthetic_p': a.p if a.arm == 'night' else 0.0, 'data': val('--data')}
        (run / 'results.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
        if a.part == 'det':
            score_det(run, val('--data'), a.score_max)
        return
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['preview', 'prep', 'e2e', 'analyse', 'score'])
    p.add_argument('--out', default='night_out')
    p.add_argument('--copies', type=int, default=3)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--runs')
    p.add_argument('--run')
    p.add_argument('--data')
    p.add_argument('--max', type=int, default=None)
    a = p.parse_args()
    {'preview': preview, 'prep': prep, 'e2e': e2e, 'analyse': analyse,
     'score': lambda a: score_det(a.run, a.data, a.max)}[a.cmd](a)


if __name__ == '__main__':
    main()
