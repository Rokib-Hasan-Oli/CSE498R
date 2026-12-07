"""Build a training-ready night plate dataset from the collector, in the layout of D:\\498R\\dataset (All-in-One v1.1).

  python build_training_set.py [--out training_set_v1]
  python build_training_set.py --out training_set_v1_cap4 --max-per-number 4    (added 5 Dec 2026)
      the same, but at most 4 crops per plate number in each split and quality (clear / hard), so one car seen in
      40 frames does not outweigh the others; the 4 kept are the most different-looking crops of that car

Input (made by collect_night_plates.py): all_plates.csv (clear plates), all_hard_plates.csv (hard plates),
videos/*/not_plates.csv. Output folder:
  ocr/images/{train,train_hard,val,test}/  train.csv  train_hard.csv  val.csv  test.csv   (file,text,tokens,source,label_source)
  recognition/images/{split}/ labels/{split}/ data.yaml (clear) data_with_hard.yaml YOLO token boxes (101 classes of the main dataset), only for
      crops where one V4 character reader (p11/p27/p02, on the crop or a CLAHE copy) decodes exactly the checked label
      with one box per token
  negatives/images/{split}/  negatives.csv   not-a-plate crops (signs, overlays, ...)
  manifest.csv  dataset_info.json
Split = by video (one video's cars never cross splits); SPLIT below must name every collected video.
Hard plates go to train only (folders train_hard, ocr/train_hard.csv, recognition data_with_hard.yaml); never to val or test.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import shutil
import sys
from collections import Counter

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
V4 = 'D:/498R/BanglaLPR_System/V4'
MAIN = 'D:/498R/dataset'
SPLIT = {                                   # decided 5 Dec 2026: most cars in test, the user-checked video in val
    'v01_gulshan_night': 'val',
    'v02_banani_gulshan1_51min': 'train',
    'v03_banani11_gulshan2': 'val',         # added 5 Dec 2026 (Group 2): val had only 26 crops; no number shared
    'v04_gulshan1_hatirjheel': 'val',       # added 5 Dec 2026 (Group 2): 93 clear / 13 numbers; no number shared
    'v05_gulshan1_mirpur12': 'test',
    'v06_driving_dhaka_night': 'train',
    'v07_gulshan_evening': 'test',
    'v08_gulshan_mirpur_dohs': 'test',      # added 5 Dec 2026 (Group 2): 65 clear / 19 numbers; no number shared
    'v09_dhanmondi_walk': 'train',          # added 5 Dec 2026 (Group 2): no readable plate, 632 not-a-plate crops only
}
READERS = [('p11_chars_v8n', 'p11_chars_v8n.pt', 320), ('p27_chars_v8n', 'p27_chars_v8n.pt', 320),
           ('p02_lpnr_v12n', 'p02_lpnr_v12n.pt', 640)]


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def cap_per_number(rows, cap):
    """Keep at most `cap` crops per (split, quality, number): the widest crop first, then each time the crop that looks
    most different from the ones already kept (grey 96x32 thumbnail, mean/std normalised, smallest L2 distance to the
    kept ones is largest). Neighbouring frames of a car waiting at a signal are near copies; this drops those first."""
    groups = {}
    for x in rows:
        groups.setdefault((x['split'], x['quality'], x['text']), []).append(x)
    keep = []
    for xs in groups.values():
        if len(xs) <= cap:
            keep += xs
            continue
        th = []
        for x in xs:
            g = cv2.cvtColor(cv2.imdecode(np.fromfile(x['src'], np.uint8), 1), cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (96, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            th.append((g - g.mean()) / (g.std() + 1e-6))
        th = np.stack(th)
        chosen = [max(range(len(xs)), key=lambda i: int(xs[i]['plate_w_px']))]
        while len(chosen) < cap:
            d = np.min([np.linalg.norm(th - th[c], axis=1) for c in chosen], axis=0)
            d[chosen] = -1
            chosen.append(int(np.argmax(d)))
        keep += [xs[i] for i in sorted(chosen)]
    return keep


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'training_set_v1'))
    ap.add_argument('--max-per-number', type=int, default=0,
                    help='keep at most N crops per plate number in each split and quality (0 = keep all); '
                         'the kept ones are the most different-looking (see cap_per_number)')
    a = ap.parse_args()
    sys.path.insert(0, V4)
    from lpr import vocab
    from lpr.pipeline import clahe
    from lpr.readers import CharYOLOReader

    def canon(t):
        try:
            return vocab.tokens_to_text(vocab.text_tokens(vocab.N(t))) if t else None
        except Exception:
            return None

    classes = [l.strip() for l in open(os.path.join(MAIN, 'classes_recognition.txt'), encoding='utf-8') if l.strip()]
    cid = {c: i for i, c in enumerate(classes)}
    rd = lambda f: list(csv.DictReader(open(os.path.join(ROOT, f), encoding='utf-8-sig')))  # noqa: E731
    clear, hard = rd('all_plates.csv'), rd('all_hard_plates.csv')
    vids = {r['video_id'] for r in clear + hard}
    if vids - set(SPLIT):
        raise SystemExit(f'videos without a split: {sorted(vids - set(SPLIT))} (add them to SPLIT)')

    for part in ('ocr', 'recognition', 'negatives', 'manifest.csv', 'dataset_info.json'):   # README.md is kept
        p = os.path.join(a.out, part)
        if os.path.isdir(p):
            shutil.rmtree(p)
        elif os.path.exists(p):
            os.remove(p)
    rows, skipped = [], []
    for quality, src in (('clear', clear), ('hard', hard)):
        for r in src:
            split = SPLIT[r['video_id']]
            if quality == 'hard' and split != 'train':
                continue
            toks = vocab.text_tokens(vocab.N(r['text_bangla']))
            if any(t not in cid for t in toks):
                skipped.append((r['video_id'], r['plate_id'], r['text_bangla'], 'token not in the 101 classes'))
                continue
            img = os.path.join(ROOT, r['image'])
            rows.append(dict(src=img, file=f'nightyt_{md5(img)[:12]}.jpg', split=split, quality=quality,
                             folder='train_hard' if quality == 'hard' else split,
                             text=vocab.tokens_to_text(toks), tokens=' '.join(toks), video_id=r['video_id'],
                             plate_id=r['plate_id'], frame=r['frame'], time=r['time'], plate_w_px=r['plate_w_px'],
                             checked_by=r['checked_by'], model_text=r['model_text']))
    n_before = len(rows)
    if a.max_per_number > 0:
        rows = cap_per_number(rows, a.max_per_number)
        print(f'cap {a.max_per_number} per number: {n_before} -> {len(rows)} crops')
    names = Counter(x['file'] for x in rows)
    if max(names.values()) > 1:
        raise SystemExit(f'same image twice: {[k for k, v in names.items() if v > 1][:3]}')

    # ---------------------------------------------------------------- ocr/
    for x in rows:
        d = os.path.join(a.out, 'ocr', 'images', x['folder'])
        os.makedirs(d, exist_ok=True)
        shutil.copy2(x['src'], os.path.join(d, x['file']))
        x['label_source'] = ('user_check' if x['checked_by'] == 'user' else 'claude_eye_check') + (
            '_hard' if x['quality'] == 'hard' else '')
    cols = ['file', 'text', 'tokens', 'source', 'label_source']
    for name, keep in (('train.csv', lambda x: x['split'] == 'train' and x['quality'] == 'clear'),
                       ('train_hard.csv', lambda x: x['quality'] == 'hard'),
                       ('val.csv', lambda x: x['split'] == 'val'), ('test.csv', lambda x: x['split'] == 'test')):
        with open(os.path.join(a.out, 'ocr', name), 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, cols)
            w.writeheader()
            for x in sorted(filter(keep, rows), key=lambda x: x['file']):
                w.writerow({'file': x['file'], 'text': x['text'], 'tokens': x['tokens'], 'source': 'nightyt',
                            'label_source': x['label_source']})

    # ---------------------------------------------------------------- recognition/ (char boxes that decode the label)
    readers = [(n, CharYOLOReader(f, imgsz=s, device=None, wdir=os.path.join(V4, 'models', 'weights')))
               for n, f, s in READERS]
    imgs = [cv2.imdecode(np.fromfile(x['src'], np.uint8), 1) for x in rows]
    views = {'': imgs, '+clahe': [clahe(i) for i in imgs]}
    for x in rows:
        x['char_boxes_from'] = ''
    for vname, vimgs in views.items():
        for rname, reader in readers:
            todo = [i for i, x in enumerate(rows) if not x['char_boxes_from']]
            for s in range(0, len(todo), 64):
                part = todo[s:s + 64]
                for i, rr in zip(part, reader.read([vimgs[i] for i in part])):
                    x = rows[i]
                    want = x['tokens'].split()
                    got = [b[0] for b in rr.boxes]
                    if canon(rr.text) == x['text'] and sorted(got) == sorted(want):
                        x['char_boxes_from'] = rname + vname
                        x['_boxes'] = rr.boxes
    for i, x in enumerate(rows):
        if not x['char_boxes_from']:
            continue
        h, w = imgs[i].shape[:2]
        di = os.path.join(a.out, 'recognition', 'images', x['folder'])
        dl = os.path.join(a.out, 'recognition', 'labels', x['folder'])
        os.makedirs(di, exist_ok=True)
        os.makedirs(dl, exist_ok=True)
        shutil.copy2(x['src'], os.path.join(di, x['file']))
        with open(os.path.join(dl, x['file'][:-4] + '.txt'), 'w') as fh:
            for t, x1, y1, x2, y2, _ in x['_boxes']:
                x1, x2 = max(0.0, x1), min(float(w), x2)
                y1, y2 = max(0.0, y1), min(float(h), y2)
                fh.write(f'{cid[t]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} '
                         f'{(y2 - y1) / h:.6f}\n')
    # data.yaml = the main dataset's (101 names, train: images/train); data_with_hard.yaml adds images/train_hard
    yml = open(os.path.join(MAIN, 'recognition', 'data.yaml'), encoding='utf-8').read()
    open(os.path.join(a.out, 'recognition', 'data.yaml'), 'w', encoding='utf-8').write(yml)
    assert yml.count('train: images/train\n') == 1
    open(os.path.join(a.out, 'recognition', 'data_with_hard.yaml'), 'w', encoding='utf-8').write(
        yml.replace('train: images/train\n', 'train: [images/train, images/train_hard]\n'))

    # ---------------------------------------------------------------- negatives/
    neg = []
    for f in sorted(glob.glob(os.path.join(ROOT, 'videos', 'v*', 'not_plates.csv'))):
        vid = os.path.basename(os.path.dirname(f))
        for r in csv.DictReader(open(f, encoding='utf-8-sig')):
            if not r.get('image'):
                continue
            src = os.path.join(os.path.dirname(f), r['image'])
            split = SPLIT[vid]
            name = f'nightyt_neg_{md5(src)[:12]}.jpg'
            d = os.path.join(a.out, 'negatives', 'images', split)
            os.makedirs(d, exist_ok=True)
            if os.path.exists(os.path.join(d, name)):
                continue
            shutil.copy2(src, os.path.join(d, name))
            neg.append({'file': name, 'split': split, 'video_id': vid, 'plate_id': r['plate_id'],
                        'frame': r['frame'], 'model_text': r['model_text'], 'found_by': r['found_by'],
                        'checked_by': r['checked_by']})
    with open(os.path.join(a.out, 'negatives', 'negatives.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, list(neg[0]))
        w.writeheader()
        w.writerows(neg)

    # ---------------------------------------------------------------- manifest + info
    mcols = ['file', 'split', 'quality', 'text', 'tokens', 'label_source', 'video_id', 'plate_id', 'frame', 'time',
             'plate_w_px', 'model_text', 'char_boxes_from']
    with open(os.path.join(a.out, 'manifest.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, mcols, extrasaction='ignore')
        w.writeheader()
        w.writerows(sorted(rows, key=lambda x: (x['split'], x['video_id'], x['plate_id'])))
    info = {'built': __import__('datetime').date.today().isoformat(), 'split_by_video': SPLIT,
            'max_per_number': a.max_per_number or None, 'plate_crops_before_cap': n_before,
            'skipped': skipped, 'ocr': {}, 'recognition': {}, 'negatives': dict(Counter(x['split'] for x in neg))}
    for sp in ('train', 'val', 'test'):
        for q in ('clear', 'hard'):
            sel = [x for x in rows if x['split'] == sp and x['quality'] == q]
            if sel:
                info['ocr'][f'{sp}_{q}'] = {'crops': len(sel), 'numbers': len({x['text'] for x in sel}),
                                            'max_crops_one_number': max(Counter(x['text'] for x in sel).values())}
                info['recognition'][f'{sp}_{q}'] = sum(bool(x['char_boxes_from']) for x in sel)
    info['char_boxes_from'] = dict(Counter(x['char_boxes_from'] or 'none' for x in rows))
    json.dump(info, open(os.path.join(a.out, 'dataset_info.json'), 'w', encoding='utf-8'), ensure_ascii=False,
              indent=1)
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
