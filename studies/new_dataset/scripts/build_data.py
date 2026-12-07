"""Build the two training datasets for the "new dataset" study from New Dataset/extracted (archive.zip,
Kaggle raahad/bangla-plate-reading). The old 498R All-in-One dataset and its runs are not touched.

Both versions use the same images and labels; only the split differs.
  data/published : the dataset's own train / val / test split
  data/fair      : a grouped re-split: copies (md5 / pHash + NCC / same Roboflow base name) and the same plate number
                   never cross splits; synthetic (rendered template) plates go to train only; val and test hold real
                   plates only; 70 / 15 / 15 per source (seed 42)

Cleaning (same rules as the 498R dataset build, so numbers are comparable):
  * class names -> canonical Bangla tokens (vocab.canon 'blpd' map; 'Coxs-Bazar', 'Panchagarh' spellings added)
  * label fix: a 'Chattogram' box on a plate that also has a 'Metro' box becomes 'চট্ট' (the plate prints "চট্ট
    মেট্রো"; checked by eye on 18 random crops, audit/sheet_chattogram_metro.jpg)
  * a crop is kept only if its tokens form exactly one BRTA plate (one district, <= 1 মেট্রো, one letter, 6 digits)
  * synthetic: a 6-digit number used with >= 3 different heads, or a flat rendered background (>= 40 % in one bin)

Layout of each version = the 498R dataset layout, so the team kit (rec.py, seq.py, p34_svtrv2.py) runs unchanged
with DATASET_ROOT pointing at it: recognition/{images,labels}/{split}, recognition/data.yaml, ocr/{split}.csv,
ocr/images/{split} (hard links to the same crops), dataset_manifest.json.
Classes: the 101 classes of the 498R recognition set (same ids, so models stay compatible) + কুষ্টিয়া, মেহেরপুর.
Usage: <_dataset_build venv python> build_data.py
"""
import collections
import csv
import hashlib
import json
import os
import random
import shutil
import sys

import cv2
import numpy as np
import yaml

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, 'D:/498R/_dataset_build/scripts')
import vocab  # noqa: E402
from normalize import phash  # noqa: E402
from dedupe_split import hex_to_u64, popcount64, flat_fraction  # noqa: E402

SRC = 'D:/498R/New Dataset/extracted'
OUT = 'D:/498R/NewData_Training/data'
SEED = 42
TARGET = {'train': 0.70, 'val': 0.15, 'test': 0.15}
NAME_FIX = {'Coxs-Bazar': 'Cox-s-Bazar', 'Panchagarh': 'panchagarh'}

OLD_CLASSES = [vocab.N(l.strip()) for l in open('D:/498R/dataset/classes_recognition.txt', encoding='utf-8')
               if l.strip()]
CLASSES = OLD_CLASSES + [vocab.N(c) for c in ('কুষ্টিয়া', 'মেহেরপুর') if vocab.N(c) not in OLD_CLASSES]
CID = {c: i for i, c in enumerate(CLASSES)}


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def roboflow_base(f):
    b = f.split('.rf.')[0] if '.rf.' in f else os.path.splitext(f)[0]
    return b


def write_vocab(root):
    """vocab.json in the 498R format (seq.py / p34_svtrv2.py read 'classes'): the 498R entries + the 2 new districts."""
    old = json.load(open('D:/498R/dataset/vocab.json', encoding='utf-8'))
    v = dict(old)
    v['classes'] = CLASSES
    v['kind'] = {c: vocab.KIND[c] for c in CLASSES}
    v['english'] = {c: old.get('english', {}).get(c, vocab.ENGLISH.get(c, c)) for c in CLASSES}
    json.dump(v, open(f'{root}/vocab.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if '--vocab-only' in sys.argv:
    for name in ('fair', 'published'):
        write_vocab(f'{OUT}/{name}')
        print('vocab.json written:', name, len(CLASSES), 'classes')
    sys.exit(0)

# ---------------------------------------------------------------- read + clean
names = yaml.safe_load(open(f'{SRC}/data.yaml', encoding='utf-8'))['names']
names = [str(names[i]) for i in range(len(names))]
recs, dropped = [], collections.Counter()
n_chatto_fix = 0
for split in ('train', 'val', 'test'):
    for f in sorted(os.listdir(f'{SRC}/images/{split}')):
        stem = os.path.splitext(f)[0]
        boxes = []
        for line in open(f'{SRC}/labels/{split}/{stem}.txt', encoding='utf-8'):
            p = line.split()
            if len(p) != 5:
                continue
            n = NAME_FIX.get(names[int(p[0])], names[int(p[0])])
            tok = vocab.canon('blpd', n)
            if tok is None:
                dropped['unmapped_box'] += 1
                continue
            x, y, w, h = map(float, p[1:])
            boxes.append([tok, x, y, w, h])
        if any(b[0] == vocab.METRO for b in boxes) and any(b[0] == vocab.N('চট্টগ্রাম') for b in boxes):
            for b in boxes:
                if b[0] == vocab.N('চট্টগ্রাম'):
                    b[0] = vocab.N('চট্ট')
            n_chatto_fix += 1
        text, valid = vocab.plate_text([[t, x - w / 2, y - h / 2, x + w / 2, y + h / 2] for t, x, y, w, h in boxes])
        if not valid:
            dropped['not_one_brta_plate'] += 1
            continue
        path = f'{SRC}/images/{split}/{f}'
        im = cv2.imread(path)
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        t = cv2.resize(gray, (96, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        t -= t.mean()
        nrm = np.linalg.norm(t)
        recs.append(dict(orig_split=split, file=f, src=f.split('__')[0], path=path, boxes=boxes, text=text,
                         ntext=vocab.norm_text(text), md5=hashlib.md5(im.tobytes()).hexdigest(),
                         ph64=f'{phash(gray, 8):016x}', ph256=f'{phash(gray, 16):064x}',
                         thumb=(t / nrm if nrm > 0 else t), flat=flat_fraction(path), w=im.shape[1], h=im.shape[0]))
print('kept', len(recs), '| dropped', dict(dropped), '| Chattogram+Metro boxes fixed on', n_chatto_fix, 'crops')

# synthetic flag
heads = collections.defaultdict(set)
for r in recs:
    heads[r['ntext'][-6:]].add(r['ntext'][:-6])
template = {d for d, hs in heads.items() if len(hs) >= 3}
for r in recs:
    r['synthetic'] = r['ntext'][-6:] in template or r['flat'] >= 0.40
print('synthetic', sum(r['synthetic'] for r in recs))

# ---------------------------------------------------------------- groups (copies + same plate + Roboflow base)
n = len(recs)
uf = UF(n)
first = {}
for i, r in enumerate(recs):
    for key in (('md5', r['md5']), ('text', r['ntext']), ('rf', r['src'], roboflow_base(r['file']))):
        if key in first:
            uf.union(first[key], i)
        else:
            first[key] = i
H64 = np.stack([hex_to_u64(r['ph64']) for r in recs])
H256 = np.stack([hex_to_u64(r['ph256']) for r in recs])
TH = np.stack([r['thumb'] for r in recs]).astype(np.float32)
n_copy = 0
for s in range(0, n, 1024):
    d64 = popcount64(H64[s:s + 1024, 0:1] ^ H64[None, :, 0])
    d256 = np.zeros_like(d64)
    for w in range(4):
        d256 += popcount64(H256[s:s + 1024, w:w + 1] ^ H256[None, :, w])
    ii, jj = np.nonzero((d64 <= 12) & (d256 <= 56))
    for i, j in zip((ii + s).tolist(), jj.tolist()):
        if i < j and float(TH[i] @ TH[j]) >= 0.97:
            uf.union(i, j)
            n_copy += 1
groups = collections.defaultdict(list)
for i in range(n):
    groups[uf.find(i)].append(i)
print('groups', len(groups), '| verified copy pairs', n_copy)

# ---------------------------------------------------------------- fair split
rng = random.Random(SEED)
fair = {}
real_groups = collections.defaultdict(list)           # source -> groups with at least one real image
for g, idx in groups.items():
    if all(recs[i]['synthetic'] for i in idx):
        for i in idx:
            fair[i] = 'train'
    else:
        src = collections.Counter(recs[i]['src'] for i in idx).most_common(1)[0][0]
        real_groups[src].append(g)
drop_syn_heldout = 0
for src, gs in sorted(real_groups.items()):
    gs = sorted(gs)
    rng.shuffle(gs)
    total = sum(sum(not recs[i]['synthetic'] for i in groups[g]) for g in gs)
    fill = {'test': 0, 'val': 0}
    for g in gs:
        size = sum(not recs[i]['synthetic'] for i in groups[g])
        if fill['test'] + size <= TARGET['test'] * total:
            sp = 'test'
        elif fill['val'] + size <= TARGET['val'] * total:
            sp = 'val'
        else:
            sp = 'train'
        if sp != 'train':
            fill[sp] += size
        for i in groups[g]:
            if sp != 'train' and recs[i]['synthetic']:
                fair[i] = None                         # synthetic copy of a held-out plate: left out
                drop_syn_heldout += 1
            else:
                fair[i] = sp
print('synthetic images in held-out groups left out:', drop_syn_heldout)


# ---------------------------------------------------------------- write one version
def write_version(name, split_of):
    root = f'{OUT}/{name}'
    if os.path.exists(root):
        shutil.rmtree(root)
    rows = collections.defaultdict(list)
    counts = collections.Counter()
    for i, r in enumerate(recs):
        sp = split_of(i)
        if sp is None:
            continue
        fn = f'{r["src"].replace("-", "")}_{r["md5"][:12]}.jpg'
        for d in (f'{root}/recognition/images/{sp}', f'{root}/recognition/labels/{sp}', f'{root}/ocr/images/{sp}'):
            os.makedirs(d, exist_ok=True)
        dst = f'{root}/recognition/images/{sp}/{fn}'
        if os.path.exists(dst):                        # exact pixel copy already written in this split
            counts[f'{sp}_exact_copy_skipped'] += 1
            continue
        shutil.copyfile(r['path'], dst)
        try:
            os.link(dst, f'{root}/ocr/images/{sp}/{fn}')
        except OSError:
            shutil.copyfile(dst, f'{root}/ocr/images/{sp}/{fn}')
        with open(f'{root}/recognition/labels/{sp}/{fn[:-4]}.txt', 'w', encoding='utf-8') as fh:
            for t, x, y, w, h in r['boxes']:
                fh.write(f'{CID[t]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n')
        rows[sp].append(dict(file=fn, text=r['text'], tokens=' '.join(vocab.text_tokens(r['text'])), source=r['src'],
                             label_source='synthetic' if r['synthetic'] else 'human', orig_split=r['orig_split'],
                             orig_file=r['file']))
        counts[f'{sp}'] += 1
        counts[f'{sp}_synthetic'] += int(r['synthetic'])
    for sp, rs in rows.items():
        with open(f'{root}/ocr/{sp}.csv', 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0].keys()))
            w.writeheader()
            w.writerows(rs)
    with open(f'{root}/recognition/data.yaml', 'w', encoding='utf-8') as fh:
        fh.write('# path: set by the notebook to the folder that holds this file\npath: .\ntrain: images/train\n'
                 f'val: images/val\ntest: images/test\nnc: {len(CLASSES)}\nnames:\n')
        for i, c in enumerate(CLASSES):
            fh.write(f'  {i}: "{c}"\n')
    with open(f'{root}/classes_recognition.txt', 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(CLASSES) + '\n')
    write_vocab(root)
    # plate overlap between splits (the leakage number)
    txt = {sp: {vocab.norm_text(r['text']) for r in rs} for sp, rs in rows.items()}
    real_test = [r for r in rows['test'] if r['label_source'] == 'human']
    leak = dict(test_plates=len(txt['test']), test_plates_also_in_train=len(txt['test'] & txt['train']),
                test_images_real=len(real_test),
                test_images_real_plate_in_train=sum(vocab.norm_text(r['text']) in txt['train'] for r in real_test),
                val_plates_also_in_train=len(txt['val'] & txt['train']))
    man = dict(version=f'newdata-{name}-1', built='2026-11-22', source='New Dataset/archive.zip '
               '(Kaggle raahad/bangla-plate-reading)', split=name, classes=len(CLASSES),
               counts={k: counts[k] for k in sorted(counts)}, leakage=leak,
               cleaning=dict(dropped={k: v for k, v in dropped.items()}, chattogram_metro_fixed=n_chatto_fix))
    json.dump(man, open(f'{root}/dataset_manifest.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(name, json.dumps(man['counts'], ensure_ascii=False), json.dumps(leak))


write_version('published', lambda i: recs[i]['orig_split'])
write_version('fair', lambda i: fair[i])
