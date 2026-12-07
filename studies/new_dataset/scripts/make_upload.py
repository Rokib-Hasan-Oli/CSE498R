"""Pack the built new-dataset splits into ONE zip for a private Kaggle dataset (each image stored once).

  kaggle/BanglaLPR_NewData_v1.zip
    newdata_manifest.json          version, counts, leakage numbers of both splits, cleaning record
    images/<file>.jpg              7,936 plate crops (union of both splits)
    labels/<file>.txt              YOLO character boxes, 103 classes (classes_recognition.txt)
    splits/fair_{train,val,test}.csv, splits/published_{train,val,test}.csv   (file, text, tokens, source,
                                   label_source, orig_split, orig_file)
    classes_recognition.txt, vocab.json, README.md
The notebook (cell "2. Data") turns this back into the kit layout (data/fair, data/published).
Usage: <venv python> make_upload.py
"""
import json
import os
import shutil
import zipfile

R = 'D:/498R/NewData_Training'
DATA = f'{R}/data'
OUT = f'{R}/kaggle/BanglaLPR_NewData_v1.zip'
os.makedirs(os.path.dirname(OUT), exist_ok=True)

man = {'version': 'newdata-1', 'built': '2026-11-22',
       'source': 'New Dataset/archive.zip (Kaggle raahad/bangla-plate-reading), cleaned and re-split by '
                 'NewData_Training/scripts/build_data.py',
       'splits': {}}
files = {}
with zipfile.ZipFile(OUT, 'w') as z:
    for v in ('fair', 'published'):
        m = json.load(open(f'{DATA}/{v}/dataset_manifest.json', encoding='utf-8'))
        man['splits'][v] = {k: m[k] for k in ('counts', 'leakage', 'cleaning')}
        for sp in ('train', 'val', 'test'):
            z.write(f'{DATA}/{v}/ocr/{sp}.csv', f'splits/{v}_{sp}.csv', zipfile.ZIP_DEFLATED)
            for f in os.listdir(f'{DATA}/{v}/recognition/images/{sp}'):
                files.setdefault(f, (v, sp))
    for f, (v, sp) in sorted(files.items()):
        z.write(f'{DATA}/{v}/recognition/images/{sp}/{f}', f'images/{f}', zipfile.ZIP_STORED)
        z.write(f'{DATA}/{v}/recognition/labels/{sp}/{f[:-4]}.txt', f'labels/{f[:-4]}.txt', zipfile.ZIP_DEFLATED)
    z.write(f'{DATA}/fair/classes_recognition.txt', 'classes_recognition.txt', zipfile.ZIP_DEFLATED)
    z.write(f'{DATA}/fair/vocab.json', 'vocab.json', zipfile.ZIP_DEFLATED)
    man['images'] = len(files)
    z.writestr('newdata_manifest.json', json.dumps(man, ensure_ascii=False, indent=1))
    z.writestr('README.md', '# BanglaLPR NewData v1\n\nPlate crops with Bangla character boxes, cleaned and re-split '
               'from the Kaggle dataset raahad/bangla-plate-reading (BLPD + LPDB-A material). Two splits: `fair` (no '
               'plate number in two splits, val/test real plates only) and `published` (the original split). '
               'Built by the CSE 498R team (NSU) for a training study; keep this dataset private.\n')
print(OUT, f'{os.path.getsize(OUT) / 1e6:.1f} MB', len(files), 'images')
