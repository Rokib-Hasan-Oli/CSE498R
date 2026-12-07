"""Pack the checked split of every original image into a small table that the Kaggle notebook embeds, so the notebook
can rebuild data/fair and data/published from the RAW Kaggle dataset "Bangla Plate Reading" (raahad) and get exactly
the split that was audited on this PC (scripts/build_data.py, 22 Nov 2026).

One row per original image that is kept in at least one version:
  orig_split, orig_file, name (our file name), fair (train/val/test or '-'), pub (1/0), syn (1/0)
Images not listed were removed by the cleaning (not exactly one BRTA plate) or are exact pixel copies.
Also: the class list, and a SHA-1 per version over the sorted "split<TAB>file<TAB>plate text" lines, which the
notebook recomputes from the raw labels to prove that its rebuild equals this one.
Writes kaggle/split_table.json. Usage: python make_split_table.py
"""
import base64
import csv
import gzip
import hashlib
import json

R = 'D:/498R/NewData_Training'
rows = {}
check = {}
for v in ('fair', 'published'):
    lines = []
    for sp in ('train', 'val', 'test'):
        for r in csv.DictReader(open(f'{R}/data/{v}/ocr/{sp}.csv', encoding='utf-8')):
            k = (r['orig_split'], r['orig_file'])
            e = rows.setdefault(k, dict(name=r['file'], fair='-', pub=0, syn=int(r['label_source'] == 'synthetic')))
            assert e['name'] == r['file']
            if v == 'fair':
                e['fair'] = sp
            else:
                assert sp == r['orig_split']
                e['pub'] = 1
            lines.append(f'{sp}\t{r["file"]}\t{r["text"]}')
    check[v] = dict(sha1=hashlib.sha1('\n'.join(sorted(lines)).encode('utf-8')).hexdigest(), rows=len(lines))
tsv = '\n'.join(f'{s}\t{f}\t{e["name"]}\t{e["fair"]}\t{e["pub"]}\t{e["syn"]}' for (s, f), e in sorted(rows.items()))
blob = base64.b64encode(gzip.compress(tsv.encode('utf-8'), 9)).decode('ascii')
classes = [l.strip() for l in open(f'{R}/data/fair/classes_recognition.txt', encoding='utf-8') if l.strip()]
json.dump(dict(rows=len(rows), check=check, classes=classes, table_gz_b64=blob),
          open(f'{R}/kaggle/split_table.json', 'w', encoding='utf-8'), ensure_ascii=False)
print('rows', len(rows), '| blob', len(blob) // 1024, 'KB |', check)
