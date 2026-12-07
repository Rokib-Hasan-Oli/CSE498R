"""Turn Claude's typed sheet (typed_t1.tsv / typed_t2.tsv) into the CSV that LABEL_PLATES.html downloads,
so merge_labels.py --single can make the final label file.

  python claude_typed_to_csv.py t1   -> 1_T1_YouTube_test_labels/claude_typing/labels_test_Claude.csv
  python claude_typed_to_csv.py t2   -> Last one week Task/3_NightLPD-BD_dataset/claude_typing/labels_valtest_Claude.csv

typed_*.tsv columns: n, text, readable (yes/partly/no/none), note. For t2 a photo row may hold several plates:
the text column then has the plates joined by ' | ' and readable has one grade per plate joined the same way.
Made 7 Dec 2026 when the user asked Claude to do the team's T1/T2 typing (see claude_typing/README.md).
"""
import csv
import os
import sys
import time

V5 = 'D:/498R/V5_Night_Work'
CFG = {
    't1': dict(dir=V5 + '/1_T1_YouTube_test_labels/claude_typing', typed='typed_t1.tsv', set='test',
               out='labels_test_Claude.csv'),
    't2': dict(dir='D:/498R/Last one week Task/3_NightLPD-BD_dataset/claude_typing', typed='typed_t2.tsv',
               set='valtest', out='labels_valtest_Claude.csv'),
}
WHO = 'Claude (AI)'


def main(which):
    c = CFG[which]
    items = {int(r['n']): r['item_id'] for r in csv.DictReader(open(os.path.join(c['dir'], 'items.csv'), encoding='utf-8'))}
    typed = list(csv.DictReader(open(os.path.join(c['dir'], c['typed']), encoding='utf-8'), delimiter='\t'))
    seen = sorted(int(r['n']) for r in typed)
    if seen != sorted(items):
        sys.exit(f'typed rows {len(seen)} != items {len(items)}; missing: {sorted(set(items) - set(seen))[:20]}')
    stamp = time.strftime('%Y-%m-%dT%H:%M:%S')
    rows = []
    for r in sorted(typed, key=lambda r: int(r['n'])):
        iid = items[int(r['n'])]
        texts = [t.strip() for t in (r['text'] or '').split('|')]
        grades = [g.strip() for g in (r['readable'] or '').split('|')]
        if grades == ['none']:
            rows.append([c['set'], iid, 0, '', 'none', WHO, r.get('note') or '', stamp])
            continue
        if len(grades) == 1 and len(texts) > 1:
            grades = grades * len(texts)
        assert len(texts) == len(grades), (r['n'], texts, grades)
        for k, (t, g) in enumerate(zip(texts, grades), 1):
            assert g in ('yes', 'partly', 'no'), (r['n'], g)
            rows.append([c['set'], iid, k, t if g != 'no' else t, g, WHO, r.get('note') or '', stamp])
    out = os.path.join(c['dir'], c['out'])
    with open(out, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['set', 'item_id', 'plate_no', 'text', 'readable', 'labelled_by', 'notes', 'saved_at'])
        w.writerows(rows)
    print(out, len(items), 'items', len(rows), 'rows')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 't1')
