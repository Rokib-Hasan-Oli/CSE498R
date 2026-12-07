"""Merge the labels typed on LABEL_PLATES.html into ONE final label file, and list the disagreements.

Blind pair (val + test plates, walk photos): two people label the same set without seeing each other's work.
  python merge_labels.py --a labels_valtest_Rokib.csv --b labels_valtest_Tashfia.csv --out NightLPD-BD_labels_final.csv
    -> NightLPD-BD_labels_final.csv  the items both people agree on (same plate text after normalising)
    -> to_resolve.csv                the items they disagree on: a third person opens LABEL_PLATES.html,
                                     presses "Load disagreements", settles each one and downloads labels_resolve_<name>.csv
  python merge_labels.py --a ... --b ... --resolved labels_resolve_Yousuf.csv --out NightLPD-BD_labels_final.csv
    -> the final file now also holds the settled items
One person (train plates, for training only):
  add  --single labels_train_Rakibul.csv  (several files are fine); these go into the final file as they are.

Agreement rule: the two people agree when the plates they marked readable (Yes or Partly) have the same texts
(NFC, Bangla digits, spaces and hyphens ignored). Both "No" = agreed unreadable. Yes + Partly = agreed, kept as
Partly. Photos: the same set of readable plate texts. The final file is what night_test.py scores against.

Standard library only (plain Python 3 works). If the BanglaLPR V3 folder is found, texts that break the BRTA layout
(district [মেট্রো]-letter NN-NNNN) are listed as a warning (they may still be right: army or old plates).
"""
import argparse
import collections
import csv
import json
import os
import sys
import unicodedata

V3 = os.environ.get('BANGLALPR_V3', 'D:/498R/BanglaLPR_System/V3')
FIELDS = ['item_id', 'plate_no', 'text', 'readable', 'source', 'labelled_by']


def norm(s):
    s = unicodedata.normalize('NFC', s or '')
    s = s.translate(str.maketrans('0123456789', '০১২৩৪৫৬৭৮৯'))
    for ch in ' -–—.:,_':
        s = s.replace(ch, '')
    return s


def read(path):
    """labels CSV of LABEL_PLATES.html -> {item_id: {'who', 'plates': [(text, readable)], 'none': bool, 'set'}}"""
    out = {}
    for r in csv.DictReader(open(path, encoding='utf-8-sig')):
        it = out.setdefault(r['item_id'], {'who': r.get('labelled_by', ''), 'plates': [], 'none': False,
                                           'set': r.get('set', ''), 'notes': ''})
        if r.get('notes'):
            it['notes'] = r['notes']
        if r.get('readable') == 'none':
            it['none'] = True
        else:
            it['plates'].append((unicodedata.normalize('NFC', r.get('text', '').strip()), r.get('readable', '')))
    return out


def key(item):
    """what must match between two people: the readable plate texts (multiset), or 'unreadable'."""
    texts = sorted(norm(t) for t, r in item['plates'] if r in ('yes', 'partly'))
    return tuple(texts) if texts else ('<no readable plate>',)


def show(item):
    if item is None:
        return '(missing)'
    if item['none']:
        return '[none]'
    return ' | '.join(f'{t} [{r}]' for t, r in item['plates'])


def final_rows(item_id, item, source, who):
    if item['none'] or not item['plates']:
        return [{'item_id': item_id, 'plate_no': 0, 'text': '', 'readable': 'none', 'source': source, 'labelled_by': who}]
    return [{'item_id': item_id, 'plate_no': i, 'text': t, 'readable': r, 'source': source, 'labelled_by': who}
            for i, (t, r) in enumerate(item['plates'], 1)]


def merge_pair(a, b):
    """agreed item (A's spelling; Partly wins over Yes per plate) or None."""
    if key(a) != key(b):
        return None
    if key(a) == ('<no readable plate>',):
        return {'plates': [(t, 'no') for t, _ in a['plates']] if a['plates'] else [], 'none': a['none'] and b['none']}
    rb = collections.defaultdict(list)
    for t, r in b['plates']:
        if r in ('yes', 'partly'):
            rb[norm(t)].append(r)
    plates = []
    for t, r in a['plates']:
        if r in ('yes', 'partly'):
            other = rb[norm(t)].pop(0) if rb[norm(t)] else r
            plates.append((t, 'partly' if 'partly' in (r, other) else 'yes'))
        else:
            plates.append((t, 'no'))
    return {'plates': plates, 'none': False}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--a', help='labels CSV of person A (blind pair)')
    ap.add_argument('--b', help='labels CSV of person B (blind pair)')
    ap.add_argument('--resolved', nargs='*', default=[], help='labels_resolve_<name>.csv from the third person')
    ap.add_argument('--single', nargs='*', default=[], help='labels typed by one person only (train plates)')
    ap.add_argument('--out', required=True, help='final label file (CSV)')
    a = ap.parse_args()
    if bool(a.a) != bool(a.b):
        sys.exit('give both --a and --b (or neither)')
    out_dir = os.path.dirname(os.path.abspath(a.out))
    rows, summary = [], {}
    resolved = {}
    for p in a.resolved:
        resolved.update(read(p))
    if a.a:
        A, B = read(a.a), read(a.b)
        who_a = next(iter(A.values()))['who'] if A else 'A'
        who_b = next(iter(B.values()))['who'] if B else 'B'
        ids = sorted(set(A) | set(B))
        agreed, todo, missing = 0, [], []
        for i in ids:
            if i not in A or i not in B:
                missing.append(i)
                continue
            m = merge_pair(A[i], B[i])
            if m is not None:
                agreed += 1
                rows += final_rows(i, m, 'agreed', f'{who_a} + {who_b}')
            elif i in resolved:
                rows += final_rows(i, resolved[i], 'resolved', resolved[i]['who'])
            else:
                todo.append(i)
        both = len(ids) - len(missing)
        summary['pair'] = {'person_a': who_a, 'person_b': who_b, 'items_in_both': both, 'agreed': agreed,
                           'agreement_%': round(100 * agreed / max(1, both), 1),
                           'disagreed': both - agreed, 'settled': both - agreed - len(todo), 'still_to_settle': len(todo),
                           'missing_in_one_file': len(missing)}
        with open(os.path.join(out_dir, 'to_resolve.csv'), 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f)
            w.writerow(['item_id', 'person_a', 'person_b'])
            for i in todo:
                w.writerow([i, show(A[i]), show(B[i])])
        if missing:
            with open(os.path.join(out_dir, 'missing_in_one_file.csv'), 'w', encoding='utf-8-sig', newline='') as f:
                w = csv.writer(f)
                w.writerow(['item_id', 'person_a', 'person_b'])
                for i in missing:
                    w.writerow([i, show(A.get(i)), show(B.get(i))])
    for p in a.single:
        S = read(p)
        done = {r['item_id'] for r in rows}
        n = 0
        for i, it in sorted(S.items()):
            if i not in done:
                rows += final_rows(i, it, 'single', it['who'])
                n += 1
        summary.setdefault('single', {})[os.path.basename(p)] = n
    with open(a.out, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    items = len({r['item_id'] for r in rows})
    cnt = collections.Counter(r['readable'] for r in rows)
    summary['final'] = {'file': os.path.abspath(a.out), 'items': items, 'plates_yes': cnt['yes'],
                        'plates_partly': cnt['partly'], 'plates_no': cnt['no'], 'photos_none': cnt['none']}
    warn = []
    try:
        sys.path.insert(0, V3)
        from lpr.metrics import is_valid_plate
        warn = [(r['item_id'], r['text']) for r in rows if r['readable'] in ('yes', 'partly') and not is_valid_plate(r['text'])]
        summary['final']['not_brta_layout'] = len(warn)
    except Exception:
        summary['final']['not_brta_layout'] = 'not checked (BanglaLPR V3 folder not found)'
    json.dump(summary, open(os.path.splitext(a.out)[0] + '_summary.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    for i, t in warn[:20]:
        print('  not the BRTA layout (check it):', i, t)
    if a.a and summary['pair']['still_to_settle']:
        print(f"\n{summary['pair']['still_to_settle']} items to settle: open LABEL_PLATES.html, press 'Load disagreements', "
              f"choose {os.path.join(out_dir, 'to_resolve.csv')}, then run this again with --resolved <their CSV>.")


if __name__ == '__main__':
    main()
