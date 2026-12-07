"""T1 of the V5 night proof: compare the team's blind labels (final file of merge_labels.py) with Claude's labels.

  python compare_t1_labels.py ../1_T1_YouTube_test_labels/T1_labels_final.csv [--split test]

Writes ../1_T1_YouTube_test_labels/T1_label_check_<split>.csv: every crop where the team's text differs from
Claude's, or where the team did not say "Yes" (Partly / No / missing). Look at each one with the crop open.
- Team "Yes" + a different text: one of the two is wrong. Decide on the crop. If Claude's label was wrong, also fix
  the collector (Claude's marks are in checks/work/), because the same car may be in other crops.
- Team "Partly" / "No": the crop is not clear for the team. night_test.py crops scores only "Yes" crops.
Standard library only.
"""
import argparse
import csv
import os
import unicodedata
from collections import Counter

TS = 'D:/498R/Google YT Video/Night dataset collector/training_set_v1'


def norm(s):
    s = unicodedata.normalize('NFC', s or '').translate(str.maketrans('0123456789', '০১২৩৪৫৬৭৮৯'))
    for ch in ' -–—.:,_':
        s = s.replace(ch, '')
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('final')
    ap.add_argument('--split', default='test')
    a = ap.parse_args()
    claude = {r['file']: r['text'] for r in csv.DictReader(open(os.path.join(TS, 'ocr', a.split + '.csv'),
                                                                 encoding='utf-8-sig'))}
    team = {}
    for r in csv.DictReader(open(a.final, encoding='utf-8-sig')):
        team.setdefault(r['item_id'], []).append(r)
    out, c = [], Counter()
    for f, t in sorted(claude.items()):
        rs = team.get(f, [])
        if not rs:
            kind, tt, rd = 'missing (not typed)', '', ''
        else:
            tt, rd = rs[0].get('text', ''), rs[0].get('readable', '')
            if rd != 'yes':
                kind = f'team: {rd or "?"}'
            elif norm(tt) == norm(t):
                kind = 'same'
            else:
                kind = 'DIFFERENT text'
        c[kind] += 1
        if kind != 'same':
            out.append({'file': f, 'image': os.path.join(TS, 'ocr', 'images', a.split, f), 'claude_label': t,
                        'team_text': tt, 'team_readable': rd, 'kind': kind, 'decision': ''})
    dst = os.path.join(os.path.dirname(os.path.abspath(a.final)), f'T1_label_check_{a.split}.csv')
    with open(dst, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, ['file', 'image', 'claude_label', 'team_text', 'team_readable', 'kind', 'decision'])
        w.writeheader()
        w.writerows(out)
    print(f'{len(claude)} {a.split} crops:', dict(c))
    print('to look at:', len(out), '->', dst)


if __name__ == '__main__':
    main()
