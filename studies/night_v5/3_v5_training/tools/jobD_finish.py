"""Job D done by Claude (5 Dec 2026): turn the eye-check marks into the final YOLO labels of the 350 train frames.

  python jobD_finish.py [--root ../4_Train_frames_to_box]

Reads <root>/claude_check/candidates.csv and marks.txt:
  A_###: N A0012 A0040      group A = pre-boxes, kept as plates unless marked N (not a plate)
  B_###: P B0007 B0103      group B = extra low-confidence boxes, dropped unless marked P (plate)
  C_###: P C0004            group C = third pass (jobD_groupc.py, after the miss audit), dropped unless marked P
  # ...                     comments
and claude_check/added.csv (file,x1,y1,x2,y2,note: plates no detector found, boxed by hand from zoomed views), and
claude_check/refit_decisions.csv (second pass: boxes cut by a slice edge, replaced / kept / dropped).
Writes <root>/labels/<frame>.txt for every frame (empty = no plate), claude_check/jobD_summary.json and TEAM_DONE.txt
(so build_night_data.py adds the frames). Run finish_t3_labels.py --root <root> afterwards for the check pictures.
"""
import argparse
import csv
import json
import os
import re
import time

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(os.path.dirname(HERE), '4_Train_frames_to_box'))
    a = ap.parse_args()
    cc = os.path.join(a.root, 'claude_check')
    cands = list(csv.DictReader(open(os.path.join(cc, 'candidates.csv'), encoding='utf-8')))
    marks = {'N': set(), 'P': set()}
    for line in open(os.path.join(cc, 'marks.txt'), encoding='utf-8'):
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        m = re.match(r'^[ABC]_\d+\s*:\s*([NP])\s*(.*)$', line)
        if not m:
            raise SystemExit(f'bad marks line: {line}')
        marks[m.group(1)] |= set(m.group(2).split())
    ids = {c['cid'] for c in cands}
    unknown = (marks['N'] | marks['P']) - ids
    if unknown:
        raise SystemExit(f'marks name unknown ids: {sorted(unknown)[:10]}')
    bad = [x for x in marks['N'] if not x.startswith('A')] + [x for x in marks['P'] if x.startswith('A')]
    if bad:
        raise SystemExit(f'N is for group A, P for groups B and C: {bad[:10]}')
    keep = {}
    for c in cands:
        ok = (c['group'] == 'A' and c['cid'] not in marks['N']) or (c['group'] in 'BC' and c['cid'] in marks['P'])
        if ok:
            keep.setdefault(c['file'], []).append([float(c[k]) for k in ('x1', 'y1', 'x2', 'y2')] + [c['cid']])
    added = os.path.join(cc, 'added.csv')
    n_add = 0
    if os.path.exists(added):
        for r in csv.DictReader(open(added, encoding='utf-8')):
            keep.setdefault(r['file'], []).append([float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')] + ['added'])
            n_add += 1
    # second pass (jobD_edges.py / jobD_refit.py): boxes cut by a 640 px slice edge. Y = the refit box replaces the old
    # box(es), H = a hand box replaces them, K = the old box stays, D = the old box is dropped (extent unknown).
    refit = os.path.join(cc, 'refit_decisions.csv')
    n_refit = {'Y': 0, 'H': 0, 'K': 0, 'D': 0}
    if os.path.exists(refit):
        for r in csv.DictReader(open(refit, encoding='utf-8')):
            n_refit[r['decision']] += 1
            if r['decision'] == 'K':
                continue
            old = set(r['old_ids'].split())
            hit = [b for b in keep.get(r['file'], []) if b[4] in old]
            if len(hit) != len(old):
                raise SystemExit(f'refit row {r["row"]}: old ids {sorted(old)} not all kept in {r["file"]}')
            keep[r['file']] = [b for b in keep[r['file']] if b[4] not in old]
            if r['decision'] in 'YH':
                keep[r['file']].append([float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')] + [r['row']])
    os.makedirs(os.path.join(a.root, 'labels'), exist_ok=True)
    frames = sorted(os.listdir(os.path.join(a.root, 'images')))
    n_box = 0
    for f in frames:
        w, h = Image.open(os.path.join(a.root, 'images', f)).size
        with open(os.path.join(a.root, 'labels', f[:-4] + '.txt'), 'w') as fh:
            for x1, y1, x2, y2, _ in keep.get(f, []):
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                fh.write(f'0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n')
                n_box += 1
    summ = {'made': time.strftime('%Y-%m-%d %H:%M'), 'frames': len(frames), 'boxes': n_box,
            'frames_with_plates': sum(1 for f in frames if keep.get(f)),
            'A_prebox': sum(c['group'] == 'A' for c in cands), 'A_removed_not_plate': len(marks['N']),
            'B_extra': sum(c['group'] == 'B' for c in cands), 'B_accepted_plate': sum(x[0] == 'B' for x in marks['P']),
            'C_extra': sum(c['group'] == 'C' for c in cands), 'C_accepted_plate': sum(x[0] == 'C' for x in marks['P']),
            'added_by_hand': n_add,
            'slice_edge_refit': n_refit}
    json.dump(summ, open(os.path.join(cc, 'jobD_summary.json'), 'w'), indent=1)
    open(os.path.join(a.root, 'TEAM_DONE.txt'), 'w', encoding='utf-8').write(
        f'Job D done by Claude on {summ["made"]} at the user\'s request (not by the team).\n'
        'Method: claude_check/README.md. Summary: ' + json.dumps(summ) + '\n')
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
