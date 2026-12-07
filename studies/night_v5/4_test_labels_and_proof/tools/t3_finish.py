"""T3 done by Claude (user's request, 7 Dec 2026): turn the eye-check decisions into the YOLO labels of the 150 test frames.

  python t3_finish.py [--root ../2_T3_detection_frames]

Reads <root>/claude_check/:
  candidates.csv      boxes proposed by the neutral detectors (t3_candidates.py; no model of V2/V4/V5)
  marks.txt           one line per frame: "<frame> P c01 c03 ..." = candidates kept as plates (all others dropped),
                      "spot x y" = a place zoomed for a plate no detector proposed (comments after #)
  spot_decisions.csv  spot,decision,note per zoomed spot: "R r2" = take re-detection r2 of that spot (spots_redet.csv),
                      "H x1 y1 x2 y2" = hand box in frame pixels, "C c03" = take candidate c03, "N" = no plate
  spots.csv, spots_redet.csv
A spot box that overlaps a box already kept (intersection over the smaller box > 0.5) is the same plate and is skipped.
Writes <root>/labels/<frame>.txt for every frame (YOLO "0 cx cy w h"; empty = no plate) and claude_check/t3_summary.json.
Then run finish_t3_labels.py for the check pictures.
"""
import argparse
import csv
import json
import os
import re
import time

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def ios(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    s = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix / s if s > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(HERE, '..', '2_T3_detection_frames'))
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    cc = os.path.join(root, 'claude_check')
    cand = {r['cand']: r for r in csv.DictReader(open(os.path.join(cc, 'candidates.csv'), encoding='utf-8'))}
    frames = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(root, 'images')) if f.endswith('.jpg'))
    keep = {f: [] for f in frames}
    src = {f: [] for f in frames}
    seen = set()
    for line in open(os.path.join(cc, 'marks.txt'), encoding='utf-8'):
        body = line.split('#')[0].strip()
        if not body:
            continue
        parts = body.split()
        f = parts[0]
        assert f in keep, f'unknown frame {f}'
        assert f not in seen, f'frame twice in marks.txt: {f}'
        seen.add(f)
        assert parts[1] == 'P', line
        for c in re.findall(r'\bc(\d\d)\b', re.sub(r'spot\s+\d+\s+\d+', '', body)):
            r = cand[f'{f}_c{c}']
            keep[f].append([int(r['x1']), int(r['y1']), int(r['x2']), int(r['y2'])])
            src[f].append(f'candidate c{c} ({r["dets"]})')
    missing = [f for f in frames if f not in seen]
    assert not missing, f'frames not in marks.txt: {missing[:5]}'
    spots = {r['spot']: r for r in csv.DictReader(open(os.path.join(cc, 'spots.csv'), encoding='utf-8'))}
    redet = {(r['spot'], r['r']): r for r in csv.DictReader(open(os.path.join(cc, 'spots_redet.csv'), encoding='utf-8'))}
    decided, added, dup, kinds = set(), 0, 0, {'R': 0, 'H': 0, 'C': 0, 'N': 0}
    for r in csv.DictReader(open(os.path.join(cc, 'spot_decisions.csv'), encoding='utf-8')):
        sid = r['spot']
        base = re.sub(r'[a-z]$', '', sid)
        f = spots[base]['frame']
        decided.add(base)
        d = r['decision'].split()
        kinds[d[0]] += 1
        if d[0] == 'N':
            continue
        if d[0] == 'R':
            q = redet[(base, d[1])]
            box = [round(float(q['x1'])), round(float(q['y1'])), round(float(q['x2'])), round(float(q['y2']))]
            how = f'spot {sid} re-detection {d[1]} ({q["det"]})'
        elif d[0] == 'H':
            box = [int(v) for v in d[1:5]]
            how = f'spot {sid} hand box'
        else:
            q = cand[f'{f}_{d[1]}']
            box = [int(q['x1']), int(q['y1']), int(q['x2']), int(q['y2'])]
            how = f'spot {sid} candidate {d[1]}'
        assert box[2] > box[0] and box[3] > box[1], (sid, box)
        if any(ios(box, k) > 0.5 for k in keep[f]):
            dup += 1
            continue
        keep[f].append(box)
        src[f].append(how)
        added += 1
    undecided = sorted(set(spots) - decided)
    assert not undecided, f'spots without a decision: {undecided[:10]}'
    lab = os.path.join(root, 'labels')
    os.makedirs(lab, exist_ok=True)
    widths, n_box, empty = [], 0, 0
    per_video = {}
    for f in frames:
        w, h = Image.open(os.path.join(root, 'images', f + '.jpg')).size
        lines = []
        for x1, y1, x2, y2 in keep[f]:
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            lines.append(f'0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}')
            widths.append(x2 - x1)
        open(os.path.join(lab, f + '.txt'), 'w').write('\n'.join(lines) + ('\n' if lines else ''))
        n_box += len(lines)
        empty += not lines
        v = per_video.setdefault(f[:3], {'frames': 0, 'boxes': 0, 'frames_no_plate': 0})
        v['frames'] += 1
        v['boxes'] += len(lines)
        v['frames_no_plate'] += not lines
    widths.sort()
    S = {'date': time.strftime('%Y-%m-%d %H:%M'), 'made_by': 'Claude (AI), at the user\'s request; not the team',
         'frames': len(frames), 'boxes': n_box, 'frames_no_plate': empty, 'per_video': per_video,
         'from_candidates': n_box - added, 'from_spots': added, 'spot_boxes_skipped_as_duplicate': dup,
         'spot_decisions': kinds, 'candidates_proposed': len(cand),
         'box_width_px': {'min': widths[0], 'median': widths[len(widths) // 2], 'max': widths[-1],
                          'under_32': sum(x < 32 for x in widths), 'under_100': sum(x < 100 for x in widths)},
         'sources': {f: src[f] for f in frames if src[f]}}
    json.dump(S, open(os.path.join(cc, 't3_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in S.items() if k != 'sources'}, indent=1))


if __name__ == '__main__':
    main()
