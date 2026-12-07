"""Teammate photo test, step 4: score the systems against labels.csv (rules fixed in README.md before any run)."""
import csv, json, os, sys
sys.path.insert(0, 'D:/498R/BanglaLPR_System/V5')
from lpr.vocab import norm_text
from lpr.metrics import mcnemar_exact
HERE = os.path.dirname(os.path.abspath(__file__))
LAB = sys.argv[1] if len(sys.argv) > 1 else 'labels.csv'
TAG = sys.argv[2] if len(sys.argv) > 2 else ''
rows = list(csv.DictReader(open(HERE + '/' + LAB, encoding='utf-8-sig')))
sure = [(int(r['photo']), r['plate_text']) for r in rows if r['confidence'] == 'sure']
unsure = [(int(r['photo']), r['plate_text']) for r in rows if r['confidence'] == 'unsure']
runs = {}
for k in ('V2_normal', 'V4_normal', 'V4_night', 'V5_normal', 'V5_night'):
    runs[k] = json.load(open(f'{HERE}/outputs/{k}.json', encoding='utf-8'))
def hit(run, p, t):
    return any(norm_text(x['text']) == norm_text(t) for x in run['photos'][str(p)]['plates'])
R = {k: [hit(v, p, t) for p, t in sure] for k, v in runs.items()}
U = {k: [hit(v, p, t) for p, t in unsure] for k, v in runs.items()}
dark = [runs['V5_normal']['photos'][str(p)]['scene_light'] < 60 for p, _ in sure]
plates = sorted({t for _, t in sure})
L = [f'Labels: `{LAB}`', '', f'| System, mode | Sure plates read exactly ({len(sure)}) | dark photos (mean grey < 60) | other photos | distinct plates read in every photo ({len(plates)}) | unsure plates = my guess ({len(unsure)}) | s per photo |',
     '|---|---|---|---|---|---|---|']
plates = sorted({t for _, t in sure})
for k, v in R.items():
    nd = sum(dark); dk = sum(a for a, d in zip(v, dark) if d); ot = sum(a for a, d in zip(v, dark) if not d)
    every = sum(all(a for (p, t), a in zip(sure, v) if t == pl) for pl in plates)
    L.append(f"| {k.replace('_', ', ')} | {sum(v)} ({100 * sum(v) / len(v):.1f} %) | {dk} / {nd} | {ot} / {len(v) - nd} | {every} | {sum(U[k])} | "
             f"{runs[k]['seconds'] / 98:.2f} |")
L += ['', '| Pair | only first right | only second right | exact McNemar p |', '|---|---|---|---|']
for a, b in (('V5_night', 'V4_night'), ('V5_normal', 'V4_normal'), ('V5_night', 'V2_normal'), ('V5_normal', 'V2_normal'), ('V4_night', 'V2_normal')):
    o1 = sum(x and not y for x, y in zip(R[a], R[b])); o2 = sum(y and not x for x, y in zip(R[a], R[b]))
    L.append(f'| {a} vs {b} | {o1} | {o2} | {mcnemar_exact(o1, o2):.3g} |')
L += ['', '## Per photo (sure plates)', '', '| Photo | Plate | ' + ' | '.join(R) + ' |', '|---|---|' + '---|' * len(R)]
for i, (p, t) in enumerate(sure):
    cells = []
    for k in R:
        got = [x['text'] for x in runs[k]['photos'][str(p)]['plates']]
        cells.append('right' if R[k][i] else ('wrong: ' + ' / '.join(got) if got else 'no plate'))
    L.append(f'| {p} | {t} | ' + ' | '.join(cells) + ' |')
open(HERE + f'/RESULTS_TABLE{TAG}.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L[:12]))
json.dump({'sure': R, 'unsure': U, 'sure_items': sure}, open(HERE + f'/scores{TAG}.json', 'w', encoding='utf-8'), ensure_ascii=False)
