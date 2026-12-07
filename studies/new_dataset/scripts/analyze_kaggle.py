"""Check and extend the Kaggle results of the new-dataset study (run 23 Nov 2026, Kaggle T4 x2).

1. Re-builds results/RESULTS.md here from the downloaded run files (report.py, same code as on Kaggle) and compares
   it with the RESULTS.md that Kaggle wrote.
2. Extra statistics that treat the PLATE (not the crop) as the unit, because the fair test has 974 crops of 268
   plates (Roboflow copies):
   * V2-style vote vs each single reader: paired difference of per-plate accuracy, 95 % cluster bootstrap CI
     (resample plates, 5,000 draws, seed 42)
   * published split, char-YOLOv8n: crops whose plate number is in its own train split ("seen") vs not ("unseen"),
     real crops only: difference with a 95 % plate bootstrap CI
   * per source (bd-lpr / blpd) for every reader and the vote
Writes results/extra_stats.json and prints a summary.
Usage: <_dataset_build venv python> analyze_kaggle.py
"""
import csv
import json
import os
import random
import subprocess
import sys
from collections import defaultdict

sys.stdout.reconfigure(encoding='utf-8')
R = 'D:/498R/NewData_Training'
K = f'{R}/kaggle/After Train/extracted'
sys.path.insert(0, f'{R}/kit')
import metrics  # noqa: E402
import vocab  # noqa: E402

# ---- 1. rebuild the report here and compare
env = dict(os.environ, NDT_RUNS=f'{K}/runs', NDT_OUT=f'{R}/results', NDT_DATA=f'{R}/data', PYTHONIOENCODING='utf-8')
subprocess.run([sys.executable, f'{R}/scripts/report.py'], env=env, check=True, capture_output=True)
a = open(f'{R}/results/RESULTS.md', encoding='utf-8').read().replace('\r', '')
b = open(f'{K}/results/RESULTS.md', encoding='utf-8').read().replace('\r', '')
print('RESULTS.md rebuilt here == Kaggle RESULTS.md:', a == b)


def rcsv(p):
    return list(csv.DictReader(open(p, encoding='utf-8-sig')))


def ok(p, t):
    return vocab.norm_text(p or '') == vocab.norm_text(t)


meta = {r['file']: r for r in rcsv(f'{R}/data/fair/ocr/test.csv')}
READERS = ['chars_v8n', 'chars_v10n', 'lpnr_v12n', 'crnn', 'svtrv2_t_msr', 'svtrv2_s_msr']
P = {n: {r['file']: r for r in rcsv(f'{K}/runs/fair/{n}/ocr_preds_test.csv')} for n in READERS}
files = sorted(meta)
res = json.load(open(f'{K}/results/results.json', encoding='utf-8'))
vote_readers, tie = res['vote']['readers'], res['vote']['tie_reader']
vote = {f: metrics.fuse([(n, P[n][f]['pred'], float(P[n][f].get('conf') or 0)) for n in vote_readers],
                        'MV-BM+format', best_model=tie) for f in files}
right = {n: {f: ok(P[n][f]['pred'], meta[f]['text']) for f in files} for n in READERS}
right['vote'] = {f: ok(vote[f], meta[f]['text']) for f in files}
vote_exact = 100 * sum(right['vote'].values()) / len(files)
print(f'vote recomputed: {vote_exact:.2f} % (Kaggle report: {res["vote"]["test_exact"]} %)')

plates = defaultdict(list)
for f in files:
    plates[vocab.norm_text(meta[f]['text'])].append(f)
plist = list(plates.values())


def per_plate(sys_name, fs):
    return sum(right[sys_name][f] for f in fs) / len(fs)


def boot_diff(a_name, b_name, groups, draws=5000):
    d = [per_plate(a_name, g) - per_plate(b_name, g) for g in groups]
    rng = random.Random(42)
    m = []
    for _ in range(draws):
        s = [d[rng.randrange(len(d))] for _ in d]
        m.append(100 * sum(s) / len(s))
    m.sort()
    return round(100 * sum(d) / len(d), 2), round(m[int(0.025 * draws)], 2), round(m[int(0.975 * draws) - 1], 2)


out = {'report_identical': a == b, 'vote_recomputed_exact': round(vote_exact, 2), 'plates': len(plist),
       'vote_vs_single_per_plate': {}, 'by_source': {}}
for n in READERS:
    out['vote_vs_single_per_plate'][n] = dict(zip(('diff_pts', 'ci_lo', 'ci_hi'), boot_diff('vote', n, plist)))
for src in ('bd-lpr', 'blpd'):
    fs = [f for f in files if meta[f]['source'] == src]
    out['by_source'][src] = {n: dict(crops=len(fs), exact=round(100 * sum(right[n][f] for f in fs) / len(fs), 2))
                             for n in READERS + ['vote']}

# ---- published split: seen vs unseen (real crops), plate bootstrap
pub_train = {vocab.norm_text(r['text']) for r in rcsv(f'{R}/data/published/ocr/train.csv')}
pmeta = {r['file']: r for r in rcsv(f'{R}/data/published/ocr/test.csv')}
pp = rcsv(f'{K}/runs/published/chars_v8n/ocr_preds_test.csv')
grp = {'seen': defaultdict(list), 'unseen': defaultdict(list)}
for r in pp:
    m = pmeta[r['file']]
    if m['label_source'] != 'human':
        continue
    t = vocab.norm_text(r['true'])
    grp['seen' if t in pub_train else 'unseen'][t].append(ok(r['pred'], r['true']))


def crop_and_plate(g):
    crops = [x for v in g.values() for x in v]
    per = [sum(v) / len(v) for v in g.values()]
    return round(100 * sum(crops) / len(crops), 2), round(100 * sum(per) / len(per), 2), len(crops), len(per)


rng = random.Random(42)
S = [sum(v) / len(v) for v in grp['seen'].values()]
U = [sum(v) / len(v) for v in grp['unseen'].values()]
diffs = []
for _ in range(5000):
    s = [S[rng.randrange(len(S))] for _ in S]
    u = [U[rng.randrange(len(U))] for _ in U]
    diffs.append(100 * (sum(s) / len(s) - sum(u) / len(u)))
diffs.sort()
out['published_seen_vs_unseen_real'] = dict(
    seen=dict(zip(('crop_exact', 'plate_exact', 'crops', 'plates'), crop_and_plate(grp['seen']))),
    unseen=dict(zip(('crop_exact', 'plate_exact', 'crops', 'plates'), crop_and_plate(grp['unseen']))),
    plate_diff_pts=round(100 * (sum(S) / len(S) - sum(U) / len(U)), 2),
    ci95=[round(diffs[125], 2), round(diffs[4874], 2)])
json.dump(out, open(f'{R}/results/extra_stats.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
