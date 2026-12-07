"""Step 5: one results table from the per-item files of the proof run (proof_run.py). Rules: PROOF_RULES.md.

  python combine.py   -> RESULTS.md, results.json

Every comparison is paired on the same items: Wilson 95 % CI per rate, exact McNemar (two-sided binomial on the
items where exactly one system is right). Main rows and main pairs are the ones fixed in PROOF_RULES.md.
"""
import csv
import json
import math
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'results')
SYS = 'D:/498R/BanglaLPR_System'
NAMES = {'V2': 'V2', f'{SYS}/V4': 'V4', f'{SYS}/V4+night': 'V4 night', f'{SYS}/V5': 'V5', f'{SYS}/V5+night': 'V5 night'}
ORDER = ['V2', 'V4', 'V4 night', 'V5', 'V5 night']
PAIRS = [('V5 night', 'V2', 'main 1'), ('V5 night', 'V4 night', 'main 2'), ('V5', 'V4', ''), ('V4 night', 'V2', ''),
         ('V5', 'V2', '')]


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load(job, kind):
    """{system: {item_id: row}} over the three code-root runs of one job"""
    out, meta = {}, {}
    for code in ('V3', 'V4', 'V5'):
        d = os.path.join(R, code, f'{job}_{code}')
        f = os.path.join(d, 'per_crop.csv' if kind == 'crops' else 'per_plate.csv')
        rows = list(csv.DictReader(open(f, encoding='utf-8-sig')))
        S = json.load(open(os.path.join(d, 'summary.json'), encoding='utf-8')) if os.path.exists(
            os.path.join(d, 'summary.json')) else {}
        for raw in S.get('systems', []) or [k[:-6] for k in rows[0] if k.endswith(' right')]:
            nm = NAMES[raw]
            meta[nm] = S
            out[nm] = {}
            for r in rows:
                key = r['file'] if kind == 'crops' else r['plate_id']
                if kind == 'crops':
                    v = {'right': r[f'{raw} right'] == '1', 'text': r[f'{raw} text']}
                elif kind == 'nlpd':
                    v = {'found': r[f'{raw}|found'] == '1', 'e2e': r.get(f'{raw}|whole_photo_right') == '1',
                         'crop': r.get(f'{raw}|crop_right') == '1', 'text': r.get(f'{raw}|whole_photo_text', '')}
                else:
                    v = {'found': r[f'{raw} found'] == '1', 'text': r[f'{raw} text']}
                out[nm][key] = {**r, **v}
    return out, meta


def compare(res, items, field):
    """res {system: {id: row}}, items = list of ids -> rates + pairs"""
    rates = {}
    for nm in ORDER:
        if nm in res:
            k = sum(res[nm][i][field] for i in items)
            rates[nm] = {'k': k, 'n': len(items), 'pct': round(100 * k / len(items), 2) if items else None,
                         'ci95': wilson(k, len(items))}
    pairs = []
    for a, b, tag in PAIRS:
        if a in res and b in res:
            only_a = sum(res[a][i][field] and not res[b][i][field] for i in items)
            only_b = sum(res[b][i][field] and not res[a][i][field] for i in items)
            pairs.append({'a': a, 'b': b, 'tag': tag, 'only_a': only_a, 'only_b': only_b,
                          'p': round(mcnemar(only_a, only_b), 4)})
    return {'n': len(items), 'rates': rates, 'pairs': pairs}


def main():
    out = {'date': time.strftime('%Y-%m-%d %H:%M'), 'rules': 'PROOF_RULES.md', 'sets': {}}
    # ---------------- T1: reading of the YouTube test crops (scored = crops with a Yes label)
    for job, title in (('T1', 'T1 YouTube test crops, exact reading (Yes labels)'),
                       ('T1p', 'T1 secondary: Partly counted as Yes (all 171 crops)')):
        res, meta = load(job, 'crops')
        any_sys = res['V2']
        scored = [i for i, r in any_sys.items() if r['label']]
        groups = {'MAIN: checked on the sheets (not propagated)': [i for i in scored if any_sys[i]['propagated'] == '0'],
                  'all scored crops': scored,
                  'cap4 (max 4 crops per car)': [i for i in scored if any_sys[i]['in_cap4'] == '1'],
                  'crop < 100 px wide': [i for i in scored if int(any_sys[i]['width']) < 100]}
        for v in sorted({any_sys[i]['video_id'] for i in scored}):
            groups[v] = [i for i in scored if any_sys[i]['video_id'] == v]
        out['sets'][job] = {'title': title, 'groups': {g: compare(res, ids, 'right') for g, ids in groups.items()},
                            'ms_note': 'reading only'}
        if job == 'T1':
            ex = {'V2 wrong, V5 night right': [], 'V2 right, V5 night wrong': []}
            for i in groups['all scored crops']:
                a, b = res['V2'][i], res['V5 night'][i]
                if a['right'] != b['right']:
                    ex['V2 wrong, V5 night right' if b['right'] else 'V2 right, V5 night wrong'].append(
                        {'crop': i, 'video': a['video_id'], 'label': a['label'], 'V2': a['text'], 'V5 night': b['text']})
            examples = ex   # plate texts of YouTube cars: team-only file, kept out of RESULTS.md / results.json
            out['sets'][job]['differences_V2_vs_V5night'] = {k: len(v) for k, v in ex.items()}
    # ---------------- T2: NightLPD-BD test split
    res, meta = load('T2', 'nlpd')
    a0 = res['V2']
    allp = list(a0)
    readable = [i for i in allp if a0[i].get('readable') in ('yes', 'partly')]
    groups_f = {'all test plates': allp, 'dark photos (grey < 60)': [i for i in allp if float(a0[i]['grey']) < 60],
                'small plate (< 100 px)': [i for i in allp if float(a0[i]['box_w']) < 100]}
    out['sets']['T2'] = {
        'title': 'T2 NightLPD-BD test split (60 photos)',
        'found': {g: compare(res, ids, 'found') for g, ids in groups_f.items()},
        'e2e': {'MAIN: readable plates, found and read exactly': compare(res, readable, 'e2e'),
                'readable plates, Yes only': compare(res, [i for i in readable if a0[i]['readable'] == 'yes'], 'e2e'),
                'readable plates in dark photos': compare(res, [i for i in readable if float(a0[i]['grey']) < 60], 'e2e')},
        'crop_reading': {'readable plates, reading the authors\' box': compare(res, readable, 'crop')},
        'extra_boxes_60_photos': {nm: m.get('detection', {}).get(next(k for k, v in NAMES.items() if v == nm), {}).get('extra_boxes')
                                  for nm, m in meta.items()}}
    # ---------------- T3: finding on the hand-boxed 4K frames
    res, meta = load('T3', 'frames')
    a0 = res['V2']
    allp = list(a0)
    groups = {'MAIN: all plates': allp, 'dark frames (grey < 60)': [i for i in allp if a0[i]['dark'] == '1'],
              'plate < 32 px wide': [i for i in allp if int(a0[i]['box_w']) < 32],
              'plate < 100 px wide': [i for i in allp if int(a0[i]['box_w']) < 100],
              'plate >= 100 px wide': [i for i in allp if int(a0[i]['box_w']) >= 100]}
    for v in ('v05', 'v07', 'v08'):
        groups[v] = [i for i in allp if a0[i]['frame'].startswith(v)]
    extra, ms = {}, {}
    for nm, m in meta.items():
        raw = next(k for k, v in NAMES.items() if v == nm)
        extra[nm] = m.get('extra_boxes_per_frame', {}).get(raw)
        ms[nm] = m.get('ms_per_frame', {}).get(raw)
    out['sets']['T3'] = {'title': 'T3 150 hand-boxed 4K test frames, plates found (IoU 0.5)',
                         'groups': {g: compare(res, ids, 'found') for g, ids in groups.items()},
                         'extra_boxes_per_frame': extra, 'ms_per_frame': ms}
    json.dump(out, open(os.path.join(HERE, 'results.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    write_md(out)
    L = ['# T1 crops where V2 and V5 night mode differ (TEAM ONLY: plate texts of YouTube cars, do not upload)', '']
    for k, lst in examples.items():
        L.append(f"**{k}: {len(lst)}**")
        L += [f"- {e['crop']} ({e['video']}): label {e['label']} · V2 {e['V2'] or '-'} · V5 night {e['V5 night'] or '-'}"
              for e in lst]
        L.append('')
    open(os.path.join(HERE, 'T1_differences_team_only.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print(open(os.path.join(HERE, 'RESULTS.md'), encoding='utf-8').read())


def fp(p):
    return '< 0.001' if p < 0.001 else f'{p:.3g}'


def row(name, c):
    cells = []
    for nm in ORDER:
        x = c['rates'].get(nm)
        cells.append(f"{x['pct']:.2f} % ({x['k']}/{x['n']}) [{x['ci95'][0]}-{x['ci95'][1]}]" if x and x['n'] else
                     ('no items' if x else ''))
    pr = '; '.join(f"{p['a']} vs {p['b']}: +{p['only_a']}/-{p['only_b']}, p {fp(p['p'])}" for p in c['pairs'] if p['tag'])
    return f"| {name} | " + ' | '.join(cells) + f" | {pr} |"


def write_md(o):
    L = [f"# Step 5 results: V2 vs V4 vs V5 on T1–T3 ({o['date']})", '',
         'One run, rules fixed before it (`PROOF_RULES.md`). **Test labels by Claude (AI), not the team** '
         '(one blind labeller per set). Rates with Wilson 95 % CI; pairs = exact McNemar on the same items '
         '(+a/-b = items only the first / only the second system got right). "Better" only if p < 0.05.', '',
         'Main pairs: **main 1 = V5 night mode vs V2**, **main 2 = V5 night mode vs V4 night mode**.', '']
    head = '| | ' + ' | '.join(ORDER) + ' | main pairs |'
    sep = '|---|' + '---|' * len(ORDER) + '---|'
    L += ['## Main table', '', head, sep]
    t1 = o['sets']['T1']['groups']['MAIN: checked on the sheets (not propagated)']
    L.append(row('**T1** reading, crops checked on the sheets', t1))
    L.append(row('**T2** end-to-end, readable test plates', o['sets']['T2']['e2e']['MAIN: readable plates, found and read exactly']))
    L.append(row('**T3** plates found, all 225', o['sets']['T3']['groups']['MAIN: all plates']))
    L += ['', '## All pairs of the main rows', '']
    for nm, c in (('T1', t1), ('T2', o['sets']['T2']['e2e']['MAIN: readable plates, found and read exactly']),
                  ('T3', o['sets']['T3']['groups']['MAIN: all plates'])):
        L.append(f"- **{nm}**: " + '; '.join(f"{p['a']} vs {p['b']} +{p['only_a']}/-{p['only_b']} (p {fp(p['p'])})"
                                            for p in c['pairs']))
    for key in ('T1', 'T1p'):
        s = o['sets'][key]
        L += ['', f"## {s['title']}", '', head, sep]
        L += [row(g, c) for g, c in s['groups'].items()]
    s = o['sets']['T2']
    L += ['', f"## {s['title']}", '', head, sep]
    L += [row('found: ' + g, c) for g, c in s['found'].items()]
    L += [row('end-to-end: ' + g, c) for g, c in s['e2e'].items()]
    L += [row('reading: ' + g, c) for g, c in s['crop_reading'].items()]
    L.append('')
    L.append('Boxes that match no authors\' box, 60 photos (mostly unlabelled plates, see the scorer note): ' +
             ', '.join(f'{k} {v}' for k, v in s['extra_boxes_60_photos'].items()))
    s = o['sets']['T3']
    L += ['', f"## {s['title']}", '', head, sep]
    L += [row(g, c) for g, c in s['groups'].items()]
    L.append('')
    L.append('Boxes that match no hand box, per frame: ' + ', '.join(f'{k} {v}' for k, v in s['extra_boxes_per_frame'].items()))
    L.append('ms per 4K frame (PC GPU): ' + ', '.join(f'{k} {v}' for k, v in s['ms_per_frame'].items()))
    d = o['sets']['T1'].get('differences_V2_vs_V5night', {})
    L += ['', '## T1 crops where V2 and V5 night mode differ (all scored crops)', '',
          ', '.join(f'{k}: {v}' for k, v in d.items()) + '. The crops and texts are in `T1_differences_team_only.md` '
          '(team only: YouTube licence).', '']
    open(os.path.join(HERE, 'RESULTS.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
