"""results/lowlight_eval.json (+ run 1) -> results/LOWLIGHT_RESULTS.md. Numbers are copied from the json, nothing typed.

  D:/498R/_dataset_build/venv/Scripts/python.exe tools/lowlight_report.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(os.path.dirname(HERE), 'results')


def row(name, r):
    def f(sub):
        x = r[sub]
        return f"{x['found']}/{x['plates']} ({x['found_%']} %)" if x['plates'] else '–'
    return (f"| {name} | {f('ours_night')} | {f('nlpd')} | {f('night_dark')} | {f('nlpd_small')} | {f('ours_all')} "
            f"| {r['ours_all']['extra']} | {r['nlpd']['extra']} |")


HEAD = ('| System | Our night photos | NightLPD-BD | Dark night photos (step runs) | NightLPD-BD small plates | '
        'All our photos | Extra boxes, ours | Extra boxes, NightLPD-BD |\n|---|---|---|---|---|---|---|---|')


def main():
    d = json.load(open(os.path.join(R, 'lowlight_eval.json'), encoding='utf-8'))
    v, pick = d['val'], d['picked_on_val']
    names = ['V3'] + sorted([n for n in v if n != 'V3'], key=lambda n: (-v[n]['night_found'], v[n]['ours_all']['extra']))
    fams = ['gamma', 'gamma2', 'zoom960', 'zoom1152', 'zoomgamma', 'zoom+gamma', 'tiles', 'tilesgamma']
    show = ['V3', pick] + [n for f in fams for n in (f'+{f}|dark|0.25', f'+{f}|miss|0.25') if n in v and n != pick]
    vp = d['val_photos']
    out = [f"# V4 dark photos: what helps the model FIND plates? ({d['date']})", '',
           'Made by `tools/lowlight_eval.py` (choices on val, test once) and `tools/lowlight_report.py`.',
           'Found = a box with IoU >= 0.5 on the plate. "Dark" = mean grey of the photo < 60: what the app can see, so the '
           'step runs only there. Night photos lit by a flash are night but not dark; the step does not run on them.', '',
           f"Val photos: {vp['ours']} of ours ({vp['ours_night']} night), {vp['nlpd']} NightLPD-BD; the dark trigger "
           f"fired on {vp['dark_trigger']} photos ({vp['day_dark_trigger']} of them day photos).", '',
           f"**Rule fixed before looking:** {d['rule']}. **Picked on val: `{pick}`** = the main detector again at input "
           'size 960 on dark photos, boxes with confidence >= 0.25 added.', '',
           '## Val (candidates; plates found)', '', HEAD]
    out += [row(n, v[n]) for n in show]
    out += ['', 'Names: `+<step>|<when>|<confidence>`; gamma = brightened copy, zoom960/1152 = bigger input size, tiles = '
            '2 x 2 slices, when = dark / miss (nothing found) / darkmiss. Every gamma variant found exactly the same '
            'plates as V3: **brightening a dark photo did not help the model find plates.**', '']
    if 'test' in d:
        t = d['test']
        p = t['paired_night_test']
        out += [f"## Test (run once, {d.get('test_date', '')})", '', HEAD, row('V3', t['V3']), row(pick + ' (V4)', t[pick]), '',
                f"Paired on the {p['plates']} night test plates: found only by V4 **{p['only_v4_found']}**, only by V3 "
                f"**{p['only_v3_found']}**, exact McNemar p = **{p['p_mcnemar']}**.", '']
    r1 = os.path.join(R, 'lowlight_eval_run1_all_night_as_dark.json')
    if os.path.exists(r1):
        d1 = json.load(open(r1, encoding='utf-8'))
        t1 = d1.get('test', {})
        p1 = t1.get('paired_dark_test')
        out += ['## Run 1 (kept, not used)', '',
                'The first run switched the step on for EVERY night photo (all NightLPD-BD and NightLPBD photos), which the '
                'app cannot know: a phone sees only how dark the picture is. It picked `' + d1['picked_on_val'] + '`.'
                + (f" Its test: night plates found only by it {p1['only_v4_found']}, only by V3 {p1['only_v3_found']}, "
                   f"p = {p1['p_mcnemar']}." if p1 else ''),
                'Files: `lowlight_eval_run1_all_night_as_dark.json`, `lowlight_eval_run1_val.log`, `lowlight_eval_run1_test.log`.', '']
    out += ['## What this means for the app', '',
            '- A brighter picture is for the **person** (Bright view helps aim), not for the model.',
            '- What the model needs at night is **light on the plate** and **more pixels on far plates**: V4 switches the '
            'phone light on by itself, raises the exposure, focuses on the plate, tells the user to move closer, and on dark '
            'photos looks again at a bigger size (dark zoom).',
            '- Reading (the text) is not scored here: NightLPD-BD has no typed texts yet. V4 reads with the same readers as V3.',
            '- The light, exposure and focus controls cannot be measured on stored photos; they need the night walk with '
            'Light Off / Auto pairs (`V3/tools/night_test.py walk`).']
    open(os.path.join(R, 'LOWLIGHT_RESULTS.md'), 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
