"""Turn Claude's eye-check marks (checks/work/<vNN>_marks.txt) into a checks JSON for collect_night_plates.py.

Two stages, run for all videos in checks/work/:
  python marks_to_checks.py sheets <run root> <out dir>
      lists the "propagated" crops (members of an accepted group that were NOT shown on the check sheets and that the
      model read as exactly the accepted number) and draws them on sheets P<vNN>_NNN.jpg for one more eye check.
      Marks for those sheets go into checks/work/<vNN>_prop_marks.txt: "<sheet>:<cell> X" = leave this crop out.
      Every cell not marked X is accepted (each cell was looked at).
  python marks_to_checks.py checks <run root>
      writes checks/<video_id>__claude_checks.json (same format as the v01 file) from the marks + prop marks.

Mark meaning (see checks/work/README.txt):
  A  = the group reading is right for every shown crop except the excluded ones (-k)
  W  = the group reading is wrong; the number read by eye is given (crops with another reading get it too)
  N  = not a number plate (whole group = the shown crops only; N 2,3 = those crops)
  s<sheet>:<cell> N = small crop that is not a plate; lines starting with # are comments.
Check values written: same (reading == label), wrong + fix (Claude read the label; model reading differs), notplate.
"""
import glob
import json
import os
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORK = os.path.join(ROOT, 'checks', 'work')
sys.path.insert(0, HERE)
import vocab  # noqa: E402


def tidy(t):
    t = vocab.N(t or '')
    try:
        return vocab.tokens_to_text(vocab.text_tokens(t))
    except Exception:
        return t.strip()


def parse_marks(path):
    acc, notp, small = {}, {}, []
    for line in open(path, encoding='utf-8'):
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        m = re.match(r'^G([0-9]+) ([AWNZ])\s*(.*)$', line)
        if m:
            g, kind, rest = int(m.group(1)), m.group(2), m.group(3).strip()
            if kind == 'Z':
                raise SystemExit(f'{path}: G{g} still marked Z')
            if kind == 'N':
                notp[g] = [int(x) for x in rest.split(',')] if rest else None   # ASCII crop numbers
                continue
            excl = []
            # [0-9], not \d: \d also matches Bangla digits, so '...-৭৪৩০' would be read as an exclusion list
            mm = re.search(r'\s-([0-9]+(?:,[0-9]+)*)$', rest)
            if mm:
                excl = [int(x) for x in mm.group(1).split(',')]
                rest = rest[:mm.start()].strip()
            acc[g] = (kind, tidy(rest) if kind == 'W' else None, excl)
            continue
        m = re.match(r'^s([0-9]+):([0-9]+) N$', line)
        if m:
            small.append((int(m.group(1)), int(m.group(2))))
            continue
        raise SystemExit(f'{path}: cannot read line "{line}"')
    return acc, notp, small


def videos():
    for gf in sorted(glob.glob(os.path.join(WORK, 'groups', '*.groups.json'))):
        vid = os.path.basename(gf).split('.')[0]
        pre = vid[:3]
        mf = os.path.join(WORK, pre + '_marks.txt')
        if os.path.exists(mf):
            yield vid, pre, json.load(open(gf, encoding='utf-8')), json.load(
                open(os.path.join(WORK, 'sheet_index', pre + '_index.json'), encoding='utf-8')), parse_marks(mf)


def decide(G, index, pre, marks):
    """returns accepted {pid: (label, group, how)}, notplate {pid: group}, propagation candidates [(pid, label, g)]"""
    acc, notp, small = marks
    Gd = {g['g']: g for g in G}
    shown = {}                                    # (group, k) -> pid from the sheet index (big sheets)
    for key, pid in index.items():
        m = re.match(rf'^{pre}_b\d+:G(\d+)\.(\d+)$', key)
        if m:
            shown[(int(m.group(1)), int(m.group(2)))] = pid
    ok, bad, cand = {}, {}, []
    for g, (kind, fix, excl) in acc.items():
        grp = Gd[g]
        label = tidy(grp['text']) if kind == 'A' else fix
        ks = sorted(k for (gg, k) in shown if gg == g)
        shown_ids = {shown[(g, k)] for k in ks}
        for k in ks:
            if k not in excl:
                ok[shown[(g, k)]] = (label, g, f'G{g}.{k} shown on check sheet ({kind})')
        for mbr in grp['members']:
            if mbr['id'] not in shown_ids and tidy(mbr['text']) == label:
                cand.append((mbr['id'], label, g))
    for g, ks in notp.items():
        for k in (ks or [k for (gg, k) in shown if gg == g]):
            bad[shown[(g, k)]] = f'G{g}.{k}'
    for s, c in small:
        bad[index[f'{pre}_s{s:03d}:{c}']] = f's{s:03d}:{c}'
    clash = set(ok) & set(bad)
    if clash:
        raise SystemExit(f'{pre}: crops both accepted and not-a-plate: {sorted(clash)[:5]}')
    return ok, bad, cand


def stage_sheets(run_root, out):
    os.makedirs(out, exist_ok=True)
    F = 'C:/Windows/Fonts/Nirmala.ttc'
    ft, fs = ImageFont.truetype(F, 13, index=0), ImageFont.truetype(F, 15, index=0)
    CW, CH, IH, COLS, ROWS = 260, 190, 150, 5, 6
    for vid, pre, G, index, marks in videos():
        _, _, cand = decide(G, index, pre, marks)
        cand.sort(key=lambda x: (x[2], x[0]))
        # keep the sheets already checked: only crops not on any earlier P sheet go on new sheets after them
        pidx_f = os.path.join(WORK, 'sheet_index', f'P{pre}_index.json')
        sheet_index = json.load(open(pidx_f, encoding='utf-8')) if os.path.exists(pidx_f) else {}
        seen = set(sheet_index.values())
        first = max([int(k.split(':')[0].split('_')[1]) for k in sheet_index] or [0])
        n_all, cand = len(cand), [c for c in cand if c[0] not in seen]
        per = COLS * ROWS
        for s in range(0, len(cand), per):
            part = cand[s:s + per]
            sid = f'P{pre}_{first + s // per + 1:03d}'
            img = Image.new('RGB', (CW * COLS, CH * ((len(part) + COLS - 1) // COLS)), 'white')
            d = ImageDraw.Draw(img)
            last, tint = None, 0
            for i, (pid, label, g) in enumerate(part):
                if g != last:
                    tint, last = 1 - tint, g
                x, y = (i % COLS) * CW, (i // COLS) * CH
                d.rectangle([x, y, x + CW - 1, y + CH - 1], fill=(255, 255, 255) if tint else (226, 236, 250),
                            outline=(170, 170, 170))
                c = cv2.imdecode(np.fromfile(os.path.join(run_root, vid, 'night_plates', 'plates', pid + '.jpg'),
                                             np.uint8), 1)
                sc = min(IH / c.shape[0], (CW - 8) / c.shape[1])
                c = cv2.resize(c, (max(1, int(c.shape[1] * sc)), max(1, int(c.shape[0] * sc))),
                               interpolation=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA)
                img.paste(Image.fromarray(c[:, :, ::-1]), (x + 4, y + 2))
                d.text((x + 4, y + IH + 3), f'{i + 1}  G{g}', font=fs, fill=(150, 0, 0))
                d.text((x + 70, y + IH + 4), label, font=ft, fill=(0, 0, 0))
                sheet_index[f'{sid}:{i + 1}'] = pid
            img.save(os.path.join(out, sid + '.jpg'), quality=88)
        json.dump(sheet_index, open(pidx_f, 'w'), indent=0)
        print(vid, n_all, 'propagated crops,', len(cand), 'new ->', (len(cand) + per - 1) // per,
              f'new sheets (from P{pre}_{first + 1:03d})')


def stage_checks():
    for vid, pre, G, index, marks in videos():
        ok, bad, cand = decide(G, index, pre, marks)
        pidx_f = os.path.join(WORK, 'sheet_index', f'P{pre}_index.json')
        pm_f = os.path.join(WORK, pre + '_prop_marks.txt')
        if cand and not (os.path.exists(pidx_f) and os.path.exists(pm_f)):
            raise SystemExit(f'{pre}: propagated crops not checked yet (run "sheets", then write {pm_f})')
        rejected = set()
        if cand:
            pidx = json.load(open(pidx_f, encoding='utf-8'))
            for line in open(pm_f, encoding='utf-8'):
                line = line.split('#', 1)[0].strip()
                if line:
                    m = re.match(r'^(P\w+_\d+:\d+) X$', line)
                    if not m:
                        raise SystemExit(f'{pm_f}: cannot read "{line}"')
                    rejected.add(pidx[m.group(1)])
            unseen = [c[0] for c in cand if c[0] not in set(pidx.values())]
            if unseen:
                raise SystemExit(f'{pre}: {len(unseen)} propagated crops are on no P sheet yet (run "sheets")')
        recs = [json.loads(l) for l in open(os.path.join(RUN_ROOT, vid, 'night_plates', 'records.jsonl'),
                                            encoding='utf-8') if l.strip()]
        text = {p['id']: p['text'] for r in recs for p in r['plates']}
        notes = {}
        at = '2026-12-05T00:00:00.000Z'
        for pid, (label, g, how) in ok.items():
            same = tidy(text[pid]) == label
            notes[pid] = {'check': 'same' if same else 'wrong', 'fix': '' if same else label,
                          'note': f'[Claude check] {how}; every character read in the crop', 'at': at, 'group': g}
        for pid, label, g in cand:
            if pid not in rejected:
                notes[pid] = {'check': 'same', 'fix': '',
                              'note': f'[Claude check] G{g} member not on the check sheet, same reading as the group; '
                                      f'eye-checked on the propagation sheet', 'at': at, 'group': g}
        for pid, where in bad.items():
            notes[pid] = {'check': 'notplate', 'fix': '', 'note': f'[Claude check] {where} not a number plate',
                          'at': at}
        out = {'video_id': vid, 'checked_by': 'Claude (eye check of plate crops grouped by car, 5 Dec 2026)',
               'rule': 'same = every character readable in the crop and equal to the reading; wrong = the model '
                       'reading is wrong and fix is the number Claude read in this crop (or in the clear crops of '
                       'the same car shown with it); notplate = box is not a number plate; plates not listed = not sure',
               'notes': notes}
        dst = os.path.join(ROOT, 'checks', f'{vid}__claude_checks.json')
        json.dump(out, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        n = lambda c: sum(x['check'] == c for x in notes.values())  # noqa: E731
        print(f'{vid}: same {n("same")}, wrong+fix {n("wrong")}, notplate {n("notplate")} '
              f'(propagated accepted {len(cand) - len(rejected & {c[0] for c in cand})} of {len(cand)})')


if __name__ == '__main__':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    RUN_ROOT = sys.argv[2]
    if sys.argv[1] == 'sheets':
        stage_sheets(sys.argv[2], sys.argv[3])
    else:
        stage_checks()
