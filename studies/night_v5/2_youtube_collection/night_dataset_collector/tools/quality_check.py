"""Quality pass over the collected plates that Claude accepted: is EVERY character readable in this crop by itself?

The eye check accepted crops by car (group): the number is known from the clear crops of the same car. Some accepted
crops are blurred, washed out or cut, so the crop alone does not show every character. This pass splits them:
  clear = every character readable in the crop          -> stays in labels.csv / all_plates.csv
  hard  = label known from the same car, crop not fully readable (blur, faint or overexposed line, cut or covered
          character)                                    -> hard_labels.csv (training only, never test)

  python quality_check.py sheets <out dir>    draws Q<vNN>_NNN.jpg (6 x 6 cells, sorted by label) for the plates with
                                              checked_by = claude in videos/*/labels.csv; writes checks/work/sheet_index/
                                              Q<vNN>_index.json (kept if it exists, so marks stay valid)
  python quality_check.py apply               reads checks/work/<vNN>_quality_marks.txt ("<sheet>:<cell> H" = hard) and
                                              writes "quality": "clear"/"hard" into checks/<video_id>__claude_checks.json
Run "apply" again after marks_to_checks.py "checks" (that rebuilds the json). Then run collect_night_plates.py.
"""
import csv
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


def collected():
    for d in sorted(glob.glob(os.path.join(ROOT, 'videos', 'v*'))):
        vid = os.path.basename(d)
        rows = [r for r in csv.DictReader(open(os.path.join(d, 'labels.csv'), encoding='utf-8-sig'))
                if r['checked_by'] == 'claude']
        # hard crops already moved out of labels.csv by an earlier collect run are still in hard_labels.csv
        hp = os.path.join(d, 'hard_labels.csv')
        if os.path.exists(hp):
            rows += [r for r in csv.DictReader(open(hp, encoding='utf-8-sig')) if r['checked_by'] == 'claude']
        yield vid, d, rows


def sheets(out):
    os.makedirs(out, exist_ok=True)
    F = 'C:/Windows/Fonts/Nirmala.ttc'
    fs, ft = ImageFont.truetype(F, 15, index=0), ImageFont.truetype(F, 13, index=0)
    CW, IH, CH, COLS, ROWS = 215, 128, 152, 6, 6
    per = COLS * ROWS
    for vid, d, rows in collected():
        pre = vid[:3]
        f_idx = os.path.join(WORK, 'sheet_index', f'Q{pre}_index.json')
        if os.path.exists(f_idx):
            print(vid, 'index exists, not redrawn')
            continue
        rows.sort(key=lambda r: (r['text_bangla'], -int(r['plate_w_px']), r['plate_id']))
        index = {}
        for s in range(0, len(rows), per):
            part = rows[s:s + per]
            sid = f'Q{pre}_{s // per + 1:03d}'
            img = Image.new('RGB', (CW * COLS, CH * ((len(part) + COLS - 1) // COLS)), 'white')
            dr = ImageDraw.Draw(img)
            last, tint = None, 0
            for i, r in enumerate(part):
                if r['text_bangla'] != last:
                    tint, last = 1 - tint, r['text_bangla']
                x, y = (i % COLS) * CW, (i // COLS) * CH
                dr.rectangle([x, y, x + CW - 1, y + CH - 1], fill=(255, 255, 255) if tint else (226, 236, 250),
                             outline=(170, 170, 170))
                p = os.path.join(d, r['image'])
                if not os.path.exists(p):
                    p = os.path.join(d, r['image'].replace('plates/', 'hard_plates/', 1))
                c = cv2.imdecode(np.fromfile(p, np.uint8), 1)
                sc = min(IH / c.shape[0], (CW - 8) / c.shape[1])
                c = cv2.resize(c, (max(1, int(c.shape[1] * sc)), max(1, int(c.shape[0] * sc))),
                               interpolation=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA)
                img.paste(Image.fromarray(c[:, :, ::-1]), (x + 4, y + 2))
                dr.text((x + 4, y + IH + 4), str(i + 1), font=fs, fill=(150, 0, 0))
                dr.text((x + 30, y + IH + 5), r['text_bangla'], font=ft, fill=(0, 0, 0))
                index[f'{sid}:{i + 1}'] = r['plate_id']
            img.save(os.path.join(out, sid + '.jpg'), quality=90)
        json.dump(index, open(f_idx, 'w'), indent=0)
        print(vid, len(rows), 'crops ->', (len(rows) + per - 1) // per, 'sheets')


def apply():
    for f_idx in sorted(glob.glob(os.path.join(WORK, 'sheet_index', 'Qv*_index.json'))):
        pre = os.path.basename(f_idx)[1:4]
        idx = json.load(open(f_idx, encoding='utf-8'))
        mf = os.path.join(WORK, f'{pre}_quality_marks.txt')
        if not os.path.exists(mf):
            raise SystemExit(f'{mf} missing: look at the Q{pre} sheets first')
        hard = set()
        for line in open(mf, encoding='utf-8'):
            line = line.split('#', 1)[0].strip()
            if line:
                m = re.match(r'^(Q\w+_[0-9]+:[0-9]+) H$', line)
                if not m or m.group(1) not in idx:
                    raise SystemExit(f'{mf}: cannot read "{line}"')
                hard.add(idx[m.group(1)])
        cf = glob.glob(os.path.join(ROOT, 'checks', f'{pre}_*__claude_checks.json'))
        if len(cf) != 1:
            raise SystemExit(f'{pre}: expected one checks json, found {cf}')
        j = json.load(open(cf[0], encoding='utf-8'))
        notes = j['notes']
        # plates of groups moved to "not sure" after the Q sheets were drawn are no longer in the json: skip them
        gone = [pid for pid in idx.values() if pid not in notes]
        unseen = [pid for pid, n in notes.items() if n.get('check') in ('same', 'wrong') and pid not in set(idx.values())]
        if unseen:   # e.g. v01: Claude "wrong" suggestions or marks the user overrode; the collector leaves them out
            print(f'  note {pre}: {len(unseen)} Claude same/wrong marks are on no Q sheet -> collector leaves them out')
        for pid in idx.values():
            if pid in notes:
                notes[pid]['quality'] = 'hard' if pid in hard else 'clear'
        j['quality_rule'] = ('quality clear = every character readable in this crop by itself; hard = number known '
                             'from the clear crops of the same car, but this crop alone is blurred, washed out, cut or '
                             'covered (training only). Quality pass by Claude, 5 Dec 2026.')
        json.dump(j, open(cf[0], 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        q = [n['quality'] for n in notes.values() if 'quality' in n]
        print(f'{os.path.basename(cf[0])}: {q.count("clear")} clear, {q.count("hard")} hard'
              + (f' ({len(gone)} sheet crops no longer accepted)' if gone else ''))


if __name__ == '__main__':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    sheets(sys.argv[2]) if sys.argv[1] == 'sheets' else apply()
