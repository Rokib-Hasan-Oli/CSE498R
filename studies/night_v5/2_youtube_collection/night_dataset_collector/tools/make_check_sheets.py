"""Check sheets for Claude's eye check of one video: crops grouped by car (group_plates.py output).

Big sheets (groups with a crop >= 100 px wide): 5 x 6 cells, up to 6 crops per group (widest first). Cells of one
group share a background tint; the first cell shows the group's reading. Small sheets (groups whose crops are all
< 100 px): 8 x 6 small cells, checked only for "not a plate".
  python make_check_sheets.py <night_plates dir> <groups.json> <out dir> <prefix>
Writes <prefix>_bNNN.jpg, <prefix>_sNNN.jpg and <prefix>_index.json (cell -> plate id, group).
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

run, gfile, out, pre = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
G = json.load(open(gfile, encoding='utf-8'))
F = 'C:/Windows/Fonts/Nirmala.ttc'
fb, fs, ft = ImageFont.truetype(F, 21, index=0), ImageFont.truetype(F, 16, index=0), ImageFont.truetype(F, 13, index=0)
TINTS = [(255, 255, 255), (226, 236, 250)]


_fonts = {}


def fit(d, txt, width, size):
    """largest font <= size that fits the text into width"""
    while size > 10:
        f = _fonts.setdefault(size, ImageFont.truetype(F, size, index=0))
        if d.textlength(txt, font=f) <= width:
            return f
        size -= 1
    return _fonts.setdefault(10, ImageFont.truetype(F, 10, index=0))


def load(img):
    return cv2.imdecode(np.fromfile(os.path.join(run, img), np.uint8), 1)


def paste(sheet, c, x, y, w, h):
    sc = min(h / c.shape[0], w / c.shape[1])
    c = cv2.resize(c, (max(1, int(c.shape[1] * sc)), max(1, int(c.shape[0] * sc))),
                   interpolation=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA)
    sheet.paste(Image.fromarray(c[:, :, ::-1]), (x, y))


index = {}
# ---------------- big sheets
cells = []
for g in G:
    if g['max_w'] < 100:
        continue
    ms = sorted(g['members'], key=lambda m: -m['w'])[:6]
    for k, m in enumerate(ms, 1):
        cells.append((g, k, m))
CW, CH, IH, COLS, ROWS = 260, 205, 150, 5, 6
per = COLS * ROWS
ti = -1
last_g = None
for s in range(0, len(cells), per):
    part = cells[s:s + per]
    sid = f'{pre}_b{s // per + 1:03d}'
    sheet = Image.new('RGB', (CW * COLS, CH * ((len(part) + COLS - 1) // COLS)), 'white')
    d = ImageDraw.Draw(sheet)
    for i, (g, k, m) in enumerate(part):
        if g['g'] != last_g:
            ti, last_g = ti + 1, g['g']
        x, y = (i % COLS) * CW, (i // COLS) * CH
        d.rectangle([x, y, x + CW - 1, y + CH - 1], fill=TINTS[ti % 2], outline=(170, 170, 170))
        paste(sheet, load(m['img']), x + 4, y + 2, CW - 8, IH)
        same = m['text'] == g['text']
        head = f"G{g['g']}.{k}" + (f"/{g['n']}" if k == 1 else '')
        d.text((x + 4, y + IH + 3), head, font=fs, fill=(150, 0, 0))
        hw = d.textlength(head, font=fs)
        txt = (g['text'] or '-') if k == 1 else ('= same reading' if same else (m['text'] or '-'))
        f = fit(d, txt, CW - 14 - hw, 21 if k == 1 else 17)
        d.text((x + 10 + hw, y + IH + 2), txt, font=f,
               fill='black' if k == 1 else (90, 90, 90) if same else (0, 0, 160))
        d.text((x + 4, y + IH + 30), f"{m['status'][0]}{'' if m['valid'] else ' x'} w{m['w']} {m['id'][:7]}"
               + (' tile' if m['found_by'] == 'tile pass' else ' slice' if m['found_by'] == 'slice pass' else ''),
               font=ft, fill=(90, 90, 90))
        index[f"{sid}:G{g['g']}.{k}"] = m['id']
    sheet.save(os.path.join(out, sid + '.jpg'), quality=88)
nb = (len(cells) + per - 1) // per
# ---------------- small sheets
small = [(g, m) for g in G if g['max_w'] < 100 for m in g['members']]
SW, SH, SIH, SC, SR = 160, 118, 96, 8, 6
sper = SC * SR
for s in range(0, len(small), sper):
    part = small[s:s + sper]
    sid = f'{pre}_s{s // sper + 1:03d}'
    sheet = Image.new('RGB', (SW * SC, SH * ((len(part) + SC - 1) // SC)), 'white')
    d = ImageDraw.Draw(sheet)
    for i, (g, m) in enumerate(part):
        x, y = (i % SC) * SW, (i // SC) * SH
        d.rectangle([x, y, x + SW - 1, y + SH - 1], outline=(170, 170, 170))
        paste(sheet, load(m['img']), x + 3, y + 2, SW - 6, SIH)
        d.text((x + 3, y + SIH + 3), f"{i + 1} w{m['w']}", font=ft, fill=(150, 0, 0))
        index[f'{sid}:{i + 1}'] = m['id']
    sheet.save(os.path.join(out, sid + '.jpg'), quality=85)
json.dump(index, open(os.path.join(out, pre + '_index.json'), 'w'), indent=0)
print(pre, f'{len(cells)} big cells -> {nb} sheets; {len(small)} small crops -> {(len(small) + sper - 1) // sper} sheets')
