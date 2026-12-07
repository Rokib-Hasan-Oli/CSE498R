"""Zoom sheets for the groups marked Z in the eye check: one group per row, its 3 widest crops shown large.

  python make_zoom_sheets.py <run root> <groups dir> <marks dir> <out dir>
<run root>/<vid>/night_plates holds the crops, <groups dir>/<vid>.groups.json the groups (group_plates.py) and
<marks dir>/<vNN>_marks.txt the marks. Writes zoom_NNN.jpg. The crop numbers (G<n>.<k>) are the same as on the
check sheets (k = order by width, widest first).
"""
import glob
import os
import re
import sys
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root, gdir, mdir, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
F = 'C:/Windows/Fonts/Nirmala.ttc'
fh, ft = ImageFont.truetype(F, 20, index=0), ImageFont.truetype(F, 14, index=0)
K, CW, IH, CH, ROWS = 3, 427, 205, 245, 4

rows = []
for gf in sorted(glob.glob(os.path.join(gdir, '*.groups.json'))):
    vid = os.path.basename(gf).split('.')[0]
    mf = os.path.join(mdir, vid[:3] + '_marks.txt')
    if not os.path.exists(mf):
        continue
    z = [int(m.group(1)) for m in re.finditer(r'^G(\d+) Z\s*$', open(mf, encoding='utf-8').read(), re.M)]
    G = {g['g']: g for g in json.load(open(gf, encoding='utf-8'))}
    for n in z:
        rows.append((vid, G[n]))

for s in range(0, len(rows), ROWS):
    part = rows[s:s + ROWS]
    sheet = Image.new('RGB', (CW * K, CH * len(part)), 'white')
    d = ImageDraw.Draw(sheet)
    for r, (vid, g) in enumerate(part):
        y = r * CH
        d.rectangle([0, y, CW * K - 1, y + CH - 1], fill=(255, 255, 255) if r % 2 == 0 else (230, 238, 250),
                    outline=(150, 150, 150))
        ms = sorted(g['members'], key=lambda m: -m['w'])[:K]
        for k, m in enumerate(ms, 1):
            x = (k - 1) * CW
            c = cv2.imdecode(np.fromfile(os.path.join(root, vid, 'night_plates', m['img']), np.uint8), 1)
            sc = min(IH / c.shape[0], (CW - 8) / c.shape[1])
            c = cv2.resize(c, (max(1, int(c.shape[1] * sc)), max(1, int(c.shape[0] * sc))),
                           interpolation=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA)
            sheet.paste(Image.fromarray(c[:, :, ::-1]), (x + 4, y + 3))
            d.text((x + 4, y + IH + 6), f"{vid[:3]} G{g['g']}.{k}/{g['n']}  w{m['w']}  {m['text'] or '-'}",
                   font=ft, fill=(150, 0, 0))
    sheet.save(os.path.join(out, f'zoom_{s // ROWS + 1:03d}.jpg'), quality=90)
print(len(rows), 'Z groups ->', (len(rows) + ROWS - 1) // ROWS, 'sheets')
