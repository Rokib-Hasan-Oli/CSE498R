"""Teammate photo test: bigger crops of the plates that were hard to read on the proposal sheets (no text is read)."""
import json, os, sys
import cv2
from PIL import Image, ImageDraw
SRC = 'D:/498R/New Dataset From Teammat'
OUT = os.path.dirname(os.path.abspath(__file__))
props = json.load(open(OUT + '/proposals.json'))
want = sys.argv[1].split(',')
tiles = []
for w in want:
    n, k = w.split('.')
    x1, y1, x2, y2 = props[n][int(k)][:4]
    img = cv2.imread(f'{SRC}/photo_{n}_2026-12-06_22-14-16.jpg'); h, ww = img.shape[:2]
    px, py = (x2 - x1) * 0.08, (y2 - y1) * 0.12
    c = img[max(0, int(y1 - py)):min(h, int(y2 + py)), max(0, int(x1 - px)):min(ww, int(x2 + px))]
    c = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
    s = min(780 / c.width, 360 / c.height); c = c.resize((int(c.width * s), int(c.height * s)), Image.BICUBIC)
    tiles.append(('P' + w, c))
for s in range(0, len(tiles), 6):
    sheet = Image.new('RGB', (2 * 790, 3 * 385), 'white'); d = ImageDraw.Draw(sheet)
    for j, (lab, c) in enumerate(tiles[s:s + 6]):
        x, y = (j % 2) * 790, (j // 2) * 385
        sheet.paste(c, (x + 5, y + 22)); d.rectangle([x, y, x + 70, y + 18], fill='yellow'); d.text((x + 4, y + 3), lab, fill='black')
    sheet.save(f'{OUT}/zoom_sheets/{sys.argv[2]}_{s // 6 + 1:02d}.jpg', quality=90)
print(len(tiles))
