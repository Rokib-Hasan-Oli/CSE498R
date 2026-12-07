"""Teammate photo test, step 1 (6 Dec 2026): plate PROPOSALS only, so the plates can be read by eye before any reader runs.
Boxes from p18 @576 / @960, p06 and the V5 detector at conf 0.05, merged (NMS 0.5); no text is read here."""
import glob, os, sys, json
import cv2
from PIL import Image, ImageDraw
V5 = 'D:/498R/BanglaLPR_System/V5'
sys.path.insert(0, V5)
from lpr.pipeline import PlateDetector, nms_boxes
SRC = 'D:/498R/New Dataset From Teammat'
OUT = os.path.dirname(os.path.abspath(__file__))
W = V5 + '/models/weights'
dets = [PlateDetector('p18_v8n_576.pt', 576, wdir=W), PlateDetector('p18_v8n_576.pt', 960, wdir=W),
        PlateDetector('p06_det_v8s.pt', 640, wdir=W), PlateDetector('v5_det_v8n_576_s2.pt', 576, wdir=W)]
fs = sorted(glob.glob(SRC + '/*.jpg'), key=lambda f: int(os.path.basename(f).split('_')[1]))
props, tiles = {}, []
for f in fs:
    n = int(os.path.basename(f).split('_')[1])
    img = cv2.imread(f); h, w = img.shape[:2]
    b = []
    for d in dets:
        b += d.detect(img, conf=0.05)
    b = sorted(nms_boxes(b, 0.5), key=lambda x: -x[4])[:6]
    props[n] = [[round(float(x), 1) for x in bb[:5]] for bb in b]
    for k, bb in enumerate(b):
        x1, y1, x2, y2 = bb[:4]; px, py = (x2 - x1) * 0.15, (y2 - y1) * 0.25
        c = img[max(0, int(y1 - py)):min(h, int(y2 + py)), max(0, int(x1 - px)):min(w, int(x2 + px))]
        c = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)); c.thumbnail((400, 190)) if c.width > 400 or c.height > 190 else None
        s = min(400 / c.width, 190 / c.height); c = c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))), Image.LANCZOS)
        tiles.append((f'P{n}.{k}', c))
json.dump(props, open(OUT + '/proposals.json', 'w'), indent=0)
per = 20
for s in range(0, len(tiles), per):
    sheet = Image.new('RGB', (4 * 410, 5 * 215), 'white'); d = ImageDraw.Draw(sheet)
    for j, (lab, c) in enumerate(tiles[s:s + per]):
        x, y = (j % 4) * 410, (j // 4) * 215
        sheet.paste(c, (x + 5, y + 22)); d.rectangle([x, y, x + 70, y + 18], fill='yellow'); d.text((x + 4, y + 3), lab, fill='black')
    sheet.save(f'{OUT}/proposal_sheets/sheet_{s // per + 1:02d}.jpg', quality=88)
print(len(tiles), 'proposals in', (len(tiles) + per - 1) // per, 'sheets')
