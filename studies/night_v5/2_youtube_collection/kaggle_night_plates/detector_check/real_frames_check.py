"""Run setups B (Kaggle run 1) and J (SAHI slices + p36 SF) on real Gulshan 4K frames; save crops of boxes only J finds."""
import os, sys, random, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_detectors as C
src = sys.argv[1]; out = sys.argv[2]; os.makedirs(out, exist_ok=True)
fs = sorted(os.listdir(src)); random.Random(1).shuffle(fs); fs = fs[:60]
D = {'p18': C.Det('p18_v8n_576', 576), 'p18_960': C.Det('p18_v8n_576', 960), 'p36sf': C.Det('p36_v8s_sf', 640)}
S = C.setups(D); B, J = S['B  V4 + 2x2 tiles p18 @960 (Kaggle run 1)'], S['J  V4 + SAHI slices 640 p36 v8s-SF']
nb = nj = 0; crops = []
for f in fs:
    im = cv2.imdecode(np.fromfile(os.path.join(src, f), np.uint8), 1)
    b, j = B(im), J(im); nb += len(b); nj += len(j)
    new = j if not len(b) else j[C.ios(j[:, :4], b[:, :4]).max(1) < 0.5]
    for x1, y1, x2, y2, c in new:
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2)); pw, ph = (x2-x1)//3, (y2-y1)//3
        crops.append((f, c, im[max(0,y1-ph):y2+ph, max(0,x1-pw):x2+pw].copy(), x2-x1))
print(f'{len(fs)} frames: B {nb} boxes, J {nj} boxes, only J {len(crops)}')
H = 150; tiles = []
for f, c, cr, w in crops:
    cr = cv2.resize(cr, (max(1, int(cr.shape[1]*H/cr.shape[0])), H)); cr = cv2.copyMakeBorder(cr, 0, 26, 0, max(0, 300-cr.shape[1]), cv2.BORDER_CONSTANT, value=(255,255,255))[:, :300]
    cv2.putText(cr, f'{len(tiles)+1} {f[:7]} w{w} c{c:.2f}', (3, H+19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1); tiles.append(cr)
for s in range(0, len(tiles), 24):
    part = tiles[s:s+24]; part += [np.full_like(tiles[0], 255)] * (-len(part) % 4)
    cv2.imwrite(os.path.join(out, f'onlyJ_{s//24+1}.jpg'), np.vstack([np.hstack(part[r:r+4]) for r in range(0, len(part), 4)]))
