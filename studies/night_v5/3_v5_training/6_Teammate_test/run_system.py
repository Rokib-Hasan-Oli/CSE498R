"""Teammate photo test, step 3: run ONE BanglaLPR system on all 98 photos (child process, so each version uses its own
lpr package). Usage: run_system.py <system folder> <out.json> <normal|night>"""
import glob, json, os, sys, time
folder, out, mode = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, folder)
import cv2
from lpr.pipeline import LPRSystem
s = LPRSystem(folder)
res = {}
fs = sorted(glob.glob('D:/498R/New Dataset From Teammat/*.jpg'), key=lambda f: int(os.path.basename(f).split('_')[1]))
t0 = time.time()
for f in fs:
    n = int(os.path.basename(f).split('_')[1])
    img = cv2.imread(f)
    try:
        r = s.process(img, night=(mode == 'night'), vehicles=False)
    except TypeError:                     # V2 engine: no night mode, no vehicle step
        assert mode == 'normal'
        r = s.process(img)
    res[n] = {'plates': [{'text': p['text'], 'status': p.get('status'), 'det_conf': p['det_conf'], 'box': p['box']} for p in r['plates']],
              'retry_used': r.get('retry_used'), 'dark_zoom_used': r.get('dark_zoom_used'), 'dark_zoom_added': r.get('dark_zoom_added'),
              'scene_light': r.get('scene_light'), 'ms': r['ms']['total']}
json.dump({'system': s.version, 'mode': mode, 'seconds': round(time.time() - t0, 1), 'photos': res}, open(out, 'w', encoding='utf-8'),
          ensure_ascii=False, indent=0)
print(s.version, mode, 'done', round(time.time() - t0, 1), 's')
