"""Step 2 of the V5 night plan: pick 4K frames of the TRAIN videos for detector training and pre-box them for the team.

  python pick_train_frames.py [--out ../4_Train_frames_to_box]

Frames (train videos only: v02, v06; v09 for background; the test videos v05/v07/v08 are never used):
  run     frames the Kaggle run saved (it found >= 1 box there): each video is cut into N equal time parts and in
          each part the frame with the most boxes that Claude did not mark "not a plate" is taken
          (v02 140, v06 60). v09 (Dhanmondi walk, no readable plate): 50 frames with the most boxes, all of them
          signs -> hard background, but the team must still box any real plate they see.
  random  frames at random times from the local 4K video (v02 60, v06 40), so frames where the model found NOTHING
          (missed plates) are in the set too.
Pre-boxes (labels_prebox/, YOLO, one class "plate"), to save the team time; they are NOT ground truth:
  union of  - the boxes Claude accepted as plates (run frames)
            - V2's detector p18_v8n_576 on the whole frame (conf 0.25)
            - the slice detector of the SAHI study (best_det_v8s_sf.pt) on 640 px slices (conf 0.25)
  minus the boxes Claude marked "not a plate" (IoU >= 0.5). The team deletes wrong boxes and adds missed plates.
"""
import argparse
import csv
import glob
import json
import os
import random
import shutil
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pick_test_frames import DL, tool  # noqa: E402
from slice_frames import nms, predict_slices  # noqa: E402

RUNS = 'D:/498R/Google YT Video/After Train 8 videos'
CHECKS = 'D:/498R/Google YT Video/Night dataset collector/checks'
P18 = 'D:/498R/BanglaLPR_System/V2/models/weights/p18_v8n_576.pt'
SF = ('D:/498R/docs/Rokib Hasna/new5/36_SAHI - Slicing Aided Hyper Inference and Fine-tuning for Small Object '
      'Detection/After Train/github_upload/weights/paper36/MD.Rokib.Hasan.Oli/best_det_v8s_sf.pt')
PLAN = [  # video id, start of the local file name, run frames, random frames
    ('v02_banani_gulshan1_51min', "51 Minutes in Dhaka", 140, 60),
    ('v06_driving_dhaka_night', 'Driving Through Dhaka at Night', 60, 40),
    ('v09_dhanmondi_walk', None, 50, 0),
]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix
    return ix / u if u > 0 else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(os.path.dirname(HERE), '4_Train_frames_to_box'))
    ap.add_argument('--seed', type=int, default=498)
    a = ap.parse_args()
    from ultralytics import YOLO
    p18, sf = YOLO(P18), YOLO(SF)
    rng = random.Random(a.seed)
    os.makedirs(os.path.join(a.out, 'images'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'labels_prebox'), exist_ok=True)
    rows = []
    for vid, start, n_run, n_rand in PLAN:
        notes = json.load(open(os.path.join(CHECKS, vid + '__claude_checks.json'), encoding='utf-8'))['notes']
        recs = [json.loads(l) for l in open(os.path.join(RUNS, vid, 'night_plates', 'records.jsonl'), encoding='utf-8')
                if l.strip()]
        recs = [r for r in recs if r['plates']]
        recs.sort(key=lambda r: r['frame'])
        picks = []
        for i in range(n_run):                                        # one frame per equal time part
            part = recs[i * len(recs) // n_run:(i + 1) * len(recs) // n_run]
            if not part:
                continue
            score = lambda r: (sum(notes.get(p['id'], {}).get('check') != 'notplate' for p in r['plates'])  # noqa: E731
                               if not vid.startswith('v09') else len(r['plates']), rng.random())
            picks.append(('run', max(part, key=score)))
        if n_rand:
            src = [f for f in glob.glob(os.path.join(DL, '*.mkv')) if os.path.basename(f).startswith(start)]
            assert len(src) == 1, (vid, src)
            dur = float(subprocess.run([tool('ffprobe'), '-v', 'error', '-show_entries', 'format=duration', '-of',
                                        'csv=p=0', src[0]], capture_output=True, text=True, check=True).stdout)
            step = (dur - 30) / n_rand
            picks += [('random', 15 + step * i + rng.random() * step) for i in range(n_rand)]
        for kind, x in picks:
            if kind == 'run':
                name = f"{vid[:3]}_f{x['frame']:06d}.jpg"
                dst = os.path.join(a.out, 'images', name)
                shutil.copy2(os.path.join(RUNS, vid, 'night_plates', x['full']), dst)
                t = x['t']
                good = [p['box'] for p in x['plates'] if notes.get(p['id'], {}).get('check') in ('same', 'wrong')]
                bad = [p['box'] for p in x['plates'] if notes.get(p['id'], {}).get('check') == 'notplate']
            else:
                t = x
                name = f'{vid[:3]}_r{int(t * 100):07d}.jpg'
                dst = os.path.join(a.out, 'images', name)
                if not os.path.exists(dst):
                    subprocess.run([tool('ffmpeg'), '-v', 'error', '-ss', f'{t:.2f}', '-i', src[0], '-frames:v', '1',
                                    '-q:v', '2', '-y', dst], check=True)
                good, bad = [], []
            img = cv2.imdecode(np.fromfile(dst, np.uint8), 1)
            h, w = img.shape[:2]
            r18 = p18.predict(img, imgsz=576, conf=0.25, verbose=False)[0]
            cand = [tuple(b) + (c,) for b, c in zip(r18.boxes.xyxy.tolist(), r18.boxes.conf.tolist())]
            cand += predict_slices(sf, img, conf=0.25)
            cand += [tuple(b) + (1.0,) for b in good]                 # checked plates first in the merge
            boxes = [b for b in nms(cand) if not any(iou(b, z) >= 0.5 for z in bad)]
            with open(os.path.join(a.out, 'labels_prebox', name[:-4] + '.txt'), 'w') as fh:
                for x1, y1, x2, y2, _ in boxes:
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                    fh.write(f'0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n')
            rows.append({'file': name, 'video_id': vid, 'kind': kind, 'time_s': f'{t:.2f}', 'preboxes': len(boxes),
                         'claude_plates': len(good), 'claude_not_plates_removed': len(bad)})
        print(f'{vid}: {len(picks)} frames', flush=True)
    with open(os.path.join(a.out, 'frames.csv'), 'w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    open(os.path.join(a.out, 'classes.txt'), 'w').write('plate\n')
    print(len(rows), 'frames,', sum(r['preboxes'] for r in rows), 'pre-boxes ->', a.out)


if __name__ == '__main__':
    main()
