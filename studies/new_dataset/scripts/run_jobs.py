"""Train the team's best readers on the new dataset, one job after the other on the local GPU (RTX 5060 Ti).
Same recipes as the original Kaggle kit runs (docs/_kit/specs.py), only the data differs. A job whose results.json
already exists is skipped, so the queue can be restarted after a stop.

  fair/chars_v8n       char-YOLOv8n, 320 px, 70 epochs, batch 32   (reader of the YOLOv10 and Video-LPR studies)
  published/chars_v8n  the same on the dataset's own (leaky) split  -> how much the published split inflates scores
  fair/chars_v10n      char-YOLOv10n, 320 px, 70 epochs             (YOLOv10 study)
  fair/lpnr_v12n       LPNR char-YOLO12n, 640 px, 70 epochs, batch 16 (Cascaded-YOLO study; best single reader)
  fair/crnn            CRNN-CTC, 60 epochs (seq.py; reader of the super-resolution / LPLCv2 studies)
  fair/svtrv2_t_msr    SVTRv2-T, MSR, English weights, 60 epochs (SVTRv2 study)   - only if OpenOCR is set up
  fair/svtrv2_s_msr    SVTRv2-S, MSR, English weights, 60 epochs (SVTRv2 study)   - only if OpenOCR is set up
Usage: <_dataset_build venv python> run_jobs.py [job names...]
"""
import datetime
import json
import os
import subprocess
import sys

R = 'D:/498R/NewData_Training'
PY = 'D:/498R/_dataset_build/venv/Scripts/python.exe'
KIT = f'{R}/kit'
OCRD = f'{R}/openocr'


def rec(var, name, model, epochs, imgsz, batch):
    return var, name, [PY, f'{KIT}/rec.py', '--data', f'{R}/yaml/{var}.yaml', '--model', model, '--name', name,
                       '--project', f'{R}/runs/{var}', '--epochs', epochs, '--imgsz', imgsz, '--batch', batch]


def svtr(name, size):
    return 'fair', name, [PY, f'{KIT}/p34_svtrv2.py', 'train', '--size', size, '--pretrained', '--name', name,
                          '--project', f'{R}/runs/fair', '--epochs', 60, '--max-hours', 1.75]


JOBS = [rec('fair', 'chars_v8n', 'yolov8n.pt', 70, 320, 32),
        rec('published', 'chars_v8n', 'yolov8n.pt', 70, 320, 32),
        rec('fair', 'chars_v10n', 'yolov10n.pt', 70, 320, 32),
        rec('fair', 'lpnr_v12n', 'yolo12n.pt', 70, 640, 16),
        ('fair', 'crnn', [PY, f'{KIT}/seq.py', '--model', 'crnn', '--name', 'crnn', '--project', f'{R}/runs/fair',
                          '--epochs', 60]),
        svtr('svtrv2_t_msr', 'T'),
        svtr('svtrv2_s_msr', 'S')]

only = set(sys.argv[1:])
os.makedirs(f'{R}/logs', exist_ok=True)
for var, name, cmd in JOBS:
    tag = f'{var}_{name}'
    if only and name not in only and tag not in only:
        continue
    if os.path.exists(f'{R}/runs/{var}/{name}/results.json'):
        print('skip (done)', tag, flush=True)
        continue
    if 'svtrv2' in name and not os.path.isdir(f'{OCRD}/openrec'):
        print('skip (OpenOCR not set up)', tag, flush=True)
        continue
    env = dict(os.environ, DATASET_ROOT=f'{R}/data/{var}', LPR_NO_DOWNLOAD='1', LPR_WORKERS='8', PYTHONUTF8='1',
               OPENOCR_DIR=OCRD, LPR_WORK=R)
    t0 = datetime.datetime.now()
    print(t0.strftime('%H:%M'), 'start', tag, flush=True)
    with open(f'{R}/logs/{tag}.log', 'w', encoding='utf-8') as log:
        code = subprocess.call([str(c) for c in cmd], cwd=f'{R}/base_weights', env=env, stdout=log,
                               stderr=subprocess.STDOUT)
    t1 = datetime.datetime.now()
    rec_line = dict(job=tag, code=code, start=t0.isoformat(timespec='seconds'), end=t1.isoformat(timespec='seconds'),
                    minutes=round((t1 - t0).total_seconds() / 60, 1))
    with open(f'{R}/logs/jobs.jsonl', 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(rec_line) + '\n')
    print(t1.strftime('%H:%M'), 'end', tag, 'code', code, f'{rec_line["minutes"]} min', flush=True)
print('ALL DONE', flush=True)
