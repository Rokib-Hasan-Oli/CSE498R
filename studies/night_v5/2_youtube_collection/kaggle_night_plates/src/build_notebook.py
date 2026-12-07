"""Builds ../night_plates_kaggle.ipynb from night_plates_core.py + review_template.html + the cells below.
Run:  python build_notebook.py"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'night_plates_kaggle.ipynb')

INTRO = """# Night number plates from a 4K video (BanglaLPR V4)

**What it does:** takes one frame every `EVERY_SEC` seconds from the video, finds every number plate in the frame, reads it
with the team's **BanglaLPR V4** engine (same weights as the app, no new training; night reading = `vote10`), and saves:

| File | What is inside |
|---|---|
| `night_plates_review.zip` | `review.html` (checking page), `frames_marked/` (frames with numbered boxes), `plates/` (plate crops), `plates.csv` |
| `night_plates_4k_frames.zip` | `frames_4k/` (full 4K frames that have plates) + `labels_yolo/` (plate boxes, YOLO format, made by the model: check them) |

Unzip **both into the same folder**, open `night_plates/review.html` in Chrome or Edge, mark each plate
**Same / Wrong / Unreadable / Not a plate**, type the correct number for wrong ones, and press **Save notes into HTML**.

**Before you run:** Accelerator = **GPU T4** (or P100), Internet = **On** (Settings, right panel; needs a phone-verified
Kaggle account). Paste the Drive link of `BanglaLPR_V4_engine.zip` into `ENGINE_LINK` below. Run once with
`QUICK_TEST = True` (2 minutes of video, about 5-10 minutes), then set it to `False` and use **Save Version -> Save & Run All**
for the whole video (about 1 hour, runs in the background)."""

SETTINGS = """# ============================== SETTINGS ==============================
# Video: a Google Drive FILE link, a Drive FOLDER link (every video inside is read), or a path under /kaggle/input
VIDEO_LINK = 'https://drive.google.com/file/d/1Nj_HFcA0e6puvqPDtMgZ8D6W-TFlmcqO/view?usp=sharing'   # Gulshan 4K night video
# Engine: Drive link of BanglaLPR_V4_engine.zip (share it as 'Anyone with the link'), or a path under /kaggle/input
ENGINE_LINK = 'PASTE_DRIVE_LINK_OF_BanglaLPR_V4_engine.zip_HERE'

QUICK_TEST = True        # True: only the first 2 minutes of the video (to check everything works). Then set False.
EVERY_SEC = 1.0          # one frame every 1 s (0.5 = more frames of the same cars; 2 = fewer)
START_SEC, END_SEC = 0, None   # part of the video to read, in seconds (None = to the end)
NIGHT_READING = True     # V4 night reading rule (vote10: all 5 readers on the crop + a CLAHE copy)
TILE_PASS = True         # extra search on 2x2 tiles of the 4K frame: finds more far / small plates, a few false boxes
MAX_PLATES = 12          # most plates kept per frame
SAVE_FULL_FRAMES = True  # save the 4K frames + YOLO boxes (for training data); False = only the review pack
KEEP_FOLDERS = False     # False: after zipping, delete the loose folders so Output holds just the zips
# =====================================================================
"""

INSTALL = """# about 1 minute; torch is already on Kaggle
!pip -q install gdown ultralytics==8.4.170 onnxruntime"""

SETUP = """import datetime, glob, json, os, shutil, subprocess, sys, time, zipfile

WORK = '/kaggle/working' if os.path.isdir('/kaggle/working') else os.path.abspath('kaggle_working')
TMP = '/kaggle/temp' if os.path.isdir('/kaggle/temp') else ('/tmp' if os.name == 'posix' else os.path.join(WORK, '_tmp'))
DL = os.path.join(TMP, 'downloads')
os.makedirs(WORK, exist_ok=True); os.makedirs(DL, exist_ok=True)
VIDEO_EXT = ('.mkv', '.mp4', '.webm', '.mov', '.avi')

def in_inputs(pred):
    hits = [p for p in glob.glob('/kaggle/input/**/*', recursive=True) if pred(p)]
    return sorted(hits)

def fetch(link, what):
    \"\"\"local path -> itself; Drive file link -> downloaded file; Drive folder link -> list of downloaded files\"\"\"
    if os.path.exists(link):
        return [link]
    if 'drive.google.com' not in link and 'docs.google.com' not in link:
        raise ValueError(f'{what}: {link!r} is neither a file path nor a Google Drive link')
    import gdown
    if '/folders/' in link:
        out = os.path.join(DL, what)
        files = gdown.download_folder(url=link, output=out, quiet=False, remaining_ok=True) or []
        return [f for f in files if f and os.path.isfile(f)]
    f = gdown.download(url=link, output=DL + os.sep, fuzzy=True, quiet=False)
    if not f or not os.path.isfile(f):
        raise RuntimeError(f'{what}: download failed. Is the file shared as "Anyone with the link"? '
                           'If Drive says "too many downloads", add the file as a Kaggle dataset instead (see the guide).')
    return [f]

# ---- video
videos = in_inputs(lambda p: p.lower().endswith(VIDEO_EXT))
if not videos:
    videos = [f for f in fetch(VIDEO_LINK, 'video') if f.lower().endswith(VIDEO_EXT)]
assert videos, 'No video found'
print('Video(s):', *[f'{os.path.basename(v)}  ({os.path.getsize(v) / 1e9:.2f} GB)' for v in videos], sep='\\n  ')

# ---- engine (lpr/ code + models/ weights)
ENGINE = None
for p in in_inputs(lambda p: p.endswith(os.path.join('lpr', 'pipeline.py'))):
    ENGINE = os.path.dirname(os.path.dirname(p)); break
if ENGINE is None:
    zips = in_inputs(lambda p: os.path.basename(p).startswith('BanglaLPR_V4_engine') and p.endswith('.zip'))
    if not zips:
        assert 'PASTE' not in ENGINE_LINK, 'Paste the Drive link of BanglaLPR_V4_engine.zip into ENGINE_LINK (settings cell)'
        zips = [f for f in fetch(ENGINE_LINK, 'engine') if f.endswith('.zip')]
    assert zips, 'BanglaLPR_V4_engine.zip not found'
    edir = os.path.join(TMP, 'engine')
    shutil.rmtree(edir, ignore_errors=True)
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(edir)
    ENGINE = os.path.dirname(os.path.dirname(glob.glob(os.path.join(edir, '**', 'lpr', 'pipeline.py'), recursive=True)[0]))
print('Engine:', ENGINE)"""

LOAD = """FFMPEG, FFPROBE = get_ffmpeg(TMP)
print('ffmpeg:', FFMPEG)

import torch
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE - turn on GPU T4 in Settings (CPU works but is ~10x slower)')
reader = PlateReader(ENGINE, night=NIGHT_READING, tile_pass=TILE_PASS, max_plates=MAX_PLATES)
cfg = reader.s.cfg
print('Engine loaded:', cfg.get('name'), '| detector', cfg['detector']['file'], '| readers', [r['name'] for r in cfg['readers']])"""

RUN = """import re
OUT = os.path.join(WORK, 'night_plates_test' if QUICK_TEST else 'night_plates')
end = (START_SEC + 120) if QUICK_TEST else END_SEC
all_frames, infos, SUBS = [], [], []
for vid in videos:
    # one video: files straight in OUT; several videos: one sub-folder per video
    rel = '' if len(videos) == 1 else re.sub(r'[^A-Za-z0-9_-]+', '_', os.path.splitext(os.path.basename(vid))[0])[:40]
    frames, info = run_video(reader, FFMPEG, FFPROBE, vid, os.path.join(OUT, rel) if rel else OUT,
                             every_s=EVERY_SEC, start_s=START_SEC, end_s=end, save_full_frames=SAVE_FULL_FRAMES)
    if rel:                                              # keep picture paths relative to OUT
        for r in frames:
            r['marked'] = rel + '/' + r['marked']
            r['full'] = rel + '/' + r['full'] if r['full'] else None
            for p in r['plates']:
                p['img'] = rel + '/' + p['img']
    all_frames += frames; infos.append(info); SUBS.append(rel)"""

FINISH = """# ---- CSV, review page, README, zips
write_csv(all_frames, os.path.join(OUT, 'plates.csv'))
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
meta = {'video': ', '.join(i['video'] for i in infos), 'run_id': infos[0]['video'][:40] + '|' + stamp,
        'created': stamp, 'every_s': EVERY_SEC, 'frames_read': sum(i['frames_read'] for i in infos),
        'engine': 'BanglaLPR V4 (team weights)' + (' · night reading vote10' if NIGHT_READING else '') +
                  (' · tile pass' if TILE_PASS else ''), 'runs': infos}
make_html(all_frames, meta, REVIEW_TEMPLATE, os.path.join(OUT, 'review.html'))
with open(os.path.join(OUT, 'README.txt'), 'w', encoding='utf-8') as f:
    f.write(f'''Night plates from: {meta['video']}
Made {stamp} on Kaggle by night_plates_kaggle.ipynb with {meta['engine']}.
One frame every {EVERY_SEC} s; {meta['frames_read']} frames read; {len(all_frames)} frames with plates; {sum(len(r['plates']) for r in all_frames)} plates.

review.html      open in Chrome / Edge: check every model reading, type correct numbers, Save notes into HTML
frames_marked/   frames (1600 px wide) with numbered plate boxes (green verified, orange likely, red review)
plates/          plate crops cut from the 4K frame (name = frame number + plate number)
plates.csv       one row per plate: frame, time, box, model reading (Bangla + English), status
records.jsonl    the same as JSON, plus every reader's own reading
frames_4k/       (other zip) the full 4K frames that have plates
labels_yolo/     (other zip) YOLO boxes of those frames, class 0 = license_plate. MADE BY THE MODEL: remove the
                 boxes you marked "Not a plate" and add missed plates before training.
The readings are model output, not ground truth. Keep all frames of this one video in ONE split (train OR val OR test).
''')
J = lambda rel, x: rel + '/' + x if rel else x
review_files = ['review.html', 'README.txt', 'plates.csv'] + [J(r, x) for r in SUBS for x in ('records.jsonl', 'frames_marked', 'plates')]
tag = '_test' if QUICK_TEST else ''
z1 = os.path.join(WORK, f'night_plates_review{tag}.zip')
n1 = zip_dir(OUT, z1, review_files)
print(f'{os.path.basename(z1)}: {n1} files, {os.path.getsize(z1) / 1e6:.0f} MB')
if SAVE_FULL_FRAMES:
    z2 = os.path.join(WORK, f'night_plates_4k_frames{tag}.zip')
    n2 = zip_dir(OUT, z2, [J(r, x) for r in SUBS for x in ('frames_4k', 'labels_yolo')] + ['plates.csv', 'README.txt'])
    print(f'{os.path.basename(z2)}: {n2} files, {os.path.getsize(z2) / 1e9:.2f} GB')
if not KEEP_FOLDERS:
    shutil.rmtree(OUT, ignore_errors=True)
    print('Loose folders deleted; download the zip(s) from Output (right panel, /kaggle/working).')

# ---- summary
from collections import Counter
ps = [p for r in all_frames for p in r['plates']]
print(f'\\nFrames read {meta["frames_read"]} | frames with plates {len(all_frames)} | plates {len(ps)}')
print('Model status:', dict(Counter(p['status'] for p in ps)), '| found by:', dict(Counter(p['found_by'] for p in ps)))
print('Complete BRTA layout:', sum(p['valid'] for p in ps), 'of', len(ps))"""

PREVIEW = """# ---- quick look at the first plates (from the zip, so it also works after the folders were deleted)
import base64, html as _html
try:
    from IPython.display import HTML, display
    cells = []
    with zipfile.ZipFile(z1) as z:
        for r in all_frames:
            for p in r['plates']:
                if len(cells) >= 24:
                    break
                b64 = base64.b64encode(z.read('night_plates/' + p['img'])).decode()
                cells.append(f'<div style="display:inline-block;margin:6px;text-align:center;font:13px sans-serif">'
                             f'<img src="data:image/jpeg;base64,{b64}" style="height:60px"><br>'
                             f'<b>{_html.escape(p["text"] or "-")}</b><br>{_html.escape(p["text_en"])}<br>'
                             f'<span style="color:#888">{r["time"]} · {p["status"]}</span></div>')
    display(HTML(''.join(cells) or 'No plates found.'))
except ImportError:
    pass"""

DONE = """## After the run

1. Right panel **Output** (or *Data -> Output* of the saved version): download `night_plates_review.zip` and
   `night_plates_4k_frames.zip`.
2. Unzip **both into the same folder** (they share the folder `night_plates/`).
3. Open `night_plates/review.html` in Chrome or Edge. Click a plate row, press `1` Same, `2` Wrong (then type the
   correct number), `3` Unreadable, `4` Not a plate. **Save notes into HTML** writes your marks into the file;
   **Export CSV** gives every plate with your check, correct number and note.

If the run stopped early (Kaggle time limit), run all cells again: it continues after the last saved frame."""


def code(src):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': src.strip('\n').splitlines(keepends=True)}


def md(src):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': src.strip('\n').splitlines(keepends=True)}


def main():
    core = open(os.path.join(HERE, 'night_plates_core.py'), encoding='utf-8').read()
    tpl = open(os.path.join(HERE, 'review_template.html'), encoding='utf-8').read()
    assert "'''" not in tpl and not tpl.rstrip().endswith('\\')
    tpl_cell = "# The checking page (HTML + JavaScript); make_html() puts the plate data into it.\nREVIEW_TEMPLATE = r'''" + tpl + "'''"
    cells = [md(INTRO), code(SETTINGS), code(INSTALL), md('## Code (run as is)'), code(core), code(tpl_cell),
             md('## Download the video and the engine'), code(SETUP), code(LOAD),
             md('## Read the video'), code(RUN), md('## Save: CSV, review page, zips'), code(FINISH), code(PREVIEW),
             md(DONE)]
    nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                       'language_info': {'name': 'python'},
                                       'kaggle': {'accelerator': 'gpu', 'isInternetEnabled': True}},
          'nbformat': 4, 'nbformat_minor': 5}
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print('wrote', os.path.abspath(OUT), len(cells), 'cells')


if __name__ == '__main__':
    main()
