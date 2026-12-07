"""Builds ../night_plates_8videos_kaggle.ipynb: the night-plate notebook for the 8 new videos in the Drive folder
"498 R night dataset / Video 4K", in two runs of 4 videos (RUN_GROUP = 1 or 2), with the slice pass (SAHI).
Uses the same core code and review page as night_plates_kaggle.ipynb (run 1, Gulshan video).
Run:  python build_notebook_8videos.py"""
import json
import os

from build_notebook import code, md

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'night_plates_8videos_kaggle.ipynb')

# (video id, Drive file id, title, length in seconds) - file ids from the shared folder "Video 4K", 4 Dec 2026;
# lengths measured with ffprobe on the downloaded copies in Google YT Video/downloads.
VIDEOS = [
    ('v02_banani_gulshan1_51min', '13ZhI4XlYdL32NT2VxTuZOGbPofgjEKs-', "51 Minutes in Dhaka's Night Traffic | Banani to Gulshan 1", 3075),
    ('v03_banani11_gulshan2', '1eObZsxPY9k-QVGJ32iB_webmCjAoonyk', 'Dhaka 4K ASMR POV Drive | Banani 11 to Gulshan 2', 2225),
    ('v04_gulshan1_hatirjheel', '1XRJpQ3ZUWyj5LLTn1Iw1KXfSZzvf_CWd', 'Dhaka 4K ASMR POV Night Drive | Gulshan 1 to Hatirjheel & Banani', 1842),
    ('v05_gulshan1_mirpur12', '1KGak-ZyS8IZErl9A4iyTVbECBDpUe2CK', 'Dhaka Night Ride ASMR POV | Gulshan 1 to Mirpur 12', 2233),
    ('v06_driving_dhaka_night', '10u1ZleJBo6JW_ydRWIM8KpT4ce_npLI9', 'Driving Through Dhaka at Night | 4K City Ambience', 1692),
    ('v07_gulshan_evening', '1PtgTPdKjBBnSjunuaos3BGqd3FOSgx1p', 'Exploring Dhaka at Evening | Gulshan 4K ASMR POV Drive', 1270),
    ('v08_gulshan_mirpur_dohs', '1jLNqID2XZpAFW2FN91Xi1UMusmu3-D8p', 'Is This the Wildest City at Night? Dhaka POV Ride | Gulshan to Mirpur DOHS', 1768),
    ('v09_dhanmondi_walk', '1J4hNNPWCSfO9WaYQLtrqktWrQFnoOMUC', 'MODERN DHAKA CITY DHANMONDI NIGHT LIFE - night walking street 4K', 2563),
]
GROUPS = {1: ['v02_banani_gulshan1_51min', 'v05_gulshan1_mirpur12', 'v06_driving_dhaka_night', 'v07_gulshan_evening'],
          2: ['v03_banani11_gulshan2', 'v04_gulshan1_hatirjheel', 'v08_gulshan_mirpur_dohs', 'v09_dhanmondi_walk']}

INTRO = """# Night number plates from 8 more 4K videos (BanglaLPR V4 + slice pass)

Same job as the first notebook (Gulshan video), now for the **8 new videos** in the Drive folder
*498 R night dataset / Video 4K*, run in **two groups of 4** so each run stays well under Kaggle's 12-hour limit:

| RUN_GROUP | Videos | Video time | Expected run time (T4) |
|---|---|---|---|
| 1 | v02 Banani-Gulshan 1 (51 min), v05 Gulshan 1-Mirpur 12, v06 Driving Dhaka at night, v07 Gulshan evening | 2 h 18 min | about 4-5 h |
| 2 | v03 Banani 11-Gulshan 2, v04 Gulshan 1-Hatirjheel, v08 Gulshan-Mirpur DOHS, v09 Dhanmondi night walk | 2 h 20 min | about 4-5 h |

(The run time is a guess from run 1: 0.52 frames/s on a T4 without the slice pass; the slice pass adds GPU work.)

**Plate finding, three passes:**
1. **V4** as in the app: main detector, retry, dark zoom.
2. **Tile pass**: the same detector on 2x2 tiles of the 4K frame, for far plates.
3. **Slice pass (new, SAHI)**: a YOLOv8s fine-tuned on 640 px slices (the team's SAHI study) runs on 640 px slices of
   the whole 4K frame.
   - On 436 labelled night plates tiled into 4K-sized frames, V4 + slice pass found **89.7 %** and V4 + tile pass
     **85.8 %**. The slice pass found 19 plates the tile pass missed and missed 2 it found.
   - On real Gulshan frames, its other boxes were signs, trees and tiny blurred plates. So a slice-pass box is kept
     **only if the 5 readers agree on its number** (status verified or likely).

**Output, one pair of zips per video:** `v0N_..._review.zip` and `v0N_..._4k_frames.zip`.
- Unzip both into the same folder: you get `v0N_.../night_plates/review.html`.
- Check plates there.
- Add the checked plates to the *Night dataset collector* with `collect_night_plates.py`.

**Before you run:**
- Turn on **GPU T4** and **Internet**.
- Upload the **new** `BanglaLPR_V4_engine.zip` (130.6 MB, it has the slice detector) as a new version of the engine
  zip in your Drive folder, so the link in `ENGINE_LINK` stays the same. If you upload it as a new file instead,
  paste its link into `ENGINE_LINK`.
- Run once with `QUICK_TEST = True`, then set `False` and **Save Version, Save & Run All (Commit)**: once with
  `RUN_GROUP = 1`, once with `RUN_GROUP = 2`."""

SETTINGS = """# ============================== SETTINGS ==============================
# Engine: Drive link of the NEW BanglaLPR_V4_engine.zip (130.6 MB, with models/weights/p36_det_v8s_sf.pt)
# (this is the link of the engine zip already in your Drive folder: upload the new zip there as a NEW VERSION of the same
#  file - right-click, File information, Manage versions, Upload new version - and the link stays the same)
ENGINE_LINK = 'https://drive.google.com/file/d/1x5-ZiQhsZHrSoNhOR8GaT5P-fzya--jn/view?usp=sharing'

RUN_GROUP = 1            # 1 or 2 (4 videos each, see the table above); or a list of video ids, e.g. ['v07_gulshan_evening']
QUICK_TEST = True        # True: first 2 minutes of the group's first video only. Then set False for the real run.
EVERY_SEC = 1.0          # one frame every 1 s
NIGHT_READING = True     # V4 night reading rule (vote10)
TILE_PASS = True         # 2x2 tiles of the 4K frame with p18 @960 (as in run 1)
SLICE_PASS = True        # SAHI 640 px slices with the slice-fine-tuned YOLOv8s; extra boxes kept only if the readers agree
MAX_PLATES = 16          # most plates kept per frame
SAVE_FULL_FRAMES = True  # 4K frames + YOLO boxes in the second zip
MAX_HOURS = 11.3         # stop reading before Kaggle's 12 h limit and still save what was read
# =====================================================================

# video id, Drive file id, title, length (s)  -  from the folder '498 R night dataset / Video 4K'
VIDEOS = """ + '[\n' + ''.join(f'    {v!r},\n' for v in VIDEOS) + ']\n' + 'GROUPS = ' + repr(GROUPS)

INSTALL = """# about 1 minute; torch is already on Kaggle
!pip -q install gdown ultralytics==8.4.170 onnxruntime"""

SETUP = """import datetime, glob, json, os, re, shutil, sys, time, zipfile
T_START = time.time()
WORK = '/kaggle/working' if os.path.isdir('/kaggle/working') else os.path.abspath('kaggle_working')
TMP = '/kaggle/temp' if os.path.isdir('/kaggle/temp') else ('/tmp' if os.name == 'posix' else os.path.join(WORK, '_tmp'))
DL = os.path.join(TMP, 'downloads')
os.makedirs(WORK, exist_ok=True); os.makedirs(DL, exist_ok=True)
VIDEO_EXT = ('.mkv', '.mp4', '.webm', '.mov', '.avi')
import gdown

def in_inputs(pred):
    return sorted(p for p in glob.glob('/kaggle/input/**/*', recursive=True) if pred(p))

def key(s):                                   # compare file names without odd characters (｜ ？ emoji ...)
    return re.sub(r'[^a-z0-9]+', '', s.lower())[:30]

def get_video(vid, fid, title):
    \"\"\"the video from /kaggle/input (if you added it as a dataset) or from Drive by its file id\"\"\"
    for p in in_inputs(lambda p: p.lower().endswith(VIDEO_EXT)):
        if key(os.path.basename(p)).startswith(key(title)[:20]) or vid in p:
            return p
    out = os.path.join(DL, vid + '.mkv')
    if not os.path.exists(out):
        f = gdown.download(id=fid, output=out, quiet=False)
        if not f or not os.path.isfile(out):
            raise RuntimeError(f'{vid}: Drive download failed. Is the file shared as "Anyone with the link"? '
                               'If Drive says "too many downloads", add the videos as a Kaggle dataset (see HOW_TO_RUN).')
    return out

# ---- engine (lpr/ code + models/ weights)
ENGINE = None
for p in in_inputs(lambda p: p.endswith(os.path.join('lpr', 'pipeline.py'))):
    ENGINE = os.path.dirname(os.path.dirname(p)); break
if ENGINE is None:
    zips = in_inputs(lambda p: os.path.basename(p).startswith('BanglaLPR_V4_engine') and p.endswith('.zip'))
    if not zips and os.path.isfile(ENGINE_LINK):
        zips = [ENGINE_LINK]
    if not zips:
        assert 'PASTE' not in ENGINE_LINK, 'Paste the Drive link of the new BanglaLPR_V4_engine.zip into ENGINE_LINK'
        f = gdown.download(url=ENGINE_LINK, output=DL + os.sep, fuzzy=True, quiet=False)
        assert f and os.path.isfile(f), 'Engine download failed: share the zip as "Anyone with the link"'
        zips = [f]
    edir = os.path.join(TMP, 'engine')
    shutil.rmtree(edir, ignore_errors=True)
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(edir)
    ENGINE = os.path.dirname(os.path.dirname(glob.glob(os.path.join(edir, '**', 'lpr', 'pipeline.py'), recursive=True)[0]))
print('Engine:', ENGINE)
if SLICE_PASS:
    assert os.path.exists(os.path.join(ENGINE, 'models', 'weights', 'p36_det_v8s_sf.pt')), (
        'This is the OLD engine zip (no slice detector). Upload the new BanglaLPR_V4_engine.zip (130.6 MB) and paste '
        'its link, or set SLICE_PASS = False.')

ids = list(RUN_GROUP) if isinstance(RUN_GROUP, (list, tuple)) else GROUPS[RUN_GROUP]
todo = [v for v in VIDEOS if v[0] in ids]
assert todo, f'No videos for RUN_GROUP = {RUN_GROUP!r}'
print('This run:', *[f'{v[0]}  ({v[3] / 60:.0f} min)  {v[2]}' for v in todo], sep='\\n  ')"""

LOAD = """FFMPEG, FFPROBE = get_ffmpeg(TMP)
print('ffmpeg:', FFMPEG)
import torch
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE - turn on GPU T4 in Settings')
reader = PlateReader(ENGINE, night=NIGHT_READING, tile_pass=TILE_PASS, max_plates=MAX_PLATES, slice_pass=SLICE_PASS)
cfg = reader.s.cfg
print('Engine loaded:', cfg.get('name'), '| detector', cfg['detector']['file'], '| readers', [r['name'] for r in cfg['readers']],
      '| slice pass', 'ON' if SLICE_PASS else 'off')"""

FINISH_FN = """def finish_video(vid, title, frames, info, out, tag=''):
    \"\"\"plates.csv, review.html, README.txt and the two zips of one video; returns the zip paths\"\"\"
    write_csv(frames, os.path.join(out, 'plates.csv'))
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    engine = ('BanglaLPR V4 (team weights)' + (' · night reading vote10' if NIGHT_READING else '') +
              (' · tile pass' if TILE_PASS else '') + (' · slice pass (SAHI)' if SLICE_PASS else ''))
    meta = {'video': f'{vid}: {title}', 'run_id': vid + '|' + stamp, 'created': stamp, 'every_s': EVERY_SEC,
            'frames_read': info['frames_read'], 'engine': engine, 'runs': [info]}
    make_html(frames, meta, REVIEW_TEMPLATE, os.path.join(out, 'review.html'))
    part = (f"\\nNOTE: the run stopped at {fmt_time(info['stopped_at_s'])} (time limit); the rest of the video was not read."
            if info.get('stopped_at_s') else '')
    with open(os.path.join(out, 'README.txt'), 'w', encoding='utf-8') as f:
        f.write(f'''Night plates from: {vid}: {title} ({info['video']})
Made {stamp} on Kaggle by night_plates_8videos_kaggle.ipynb with {engine}.
One frame every {EVERY_SEC} s; {info['frames_read']} frames read; {len(frames)} frames with plates; {sum(len(r['plates']) for r in frames)} plates.{part}

review.html      open in Chrome / Edge: check every model reading, type correct numbers, Save notes into HTML
frames_marked/   frames (1600 px wide) with numbered plate boxes (green verified, orange likely, red review)
plates/          plate crops cut from the 4K frame (name = frame number + plate number)
plates.csv       one row per plate: frame, time, box, model reading (Bangla + English), status, found_by
records.jsonl    the same as JSON, plus every reader's own reading
frames_4k/       (other zip) the full 4K frames that have plates
labels_yolo/     (other zip) YOLO boxes of those frames, class 0 = license_plate. MADE BY THE MODEL: remove the
                 boxes you marked "Not a plate" and add missed plates before training.
The readings are model output, not ground truth. Keep all frames of this one video in ONE split (train OR val OR test).
''')
    top = f'{vid}/night_plates'
    z1 = os.path.join(WORK, f'{vid}_review{tag}.zip')
    n1 = zip_dir(out, z1, ['review.html', 'README.txt', 'plates.csv', 'records.jsonl', 'frames_marked', 'plates'], top=top)
    print(f'  {os.path.basename(z1)}: {n1} files, {os.path.getsize(z1) / 1e6:.0f} MB')
    zs = [z1]
    if SAVE_FULL_FRAMES:
        z2 = os.path.join(WORK, f'{vid}_4k_frames{tag}.zip')
        n2 = zip_dir(out, z2, ['frames_4k', 'labels_yolo', 'plates.csv', 'README.txt'], top=top)
        print(f'  {os.path.basename(z2)}: {n2} files, {os.path.getsize(z2) / 1e9:.2f} GB')
        zs.append(z2)
    return zs"""

RUN = """from collections import Counter
deadline = T_START + MAX_HOURS * 3600
tag = '_test' if QUICK_TEST else ''
summary, not_done = [], {}
# A video whose download fails (Drive: "Too many users have viewed or downloaded this file recently") does not stop
# the run: the other videos go on, and the failed one is tried once more at the end of the queue.
queue_, tries, started = list(todo), Counter(), 0
while queue_:
    vid, fid, title, secs = queue_.pop(0)
    if QUICK_TEST and started:
        break
    z_done = os.path.join(WORK, f'{vid}_review{tag}.zip')
    if os.path.exists(z_done) and not QUICK_TEST:
        print(f'{vid}: zip already in Output, skipped'); continue
    if time.time() > deadline - 900:
        not_done[vid] = 'not started: less than 15 min left'
        print(f'{vid}: not started, less than 15 min left'); continue
    print(f'\\n===== {vid}: {title} =====')
    t0 = time.time()
    started += 1
    try:
        path = get_video(vid, fid, title)
    except Exception as e:
        tries[vid] += 1
        not_done[vid] = 'video download failed: ' + ' '.join(str(e).split())[:300]
        dl_file = os.path.join(DL, vid + '.mkv')
        if os.path.exists(dl_file):
            os.remove(dl_file)
        again = tries[vid] < 2 and not QUICK_TEST
        if again:
            queue_.append((vid, fid, title, secs))
        print(f'  {not_done[vid][:220]}\\n  -> ' + ('will try once more after the other videos' if again else 'skipped'))
        continue
    not_done.pop(vid, None)
    print(f'  video {os.path.getsize(path) / 1e9:.2f} GB, ready in {(time.time() - t0) / 60:.1f} min')
    out = os.path.join(TMP, 'work', vid, 'night_plates')
    frames, info = run_video(reader, FFMPEG, FFPROBE, path, out, every_s=EVERY_SEC,
                             end_s=120 if QUICK_TEST else None, save_full_frames=SAVE_FULL_FRAMES, stop_at=deadline)
    finish_video(vid, title, frames, info, out, tag)
    ps = [p for r in frames for p in r['plates']]
    summary.append({'video': vid, 'frames_read': info['frames_read'], 'frames_with_plates': len(frames), 'plates': len(ps),
                    'verified': sum(p['status'] == 'verified' for p in ps), 'found_by': dict(Counter(p['found_by'] for p in ps)),
                    'minutes': round((time.time() - t0) / 60, 1), 'stopped_at': info.get('stopped_at_s')})
    print('  ', summary[-1])
    if path.startswith(DL):
        os.remove(path)                         # free the disk for the next video
    shutil.rmtree(os.path.dirname(out), ignore_errors=True)

gname = 'custom' if isinstance(RUN_GROUP, (list, tuple)) else f'group{RUN_GROUP}'
json.dump(summary + [{'video': v, 'not_done': m} for v, m in not_done.items()],
          open(os.path.join(WORK, f'run_summary_{gname}{tag}.json'), 'w'), indent=1)
print('\\nDONE in', round((time.time() - T_START) / 3600, 2), 'h')
for s in summary:
    print(s)
if not_done:
    print('\\nNOT DONE:', *[f'{v}: {m[:160]}' for v, m in not_done.items()], sep='\\n  ')
    print(f'Run them in a new version with RUN_GROUP = {list(not_done)!r}. If Drive said "Too many users have viewed or '
          'downloaded", wait (up to 24 h) or add the videos as a Kaggle dataset (see HOW_TO_RUN).')"""

PREVIEW = """# ---- quick look at the first plates of the last video (from its zip)
import base64, html as _html
try:
    from IPython.display import HTML, display
    zs = sorted(glob.glob(os.path.join(WORK, '*_review*.zip')), key=os.path.getmtime)
    cells = []
    if zs:
        with zipfile.ZipFile(zs[-1]) as z:
            recs = [json.loads(l) for n in z.namelist() if n.endswith('records.jsonl') for l in z.read(n).decode().splitlines() if l.strip()]
            top = [n for n in z.namelist() if n.endswith('records.jsonl')][0].rsplit('/', 1)[0]
            for r in recs:
                for p in r['plates']:
                    if len(cells) < 24:
                        b64 = base64.b64encode(z.read(top + '/' + p['img'])).decode()
                        cells.append(f'<div style="display:inline-block;margin:6px;text-align:center;font:13px sans-serif">'
                                     f'<img src="data:image/jpeg;base64,{b64}" style="height:60px"><br>'
                                     f'<b>{_html.escape(p["text"] or "-")}</b><br>{_html.escape(p["text_en"])}<br>'
                                     f'<span style="color:#888">{r["time"]} · {p["status"]} · {p["found_by"]}</span></div>')
    display(HTML(''.join(cells) or 'No plates found.'))
except ImportError:
    pass"""

DONE = """## After the run

1. Open the saved version, then **Output**. Download the zips: 2 per video, `v0N_..._review.zip` and
   `v0N_..._4k_frames.zip`.
2. Unzip all of them into `D:\\498R\\Google YT Video\\After Train 8 videos\\`. Each video gets its own folder
   `v0N_.../night_plates/`.
3. Open each `review.html` in Chrome or Edge and mark plates. Most useful: the plates the model read wrong. Type the
   correct number for those. Then **Save notes into HTML**.
4. Add the checked plates to the collector, from `Night dataset collector\\tools`:
   `python collect_night_plates.py --run "..\\..\\after Train\\v0N_...\\night_plates" --video-id v0N_... --notes "..\\..\\after Train\\v0N_...\\night_plates\\review.html"`

**If the run stops early:**
- A video that hit `MAX_HOURS` is saved up to that point. Its README says where it stopped.
- A video whose Drive download fails (*"Too many users have viewed or downloaded this file recently"*) does not stop
  the run. The other videos go on, and the failed one is tried once more at the end. If it still fails, it is listed
  under **NOT DONE** at the end, with the `RUN_GROUP = [...]` line to run it later.
- **Run later = a new version.** A new version starts with an empty Output, so put only the videos still to do in
  `RUN_GROUP`. Download the zips of the old version first: Output keeps them per version.
- Drive's limit lifts after some hours (up to 24 h). To avoid it, upload the videos as a Kaggle dataset and add it
  with **Add Input**; the notebook finds them in `/kaggle/input` by title or video id.
- Videos whose zips are already in Output are skipped. That happens only when you press Run All again in the same
  session."""


def main():
    core = open(os.path.join(HERE, 'night_plates_core.py'), encoding='utf-8').read()
    tpl = open(os.path.join(HERE, 'review_template.html'), encoding='utf-8').read()
    assert "'''" not in tpl and not tpl.rstrip().endswith('\\')
    tpl_cell = "# The checking page (HTML + JavaScript); make_html() puts the plate data into it.\nREVIEW_TEMPLATE = r'''" + tpl + "'''"
    cells = [md(INTRO), code(SETTINGS), code(INSTALL), md('## Code (run as is)'), code(core), code(tpl_cell),
             code(FINISH_FN), md('## Engine, video list'), code(SETUP), code(LOAD),
             md('## Read the videos (one after the other: download, read, zip, delete)'), code(RUN), code(PREVIEW),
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
