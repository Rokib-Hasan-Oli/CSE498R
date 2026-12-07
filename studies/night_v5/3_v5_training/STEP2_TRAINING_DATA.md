# V5 night work: step 2, the night training data

Started 5 Dec 2026. This is step 2 of `D:\498R\V5_NIGHT_PLAN.md`. Test data (T1, T2, T3) is never copied into
training: `tools\check_leaks.py` checks it (result in `3_Training_data\LEAK_CHECK.md`).

**Leak check, 5 Dec 2026 21:28.** Two comparisons, both with 0 exact copies and 0 near-copies:
- 945 reader crops vs 241 test plate crops;
- 690 detector photos/frames vs 210 test photos/frames. The 690 include the 350 train frames.

Also, 0 reader plate numbers are T1 test numbers.

**Leak check again after the job D rebuild, 6 Dec 2026:** 945 reader crops vs 241, and 1,040 detector photos/frames vs 210 (the 350 train frames now count twice: in `4_Train_frames_to_box` and as their copies in the pack). Again 0 exact, 0 near-copies, 0 shared plate numbers. The 5 Dec result is kept as `3_Training_data\LEAK_CHECK_2026-12-05.md`.

Run the check again after every rebuild:

```powershell
& "D:\498R\_dataset_build\venv\Scripts\python.exe" "D:\498R\V5_Night_Work\tools\check_leaks.py"
```

## What is in `3_Training_data\V5_night_data\` now

| Part | Contents | For |
|---|---|---|
| `reader/ocr/` | YouTube plate crops, max 4 per car: train 222 (v02, v06), train_hard 179 (opt-in), val 118 (v01, v03, v04); CSVs = `file,text,tokens,source,label_source` like the main dataset | CRNN / SVTRv2 / slot readers |
| `reader/recognition/` | the same crops with YOLO character boxes (101 classes of the main dataset): train 217, train_hard 104, val 105; `classes_data.yaml` = the main dataset's yaml | char-YOLO readers (p11, p27, p02) |
| `reader/ocr/nlpd_train.csv` | NightLPD-BD train plate crops with the team's texts (only "Yes" plates, photo 327 left out) | readers. **Comes when the train set of the NightLPD-BD pack is typed** |
| `detector/nlpd/` | NightLPD-BD photos + the authors' plate boxes (YOLO, class 0 = plate): train 280 photos / 302 plates (photo 327 left out: near-copy of test photo 326), val 60 / 63 | detector training + val |
| `detector/yt_frames/` | the boxed 4K frames of the train videos (job D, done by Claude 6 Dec 2026): 350 full frames / 656 plates, and 640 px slices: 735 with plates (842 boxes) + 350 background, 349 dropped because a plate was cut | detector training. In the pack since the 6 Dec rebuild (408 MB) |
| `MANIFEST.csv` | every file, where it came from, md5 | |

**Not in the pack:**
- the main dataset. Step 3's notebooks download the All-in-One v1.1 zip from Drive, as all paper kits do;
- NightLPD-BD test;
- YouTube test (v05, v07, v08);
- the T3 frames.

Rebuild at any time; it starts from scratch each run:

```powershell
& "D:\498R\_dataset_build\venv\Scripts\python.exe" "D:\498R\V5_Night_Work\tools\build_night_data.py" --zip
```

## Team job D: correct the boxes of the train frames (`4_Train_frames_to_box\`)

**Status 6 Dec 2026: done by Claude, at the user's request, not by the team.**
- `4_Train_frames_to_box\labels\` holds the final boxes: 350 files, 656 plates, 65 frames with no plate.
- How it was done: candidate eye-check (pre-boxes + two more sensitive detector passes), slice-edge fixes, a random
  whole-frame miss audit (29 frames), hand boxes from zoomed views. Method, numbers and limits:
  `4_Train_frames_to_box\claude_check\README.md`.
- Known limit: about 6 % of plates are probably still unboxed in the frames outside the audit (mostly far, small v06
  plates that no detector proposes). These are training labels only; the test labels (T1/T2/T3) stay with the team.
- `TEAM_DONE.txt` is written and the pack is rebuilt (6 Dec, 408 MB, leak check 0). A team member may still look
  through `check\` and report wrong or missing boxes; Claude's tools rebuild the labels from `claude_check\`.

The plan the team would have followed is kept below for reference.

350 frames from the **train** videos only:

| Source | Frames | Why |
|---|---|---|
| v02 frames the Kaggle run saved | 140 | most plates per time slot |
| v06 frames the Kaggle run saved | 60 | the same |
| v02 / v06 at random times | 60 / 40 | frames where the model found nothing: missed plates |
| v09 (Dhanmondi walk) | 50 | many sign boxes: hard background |

Pre-boxes per source, as built on 5 Dec 2026 (`frames.csv` has the numbers for each frame):

| Source | Frames | Pre-boxes | Frames with no pre-box |
|---|---|---|---|
| v02 run frames | 140 | 366 | 7 |
| v02 random | 60 | 86 | 15 |
| v06 run frames | 60 | 151 | 1 |
| v06 random | 40 | 40 | 16 |
| v09 | 50 | 68 (79 boxes Claude marked "not a plate" already removed) | 17 |
| **Total** | **350** | **711** | 56 |

- Claude eye-checked a sample of 8 frames:
  - pre-boxes sit tightly on car and bike plates, near and far;
  - one stray small box was seen under a bike (v02_r0054567);
  - some far plates in the random v06 frames have no box.
- So the job is mainly: **add the missed far plates** and delete strays.

Every frame comes with **pre-boxes** in `labels_prebox\`. They are made by:
- the plates Claude accepted;
- V2's detector;
- the SAHI study's slice detector;
- minus the boxes Claude marked "not a plate".

**Pre-boxes are only a start, not ground truth.**

1. In makesense.ai: drop all files of `images\`, Object detection, labels from `classes.txt`. Then **Actions,
   Import annotations, YOLO**, and pick all files of `labels_prebox\`.
2. For every frame:
   - delete boxes that are not plates;
   - fix loose boxes;
   - **add every plate that has no box** (same rules as T3: any plate at least half visible, readable or not, tight
     box, no posters or signs).
   - v09 frames: delete the sign boxes and box any real plate.
3. Export YOLO into `4_Train_frames_to_box\labels\` (all 350 files; a frame with no plate gets an empty file).
4. A second person checks the frames:

```powershell
python "D:\498R\V5_Night_Work\tools\finish_t3_labels.py" --root "D:\498R\V5_Night_Work\4_Train_frames_to_box"
```

   That command reads `images\` and `labels\` there. Look at every picture in `check\` the same way as for T3.
5. When done, create an empty file `4_Train_frames_to_box\TEAM_DONE.txt`, then rebuild the pack (command above). The
   frames are added as full frames and as 640 px slices (`tools\slice_frames.py`).

These are train frames, so a few missed plates hurt less than in T3, but a missed plate still teaches the detector
"this is background". Take care with small and far plates.

## Why slices

- In a 3840x2160 frame most plates are 60-150 px wide.
- The app's detector (p18, input 576 px) shrinks the whole frame, so such a plate becomes 9-23 px.
- On 640 px slices the plate keeps its pixels. The team's SAHI study (slice fine-tuning) measured +11.8 small-plate
  mAP50.
- **Slice rules:**
  - a plate counts in a slice when at least 60 % of it is inside;
  - slices that cut a plate badly are dropped;
  - one plate-free slice per frame is kept as background.

Whether V5's detector also needs slices **at run time** (a tile pass, as in the Kaggle notebook) is decided in step 3
on val.

## Synthetic night

The NightAug kit (`35night`, built 22 Nov, local smoke test passed) makes night-looking copies of the main dataset's
day photos during training. That happens in step 3's notebook; it needs no files here.
