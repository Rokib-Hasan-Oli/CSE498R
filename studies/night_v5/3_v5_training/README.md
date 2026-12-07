# V5 night work: step 1 (freeze V2, test labels, before-numbers)

Started 5 Dec 2026. This is step 1 of `D:\498R\V5_NIGHT_PLAN.md`. Claude prepared the files below. The typing and
boxing were planned as the team's job. **On 7 Dec 2026 they were done by Claude (AI) instead** (see
[`../4_test_labels_and_proof/`](../4_test_labels_and_proof/README.md)), so the test labels are Claude's, not the team's.

## What is ready

| Folder | What | Team job |
|---|---|---|
| `0_Baseline_V2/` | `V2_sha256.txt`: hash of every file of `BanglaLPR_System\V2` (weights, config, code, APK) | none. Run `tools\freeze_baseline.py check` before the proof run |
| `1_T1_YouTube_test_labels/` | `T1_youtube_pack.zip` (5.8 MB): labelling page + 171 test crops + 176 val crops, **no readings** | 2 people type, blind |
| `2_T3_detection_frames/` | 150 4K frames (50 each from v05, v07, v08) at random times, **no boxes**; `frames.csv` = video + time | box every plate (2 people) |
| NightLPD-BD (T2) | already packed: `Last one week Task\3_NightLPD-BD_dataset\NightLPD-BD_labelling_pack.zip`, set "val + test" (133 plates) | 2 people type, blind |
| `3_Training_data/` (step 2) | `V5_night_data` + `.zip` (408 MB, rebuilt 6 Dec): night reader crops + NightLPD-BD detector train/val + the 350 boxed train frames (full + 640 px slices); `LEAK_CHECK.md` (0 leaks, 6 Dec). The 5 Dec zip without frames (the one uploaded first) is kept as `V5_night_data_reader_only_2026-12-05.zip` | upload the 6 Dec zip as a new version of the Drive file (guide: `STEP2_TRAINING_DATA.md`) |
| `4_Train_frames_to_box/` (step 2) | 350 4K frames of the train videos v02/v06/v09; final boxes in `labels\` (656 plates). **Job D was done by Claude on 5-6 Dec 2026 at the user's request, not by the team**; method, audit and limits in `claude_check\README.md` | none (a team re-check of `check\` is welcome) |
| `5_Kaggle_training/` (step 3) | `kaggle/v5_detector_kaggle.ipynb` (3 arms x 2 seeds) and `kaggle/v5_reader_kaggle.ipynb` (4 arms x 3 seeds), val only; guide `STEP3_KAGGLE_GUIDE.md`. **Both ran on 6 Dec 2026**: outputs in `kaggle/After Train/`, checked results `STEP3_RESULTS.md` (detector arm `v5`, reader arm `v5hard`). The `v5` detector runs stopped at the 3 h cap, so they were re-run for the full 60 epochs on 7 Dec 2026 (`kaggle/v5_detector_60ep_kaggle.ipynb`, guide `STEP3B_60EP_GUIDE.md`, outputs `kaggle/After Train/detector60/`): same choice, and V5 uses the 60-epoch seed 1 | none; V5 is built (step 4): `BanglaLPR_System\V5` |
| `6_Teammate_test/` | 98 night phone photos from a teammate (6 Dec 2026): blind labels by Claude (`labels.csv`), V2 / V4 / V5 run once, `RESULTS.md` | check the 29 `unsure` labels and photos 68 / 81 |
| `tools/` | `freeze_baseline.py`, `pick_test_frames.py`, `compare_t1_labels.py`, `finish_t3_labels.py`; step 2: `build_night_data.py`, `pick_train_frames.py`, `slice_frames.py`, `check_leaks.py` | |

**New scorer modes** in `BanglaLPR_System\V3\tools\night_test.py`:
- **`crops`:** T1 reading.
- **`frames`:** T3 detection.
- Both give a Wilson 95 % CI and a paired McNemar test against the first system.
- The system name `V2` now loads the frozen V2 folder. Its weight files are byte-identical to V3's and V4's (checked
  5 Dec 2026).

## Team jobs

### A. T1: type the YouTube test crops (2 people, blind, about 1 hour each)

1. Each person unzips `1_T1_YouTube_test_labels\T1_youtube_pack.zip` and opens `LABEL_PLATES.html` in Chrome or Edge.
2. Type your name. Set = **test crops (171)**. Type what the plate shows. Readable = **Yes** only when you are sure of
   every character. Do not look at the other person's work or at any app reading.
3. **Download my CSV.** Send both files to one person, who runs (from `Last one week Task\6_Night_tools`):

```powershell
python merge_labels.py --a labels_test_A.csv --b labels_test_B.csv --out "D:\498R\V5_Night_Work\1_T1_YouTube_test_labels\T1_labels_final.csv"
```

4. Settle the disagreements (a third person, **Load disagreements**), run merge again with `--resolved`.
5. Compare with Claude's labels, then decide every listed crop by looking at it:

```powershell
python "D:\498R\V5_Night_Work\tools\compare_t1_labels.py" "D:\498R\V5_Night_Work\1_T1_YouTube_test_labels\T1_labels_final.csv"
```

6. Later, the val set (176) the same way; val is used to choose the V5 models.

### B. T3: box every plate in the 150 test frames (2 people)

Tool: **makesense.ai** in Chrome. It runs in the browser and the photos are not uploaded. CVAT or LabelImg are fine
too.
1. Open makesense.ai, **Get started**, drop all files of `2_T3_detection_frames\images`, choose **Object detection**,
   load labels from `classes.txt` (one class: `plate`).
2. **Box rules:**
   - Box **every** number plate you can see: front or back, any vehicle, near or far, sharp or blurred, readable or
     not, if at least half of the plate is visible.
   - Draw the box tight on the plate border.
   - Do **not** box plates on posters, signs or screens, or the YouTube logo.
   - A frame with no plate gets no box.
3. **Export:** Actions, Export annotations, **YOLO format**. Unzip the .txt files into `2_T3_detection_frames\labels\`.
4. Draw the boxes for the second person:

```powershell
python "D:\498R\V5_Night_Work\tools\finish_t3_labels.py"
```

   The second person looks at every picture in `check\` and writes missed plates or bad boxes into `check_notes.csv`.
   Fix them in the tool and export again.
5. When all 150 frames were looked at, run it once more with `--all-done`. That writes an empty file for the frames
   with no plate.

### C. T2: type NightLPD-BD val + test (2 people, blind)

Same as A, with `NightLPD-BD_labelling_pack.zip`, set **val + test plates (133)**.
Final file: `NightLPD-BD_labels_final.csv`.

## The before-numbers (V2)

Run from `D:\498R\BanglaLPR_System\V3` with the `_dataset_build` venv. Use these names, so that the V5 run can sit
next to them:

```powershell
python tools/night_test.py crops --systems V2,V3+night --labels "D:\498R\V5_Night_Work\1_T1_YouTube_test_labels\T1_labels_final.csv" --name T1_before
```

```powershell
python tools/night_test.py frames --systems V2,V3+night --name T3_before
```

```powershell
python tools/night_test.py nlpd --splits test --systems V2,V3+night --labels "<...>\NightLPD-BD_labels_final.csv" --name T2_before
```

### Already run (5 Dec 2026), with Claude's provisional labels

T1 test crops: `BanglaLPR_System\V3\results\night_test\T1_before_2026-12-05_claude_labels\summary.md`.

| T1 test crops (labels: Claude, provisional) | V2 | V3/V4 night reading (vote10) |
|---|---|---|
| **MAIN: 158 crops checked on the sheets** | **81.65 %** (129/158) [74.9-86.9] | 83.54 % [77.0-88.5]; +3/-0, p = 0.25 |
| all 171 crops | 83.04 % [76.7-87.9] | 84.80 % [78.7-89.4] |
| cap4 (129 crops, max 4 per car) | 85.27 % | 87.60 % |
| v05 / v07 / v08 | 97.53 / 68.97 / 70.49 % | 98.77 / 72.41 / 72.13 % |
| per car (53 cars) | 90.57 % | 90.57 % |

Run these again with the team's labels before they are used anywhere. V2 reads v07 and v08 (district plates, CNG,
dark evening) much worse than v05, so that is where V5 has room to gain.

## Facts about the test frames (T3)

- 150 frames, 3840x2160, from the local 4K copies in `Google YT Video\downloads`.
- **Random times:** each video is cut into 50 equal parts, with one random moment in each part (seed 498, first and
  last 15 s skipped).
- **Why not the Kaggle frames:** the run saved only frames where the model found something, which would favour V2.
- **Brightness:** 104 of 150 are dark (mean grey < 60). A few are title or drone shots; the scorer also reports dark
  frames alone.
- **Licence:** the frames are from YouTube videos. Keep them inside the team, as for the collector.
