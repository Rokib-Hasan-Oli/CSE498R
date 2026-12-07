# BanglaLPR V5: plan to improve night plates and prove V5 beats V2 at night

Written 5 Dec 2026. Every number below comes from a file in this folder. Nothing here is trained yet.

## Where we start (measured, file-backed)

| What | V2 now | Source |
|---|---|---|
| Night e2e photos, plate exact | 83.33 % (night photos of the 204-photo e2e test, mostly NightLPBD, which is also in train) | `BanglaLPR_System` V1/V2 report |
| Day e2e photos, plate exact | 96.53 % | same |
| NightLPD-BD plates found (436 plates, outside source) | 89.9 % (test split 84.3 %; plates < 100 px only 48.8 %) | `V3/results/night_test/` (V3 = V2 engine) |
| p18 detector mAP50 on NightLPD-BD test | 89.37 (98.96 on our day-heavy test) | same |
| YouTube night test crops (v05 + v07 + v08), V4 reading = label | 85.4 % of 171 clear crops | `training_set_v1` |
| Night share of our training data | detection 301 / 8,574 photos (3.5 %), recognition 168 / 5,465 | night-training-kit note |

**Where V2 is weak at night:**
- **Small and far plates.** Half of the plates under 100 px are missed.
- **Reading blurred or dark crops.**
- **District plates.** V2 reads জয়পুরহাট as জামালপুর, ঝালকাঠি and others.

Software brightening gave 0 gain, measured for V4. The gain has to come from data and training.

## The proof design (fix this BEFORE training)

To claim "V5 is better than V2 at night", V2 and V5 must run on the **same test images**, which **neither saw in
training or in model choice**. Each test is run **once**, at the end.

### Test sets

| ID | Test set | Measures | Ground truth | Status |
|---|---|---|---|---|
| **T1** | YouTube night test crops: `training_set_v1/ocr/test.csv` (v05, v07, v08; 171 crops, 53 cars) | night **reading** | Claude's eye check | ready; team must re-type blind (step 1.2) |
| **T2** | NightLPD-BD **test** split (60 photos, 70 plates) | night **detection** + end-to-end | boxes: dataset's own; texts: team types blind | boxes ready, texts not typed |
| **T3** | 150 4K frames from the test videos v05/v07/v08, every plate boxed by hand | night **detection** on real Dhaka video, small plates | hand boxes | to do (step 1.3) |
| **T4** | Main day tests: 1,153 detection photos, OCR test, 204 e2e photos | **day must not drop** (> 1 pt = fail) | existing labels | ready |
| **T5** | New night walk/drive recorded by the team, a place in no video | field proof | team types texts | optional, strongest |

### Two fairness rules

1. **Test crops found by the old pipeline only measure reading, not detection.** T1 crops exist only because V4's
   detector found them. So detection gain must be shown on T2 + T3, which have hand boxes.
2. **13 of the 171 T1 crops were added by "propagation".** They were kept only when the model's reading equalled
   the label, which favours the V2 readers. Report T1 on the **158 crops checked on the sheets** as the main number,
   and on all 171 as a second number.

### Metrics, all paired V2 vs V5 on the same items

- **Detection (T2, T3):**
  - recall = plates found at IoU 0.5;
  - precision (false boxes per photo);
  - recall on small plates (< 100 px);
  - mAP50.
- **Reading (T1, T2):** plate exact accuracy per crop, and **per car** (cap 4 = `training_set_v1_cap4/ocr/test.csv`);
  character accuracy.
- **End-to-end (T2, T5):** plate found **and** read exactly, per plate.
- **Statistics:**
  - Wilson 95 % CI for each rate;
  - **McNemar** paired test V2 vs V5;
  - claim "better" only if p < 0.05.
  - `V3/tools/night_test.py` already does Wilson + McNemar for NightLPD-BD and walks.
- **Speed:** ms/photo and FPS on this PC and the phone, so the gain does not cost real-time use.
- **Ablation, so you can say where the gain comes from:** V2 → V4 (no training) → V2 + new detector → V2 + new
  readers → V5 (all).

## Steps

### Step 1: freeze the baseline and finish the test labels (2-3 days)

**Status 5 Dec 2026:**
- Claude has prepared everything, in `D:\498R\V5_Night_Work\` (README there):
  - V2 frozen (sha256 of 23 files);
  - T1 blind label pack;
  - 150 random T3 frames;
  - `night_test.py` modes `crops` and `frames`;
  - helper scripts.
- Provisional V2 before-number on T1 (Claude labels): 81.65 % of 158 crops.
- **Team jobs left:** type T1 and T2 blind, box T3.

1. **Freeze V2.**
   - Copy `BanglaLPR_System/V2` weights + config as the baseline. Never change it.
   - Record its sha256 in `V5/BASELINE.md`.
2. **Blind re-type of T1** (makes the labels the team's, not Claude's):
   - make a label pack of the 171 test crops with `Last one week Task/6_Night_tools/make_label_pack.py` (walk mode on
     `training_set_v1/ocr/images/test`);
   - two people type them in `LABEL_PLATES.html` without seeing any reading;
   - run `merge_labels.py`, resolve disagreements, and compare with Claude's labels;
   - fix any label that changes;
   - do the same for val if time allows.
3. **T3 detection frames.**
   - Pick 150 frames from `videos/v05…, v07…, v08…/frames_4k` (about 50 each, spread over time).
   - Box **every** plate in Roboflow / CVAT / LabelImg, including unreadable and small ones.
   - Start from `frame_boxes.csv`: delete not-plate boxes, add missed plates.
   - Two people check each frame.
4. **T2 texts.** Type the 70 NightLPD-BD test plates (and val 63) blind, twice, with the same page.
5. **Before-numbers.**
   - Run V2 (and V4) on T1-T4 **only to check the scripts run and to save the baseline numbers**.
   - Do not look at V5-style variants on the test.
   - Add a `crops` mode to `night_test.py` for T1 (crop CSV in, plate exact + per-car + McNemar out).

### Step 2: build the night training data (2-3 days, parallel with step 1)

**Status 5 Dec 2026:**
- Claude has built everything that needs no team labels, in `D:\498R\V5_Night_Work\` (guide:
  `STEP2_TRAINING_DATA.md`).
- **Pack:** `3_Training_data\V5_night_data` + `.zip` (110 MB, 2,051 files). It holds:
  - reader crops cap4: train 222 / train_hard 179 / val 118, with char boxes 217 / 104 / 105;
  - NightLPD-BD detector train 280 photos / 302 plates. Photo 327 is out because it is a near-copy of test photo 326.
  - NightLPD-BD detector val 60 / 63.
- **Train frames:** 350 frames of the train videos with 711 pre-boxes, in `4_Train_frames_to_box`:
  - v02: 140 frames the run saved + 60 at random times;
  - v06: 60 + 40;
  - v09: 50 sign-heavy frames for background.
- **Leak check:** 0 exact and 0 near-copies vs T1/T2/T3, and 0 shared plate numbers. Result in
  `3_Training_data\LEAK_CHECK.md`.
- **Team jobs left:**
  - D: correct the pre-boxes. The frames are added as full frames + 640 px slices on rebuild.
  - Type the NightLPD-BD train texts, if wanted for the readers.

**Status 6 Dec 2026:**
- **Job D is done, by Claude at the user's request, not by the team.**
  - `4_Train_frames_to_box\labels\` holds 656 plates in 350 frames; 65 frames have no plate.
  - How it was done: pre-boxes plus two more sensitive detector passes, eye-checked on sheets; slice-edge fixes; 18
    hand boxes.
  - A random 29-frame miss audit found 9 of 54 plates missing before the third pass. About 3 of 54 (≈ 6 %) are
    probably still missing in the other frames.
  - Details: `4_Train_frames_to_box\claude_check\README.md`.
- **Pack rebuilt:** `.zip` 408 MB (427,784,606 bytes), 2,751 files.
  - It adds `detector/yt_frames`: 350 full frames plus 1,085 slices (735 with plates, 350 background).
  - The earlier 2,051 files are unchanged.
  - Leak check again 0 / 0 / 0 (`LEAK_CHECK.md`, 6 Dec 00:44).
- **Left:** upload the 6 Dec zip as a new version of the Drive file before the detector run. The NightLPD-BD train
  texts are still optional.

1. **Reader data (ready):**
   - main dataset OCR/recognition train;
   - plus `training_set_v1_cap4` train (222 clear crops, 217 with char boxes);
   - optionally train_hard (179 / 104).
   - Use cap4 so cars seen in 40 frames do not dominate.
2. **Detector data (to make):**
   - NightLPD-BD **train** (281 photos, 303 plates, boxes ready). Keep its val/test out.
   - Hand-boxed 4K frames from the **train** videos v02 + v06 (e.g. 300 frames, same method as T3). Train them as
     640 px slices of the 4K frame, so small plates keep their pixels.
   - Background-only frames (frames with signs and no plate, e.g. from v09 after an eye check) to cut false boxes
     on shop signs.
   - Synthetic night copies of day photos with the NightAug kit (`35night`, already built and smoke-tested).
3. **Rule:** nothing from v05, v07, v08 or NightLPD-BD test goes into training. Check with md5 and the image
   near-copy check, as in the All-in-One build.

### Step 3: train on Kaggle (3-4 days)

**Status 5 Dec 2026:**
- Claude built two Kaggle notebooks in `D:\498R\V5_Night_Work\5_Kaggle_training\` (guide `STEP3_KAGGLE_GUIDE.md`):
  - `v5_detector_kaggle.ipynb`: arms base / night / v5 x 2 seeds, about 5-6 h;
  - `v5_reader_kaggle.ipynb`: arms base / night / v5 / v5hard x 3 seeds, about 4-5 h.
- **Val only.** `det.py` / `rec.py` got a `--no-test` switch, so no test set is scored in step 3. The decision rule
  is written in both notebooks and the guide before any run.
- Readers use one recipe (p27's: YOLOv8n 320, 70 epochs) with 3 seeds instead of two recipes. In step 4 the two best
  val seeds of the chosen arm take the places of p11_chars_v8n and p27_chars_v8n.
- Both notebooks passed a local quick test (all 18 jobs code 0).
- The val scorer reproduces V2's recorded val numbers exactly:
  - p18: 96.35 % of the main val plates, NightLPD-BD val mAP50 0.8796;
  - p11 / p27: 80.81 / 80.29 % of the main OCR val crops.
- **Team:**
  - upload `V5_night_data.zip` (private Kaggle dataset);
  - run the reader notebook now;
  - run the detector notebook after job D and a pack rebuild.
- **6 Dec 2026:**
  - The user uploaded the 5 Dec zip to Drive.
  - Job D and the pack rebuild are done (see step 2).
  - The detector notebook runs once the 6 Dec zip is on Drive as a new version of the same file.
- **Done 6 Dec 2026** (both notebooks ran on Kaggle, 2 × T4; results checked by Claude:
  `5_Kaggle_training\STEP3_RESULTS.md`, every decision row recomputed from the per-item files):
  - **Detector: arm `v5` chosen** (night val +7.69 / +4.20 plates over `base`, day −0.52).
    - The `night` and `v5` runs hit the 3 h time cap after 27–37 of 60 epochs, so the weights are not fully trained.
    - Against V2's own p18: night 138 against 135 of 143, day 729 against 741 of 770.
  - **Reader: arm `v5hard` chosen** (night val +11.79 mean over `base`, day +2.73). Seeds s1 and s2 read 84.76 % of
    night val crops, against 73.17 / 75.00 % for V2's p11 / p27.

1. **Detector arms:**
   - `base` = V2 recipe (YOLOv8n 576, p18);
   - `night` = base + night detector data;
   - optional `night+slices` (p36 SF model on slices).
   - Two seeds each.
2. **Reader arms:**
   - p11_chars_v8n and p27_chars_v8n, each `base` vs `+night crops`, 3 seeds;
   - optional CRNN/SVTRv2 with the OCR CSVs.
3. **Pick a winner on validation only:**
   - val = NightLPD-BD val, YouTube val (v01 + v03 + v04), and the main val;
   - an arm wins only if it is better on night val in **every seed** and day val drops ≤ 1 pt;
   - write this rule in the report **before** looking.

### Step 4: assemble V5 (2 days)

1. `BanglaLPR_System/V5` = copy of V4 (dark zoom, light assist, night shot, skip-blurry, multi-frame vote) + the
   winning weights, with `tools/make_variant.py`.
2. Re-tune only on val: detector confidence, dark-zoom threshold, sharpness threshold.
3. Export ONNX for Android (`tools/export_onnx_mobile.py`). Check Java parity on PC (desktop-test), as for V2-V4.
   Build `BanglaLPR_V5.apk`.
4. Web app V5 on a new port, e.g. :8501.

**Status 6 Dec 2026: done** (`BanglaLPR_System\V5\README.md`):
- `V5/results/V5_VAL_RESULTS.md`: rules fixed in `tools/v5_val_check.py` before the run, val only.
  - **Readers:** v5_chars_v8n_s1 / s2 take the places of p11 / p27. Night val crops 87.20 → 90.85 % (normal reading,
    p 0.11), day 90.14 → 90.00 %.
  - **Detector:** p18 stays the main detector. On dark photos the V5 detector (576, conf 0.5) is the dark zoom: night
    val plates 138 → 139, day the same. The V5 detector as main lost too many day plates.
  - **Skip blurry:** 641.7 again.
- **Web app** :8501 tested (photo read, record saved and removed). **APK:** `BanglaLPR_V5.apk`, flavor v5. Java
  parity on val: 883 / 884 crops, 162 / 164 night crops, 163 / 163 dark-zoom photos.
- **Extra test, not one of T1–T4:** 98 night phone photos from a teammate (6 Dec), labels by Claude made blind
  (`V5_Night_Work\6_Teammate_test\RESULTS.md`). Night mode: V5 48, V4 47, V2 45 (normal) of 56 plates; V5 against
  V4 p = 1.
- **Closed 7 Dec 2026:** a full 60-epoch detector run (higher `--max-hours`) could change how V5 uses its detector. This must be
  decided on val, before step 5.
  - **Set up 6 Dec 2026:** `V5_Night_Work\5_Kaggle_training\kaggle\v5_detector_60ep_kaggle.ipynb` re-runs arm `v5`
    (seeds 1 and 2 at once, cap 10.5 h, about 7 h on T4 x2); optional second session for `night`. Guide and the
    after-run rule: `5_Kaggle_training\STEP3B_60EP_GUIDE.md`.
  - **Done 7 Dec 2026:** 60 / 60 epochs (7.2 h). Arm `v5` passes again (night +6.99 / +2.10 over `base`, day +0.33),
    and the best seed is s1. The val check against V4 gave the same pick (dark zoom @576, conf 0.5) and the same val
    numbers. V5 now uses `v5_det60_v8n_576_s1`: config, ONNX, APK, and Java parity again on val. Details:
    `5_Kaggle_training\STEP3_RESULTS.md`.

### Step 5: the proof run (1 day, run once)

1. Run V2 and V5 (plus the ablation systems) on T1, T2, T3, T4 (and T5 if recorded). Same machine, same settings,
   one run.
2. Make one results table:
   - rows = test sets;
   - columns = V2, V4, V5 detector only, V5 readers only, V5;
   - cells = rate, 95 % CI, McNemar p vs V2.
3. Show examples: 10 night plates V2 got wrong and V5 got right, and also the plates V5 got wrong that V2 got
   right. Honest both ways.
4. Field check on a phone at night (T5 or a short drive): V2 APK vs V5 APK on the same route, light off/on, log with
   `5_Night_field_test/night_field_log_TEMPLATE.csv`.

### Step 6: report (1-2 days)

Write a short report and a supervisor sheet:
- the problem (V2 night numbers);
- the data (where the night data came from and how it was checked);
- training (arms, val rule);
- the table from step 5;
- limits:
  - YouTube licence;
  - labels typed by the team;
  - T1 crops come from the old detector;
  - small test sizes, so report CIs.

## What would count as "V5 improved night detection"

Decide the thresholds now, so the result cannot be bent later. Suggested:

- **Detection:** T2 + T3 night plate recall up, McNemar p < 0.05. Small-plate recall up. False boxes per photo not
  up.
- **Reading:** T1 (158 crops) plate exact up, p < 0.05; per-car also up.
- **Day:** T4 down by no more than 1 point.
- **Speed:** the phone still ≥ 10 FPS live scan (the proposal target).

If a test shows no significant gain, report it as no gain, as was done for the V4 brightening.

## Rough time

About 2 weeks with 4 people:
- steps 1 and 2 together in week 1;
- training, V5 and the proof run in week 2.

The hand boxing for T3 and the detector frames (450 frames) is the biggest manual job: about 1-2 days for two
people.
