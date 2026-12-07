# V5 night training on Kaggle (step 3 of the V5 plan)

**Done 6 Dec 2026:** both notebooks ran. The checked results and the choices are in `STEP3_RESULTS.md`, and the
outputs are in `kaggle/After Train/`. The 60-epoch re-run of the time-capped detector arm has its own guide:
`STEP3B_60EP_GUIDE.md` (run 7 Dec 2026).

Written 5 Dec 2026. Step 3 of `D:\498R\V5_NIGHT_PLAN.md`: train V2's models again with more night data, and choose
on **validation only**. The test sets T1-T4 are not touched here; they are run once, in step 5.

| Notebook | Trains | Runs | Time on T4 x2 (estimate) |
|---|---|---|---|
| `kaggle/v5_detector_kaggle.ipynb` | the plate detector (YOLOv8n, 576 px, 60 epochs = V2's p18 recipe) | 3 arms x 2 seeds = 6 | about 5-6 h |
| `kaggle/v5_reader_kaggle.ipynb` | the character reader (YOLOv8n, 320 px, 70 epochs = V2's p27 recipe) | 4 arms x 3 seeds = 12 | about 4-5 h |

The time estimates come from earlier T4 x2 runs of the same recipes (detector 79 min, reader 32 min per run, two
runs at once), plus about 40 % more images in the night arms. The two notebooks are independent: two team members
can run them at the same time on two Kaggle accounts.

## Arms

| Arm | Detector training data | Reader training data |
|---|---|---|
| `base` | main training set (All-in-One v1.1), as V2 | main training set, as V2 |
| `night` | + 3 extra copies of every night photo of the main set + synthetic night (NightAug, 40 % of images) | the same for night crops |
| `v5` | `night` + NightLPD-BD train (280 photos) x 4 + the team-boxed YouTube train frames (full 4K + 640 px slices) | `night` + YouTube train crops (217, with character boxes) x 4 |
| `v5hard` | - | `v5` + YouTube hard crops (104) x 4 |

- One seed gives every arm the same start weights, data order and augmentation, so arms are compared item by item
  per seed (exact McNemar test).
- `night` minus `base` = what the 35night kit's synthetic night and repeats give. `v5` minus `night` = what the new real
  night data gives.

## Validation sets (choice only)

| Part | Night val | Day val |
|---|---|---|
| Detector | NightLPD-BD val (60 photos, 63 plates) + the plates on the night photos of the main val | the other main val plates |
| Reader | YouTube val crops (v01, v03, v04; 118, max 4 per car) + the night crops of the main OCR val | the other main OCR val crops |

**V2's own weights on the same val sets** (scored on the team PC on 5 Dec 2026 with this kit's `v5_night.py`). They
are for orientation only. The kit's scorer gives exactly V2's earlier val numbers: p18 96.35 % of the main val
plates, NightLPD-BD val mAP50 0.8796, p11 / p27 80.81 / 80.29 % of the main OCR val. A retrained `base` arm should
land near these numbers; far below means the run went wrong.

| V2 model | Night val | Day val |
|---|---|---|
| detector p18_v8n_576 | 94.41 % of 143 plates found (NightLPD-BD val 57 / 63 = 90.48 %; main val night 78 / 80) | 96.23 % of 770 |
| reader p11_chars_v8n | 73.17 % of 164 crops exact (YouTube val 74.58 %, main val night 69.57 %) | 81.53 % of 720 |
| reader p27_chars_v8n | 75.00 % (YouTube val 75.42 %, main val night 73.91 %) | 80.69 % |

**Decision rule, fixed before any run.** An arm passes when, in **every** seed, it gets more night val items
right than `base` of the same seed, and the day val result (mean over seeds) drops by at most 1.0 point. Of the arms
that pass, the one with the largest mean night gain is taken; a simpler arm (night < v5 < v5hard) within 1.0 point of
it is taken instead. No arm passes = V5 keeps V2's weights for this part ("no gain" is a result).

## Before you start

1. **Detector only: job D is finished.** Claude did it on 5-6 Dec 2026 at the user's request, not the team
   (`4_Train_frames_to_box\labels\`: 350 frames, 656 plates; method and limits in
   `4_Train_frames_to_box\claude_check\README.md`). The pack was rebuilt and leak-checked on 6 Dec (0 leaks):
   `3_Training_data\V5_night_data.zip`, 427,784,606 bytes (408 MB). After any later label change, rebuild and check
   again:
   ```powershell
   & "D:\498R\_dataset_build\venv\Scripts\python.exe" "D:\498R\V5_Night_Work\tools\build_night_data.py" --zip
   & "D:\498R\_dataset_build\venv\Scripts\python.exe" "D:\498R\V5_Night_Work\tools\check_leaks.py"
   ```
   The reader notebook does not need job D. Its files are the same in both zips: all 2,051 files of the 5 Dec zip are
   unchanged in the 6 Dec zip, which only adds `detector/yt_frames`. So a reader run on either version is the same.
2. **The pack is on the team Drive:**
   - 5 Dec 2026: the first upload, `V5_night_data.zip` of 115,716,966 bytes, without the boxed frames. Shared "Anyone
     with the link". That exact file is kept on the PC as `3_Training_data\V5_night_data_reader_only_2026-12-05.zip`.
   - Its link is already in `V5_DATA_LINK` (cell 3 of both notebooks), so cell 3 downloads it by itself (Internet On).
     Nothing to paste.
   - An attached Kaggle dataset with the zip is used first, if there is one.
   - **Done 6 Dec 2026:** the user uploaded the 6 Dec zip as a separate Drive file,
     id `19GSFgBNkHCXit61rj-bgRq9pcVkRG_G_`. That id is now `V5_DATA_LINK` in the local `v5_detector_kaggle.ipynb`.
     The reader notebook keeps the 5 Dec file, because its reader files are identical.
   - (Original plan) upload the 6 Dec zip (427,784,606 bytes) as a new version. Do not upload a
     second file: on Drive, right-click the zip, **File information, Manage versions, Upload new version**. The link
     stays the same, so the notebooks need no change.
     - The detector notebook stops in cell 3 when the pack has no frames, so an old version cannot slip into the real
       run.
     - With a new link instead, paste it into `V5_DATA_LINK`.
   - The pack holds frames and crops of YouTube videos. Give the link only to the team (licence: see the V5 plan).
3. The main dataset (All-in-One v1.1) downloads itself from the team Drive, as in every paper kit (Internet On), or
   attach `498r-bangla-lpr-all-in-one` if the team has it on Kaggle.

## Run

1. kaggle.com, Create, New Notebook, File, **Import Notebook**: upload the notebook from `kaggle\`.
2. **Session options:** Accelerator **GPU T4 x2**, Internet **On** (the V5 pack and the main dataset download from
   the team Drive; no input needs to be added).
3. **Quick test first:** set `FAST = True` in cell 0, Run All (about 15-25 min). Every cell must finish, and cell 3
   must print `V5 READY` with a `pack check` line. The numbers of a quick test mean nothing.
4. **Full run:** set `FAST = False`, then **Save Version, Save & Run All (Commit)**. Close the tab; it runs on.
5. When it is done: Output tab, download `v5det_outputs.zip` (or `v5rec_outputs.zip`) with the weights and
   `v5det_results.zip` / `v5rec_results.zip` without them. Put them in `D:\498R\V5_Night_Work\5_Kaggle_training\results\`.

## What to check in the results

- `v5_det_val_analysis.md` / `v5_rec_val_analysis.md` (in the results zip):
  - every run has all its epochs ("60/60", "70/70"). A run cut by the time cap is not comparable: re-run only that
    arm and seed.
  - the **Decision** table says which arm passes the rule and which seeds are best.
- Each log starts its training with `NightAug(... p=0.4) added` for `night` / `v5` / `v5hard`, and not for `base`.
- `results.json` of every run says `"test_skipped": "yes (--no-test)"`.

Then give the zips to Claude for step 4 (assemble V5 with the chosen weights and tune thresholds on val).

## Do not

- Score any test set (T1 YouTube test, NightLPD-BD test, the T3 frames, the main test) with these weights before
  step 5. Choose only from the val tables.
- Change the arms, the rule or the seeds after looking at a result. A failed run is re-run with the same arm and seed.

## Common problems

| Problem | Fix |
|---|---|
| cell 3: `V5_night_data not found` | Internet is Off (Session options), or `V5_DATA_LINK` was cleared: put the Drive link back |
| cell 3: `files of the V5 pack are missing or changed` | the zip is not the one the leak check passed: rebuild it and upload again |
| cell 3: `has no boxed YouTube train frames` | the notebook got the 5 Dec zip (no frames). Upload the 6 Dec zip (427,784,606 bytes) as a new version of the Drive file, then start a fresh session (an earlier download in `/kaggle/working` is reused). For a test only: `ALLOW_NO_FRAMES = True` |
| Drive download gives a web page | the Drive file is not shared "Anyone with the link", or the daily download limit was reached: use a Kaggle dataset |
| a run ends after a few minutes | read `logs/v5_<part>_<arm>_s<seed>.log` |
