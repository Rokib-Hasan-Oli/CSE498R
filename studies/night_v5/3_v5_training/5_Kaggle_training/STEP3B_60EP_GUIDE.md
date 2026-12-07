# Step 3b: train the V5 plate detector again for the full 60 epochs

Written 6 Dec 2026. Notebook: `kaggle/v5_detector_60ep_kaggle.ipynb` (made by `make_det60_notebook.py`).
Quick-tested on the team PC on 6 Dec 2026 (FAST, 1 epoch per seed, local data, one GPU): every cell ran, both runs
trained with NightAug and skipped the test sets, and both zips were packed.

**Done 7 Dec 2026:** it ran on Kaggle (60 / 60 epochs in both seeds, 7.2 h). Arm `v5` passes again, and the best
seed is s1. Step 4 gave the same pick as on 6 Dec, and V5 now uses the 60-epoch file. Results:
`STEP3_RESULTS.md`, section "Detector re-run for the full 60 epochs".

## Why

On 6 Dec 2026 the detector notebook chose arm `v5`. But the `v5` runs stopped at the 3 h time cap after 27 and 28 of
the 60 planned epochs, and the `night` runs after 34 and 36 (`STEP3_RESULTS.md`, caveat 1). So V5's detector
(`v5_det_v8n_576_s2.pt`) is not fully trained. The kit's own rule: *a run cut by the time cap is re-run with the same
arm and seed.*

This notebook is the 6 Dec notebook (same code, data, seeds and 60-epoch recipe) with only these changes:
- it trains **one arm** (`RERUN_ARM`, default `v5`): seed 1 on GPU 0 and seed 2 on GPU 1, at the same time;
- the time cap is **10.5 h** per run instead of 3 h (Kaggle stops a session at 12 h);
- the analysis cell writes only the table of runs, because `base` is not in this session;
- the output zips are named `v5det60_v5_outputs.zip` and `v5det60_v5_results.zip`.

**Time:** about 7 h on T4 x2. In the 6 Dec run one epoch took about 400 s while two jobs ran at once (the 4 CPUs
prepare the synthetic-night images), so 60 epochs take about 6.7 h, plus about 3 min of setup. A Kaggle week has about
30 GPU hours; the Kaggle page shows how many are left.

## Run

1. kaggle.com, **Create, New Notebook**, then **File, Import Notebook**: upload
   `D:\498R\V5_Night_Work\5_Kaggle_training\kaggle\v5_detector_60ep_kaggle.ipynb`.
2. **Session options** (right panel): Accelerator **GPU T4 x2**, Internet **On**.
   - Nothing needs to be attached. Like the 6 Dec run, the notebook downloads the V5 pack (the 6 Dec zip, Drive id
     `19GSFgBNkHCXit61rj-bgRq9pcVkRG_G_`) and the main dataset (All-in-One v1.1) from the team Drive.
   - If you attach your own Kaggle datasets with `V5_night_data.zip` (6 Dec, 427,784,606 bytes) and
     `BanglaLPR_AllInOne_v1_1.zip` instead, the notebook uses them first.
3. **Quick test first:** in the first code cell set `FAST = True`, then **Run All** (about 10-20 min). Every cell must
   finish. Section "3. The V5 night pack" must print `pack check` and `V5 READY`. The numbers of a quick test mean
   nothing.
4. **Full run:** set `FAST = False` (keep `RERUN_ARM = "v5"`), then **Save Version, Save & Run All (Commit)**. You can
   close the tab; it runs on.
5. When it is done (about 7 h), open the saved version, **Output** tab, and download:
   - `v5det60_v5_outputs.zip` (with the weights) and `v5det60_v5_results.zip` (without them);
   - the notebook and its log, as on 6 Dec (version menu, Download).

   Put them in `D:\498R\V5_Night_Work\5_Kaggle_training\kaggle\After Train 60ep\` and tell Claude.

## What to look at before you download

- Section 4 prints one line per run: `v5_det_v5_s1 | epochs 60 / 60`. **`STOPPED EARLY`** means the run hit the
  10.5 h cap. That should not happen; if it does, tell Claude before you re-run anything.
- Each run's log says `NightAug(... p=0.4) added` before training.
- `results.json` of each run says `"test_skipped": "yes (--no-test)"`. Only validation is scored.

## Optional: the `night` arm too (second session, another account)

Only needed if the team wants the whole arm choice of 6 Dec re-checked with full-length runs. Same steps, with
`RERUN_ARM = "night"` in the first code cell. About 5.5 h (about 330 s per epoch). Its zips are named
`v5det60_night_...`. Both sessions can run at the same time on two accounts.

## What happens after the run (fixed now, before it)

Claude does this on the team PC, from the zips:
1. Check that every run has 60/60 epochs and that no job failed.
2. Compare the new runs with the `base` runs of 6 Dec (same seeds, same code), by the same rule as on 6 Dec
   (`STEP3_KAGGLE_GUIDE.md`, "Decision rule").
   - Only `v5` re-run: arm `v5` stays the chosen arm. The best new seed takes the place of the time-capped weights.
   - `night` re-run too: the whole rule is applied again to the full-length runs. That includes "a simpler arm within
     1.0 point is taken instead".
3. Run step 4's validation check against V4 again (`BanglaLPR_System\V5\tools\v5_val_check.py`, rules unchanged). It
   decides again how V5 uses the detector (main detector, dark zoom, or not at all).
4. If that changes V5: update `V5\models\config.json`, the ONNX files and the APK, and check Java parity on val again.

## Do not

- Score any test set with these weights. The test sets are run once, in step 5, after the team's test labels.
- Change the arm, the seeds or the rule after looking at a result.
