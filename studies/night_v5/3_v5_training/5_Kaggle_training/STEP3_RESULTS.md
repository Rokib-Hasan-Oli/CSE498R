# V5 step 3: Kaggle training results (validation only)

**Runs:** two Kaggle notebooks on 6 Dec 2026, each on 2 × Tesla T4 (torch 2.11.0+cu130, Ultralytics 8.4.170, dataset
v1.1).
- **Detector** (`plate-detector`): analysis written 2026-12-06 03:41 (Kaggle clock), about 8.5 h in total.
- **Reader** (`character-reader`): analysis written 2026-12-06 15:10, about 8.1 h. Run on a team member's Kaggle
  account, with the 5 Dec zip. Its reader files are identical to the 6 Dec zip.

**No test set was scored** (`--no-test`). Everything below is validation. The claim "V5 beats V2 at night" is made
only in step 5, on the test sets, run once, after the team's test labels are done.

**Files:** `kaggle/After Train/`, as the user saved them:
- per kit: the results zip, the executed notebook and the log;
- unpacked into `After Train/detector/` and `After Train/reader/`: per-run folders with `weights/best.pt`,
  per-plate and per-crop CSVs, `v5_*_val_analysis.md`.

**Check by Claude (6 Dec 2026):**
- Both zips passed a CRC test. No job failed.
- Every arm-against-base row of both decision tables was recomputed from the per-item files: per-plate `found` for the
  detector, per-crop `pred == true` for the reader. All match the notebooks' tables exactly: rates, the
  only-arm / only-base counts and the McNemar p.

## Detector (YOLOv8n 576, 60 epochs planned, 2 seeds)

| Run | Epochs | Night val (143 plates) | NightLPD-BD val (63) | Day val (770) | False boxes / photo (NLPD, main night, main day) |
|---|---|---|---|---|---|
| base s1 | 60/60 | 88.11 % (126) | 84.13 % | 95.06 % (732) | 0.083, 0.048, 0.058 |
| base s2 | 60/60 | 92.31 % (132) | 90.48 % | 95.71 % (737) | 0.083, 0.084, 0.087 |
| night s1 | **34/60** | 95.10 % (136) | 92.06 % | 94.68 % (729) | 0.117, 0.060, 0.071 |
| night s2 | **36/60** | 94.41 % (135) | 92.06 % | 95.06 % (732) | 0.133, 0.060, 0.097 |
| v5 s1 | **28/60** | 95.80 % (137) | 95.24 % | 95.06 % (732) | 0.100, 0.181, 0.092 |
| v5 s2 | **27/60** | 96.50 % (138) | 95.24 % | 94.68 % (729) | 0.117, 0.157, 0.090 |
| *V2's own p18 (5 Dec, same scorer)* | | *94.41 % (135)* | *90.48 %* | *96.23 % (741)* | |

**Decision (rule fixed before the runs):** an arm passes when it gets more night val plates than `base` in every seed,
and the day val drops by at most 1.0 point (mean over seeds).
- `night`: +6.99 / +2.10, day −0.52. Passes.
- `v5`: +7.69 / +4.20 (McNemar p 0.003 / 0.03), day −0.52. Passes, and has the largest mean night gain (+5.95).
- **Chosen arm: `v5`**, seeds ranked `v5_det_v5_s2`, `v5_det_v5_s1`.

**Caveats:**
1. **The `night` and `v5` runs hit the 3 h time cap** (`--max-hours 3.0`). They stopped after 27–37 of 60 epochs:
   - one epoch took about 400 s, against about 130 s for `base`;
   - the larger list plus the on-the-fly synthetic-night copies are the likely cause, since `night` alone is also slow.

   The cap keeps the 60-epoch plan, so these weights stopped with the learning rate still at about 0.0055. `base`
   ended at 0.0003, with the last-10-epoch no-mosaic phase done. Their val mAP50-95 was still rising.
   The handicap is against the arms, so "v5 beats base at night" is, if anything, understated. But the weights are
   not fully trained. The notebook's own note says time-capped numbers are "not comparable".
2. **Against V2's own detector the gain is smaller.** `v5 s2` finds 138 of 143 night val plates against V2's 135 (+3),
   but 729 of 770 day val plates against V2's 741 (−12, −1.55 points). V4's full detection system (p18 + retry + dark
   zoom) already found 138 of 143 night val plates (30 Nov). Both retrained `base` seeds are also below V2's p18 on
   day val (−0.5 to −1.2 points), so part of this is seed and recipe variance.
3. **False boxes went up** on the main val night photos (0.157–0.181 per photo against 0.048–0.084 for base).

So step 4 must choose how V5 uses the new detector **on val, against V4's system**, not just put it in place of p18.

## Reader (char-YOLOv8n 320, 70 epochs, 3 seeds)

| Run | Epochs | Night val (164 crops) | YouTube val (118) | Main val night (46) | Day val (720) |
|---|---|---|---|---|---|
| base s1 / s2 / s3 | 70/70 | 71.95 / 70.12 / 73.78 % | 71.19 / 70.34 / 76.27 % | 73.91 / 69.57 / 67.39 % | 82.78 / 79.72 / 81.53 % |
| night s1 / s2 / s3 | 70/70 | 75.61 / 78.05 / 79.27 % | 78.81 / 80.51 / 81.36 % | 67.39 / 71.74 / 73.91 % | 85.00 / 83.19 / 81.94 % |
| v5 s1 / s2 / s3 | 70/70 | 79.27 / 83.54 / 83.54 % | 84.75 / 86.44 / 88.14 % | 65.22 / 76.09 / 71.74 % | 81.94 / 81.11 / 84.31 % |
| **v5hard s1 / s2 / s3** | 70, **66**, 70 | **84.76 / 84.76 / 81.71 %** | 88.98 / 89.83 / 84.75 % | 73.91 / 71.74 / 73.91 % | **85.69 / 83.33 / 83.19 %** |
| *V2's p11 / p27 (5 Dec)* | | *73.17 / 75.00 %* | *74.58 / 75.42 %* | *69.57 / 73.91 %* | *81.53 / 80.69 %* |

**Decision:** all three arms pass in every seed.
- `v5hard`: night +12.80 / +14.63 / +7.93 (p 0.0002 / < 0.0001 / 0.02), day +2.73 mean. It has the largest mean night
  gain, +11.79.
- `v5`: +10.16, which is more than 1.0 point behind, so the simpler arm is not taken.
- **Chosen arm: `v5hard`**, seeds ranked s1, s2, s3. Step 4 puts s1 and s2 in the places of p11_chars_v8n and
  p27_chars_v8n.

Against V2's own readers, the two chosen seeds read 84.76 % of night val crops against 73.17 / 75.00 %, and 85.69 /
83.33 % of day val against 81.53 / 80.69 %. Day is better too.

**Caveat:** `v5hard s2` hit its time cap after 66 of 70 epochs. Its numbers still rank it second, tied with s1 on
night val.

**What the reader gain means:**
- the night val is small: 164 crops, so 1 crop ≈ 0.6 points;
- the YouTube val crops come from the same kind of video as the YouTube training crops (other videos, other cars);
- the main val night crops (46) improved less: 73.91 / 71.74 % against V2's 69.57 / 73.91 %.

## Detector re-run for the full 60 epochs (7 Dec 2026)

**Run:** `kaggle/v5_detector_60ep_kaggle.ipynb` (guide `STEP3B_60EP_GUIDE.md`), on Kaggle, 2 × Tesla T4.
Arm `v5`, seeds 1 and 2 at the same time, cap 10.5 h. The analysis table was written 2026-12-07 00:56 (Kaggle clock).
Files: `kaggle/After Train/v5_detector_60ep_kaggle*` (results zip, notebook, log), unpacked into
`kaggle/After Train/detector60/`.

**Check by Claude (7 Dec 2026):**
- The zip passed a CRC test. Both jobs ended with code 0 after 431 min: **60 / 60 epochs**, best epochs 47 and 46.
- Both logs show `NightAug(... p=0.4) added`. Both `results.json` say `"test_skipped": "yes (--no-test)"`.
- The training code is the same as on 6 Dec: det.py, p35_night.py and the other kit files are byte-identical. In
  `common.py` only a web link in a print message differs. `v5_night.py` only adds `analyse --table-only`. The data
  lists are the same, and the pack check gives the same 2,751 files.

| Run | Epochs | Night val (143 plates) | NightLPD-BD val (63) | Day val (770) | False boxes / photo (NLPD, main night, main day) |
|---|---|---|---|---|---|
| v5 s1, 60 epochs | 60/60 | 95.10 % (136) | 93.65 % (59) | 95.84 % (738) | 0.067, 0.169, 0.079 |
| v5 s2, 60 epochs | 60/60 | 94.41 % (135) | 95.24 % (60) | 95.58 % (736) | 0.083, 0.193, 0.075 |
| *v5 s1, 6 Dec (28 epochs)* | *28/60* | *95.80 % (137)* | *95.24 %* | *95.06 % (732)* | *0.100, 0.181, 0.092* |
| *v5 s2, 6 Dec (27 epochs)* | *27/60* | *96.50 % (138)* | *95.24 %* | *94.68 % (729)* | *0.117, 0.157, 0.090* |
| *V2's own p18 (5 Dec, same scorer)* | | *94.41 % (135)* | *90.48 %* | *96.23 % (741)* | |

Full training gave 6-7 more day val plates and fewer false boxes on NightLPD-BD than the capped runs, and 1-3 fewer
night val plates.

**Decision, by the same rule as on 6 Dec, against the 6 Dec `base` runs** (same seeds, same code; computed on the team
PC with the kit's own `v5_night.py analyse`: `kaggle/After Train/compare60/v5_det60_vs_base_val_analysis.md`):

| Seed | Night val: base → v5 | only v5 / only base | p | Day val: base → v5 | only v5 / only base | p |
|---|---|---|---|---|---|---|
| 1 | 88.11 → 95.10 % (+6.99) | 12 / 2 | 0.01 | 95.06 → 95.84 % (+0.78) | 14 / 8 | 0.29 |
| 2 | 92.31 → 94.41 % (+2.10) | 5 / 2 | 0.45 | 95.71 → 95.58 % (−0.13) | 7 / 8 | 1.00 |

- `v5` passes again: more night plates than `base` in both seeds (mean +4.54). The mean day result went from −0.52
  (6 Dec, capped) to **+0.33**.
- Seeds ranked by the kit's rule (night val, then day val): **`v5_det_v5_s1`**, then `v5_det_v5_s2`. So V5 now uses the
  60-epoch seed 1 (`BanglaLPR_System/V5/models/weights/v5_det60_v8n_576_s1.pt`).
- One wording difference, disclosed: the notebook's first cell said "the new seed-2 weights take the place of the
  time-capped ones". The guide said "the best new seed". The kit's seed rule, which is older than both, gives seed 1,
  and that was applied. Seed 2 was not tried in step 4.
- The `night` arm was not re-run, so `night` against `v5` was not checked again with full-length runs.

**Step 4 again (val against V4, `V5/tools/v5_val_check.py`, rules unchanged, only the detector file changed):** the same
pick as on 6 Dec, **D576 0.50**. p18 stays the main detector, and on dark photos the V5 detector (576, conf 0.5) adds
its boxes. The val numbers are the same as on 6 Dec: night 138 → 139 of 143 (+2 / −1, p = 1), day 747 = 747 of 770,
extra boxes 49 → 50, NightLPD-BD val 58 → 60 of 63.
- The new detector as the main detector: 138 night plates (= V4) and 733-740 day plates with 37-68 extra boxes, so it
  is still not eligible (6 Dec file: 141-142 night, 731-736 day).
- The 6 Dec results are kept as `V5/results/*_2026-12-06_det27ep.*`.

## Next

Step 4 (`D:\498R\V5_NIGHT_PLAN.md`): `BanglaLPR_System/V5` = V4 + these weights. The detector use and its confidence,
dark zoom, and the sharpness threshold are re-chosen on val against V4. See `V5/results/V5_VAL_RESULTS.md`.
