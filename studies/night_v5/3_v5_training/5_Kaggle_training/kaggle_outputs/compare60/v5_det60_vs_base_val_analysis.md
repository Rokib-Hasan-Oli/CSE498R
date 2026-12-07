# V5 night training, detector: arms compared on VALIDATION only

Made 2026-12-07 08:10. No test set was scored (det.py / rec.py --no-test); the test sets are run once in step 5 of the V5 plan.

Training lists:

- `base`: 8574 images (main train)
- `night`: 9477 images (main train + main night photos 301 x 3)
- `v5`: 12032 images (main train + main night photos 301 x 3; NightLPD-BD train 280 x 4; YouTube train frames (full) 350 x 1; YouTube train frames (640 slices) 1085 x 1)

## Every run (plates found, conf 0.25, IoU 0.5)

| Run | Epochs | Train min | Night val | NightLPD-BD val | small plates (night val) | Main val night | Day val | NightLPD-BD mAP50 | Main val mAP50 | False boxes / photo (NLPD val, main night, main day) |
|---|---|---|---|---|---|---|---|---|---|---|
| `v5_det_base_s1` | 60/60 | 135.2 | 88.11 (126/143) | 84.13 (53/63) | 76.92 (10/13) | 91.25 (73/80) | 95.06 (732/770) | 0.8779 | 0.9655 | 0.083, 0.048, 0.058 |
| `v5_det_base_s2` | 60/60 | 124.4 | 92.31 (132/143) | 90.48 (57/63) | 92.31 (12/13) | 93.75 (75/80) | 95.71 (737/770) | 0.8901 | 0.9618 | 0.083, 0.084, 0.087 |
| `v5_det_v5_s1` | 60/60 | 430.3 | 95.1 (136/143) | 93.65 (59/63) | 92.31 (12/13) | 96.25 (77/80) | 95.84 (738/770) | 0.9325 | 0.9661 | 0.067, 0.169, 0.079 |
| `v5_det_v5_s2` | 60/60 | 430.6 | 94.41 (135/143) | 95.24 (60/63) | 92.31 (12/13) | 93.75 (75/80) | 95.58 (736/770) | 0.9323 | 0.9618 | 0.083, 0.193, 0.075 |

## Each arm against `base` of the same seed (same items; exact McNemar test)

| Arm | Seed | Subset | Items | Base % | Arm % | Diff | Only arm right | Only base right | p |
|---|---|---|---|---|---|---|---|---|---|
| v5 | 1 | night val | 143 | 88.11 | 95.1 | +6.99 | 12 | 2 | p = 0.01 |
| v5 | 1 | day val | 770 | 95.06 | 95.84 | +0.78 | 14 | 8 | p = 0.29 |
| v5 | 2 | night val | 143 | 92.31 | 94.41 | +2.10 | 5 | 2 | p = 0.45 |
| v5 | 2 | day val | 770 | 95.71 | 95.58 | -0.13 | 7 | 8 | p = 1.00 |

## Where a gain comes from: the new real night data (`v5`, `v5hard`) against `night` (same seed)

| Arm | Subset | Diff per seed | Mean |
|---|---|---|---|

## Decision (rule fixed before the runs)

An arm passes when it gets more night val items right than `base` in **every** seed, and the day val result drops by at most 1.0 point (mean over seeds). Of the passing arms the largest mean night gain wins; a simpler arm within 1.0 point of it is taken instead.

| Arm | Night diff per seed | Mean night diff | Mean day diff | Seeds | Passes |
|---|---|---|---|---|---|
| night | not run | | | 0 | no |
| v5 | +6.99, +2.10 | +4.54 | +0.33 | 2 | **yes** |

**Chosen arm: `v5`.** Its seeds ranked by night val (then day val): `v5_det_v5_s1`, `v5_det_v5_s2`. Step 4 of the V5 plan puts these weights into V5 (the reader: the best two seeds take the places of p11_chars_v8n and p27_chars_v8n) and tunes the thresholds on val.

## How to read it

- Every number here is **validation**. The claim "V5 is better than V2 at night" is made only in step 5, on the test sets, run once.
- The night val sets are small (detector: NightLPD-BD val 63 plates + the main val night plates; reader: YouTube val ? crops + ? main val night crops). One or two items are about 1 point: trust a gain only when every seed agrees.
- Runs that stopped early (epochs run < planned) hit the time cap: their numbers are not comparable.
