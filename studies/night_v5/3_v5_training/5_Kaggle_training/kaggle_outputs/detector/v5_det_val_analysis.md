# V5 night training, detector: arms compared on VALIDATION only

Made 2026-12-06 03:41. No test set was scored (det.py / rec.py --no-test); the test sets are run once in step 5 of the V5 plan.

Training lists:

- `base`: 8574 images (main train)
- `night`: 9477 images (main train + main night photos 301 x 3)
- `v5`: 12032 images (main train + main night photos 301 x 3; NightLPD-BD train 280 x 4; YouTube train frames (full) 350 x 1; YouTube train frames (640 slices) 1085 x 1)

## Every run (plates found, conf 0.25, IoU 0.5)

| Run | Epochs | Train min | Night val | NightLPD-BD val | small plates (night val) | Main val night | Day val | NightLPD-BD mAP50 | Main val mAP50 | False boxes / photo (NLPD val, main night, main day) |
|---|---|---|---|---|---|---|---|---|---|---|
| `v5_det_base_s1` | 60/60 | 135.2 | 88.11 (126/143) | 84.13 (53/63) | 76.92 (10/13) | 91.25 (73/80) | 95.06 (732/770) | 0.8779 | 0.9655 | 0.083, 0.048, 0.058 |
| `v5_det_base_s2` | 60/60 | 124.4 | 92.31 (132/143) | 90.48 (57/63) | 92.31 (12/13) | 93.75 (75/80) | 95.71 (737/770) | 0.8901 | 0.9618 | 0.083, 0.084, 0.087 |
| `v5_det_night_s1` | 34/60 | 184.7 | 95.1 (136/143) | 92.06 (58/63) | 84.62 (11/13) | 97.5 (78/80) | 94.68 (729/770) | 0.9294 | 0.965 | 0.117, 0.06, 0.071 |
| `v5_det_night_s2` | 36/60 | 182.8 | 94.41 (135/143) | 92.06 (58/63) | 92.31 (12/13) | 96.25 (77/80) | 95.06 (732/770) | 0.925 | 0.9581 | 0.133, 0.06, 0.097 |
| `v5_det_v5_s1` | 28/60 | 186.2 | 95.8 (137/143) | 95.24 (60/63) | 92.31 (12/13) | 96.25 (77/80) | 95.06 (732/770) | 0.9365 | 0.9594 | 0.1, 0.181, 0.092 |
| `v5_det_v5_s2` | 27/60 | 184.0 | 96.5 (138/143) | 95.24 (60/63) | 92.31 (12/13) | 97.5 (78/80) | 94.68 (729/770) | 0.9347 | 0.9568 | 0.117, 0.157, 0.09 |

## Each arm against `base` of the same seed (same items; exact McNemar test)

| Arm | Seed | Subset | Items | Base % | Arm % | Diff | Only arm right | Only base right | p |
|---|---|---|---|---|---|---|---|---|---|
| night | 1 | night val | 143 | 88.11 | 95.1 | +6.99 | 10 | 0 | p = 0.0020 |
| night | 1 | day val | 770 | 95.06 | 94.68 | -0.39 | 9 | 12 | p = 0.66 |
| night | 2 | night val | 143 | 92.31 | 94.41 | +2.10 | 3 | 0 | p = 0.25 |
| night | 2 | day val | 770 | 95.71 | 95.06 | -0.65 | 9 | 14 | p = 0.40 |
| v5 | 1 | night val | 143 | 88.11 | 95.8 | +7.69 | 12 | 1 | p = 0.0034 |
| v5 | 1 | day val | 770 | 95.06 | 95.06 | +0.00 | 11 | 11 | p = 1.00 |
| v5 | 2 | night val | 143 | 92.31 | 96.5 | +4.20 | 6 | 0 | p = 0.03 |
| v5 | 2 | day val | 770 | 95.71 | 94.68 | -1.04 | 5 | 13 | p = 0.10 |

## Where a gain comes from: the new real night data (`v5`, `v5hard`) against `night` (same seed)

| Arm | Subset | Diff per seed | Mean |
|---|---|---|---|
| v5 | day val | +0.39, -0.39 | +0.00 |
| v5 | night val | +0.70, +2.10 | +1.40 |

## Decision (rule fixed before the runs)

An arm passes when it gets more night val items right than `base` in **every** seed, and the day val result drops by at most 1.0 point (mean over seeds). Of the passing arms the largest mean night gain wins; a simpler arm within 1.0 point of it is taken instead.

| Arm | Night diff per seed | Mean night diff | Mean day diff | Seeds | Passes |
|---|---|---|---|---|---|
| night | +6.99, +2.10 | +4.54 | -0.52 | 2 | **yes** |
| v5 | +7.69, +4.20 | +5.95 | -0.52 | 2 | **yes** |

**Chosen arm: `v5`.** Its seeds ranked by night val (then day val): `v5_det_v5_s2`, `v5_det_v5_s1`. Step 4 of the V5 plan puts these weights into V5 (the reader: the best two seeds take the places of p11_chars_v8n and p27_chars_v8n) and tunes the thresholds on val.

## How to read it

- Every number here is **validation**. The claim "V5 is better than V2 at night" is made only in step 5, on the test sets, run once.
- The night val sets are small (detector: NightLPD-BD val 63 plates + the main val night plates; reader: YouTube val ? crops + ? main val night crops). One or two items are about 1 point: trust a gain only when every seed agrees.
- Runs that stopped early (epochs run < planned) hit the time cap: their numbers are not comparable.
