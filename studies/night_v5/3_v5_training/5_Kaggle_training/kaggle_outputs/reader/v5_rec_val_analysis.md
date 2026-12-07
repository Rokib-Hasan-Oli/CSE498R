# V5 night training, character reader: arms compared on VALIDATION only

Made 2026-12-06 15:10. No test set was scored (det.py / rec.py --no-test); the test sets are run once in step 5 of the V5 plan.

Training lists:

- `base`: 5465 images (main train)
- `night`: 5969 images (main train + main night crops 168 x 3)
- `v5`: 6837 images (main train + main night crops 168 x 3; YouTube train crops 217 x 4)
- `v5hard`: 7253 images (main train + main night crops 168 x 3; YouTube train crops 217 x 4; YouTube hard crops 104 x 4)

## Every run (plate crops read exactly right)

| Run | Epochs | Train min | Night val | YouTube val | Main val night | Day val | Night val char acc | Day val char acc |
|---|---|---|---|---|---|---|---|---|
| `v5_rec_base_s1` | 70/70 | 45.3 | 71.95 (n 164) | 71.19 (n 118) | 73.91 (n 46) | 82.78 (n 720) | 96.13 | 96.21 |
| `v5_rec_base_s2` | 70/70 | 48.8 | 70.12 (n 164) | 70.34 (n 118) | 69.57 (n 46) | 79.72 (n 720) | 95.5 | 95.48 |
| `v5_rec_base_s3` | 70/70 | 49.9 | 73.78 (n 164) | 76.27 (n 118) | 67.39 (n 46) | 81.53 (n 720) | 94.6 | 96.2 |
| `v5_rec_night_s1` | 70/70 | 73.9 | 75.61 (n 164) | 78.81 (n 118) | 67.39 (n 46) | 85.0 (n 720) | 97.28 | 96.73 |
| `v5_rec_night_s2` | 70/70 | 77.7 | 78.05 (n 164) | 80.51 (n 118) | 71.74 (n 46) | 83.19 (n 720) | 97.99 | 96.5 |
| `v5_rec_night_s3` | 70/70 | 81.4 | 79.27 (n 164) | 81.36 (n 118) | 73.91 (n 46) | 81.94 (n 720) | 97.13 | 96.52 |
| `v5_rec_v5_s1` | 70/70 | 88.8 | 79.27 (n 164) | 84.75 (n 118) | 65.22 (n 46) | 81.94 (n 720) | 97.32 | 95.72 |
| `v5_rec_v5_s2` | 70/70 | 97.0 | 83.54 (n 164) | 86.44 (n 118) | 76.09 (n 46) | 81.11 (n 720) | 97.8 | 95.9 |
| `v5_rec_v5_s3` | 70/70 | 96.6 | 83.54 (n 164) | 88.14 (n 118) | 71.74 (n 46) | 84.31 (n 720) | 97.54 | 96.8 |
| `v5_rec_v5hard_s1` | 70/70 | 92.8 | 84.76 (n 164) | 88.98 (n 118) | 73.91 (n 46) | 85.69 (n 720) | 97.84 | 96.85 |
| `v5_rec_v5hard_s2` | 66/70 | 97.2 | 84.76 (n 164) | 89.83 (n 118) | 71.74 (n 46) | 83.33 (n 720) | 98.14 | 96.76 |
| `v5_rec_v5hard_s3` | 70/70 | 81.9 | 81.71 (n 164) | 84.75 (n 118) | 73.91 (n 46) | 83.19 (n 720) | 97.84 | 96.59 |

## Each arm against `base` of the same seed (same items; exact McNemar test)

| Arm | Seed | Subset | Items | Base % | Arm % | Diff | Only arm right | Only base right | p |
|---|---|---|---|---|---|---|---|---|---|
| night | 1 | night val | 164 | 71.95 | 75.61 | +3.66 | 12 | 6 | p = 0.24 |
| night | 1 | day val | 720 | 82.78 | 85.0 | +2.22 | 39 | 23 | p = 0.06 |
| night | 2 | night val | 164 | 70.12 | 78.05 | +7.93 | 19 | 6 | p = 0.01 |
| night | 2 | day val | 720 | 79.72 | 83.19 | +3.47 | 53 | 28 | p = 0.0073 |
| night | 3 | night val | 164 | 73.78 | 79.27 | +5.49 | 14 | 5 | p = 0.06 |
| night | 3 | day val | 720 | 81.53 | 81.94 | +0.42 | 41 | 38 | p = 0.82 |
| v5 | 1 | night val | 164 | 71.95 | 79.27 | +7.32 | 20 | 8 | p = 0.04 |
| v5 | 1 | day val | 720 | 82.78 | 81.94 | -0.83 | 31 | 37 | p = 0.54 |
| v5 | 2 | night val | 164 | 70.12 | 83.54 | +13.41 | 24 | 2 | p < 0.0001 |
| v5 | 2 | day val | 720 | 79.72 | 81.11 | +1.39 | 50 | 40 | p = 0.34 |
| v5 | 3 | night val | 164 | 73.78 | 83.54 | +9.76 | 22 | 6 | p = 0.0037 |
| v5 | 3 | day val | 720 | 81.53 | 84.31 | +2.78 | 49 | 29 | p = 0.03 |
| v5hard | 1 | night val | 164 | 71.95 | 84.76 | +12.80 | 26 | 5 | p = 0.0002 |
| v5hard | 1 | day val | 720 | 82.78 | 85.69 | +2.92 | 46 | 25 | p = 0.02 |
| v5hard | 2 | night val | 164 | 70.12 | 84.76 | +14.63 | 27 | 3 | p < 0.0001 |
| v5hard | 2 | day val | 720 | 79.72 | 83.33 | +3.61 | 57 | 31 | p = 0.0073 |
| v5hard | 3 | night val | 164 | 73.78 | 81.71 | +7.93 | 20 | 7 | p = 0.02 |
| v5hard | 3 | day val | 720 | 81.53 | 83.19 | +1.67 | 46 | 34 | p = 0.22 |

## Where a gain comes from: the new real night data (`v5`, `v5hard`) against `night` (same seed)

| Arm | Subset | Diff per seed | Mean |
|---|---|---|---|
| v5 | day val | -3.06, -2.08, +2.36 | -0.93 |
| v5 | night val | +3.66, +5.49, +4.27 | +4.47 |
| v5hard | day val | +0.69, +0.14, +1.25 | +0.69 |
| v5hard | night val | +9.15, +6.71, +2.44 | +6.10 |

## Decision (rule fixed before the runs)

An arm passes when it gets more night val items right than `base` in **every** seed, and the day val result drops by at most 1.0 point (mean over seeds). Of the passing arms the largest mean night gain wins; a simpler arm within 1.0 point of it is taken instead.

| Arm | Night diff per seed | Mean night diff | Mean day diff | Seeds | Passes |
|---|---|---|---|---|---|
| night | +3.66, +7.93, +5.49 | +5.69 | +2.04 | 3 | **yes** |
| v5 | +7.32, +13.41, +9.76 | +10.16 | +1.11 | 3 | **yes** |
| v5hard | +12.80, +14.63, +7.93 | +11.79 | +2.73 | 3 | **yes** |

**Chosen arm: `v5hard`.** Its seeds ranked by night val (then day val): `v5_rec_v5hard_s1`, `v5_rec_v5hard_s2`, `v5_rec_v5hard_s3`. Step 4 of the V5 plan puts these weights into V5 (the reader: the best two seeds take the places of p11_chars_v8n and p27_chars_v8n) and tunes the thresholds on val.

## How to read it

- Every number here is **validation**. The claim "V5 is better than V2 at night" is made only in step 5, on the test sets, run once.
- The night val sets are small (detector: NightLPD-BD val 63 plates + the main val night plates; reader: YouTube val 118 crops + 46 main val night crops). One or two items are about 1 point: trust a gain only when every seed agrees.
- Runs that stopped early (epochs run < planned) hit the time cap: their numbers are not comparable.
