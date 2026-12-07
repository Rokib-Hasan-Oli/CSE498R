# V5 night training, detector: arms compared on VALIDATION only

Made 2026-12-07 00:56. No test set was scored (det.py / rec.py --no-test); the test sets are run once in step 5 of the V5 plan.

Training lists:

- `base`: 8574 images (main train)
- `night`: 9477 images (main train + main night photos 301 x 3)
- `v5`: 12032 images (main train + main night photos 301 x 3; NightLPD-BD train 280 x 4; YouTube train frames (full) 350 x 1; YouTube train frames (640 slices) 1085 x 1)

## Every run (plates found, conf 0.25, IoU 0.5)

| Run | Epochs | Train min | Night val | NightLPD-BD val | small plates (night val) | Main val night | Day val | NightLPD-BD mAP50 | Main val mAP50 | False boxes / photo (NLPD val, main night, main day) |
|---|---|---|---|---|---|---|---|---|---|---|
| `v5_det_v5_s1` | 60/60 | 430.3 | 95.1 (136/143) | 93.65 (59/63) | 92.31 (12/13) | 96.25 (77/80) | 95.84 (738/770) | 0.9325 | 0.9661 | 0.067, 0.169, 0.079 |
| `v5_det_v5_s2` | 60/60 | 430.6 | 94.41 (135/143) | 95.24 (60/63) | 92.31 (12/13) | 93.75 (75/80) | 95.58 (736/770) | 0.9323 | 0.9618 | 0.083, 0.193, 0.075 |

**Re-run session:** only the table of runs. The arm comparison and the decision are made after the run, with the `base` runs of 6 Dec 2026 (same seeds, same code), by the rule written before the runs.
