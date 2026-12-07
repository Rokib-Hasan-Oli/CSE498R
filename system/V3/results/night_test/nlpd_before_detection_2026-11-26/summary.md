# Night test (nlpd) — 2026-11-26 22:36

NightLPD-BD splits **train,val,test**: 401 photos, 436 plates (10 photos without a plate). Found = IoU ≥ 0.5 with the authors' box; reading uses the system box with IoU ≥ 0.3. First system = baseline of the paired tests (+ plates only this system gets right / − only the baseline, exact McNemar p).

## Plates found

| System | Group | Found (IoU ≥ 0.5) [95 % CI] | Found (IoU ≥ 0.3) | vs baseline |
|---|---|---|---|---|
| V3 | all | 89.9 % (392/436) [86.7–92.4] | 90.1 % (393/436) [87.0–92.6] |  |
| V3 | dark (grey < 60) | 89.8 % (221/246) [85.4–93.0] | 90.2 % (222/246) [85.9–93.4] |  |
| V3 | lit (grey >= 60) | 90.0 % (171/190) [84.9–93.5] | 90.0 % (171/190) [84.9–93.5] |  |
| V3 | small plate (< 100 px wide) | 48.8 % (21/43) [34.6–63.2] | 51.2 % (22/43) [36.8–65.4] |  |
| V3 | plate >= 100 px wide | 94.4 % (371/393) [91.7–96.3] | 94.4 % (371/393) [91.7–96.3] |  |
| V3 | split test | 84.3 % (59/70) [74.0–91.0] | 84.3 % (59/70) [74.0–91.0] |  |
| V3 | split train | 91.1 % (276/303) [87.3–93.8] | 91.4 % (277/303) [87.7–94.1] |  |
| V3 | split val | 90.5 % (57/63) [80.7–95.6] | 90.5 % (57/63) [80.7–95.6] |  |
| V3+night | all | 89.9 % (392/436) [86.7–92.4] | 90.1 % (393/436) [87.0–92.6] | +0 / −0, p = 1.0 |
| V3+night | dark (grey < 60) | 89.8 % (221/246) [85.4–93.0] | 90.2 % (222/246) [85.9–93.4] | +0 / −0, p = 1.0 |
| V3+night | lit (grey >= 60) | 90.0 % (171/190) [84.9–93.5] | 90.0 % (171/190) [84.9–93.5] | +0 / −0, p = 1.0 |
| V3+night | small plate (< 100 px wide) | 48.8 % (21/43) [34.6–63.2] | 51.2 % (22/43) [36.8–65.4] | +0 / −0, p = 1.0 |
| V3+night | plate >= 100 px wide | 94.4 % (371/393) [91.7–96.3] | 94.4 % (371/393) [91.7–96.3] | +0 / −0, p = 1.0 |
| V3+night | split test | 84.3 % (59/70) [74.0–91.0] | 84.3 % (59/70) [74.0–91.0] | +0 / −0, p = 1.0 |
| V3+night | split train | 91.1 % (276/303) [87.3–93.8] | 91.4 % (277/303) [87.7–94.1] | +0 / −0, p = 1.0 |
| V3+night | split val | 90.5 % (57/63) [80.7–95.6] | 90.5 % (57/63) [80.7–95.6] | +0 / −0, p = 1.0 |

| System | Extra boxes (all photos) | Extra boxes on plate-free photos | Photos with plates, nothing found | Retry used | ms per photo |
|---|---|---|---|---|---|
| V3 | 21 | 10 | 13 | 16 | 45.6 |
| V3+night | 21 | 10 | 13 | 16 | 121.8 |

Checked by eye (26 Nov 2026): 9 of the 10 NightLPD-BD photos without an authors' box DO show a plate (the authors did not box it), so "extra boxes" here are mostly unlabelled plates, not false alarms.
