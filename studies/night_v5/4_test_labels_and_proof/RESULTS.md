# Step 5 results: V2 vs V4 vs V5 on T1–T3 (2026-12-07 14:07)

One run, rules fixed before it (`PROOF_RULES.md`). **Test labels by Claude (AI), not the team** (one blind labeller per set). Rates with Wilson 95 % CI; pairs = exact McNemar on the same items (+a/-b = items only the first / only the second system got right). "Better" only if p < 0.05.

Main pairs: **main 1 = V5 night mode vs V2**, **main 2 = V5 night mode vs V4 night mode**.

## Main table

| | V2 | V4 | V4 night | V5 | V5 night | main pairs |
|---|---|---|---|---|---|---|
| **T1** reading, crops checked on the sheets | 82.14 % (69/84) [72.6-88.9] | 82.14 % (69/84) [72.6-88.9] | 83.33 % (70/84) [73.9-89.8] | 83.33 % (70/84) [73.9-89.8] | 84.52 % (71/84) [75.3-90.7] | V5 night vs V2: +2/-0, p 0.5; V5 night vs V4 night: +1/-0, p 1 |
| **T2** end-to-end, readable test plates | 88.37 % (38/43) [75.5-94.9] | 86.05 % (37/43) [72.7-93.4] | 88.37 % (38/43) [75.5-94.9] | 86.05 % (37/43) [72.7-93.4] | 86.05 % (37/43) [72.7-93.4] | V5 night vs V2: +2/-3, p 1; V5 night vs V4 night: +1/-2, p 1 |
| **T3** plates found, all 225 | 13.78 % (31/225) [9.9-18.9] | 21.78 % (49/225) [16.9-27.6] | 21.78 % (49/225) [16.9-27.6] | 20.89 % (47/225) [16.1-26.7] | 20.89 % (47/225) [16.1-26.7] | V5 night vs V2: +16/-0, p < 0.001; V5 night vs V4 night: +7/-9, p 0.804 |

## All pairs of the main rows

- **T1**: V5 night vs V2 +2/-0 (p 0.5); V5 night vs V4 night +1/-0 (p 1); V5 vs V4 +1/-0 (p 1); V4 night vs V2 +1/-0 (p 1); V5 vs V2 +1/-0 (p 1)
- **T2**: V5 night vs V2 +2/-3 (p 1); V5 night vs V4 night +1/-2 (p 1); V5 vs V4 +2/-2 (p 1); V4 night vs V2 +1/-1 (p 1); V5 vs V2 +2/-3 (p 1)
- **T3**: V5 night vs V2 +16/-0 (p < 0.001); V5 night vs V4 night +7/-9 (p 0.804); V5 vs V4 +7/-9 (p 0.804); V4 night vs V2 +18/-0 (p < 0.001); V5 vs V2 +16/-0 (p < 0.001)

## T1 YouTube test crops, exact reading (Yes labels)

| | V2 | V4 | V4 night | V5 | V5 night | main pairs |
|---|---|---|---|---|---|---|
| MAIN: checked on the sheets (not propagated) | 82.14 % (69/84) [72.6-88.9] | 82.14 % (69/84) [72.6-88.9] | 83.33 % (70/84) [73.9-89.8] | 83.33 % (70/84) [73.9-89.8] | 84.52 % (71/84) [75.3-90.7] | V5 night vs V2: +2/-0, p 0.5; V5 night vs V4 night: +1/-0, p 1 |
| all scored crops | 82.76 % (72/87) [73.5-89.3] | 82.76 % (72/87) [73.5-89.3] | 83.91 % (73/87) [74.8-90.2] | 83.91 % (73/87) [74.8-90.2] | 85.06 % (74/87) [76.1-91.1] | V5 night vs V2: +2/-0, p 0.5; V5 night vs V4 night: +1/-0, p 1 |
| cap4 (max 4 crops per car) | 88.52 % (54/61) [78.2-94.3] | 88.52 % (54/61) [78.2-94.3] | 90.16 % (55/61) [80.2-95.4] | 90.16 % (55/61) [80.2-95.4] | 91.80 % (56/61) [82.2-96.4] | V5 night vs V2: +2/-0, p 0.5; V5 night vs V4 night: +1/-0, p 1 |
| crop < 100 px wide | no items | no items | no items | no items | no items | V5 night vs V2: +0/-0, p 1; V5 night vs V4 night: +0/-0, p 1 |
| v05_gulshan1_mirpur12 | 100.00 % (45/45) [92.1-100.0] | 100.00 % (45/45) [92.1-100.0] | 100.00 % (45/45) [92.1-100.0] | 100.00 % (45/45) [92.1-100.0] | 100.00 % (45/45) [92.1-100.0] | V5 night vs V2: +0/-0, p 1; V5 night vs V4 night: +0/-0, p 1 |
| v07_gulshan_evening | 81.82 % (9/11) [52.3-94.9] | 81.82 % (9/11) [52.3-94.9] | 90.91 % (10/11) [62.3-98.4] | 81.82 % (9/11) [52.3-94.9] | 90.91 % (10/11) [62.3-98.4] | V5 night vs V2: +1/-0, p 1; V5 night vs V4 night: +0/-0, p 1 |
| v08_gulshan_mirpur_dohs | 58.06 % (18/31) [40.8-73.6] | 58.06 % (18/31) [40.8-73.6] | 58.06 % (18/31) [40.8-73.6] | 61.29 % (19/31) [43.8-76.3] | 61.29 % (19/31) [43.8-76.3] | V5 night vs V2: +1/-0, p 1; V5 night vs V4 night: +1/-0, p 1 |

## T1 secondary: Partly counted as Yes (all 171 crops)

| | V2 | V4 | V4 night | V5 | V5 night | main pairs |
|---|---|---|---|---|---|---|
| MAIN: checked on the sheets (not propagated) | 81.01 % (128/158) [74.2-86.4] | 81.01 % (128/158) [74.2-86.4] | 82.91 % (131/158) [76.3-88.0] | 82.28 % (130/158) [75.6-87.4] | 84.81 % (134/158) [78.4-89.6] | V5 night vs V2: +7/-1, p 0.0703; V5 night vs V4 night: +4/-1, p 0.375 |
| all scored crops | 82.46 % (141/171) [76.1-87.4] | 82.46 % (141/171) [76.1-87.4] | 84.21 % (144/171) [78.0-88.9] | 83.63 % (143/171) [77.4-88.4] | 85.96 % (147/171) [80.0-90.4] | V5 night vs V2: +7/-1, p 0.0703; V5 night vs V4 night: +4/-1, p 0.375 |
| cap4 (max 4 crops per car) | 84.50 % (109/129) [77.3-89.7] | 84.50 % (109/129) [77.3-89.7] | 86.82 % (112/129) [79.9-91.6] | 86.05 % (111/129) [79.0-91.0] | 89.15 % (115/129) [82.6-93.4] | V5 night vs V2: +7/-1, p 0.0703; V5 night vs V4 night: +4/-1, p 0.375 |
| crop < 100 px wide | 100.00 % (3/3) [43.8-100.0] | 100.00 % (3/3) [43.8-100.0] | 100.00 % (3/3) [43.8-100.0] | 100.00 % (3/3) [43.8-100.0] | 100.00 % (3/3) [43.8-100.0] | V5 night vs V2: +0/-0, p 1; V5 night vs V4 night: +0/-0, p 1 |
| v05_gulshan1_mirpur12 | 97.53 % (79/81) [91.4-99.3] | 97.53 % (79/81) [91.4-99.3] | 98.77 % (80/81) [93.3-99.8] | 98.77 % (80/81) [93.3-99.8] | 100.00 % (81/81) [95.5-100.0] | V5 night vs V2: +2/-0, p 0.5; V5 night vs V4 night: +1/-0, p 1 |
| v07_gulshan_evening | 65.52 % (19/29) [47.3-80.1] | 65.52 % (19/29) [47.3-80.1] | 68.97 % (20/29) [50.8-82.7] | 65.52 % (19/29) [47.3-80.1] | 68.97 % (20/29) [50.8-82.7] | V5 night vs V2: +1/-0, p 1; V5 night vs V4 night: +0/-0, p 1 |
| v08_gulshan_mirpur_dohs | 70.49 % (43/61) [58.1-80.4] | 70.49 % (43/61) [58.1-80.4] | 72.13 % (44/61) [59.8-81.8] | 72.13 % (44/61) [59.8-81.8] | 75.41 % (46/61) [63.3-84.5] | V5 night vs V2: +4/-1, p 0.375; V5 night vs V4 night: +3/-1, p 0.625 |

## T2 NightLPD-BD test split (60 photos)

| | V2 | V4 | V4 night | V5 | V5 night | main pairs |
|---|---|---|---|---|---|---|
| found: all test plates | 84.29 % (59/70) [74.0-91.0] | 85.71 % (60/70) [75.7-92.1] | 85.71 % (60/70) [75.7-92.1] | 85.71 % (60/70) [75.7-92.1] | 85.71 % (60/70) [75.7-92.1] | V5 night vs V2: +1/-0, p 1; V5 night vs V4 night: +1/-1, p 1 |
| found: dark photos (grey < 60) | 83.78 % (31/37) [68.9-92.3] | 86.49 % (32/37) [72.0-94.1] | 86.49 % (32/37) [72.0-94.1] | 86.49 % (32/37) [72.0-94.1] | 86.49 % (32/37) [72.0-94.1] | V5 night vs V2: +1/-0, p 1; V5 night vs V4 night: +1/-1, p 1 |
| found: small plate (< 100 px) | 11.11 % (1/9) [2.0-43.5] | 22.22 % (2/9) [6.3-54.7] | 22.22 % (2/9) [6.3-54.7] | 11.11 % (1/9) [2.0-43.5] | 11.11 % (1/9) [2.0-43.5] | V5 night vs V2: +0/-0, p 1; V5 night vs V4 night: +0/-1, p 1 |
| end-to-end: MAIN: readable plates, found and read exactly | 88.37 % (38/43) [75.5-94.9] | 86.05 % (37/43) [72.7-93.4] | 88.37 % (38/43) [75.5-94.9] | 86.05 % (37/43) [72.7-93.4] | 86.05 % (37/43) [72.7-93.4] | V5 night vs V2: +2/-3, p 1; V5 night vs V4 night: +1/-2, p 1 |
| end-to-end: readable plates, Yes only | 96.55 % (28/29) [82.8-99.4] | 96.55 % (28/29) [82.8-99.4] | 96.55 % (28/29) [82.8-99.4] | 93.10 % (27/29) [78.0-98.1] | 93.10 % (27/29) [78.0-98.1] | V5 night vs V2: +0/-1, p 1; V5 night vs V4 night: +0/-1, p 1 |
| end-to-end: readable plates in dark photos | 85.00 % (17/20) [64.0-94.8] | 80.00 % (16/20) [58.4-91.9] | 80.00 % (16/20) [58.4-91.9] | 75.00 % (15/20) [53.1-88.8] | 75.00 % (15/20) [53.1-88.8] | V5 night vs V2: +1/-3, p 0.625; V5 night vs V4 night: +1/-2, p 1 |
| reading: readable plates, reading the authors' box | 88.37 % (38/43) [75.5-94.9] | 88.37 % (38/43) [75.5-94.9] | 88.37 % (38/43) [75.5-94.9] | 88.37 % (38/43) [75.5-94.9] | 86.05 % (37/43) [72.7-93.4] | V5 night vs V2: +0/-1, p 1; V5 night vs V4 night: +0/-1, p 1 |

Boxes that match no authors' box, 60 photos (mostly unlabelled plates, see the scorer note): V2 1, V4 2, V4 night 2, V5 1, V5 night 1

## T3 150 hand-boxed 4K test frames, plates found (IoU 0.5)

| | V2 | V4 | V4 night | V5 | V5 night | main pairs |
|---|---|---|---|---|---|---|
| MAIN: all plates | 13.78 % (31/225) [9.9-18.9] | 21.78 % (49/225) [16.9-27.6] | 21.78 % (49/225) [16.9-27.6] | 20.89 % (47/225) [16.1-26.7] | 20.89 % (47/225) [16.1-26.7] | V5 night vs V2: +16/-0, p < 0.001; V5 night vs V4 night: +7/-9, p 0.804 |
| dark frames (grey < 60) | 13.45 % (23/171) [9.1-19.4] | 23.98 % (41/171) [18.2-30.9] | 23.98 % (41/171) [18.2-30.9] | 22.81 % (39/171) [17.2-29.7] | 22.81 % (39/171) [17.2-29.7] | V5 night vs V2: +16/-0, p < 0.001; V5 night vs V4 night: +7/-9, p 0.804 |
| plate < 32 px wide | 0.00 % (0/63) [-0.0-5.7] | 0.00 % (0/63) [-0.0-5.7] | 0.00 % (0/63) [-0.0-5.7] | 0.00 % (0/63) [-0.0-5.7] | 0.00 % (0/63) [-0.0-5.7] | V5 night vs V2: +0/-0, p 1; V5 night vs V4 night: +0/-0, p 1 |
| plate < 100 px wide | 2.27 % (4/176) [0.9-5.7] | 9.09 % (16/176) [5.7-14.3] | 9.09 % (16/176) [5.7-14.3] | 7.95 % (14/176) [4.8-12.9] | 7.95 % (14/176) [4.8-12.9] | V5 night vs V2: +10/-0, p 0.002; V5 night vs V4 night: +6/-8, p 0.79 |
| plate >= 100 px wide | 55.10 % (27/49) [41.3-68.1] | 67.35 % (33/49) [53.4-78.8] | 67.35 % (33/49) [53.4-78.8] | 67.35 % (33/49) [53.4-78.8] | 67.35 % (33/49) [53.4-78.8] | V5 night vs V2: +6/-0, p 0.0312; V5 night vs V4 night: +1/-1, p 1 |
| v05 | 14.29 % (10/70) [7.9-24.3] | 21.43 % (15/70) [13.4-32.4] | 21.43 % (15/70) [13.4-32.4] | 20.00 % (14/70) [12.3-30.8] | 20.00 % (14/70) [12.3-30.8] | V5 night vs V2: +4/-0, p 0.125; V5 night vs V4 night: +3/-4, p 1 |
| v07 | 17.14 % (12/70) [10.1-27.6] | 27.14 % (19/70) [18.1-38.5] | 27.14 % (19/70) [18.1-38.5] | 30.00 % (21/70) [20.5-41.5] | 30.00 % (21/70) [20.5-41.5] | V5 night vs V2: +9/-0, p 0.0039; V5 night vs V4 night: +2/-0, p 0.5 |
| v08 | 10.59 % (9/85) [5.7-18.9] | 17.65 % (15/85) [11.0-27.1] | 17.65 % (15/85) [11.0-27.1] | 14.12 % (12/85) [8.3-23.1] | 14.12 % (12/85) [8.3-23.1] | V5 night vs V2: +3/-0, p 0.25; V5 night vs V4 night: +2/-5, p 0.453 |

Boxes that match no hand box, per frame: V2 0.067, V4 0.1, V4 night 0.1, V5 0.093, V5 night 0.093
ms per 4K frame (PC GPU): V2 92.9, V4 109.0, V4 night 121.3, V5 107.9, V5 night 122.7

## T1 crops where V2 and V5 night mode differ (all scored crops)

V2 wrong, V5 night right: 2, V2 right, V5 night wrong: 0. The crops and texts are in `T1_differences_team_only.md` (team only: YouTube licence).

