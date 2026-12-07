# V4 dark photos: what helps the model FIND plates? (2026-11-30)

Made by `tools/lowlight_eval.py` (choices on val, test once) and `tools/lowlight_report.py`.
Found = a box with IoU >= 0.5 on the plate. "Dark" = mean grey of the photo < 60: what the app can see, so the step runs only there. Night photos lit by a flash are night but not dark; the step does not run on them.

Val photos: 896 of ours (83 night), 60 NightLPD-BD; the dark trigger fired on 73 photos (0 of them day photos).

**Rule fixed before looking:** most plates found on val night photos (ours night + NightLPD-BD), at most 5 more extra boxes on our val photos than V3. **Picked on val: `+zoom960|dark|0.25`** = the main detector again at input size 960 on dark photos, boxes with confidence >= 0.25 added.

## Val (candidates; plates found)

| System | Our night photos | NightLPD-BD | Dark night photos (step runs) | NightLPD-BD small plates | All our photos | Extra boxes, ours | Extra boxes, NightLPD-BD |
|---|---|---|---|---|---|---|---|
| V3 | 79/80 (98.75 %) | 58/63 (92.06 %) | 67/72 (93.06 %) | 2/3 (66.67 %) | 826/850 (97.18 %) | 49 | 5 |
| +zoom960|dark|0.25 | 80/80 (100.0 %) | 58/63 (92.06 %) | 68/72 (94.44 %) | 2/3 (66.67 %) | 827/850 (97.29 %) | 49 | 6 |
| +gamma|dark|0.25 | 79/80 (98.75 %) | 58/63 (92.06 %) | 67/72 (93.06 %) | 2/3 (66.67 %) | 826/850 (97.18 %) | 49 | 5 |
| +gamma|miss|0.25 | 79/80 (98.75 %) | 58/63 (92.06 %) | 67/72 (93.06 %) | 2/3 (66.67 %) | 826/850 (97.18 %) | 49 | 5 |
| +gamma2|dark|0.25 | 79/80 (98.75 %) | 58/63 (92.06 %) | 67/72 (93.06 %) | 2/3 (66.67 %) | 826/850 (97.18 %) | 49 | 5 |
| +gamma2|miss|0.25 | 79/80 (98.75 %) | 58/63 (92.06 %) | 67/72 (93.06 %) | 2/3 (66.67 %) | 826/850 (97.18 %) | 50 | 5 |
| +zoom960|miss|0.25 | 79/80 (98.75 %) | 58/63 (92.06 %) | 67/72 (93.06 %) | 2/3 (66.67 %) | 827/850 (97.29 %) | 61 | 5 |
| +zoom1152|dark|0.25 | 80/80 (100.0 %) | 58/63 (92.06 %) | 68/72 (94.44 %) | 2/3 (66.67 %) | 827/850 (97.29 %) | 56 | 8 |
| +zoom1152|miss|0.25 | 79/80 (98.75 %) | 58/63 (92.06 %) | 67/72 (93.06 %) | 2/3 (66.67 %) | 827/850 (97.29 %) | 78 | 5 |
| +zoomgamma|dark|0.25 | 80/80 (100.0 %) | 58/63 (92.06 %) | 68/72 (94.44 %) | 2/3 (66.67 %) | 827/850 (97.29 %) | 51 | 5 |
| +zoomgamma|miss|0.25 | 79/80 (98.75 %) | 58/63 (92.06 %) | 67/72 (93.06 %) | 2/3 (66.67 %) | 827/850 (97.29 %) | 62 | 5 |
| +zoom+gamma|dark|0.25 | 80/80 (100.0 %) | 58/63 (92.06 %) | 68/72 (94.44 %) | 2/3 (66.67 %) | 827/850 (97.29 %) | 49 | 6 |
| +zoom+gamma|miss|0.25 | 79/80 (98.75 %) | 58/63 (92.06 %) | 67/72 (93.06 %) | 2/3 (66.67 %) | 827/850 (97.29 %) | 61 | 5 |
| +tiles|dark|0.25 | 80/80 (100.0 %) | 58/63 (92.06 %) | 68/72 (94.44 %) | 2/3 (66.67 %) | 827/850 (97.29 %) | 56 | 10 |
| +tiles|miss|0.25 | 79/80 (98.75 %) | 58/63 (92.06 %) | 67/72 (93.06 %) | 2/3 (66.67 %) | 828/850 (97.41 %) | 68 | 5 |
| +tilesgamma|dark|0.25 | 80/80 (100.0 %) | 58/63 (92.06 %) | 68/72 (94.44 %) | 2/3 (66.67 %) | 827/850 (97.29 %) | 58 | 8 |
| +tilesgamma|miss|0.25 | 79/80 (98.75 %) | 58/63 (92.06 %) | 67/72 (93.06 %) | 2/3 (66.67 %) | 828/850 (97.41 %) | 68 | 5 |

Names: `+<step>|<when>|<confidence>`; gamma = brightened copy, zoom960/1152 = bigger input size, tiles = 2 x 2 slices, when = dark / miss (nothing found) / darkmiss. Every gamma variant found exactly the same plates as V3: **brightening a dark photo did not help the model find plates.**

## Test (run once, 2026-11-30)

| System | Our night photos | NightLPD-BD | Dark night photos (step runs) | NightLPD-BD small plates | All our photos | Extra boxes, ours | Extra boxes, NightLPD-BD |
|---|---|---|---|---|---|---|---|
| V3 | 63/71 (88.73 %) | 59/70 (84.29 %) | 49/55 (89.09 %) | 1/9 (11.11 %) | 990/1011 (97.92 %) | 80 | 1 |
| +zoom960|dark|0.25 (V4) | 63/71 (88.73 %) | 60/70 (85.71 %) | 50/55 (90.91 %) | 2/9 (22.22 %) | 990/1011 (97.92 %) | 81 | 2 |

Paired on the 141 night test plates: found only by V4 **1**, only by V3 **0**, exact McNemar p = **1.0**.

## Run 1 (kept, not used)

The first run switched the step on for EVERY night photo (all NightLPD-BD and NightLPBD photos), which the app cannot know: a phone sees only how dark the picture is. It picked `+zoom960|dark|0.5`. Its test: night plates found only by it 5, only by V3 1, p = 0.2188.
Files: `lowlight_eval_run1_all_night_as_dark.json`, `lowlight_eval_run1_val.log`, `lowlight_eval_run1_test.log`.

## What this means for the app

- A brighter picture is for the **person** (Bright view helps aim), not for the model.
- What the model needs at night is **light on the plate** and **more pixels on far plates**: V4 switches the phone light on by itself, raises the exposure, focuses on the plate, tells the user to move closer, and on dark photos looks again at a bigger size (dark zoom).
- Reading (the text) is not scored here: NightLPD-BD has no typed texts yet. V4 reads with the same readers as V3.
- The light, exposure and focus controls cannot be measured on stored photos; they need the night walk with Light Off / Auto pairs (`V3/tools/night_test.py walk`).
