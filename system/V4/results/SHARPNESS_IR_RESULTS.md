# V4 checks: blurry plates and grey (IR-style) plates (2026-12-01)

Made by `tools/sharpness_eval.py` on the dataset v1.1 OCR plate crops; choices on val, test once.

## Skip blurry frames

Sharpness = variance of the Laplacian of the plate crop (grey, resized to 64 px high). Rule fixed before looking: largest threshold skipping at most 5 % of the val crops read right. **Threshold picked on val: 641.7.**

| Crops | Skipped | Skipped crops read right | Kept crops read right | All crops read right |
|---|---|---|---|---|
| Val (766) | 43 (5.61 %) | 79.07 % | 90.32 % | 89.69 % |
| Val with 9 px motion blur (766) | 102 (13.32 %) | 68.63 % | 79.97 % | 78.46 % |
| **Test (651)** | 40 (6.14 %) | 67.5 % | 93.29 % | 91.71 % |

In the app, a skipped plate is still shown (marked blurry) but is not saved and does not count as a vote; the next sharp frame is used. On stored crops this cannot show the gain of waiting for a sharper frame; that needs the phone.

## Grey pictures (an IR gate camera gives grey pictures)

| Crops | Colour read right | Grey read right | Only colour right | Only grey right | McNemar p |
|---|---|---|---|---|---|
| Val (766) | 89.69 % | 87.34 % | 26 | 8 | 0.0029 |
| **Test (651)** | 91.71 % | 90.94 % | 12 | 7 | 0.3593 |

A grey copy is not a real IR picture (paint and plates reflect IR differently), so this only says whether the readers need colour. Real IR photos from the gate camera must be tested before use.
