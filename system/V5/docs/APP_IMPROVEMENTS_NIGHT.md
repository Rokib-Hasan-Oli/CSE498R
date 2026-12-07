# BanglaLPR — app improvements for night and low light (30 Nov 2026)

What helps a phone read a number plate in the dark, ordered by how much we expect it to help. **Built in V4** marks
what V4 already does. **Measured** marks what we have numbers for. Everything else is a suggestion.

## 1. What our own measurements already say

| Finding | Where it comes from |
|---|---|
| Making a dark photo brighter in software (gamma curve) found **0 more plates** on the val photos than V3 (every variant). | `V4/results/LOWLIGHT_RESULTS.md` (30 Nov 2026) |
| A second look at input size 960 on dark photos (V4 dark zoom): test night plates 122 → 123 of 141, p = 1.0. | same |
| HVI-CIDNet low-light enhancement did **not** help night plates either. | HVI-CIDNet study, 26 Oct 2026 |
| Night mode (10 readings vote, CLAHE copy): night plate crops 84.6 → 86.2 % (1 plate, p = 1.0); whole night photos no change. | `V3/results/NIGHT_MODE_RESULTS.md` (22 Nov 2026) |
| V3 finds 89.9 % of NightLPD-BD plates, but only **48.8 % of small, far plates** (< 100 px wide) against 94.4 % of bigger ones. | `V3/results/night_test/` (26 Nov 2026) |
| The model is fine when it gets enough light and enough pixels on the plate; it fails on far plates and on plates nobody lit. | the two rows above |

So the biggest wins at night are **light on the plate** and **more pixels on the plate**, not image filters.
"Dark mode" for the model does not mean a brighter filter: it means getting a better picture from the camera.

## 2. Camera side: get a better picture (biggest effect)

| # | Improvement | Why it helps | Status |
|---|---|---|---|
| 1 | **Auto light**: switch the phone light on by itself when the camera sees a dark scene for ~1 s | a lit plate is readable; number plates reflect light back to the camera | **Built in V4** (web: Android Chrome; Android app) |
| 2 | **Exposure boost** in the dark (exposure compensation to the maximum) | a brighter raw picture with less noise than a software gain | **Built in V4** |
| 3 | **Meter focus and exposure on the plate** once it is found (and on a tap) | at night the phone meters on the dark background and burns the bright plate out, or focuses on the wrong thing | **Built in V4** (Android: CameraX FocusMeteringAction; web: pointsOfInterest where Chrome allows) |
| 4 | **Bright view**: show the user a brighter preview so they can aim | helps the person aim; the model reads the real frame | **Built in V4** |
| 5 | **Tips on screen**: "move closer", "hold still", "too dark" | far plates are the main failure (48.8 % found); the user can fix that in a second | **Built in V4** |
| 6 | **Dark zoom**: on a dark frame, run the plate detector a second time at a bigger input size | a far plate keeps more pixels | **Built in V4, measured**: test night plates found 122 → 123 of 141 (p = 1.0), 1 more extra box on 1,153 test photos; small help only |
| 7 | **Auto zoom-in** when the plate is small: camera zoom (sensor crop) instead of upscaling later | more real pixels on a far plate | **Built in V4 (1 Dec), switch On/Off**: web (Chrome on Android, `zoom` constraint) + Android (CameraX `setZoomRatio`): small plate for ~1 s -> zoom so it is ~12 % of the width (x4 at most); no plate for ~4 s -> zoom out. Needs a phone to measure |
| 8 | **Burst / multi-frame**: take 3–5 frames and read each; vote (Live scan already votes over 3 frames) | one noisy frame can read a wrong but valid-looking plate | partly built (FrameVote, 26 Nov) |
| 9 | **Phone night mode** | the phone keeps the shutter open longer and merges several exposures | **Built in V4 (1 Dec)**: on phones that offer CameraX's NIGHT extension (the maker's own night mode), **Night photo** takes one photo with it and reads it; on other phones **Night shot** averages 8 frames. In a dark live scan the app also asks for Camera2 scene NIGHT or the longest auto exposure. Which phones offer the extension is up to the maker; not yet tried on a phone |
| 10 | **Higher resolution for Live scan at night** (1920×1080 instead of 1280×720) | more pixels on far plates; slower | suggestion; test the speed on a real phone |
| 11 | **Skip blurry frames** (sharpness of the plate crop, Laplacian variance) | night frames use long exposures, so shake blurs them | **Built in V4 (1 Dec), switch On/Off, measured**: threshold 641.7 picked on val; test crops it skips are read right 67.5 % vs 93.3 % for kept ones; phone = PC on 765/766 val crops |
| 12 | **IR lamp / IR camera** for a fixed gate camera | works with no visible light; plates reflect IR | **Guide** `docs/IR_GATE_CAMERA_GUIDE.md`; grey (IR-style) crops read 90.94 vs 91.71 % in colour on test (p = 0.36). Live RTSP input not built |

## 3. Model side (needs training, the real fix)

| # | Improvement | Status |
|---|---|---|
| 13 | Train the detector and readers with **real night plates** (NightLPD-BD train split + our walks) and NightAug-style synthetic night | kit `35night` built (22 Nov), not run on Kaggle yet |
| 14 | Train on **small, far plates** (copy-paste small plates, mosaic, or train at a larger input size) | suggestion; this is the 48.8 % hole |
| 15 | **Glare / headlight-flare augmentation** (white blobs, overexposed plates) | suggestion; common at night with the phone light |
| 16 | Type the plate texts of NightLPD-BD (labelling page built 26 Nov) so night **reading** can be measured, not only finding | in progress (team labelling) |
| 17 | Retrain readers on night crops after the texts are typed | after 16 |

## 4. App flow (better records, fewer wrong plates)

| # | Improvement | Status |
|---|---|---|
| 18 | **Correct "Check manually" plates** (type the right text); keep it as training data | **Built in V4 (1 Dec), switch On/Off**: web + Android; record gets status "Corrected by user", CSV keeps the model reading, pair saved in `records/corrections/corrections.csv` |
| 19 | Save the **scene light, light on/off, exposure** with each record, so the team can see later which settings read best | suggestion (easy: add CSV columns) |
| 20 | **Watchlist alert only for verified plates**, or ask for a second look on "likely" ones | suggestion; avoids false alarms at night |
| 21 | **Field test log** in the app (place, light, distance), filled for every night walk | template exists (`Last one week Task/5_Night_field_test`) |

## 5. How to show it works (for the supervisor)

1. Night walk with the phone: the same plates with **Light Off** and **Light Auto**, same distance (pairs).
2. Count plates found and read right for each pair (`V3/tools/night_test.py walk --log ...` does the paired test).
3. Report the numbers with their dates; say plainly what was not measured on a phone yet.
