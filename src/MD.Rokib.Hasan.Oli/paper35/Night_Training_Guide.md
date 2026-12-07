# Night training on Kaggle GPU T4 x2: step by step

**Question.** Do our plate detector and character reader read **night** plates better when they train on more
night images: the real ones repeated, plus synthetic night made from day photos? The HVI-CIDNet study already
showed that brightening the photo does not help.

**Why it may work.** Only about 3.5 % of the detector's training photos (301 of 8,574) and 3.1 % of the reader's
training crops (168 of 5,465) are night images (rule: mean grey < 60, or a NightLPBD image). V2 reads 83.3 % of the 60
night test photos right, against 96.5 % of the 144 day photos.

**Arms** (same network and recipe, only the training data changes):

| Arm | Training data | Trained |
|---|---|---|
| `base` | the normal training set (V2's recipe) | detector + reader |
| `real` | + 3 extra copies of every real night training image | reader only |
| `night` | + the same copies + **synthetic night** on 40 % of all training images | detector + reader |

Synthetic night (`p35_night.py`, `NightAug`) is made on the fly during training. Every time an image is picked, one
of three styles: *dark* (darkened street, often a lit centre with black edges as with a flash or headlight, plate kept
brighter), *glare* (headlight blooms beside the plate; for crops an over-exposed, washed-out plate), *flat* (low
contrast under street lights). Then sodium / LED colour, sensor noise, sometimes motion blur, a smaller plate, JPEG.
It was checked against real night images of the dataset before the run (mean grey of the synthetic photos: median 61,
real night val photos 58; contrast of synthetic crops: median 55, real night test crops 50). Cell 3 shows examples.

**Seeds.** Readers 1, 2, 3 per arm (9 runs); detectors 1, 2 per arm (4 runs). The same seed gives every arm the same
start weights and data order, so arms are compared plate by plate per seed.

**Test sets (never changed, nothing synthetic is scored):**
- Reader: the OCR test crops (65 night, 480 clear, 651 in all) and the val crops (46 night, 766 in all).
- Detector: the detection test photos (71 night photos).
- Whole photos: e2e_test, 60 NightLPBD night photos and 144 BLPD day photos, every detector x reader of a seed.

**Decided before the run:** an arm helps the reader only if it is better than `base` on **val night in every seed**;
test is the report. Day (`test clear`, `day` photos) must not get worse by more than about 1 point.

---

## 1. Import and set up
1. kaggle.com → **Create → New Notebook → File → Import Notebook** → upload `kaggle/paper35night_kaggle.ipynb`.
2. **Session options:** Accelerator **GPU T4 x2**, Internet **On**, Persistence: Files only.
3. *(Optional)* **Add Input → Datasets →** `498r-bangla-lpr-all-in-one` if the team made it (otherwise the notebook
   downloads dataset v1.1 itself).

## 2. Quick test first (about 15-20 min)
First code cell: `FAST = True`. **Run All** in the interactive session. Check:

| Cell | You should see |
|---|---|
| 0. Setup | two `Tesla T4` lines |
| 2. Dataset | `dataset: ...`, the counts, no version warning (v1.1) |
| 3. Night packs | `det_night_train_images 301`, `rec_night_train_images 168`, `NIGHT READY`, then four picture sheets |
| 4. Runs | thirteen `[done] night_..._sN code=0` lines (1 epoch each; the numbers mean nothing) |
| 5. Whole photos | `[e2e] s1 det base + reader base: ...` lines |
| 6. Compare | the reader, detector and whole-photo tables |
| last cell | `packed /kaggle/working/paper35night_outputs.zip` |

**Look at the pictures in cell 3.** The synthetic night should look like a night street (dark or glaring, plate still
readable for a person). If the plate is unreadable to you in most examples, stop and tell Rokib.

## 3. The real run (about 6 h)
`FAST = False` → **Save Version → Save & Run All (Commit)**. You can close the tab. (Earlier runs: a YOLOv8n reader
took 32 min for 70 epochs on a T4; the V2 detector recipe 79 min for 60 epochs with two jobs at once.)

## 4. What to check before trusting the numbers
- Every job `code=0`; every run in the tables shows `70/70` (readers) or `60/60` (detectors), no "(stopped early)".
- The `night` arm logs show `[p35_night] NightAug(crop, p=0.4)` (readers) or `NightAug(photo, p=0.4)` (detectors),
  and the `base` / `real` logs do not.
- The `base` readers should be near the team's earlier YOLOv8n readers on v1.1 (86.18 % at 50 epochs, 86.79 % at
  100 epochs on the test crops); the `base` detectors near the V2 detector (test mAP50 99.0, 98.02 % of plates found).
  Far below means the run failed.

## 5. How to read the result
- **Readers:** the "Mean difference over seeds" table, row `night` / `val night`. A gain counts only if it has the
  same sign in every seed. Then the same on `test night`, and check `test clear` (day) did not drop.
- `real` against `night` tells you what the synthetic night adds on top of repeating the real night images.
- **Detectors:** night plates found and night mAP50; the base detector already finds about 90 % of night plates, so
  the reader is where most of the gain can be.
- **Whole photos:** `night + night` against `base + base` of the same seed on the 60 night photos is the system result
  to report. For reference (checked on the team PC, 22 Nov 2026, same code): the V2 detector with ONE reader (the
  #11 YOLOv8n character reader) reads 58.33 % of the night photos and 93.75 % of the day photos; V2 with all its
  readers and the low-light retry reads 83.33 % / 96.53 %. So one reader at night has a lot of room. The detector-only and reader-only rows show which part made the difference.
- The night sets are small (65 crops, 60 photos): a 2-3 point difference can be noise. Most night test images come
  from NightLPBD, like many night training images, so a gain may partly be "same camera and place". **A new night
  video from another place is the real test**: record one, and run the trained models on it.

## 6. Store the outputs
| File | Where |
|---|---|
| `paper35night_results.zip`, `night_results.md` | GitHub `weights/paper35/<your-name>/night/` |
| `paper35night_outputs.zip` (13 `best.pt`) | team Drive `498R / weights / paper35 / night /` |

Then Rokib puts the best `night` reader and detector (chosen on val) into the BanglaLPR V2 evaluation on the PC
(`BanglaLPR_System/eval/system_eval.py`) to see what they change for the whole system.

## Common problems
| Problem | Fix |
|---|---|
| cell 3 stops | read the printed error; usually the dataset download failed (Internet off) |
| a run ends after a few minutes in the full run | read `logs/night_<part>_<arm>_s<seed>.log` |
| `[time cap] ... stopping` in a log | the session was slow: that run is "(stopped early)"; re-run only it (edit Q0 / Q1 in cell 4) |
| `CUDA out of memory` | in cell 4 add `batch=16` to `RECJOB(...)` (readers) for every arm, so the arms stay equal |
