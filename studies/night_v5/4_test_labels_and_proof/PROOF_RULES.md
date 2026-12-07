# Step 5: the proof run, and its rules (written 7 Dec 2026, before the run)

Step 5 of `D:\498R\V5_NIGHT_PLAN.md`: run V2, V4 and V5 **once** on the night test sets T1, T2 and T3, and compare
them pair by pair on the same items. These rules were written before any system read a T1–T3 label made on
7 Dec 2026.

## Test sets and labels

All test labels were made by **Claude (AI)** on 7 Dec 2026, at the user's request, and not by the team. Each set had
one labeller, working blind. See the `claude_typing\README.md` and `claude_check\README.md` files.

| Set | Items | Labels | What it measures |
|---|---|---|---|
| T1 | 171 YouTube night test crops (videos v05, v07, v08) | `1_T1_YouTube_test_labels\T1_labels_final.csv`: 87 Yes, 84 Partly | reading only (the crops were cut before the run) |
| T2 | NightLPD-BD **test** split: 60 photos, 70 plate boxes from the dataset's authors | `NightLPD-BD_labels_final.csv` (val + test typed; test is scored) | finding (IoU 0.5), reading, end-to-end |
| T3 | 150 4K frames of v05, v07, v08 at random times | `2_T3_detection_frames\labels\`: 225 plates, 39 frames with no plate | finding only, small plates, dark frames |

## Systems

| Name | Code | Setting |
|---|---|---|
| **V2** | frozen V2 folder, run by the V3 engine (V3 = V2's engine and weights, checked 5 Dec 2026; the same way as the 5 Dec before-numbers) | normal (V2 has no night mode) |
| V4 | V4 folder and V4 code | normal, and night mode |
| **V5** | V5 folder and V5 code (v5 readers + v5_det60 dark zoom) | normal, and **night mode** |

The ablation comes from the sets themselves:
- **T1** measures only the readers. V5 against V4 there is the effect of the v5 readers.
- **T3** measures only finding. V5 against V4 there is the effect of the v5 dark-zoom detector.
- **T2** measures both together.

## Main comparisons (fixed now)

1. **V5 night mode against V2**, on each set. This is the night question: is the new app better at night than the
   frozen old one?
2. **V5 night mode against V4 night mode**, on each set. This asks whether the V5 training added anything over V4.

**Metrics:**
- T1: exact plate reading on the scorer's main row, the crops checked on the sheets.
- T2: end-to-end (found at IoU 0.5 and read exactly) over the readable test plates.
- T3: plates found at IoU 0.5, over all 225 plates.

**The rule:**
- A system is called **better** only if the paired McNemar exact test gives p < 0.05.
- Each rate gets a Wilson 95 % CI.
- Every other row (per video, small plates, dark frames, normal mode, T1 with Partly counted as Yes, false boxes per
  frame) is secondary and is reported as such.
- The run is done once. Nothing is re-tuned after it.

## Not part of this run

- T4, the day test ("day must not drop"). V5's day check was done on val only (`V5\results\V5_VAL_RESULTS.md`).
- T5, a field drive.
