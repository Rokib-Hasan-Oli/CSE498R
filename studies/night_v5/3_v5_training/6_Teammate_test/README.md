# Teammate photo test (6 Dec 2026)

**Photos:** 98 phone photos in `D:\498R\New Dataset From Teammat`:
- sent by a teammate on 6 Dec 2026 (file names `photo_<n>_2026-12-06_22-14-16.jpg`);
- 964 × 1280 or 960 × 1280, almost all at night on Dhaka streets;
- 18 of them are dark (mean grey < 60).

No model was trained, tuned or chosen on them: V5's settings were fixed on validation before these photos were opened
(`BanglaLPR_System/V5/results/V5_VAL_RESULTS.md`). The user asked on 6 Dec 2026 to test with them.

These photos are **not** one of the step 5 test sets (T1–T4), whose labels the team makes. This is an extra, small
test.

## Labels (`labels.csv`, by Claude, blind)

The plates were read by eye by Claude **before any reader ran on these photos**. Plate proposals (boxes only) from
p18 @576 / @960, p06 and the V5 detector at conf 0.05 were cut out, enlarged and read (`make_proposals.py`,
`make_zoom.py`, the sheets in `proposal_sheets/` and `zoom_sheets/`). No reading of any model was shown.

| Kind | Count |
|---|---|
| `sure`: plate text certain | 57 plate-photo pairs in 57 photos, **28 distinct plates** |
| `unsure`: best guess, letter or digits not certain | 29 pairs |
| `no readable plate` | 17 photos: too blurry, overexposed, or no plate in view |

Notes on the labels:
- Many cars are in two to four photos, for example photos 2–4, 51/54/74/78 and 82–85. When one photo of a car is clear,
  the same text is used for its blurrier photos (noted in the `note` column).
- These are Claude's readings, not the team's. The team should check the `unsure` rows, and any `sure` row where a
  system disagrees, before these numbers go into a report.

## Rule (fixed before any system ran)

- A label is **read** when the system outputs a plate with exactly the same text (normalised as in every earlier
  test: no spaces or hyphens, Bangla digits). Plates in the background without a label are not scored.
- Score = number of the 57 `sure` pairs read. Systems are compared pair by pair (exact McNemar).
- The `unsure` rows are reported only as "agrees with Claude's guess", not as a score.

| System | Mode |
|---|---|
| V2 | normal (V2 has no night mode) |
| V4 | normal; night mode (vote10 + CLAHE, what the app's Auto mode uses at night) |
| V5 | normal; night mode (vote10 + CLAHE, what the app's Auto mode uses at night) |

- **Main comparison:** V5 against V4, both in night mode, since the photos are night photos and the app would be in
  night mode. The normal-mode pair and V5 against V2 are also reported.
- 57 pairs with repeated cars is a small test: a difference of a few plates is not significant.

## Files

| File | What |
|---|---|
| `labels.csv` | the labels |
| `outputs/<system>_<mode>.json` | every plate each system output, per photo |
| `RESULTS_TABLE.md` | the score tables and the per-photo table |
| `RESULTS.md` | the summary |
