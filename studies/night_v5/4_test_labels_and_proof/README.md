# Night test labels (T1–T3) and the step 5 test run (7 Dec 2026)

Step 5 of [`V5_NIGHT_PLAN.md`](../V5_NIGHT_PLAN.md): **V2, V4 and V5 were run once on the night test sets**, and the
results were compared pair by pair on the same items. The rules were fixed before the run in
[`PROOF_RULES.md`](PROOF_RULES.md). The full table is in [`RESULTS.md`](RESULTS.md) (and
[`results.json`](results.json)).

> **The test labels were made by Claude (AI), not by the team.** The plan gave the labelling to two team members per
> set. Instead, Claude Code made the labels on 7 Dec 2026, with one blind labeller per set. Read every number below as
> "scored against Claude's labels". A team re-check is planned.

## Results (main metric of each set)

| Test set | V2 | V4 night | **V5 night** | V5 night vs V2 | V5 night vs V4 night |
|---|---|---|---|---|---|
| T1: 84 YouTube night test crops (sure labels), read exactly | 82.14 % | 83.33 % | **84.52 %** | +2 / -0, p = 0.5 | +1 / -0, p = 1 |
| T2: NightLPD-BD test, 43 readable plates, found and read | 88.37 % | 88.37 % | 86.05 % | +2 / -3, p = 1 | +1 / -2, p = 1 |
| T3: 225 hand-boxed plates in 150 night 4K frames, found (IoU 0.5) | 13.78 % | 21.78 % | **20.89 %** | **+16 / -0, p < 0.001** | +7 / -9, p = 0.80 |

**What the table shows:**
- **V5 finds clearly more night plates than V2** in real 4K night video (T3). The gain comes from the dark zoom that
  V4 added.
- V5's night-trained second detector is not better than V4's dark zoom (T3).
- The reading gain of the V5 readers on validation is small on test and not significant (T1).
- On T2, V5 is one plate below V2.
- **Small far plates are the open problem.** No system finds any T3 plate under 32 px wide (63 plates), and only 8–9 %
  of the plates under 100 px.
- Not run: the day test T4.

## How the labels were made

| Set | Labels | Method |
|---|---|---|
| T1 | 171 crops: 87 sure + 84 best guess. Only sure crops are scored in the main row | Each crop was enlarged on contact sheets, plain and contrast-boosted. **No model reading was shown.** Typed by eye, then a second pass on cars seen in several crops (17 fixes). Then compared with Claude's own 5 Dec collection labels (168 / 171 the same; not independent, same AI) |
| T2 | 133 NightLPD-BD val + test plates: 60 sure, 30 best guess, 43 unreadable | The same contact-sheet typing. The plate boxes are the dataset authors' boxes |
| T3 | 150 4K frames, 225 plates, 39 frames with no plate | Candidate boxes came only from detectors that **no tested system uses**: the SAHI slice model, p02 YOLO12s, p21 YOLOv9s, p27 YOLOv10s and p35 YOLOv8s. There were 538 candidates. Each frame was checked by eye on one card. Then 192 zoomed spots were checked for plates that no detector proposed (44 boxes added), and every added box was looked at again |

**Box rule (T3):**
- Kept: every plate with at least half of it visible, near or far, sharp or blurred, readable or not.
- Left out: signs, posters, stickers, lights and rickshaw tin numbers.
- Unsure cases were left out.

**Tools:**
- [`tools/claude_label_sheets.py`](tools/claude_label_sheets.py) and
  [`tools/claude_typed_to_csv.py`](tools/claude_typed_to_csv.py): T1 and T2.
- [`tools/t3_candidates.py`](tools/t3_candidates.py), [`t3_cards.py`](tools/t3_cards.py),
  [`t3_spots.py`](tools/t3_spots.py) and [`t3_finish.py`](tools/t3_finish.py): T3. The counts are in
  [`t3_summary.json`](t3_summary.json).
- Scoring: [`proof_run.py`](proof_run.py) runs each version on its own code. V2 is frozen and runs through the V3
  engine (`system/V3/tools/night_test.py`). [`combine.py`](combine.py) gives the Wilson 95 % CI and the exact McNemar
  test.

**Not in the repo:**
- The label files themselves: the YouTube crops and the plate texts of real cars.
- The YouTube frames: the videos belong to their makers.
- `T1_differences_team_only.md`.

All of these stay on the team Drive.
