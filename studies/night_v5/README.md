# Night work for BanglaLPR V4 and V5 (25 Nov - 7 Dec 2026)

The faculty asked the team to make the plate reader work at night. This folder holds the code, guides and results of
that work. The apps themselves are in [`system/V4`](../../system/V4/README.md) and [`system/V5`](../../system/V5/README.md).

**Where things stand (7 Dec 2026):** V5 is chosen on **validation only**. Night val crops 87.20 → 90.85 % exact
(p = 0.11), YouTube val crops 88.98 → 94.92 % (p = 0.016), day unchanged; night plate finding 138 → 139 of 143.
**Step 5, the test run (7 Dec 2026):** [`4_test_labels_and_proof/`](4_test_labels_and_proof/README.md). Labels are
by Claude (AI), not the team.
- In 4K night video, V5 finds 20.9 % of the plates against V2's 13.8 % (+16 / -0, p < 0.001). V4 finds 21.8 %, so
  the gain comes from V4's dark zoom.
- Reading on test is not significantly different: night crops 82.1 → 84.5 %, NightLPD-BD end-to-end
  88.4 → 86.0 %.

| Folder | What | On the author's PC |
|---|---|---|
| [`V5_NIGHT_PLAN.md`](V5_NIGHT_PLAN.md) | The V5 plan (steps 1-5, decision rules fixed before training) | `D:\498R\V5_NIGHT_PLAN.md` |
| [`1_night_week/`](1_night_week/) | Night week plan (25 Nov - 1 Dec), the offline labelling page and label merge (`night_tools/`), night field-test template, model search guide, night results sheets for V3 and V4 | `D:\498R\Last one week Task` |
| [`2_youtube_collection/`](2_youtube_collection/) | Kaggle notebooks that read night plates from 4K YouTube night drives (`kaggle_night_plates/`), the detector check, and the tools that turn checked plates into a training set (`night_dataset_collector/`) | `D:\498R\Google YT Video` |
| [`4_test_labels_and_proof/`](4_test_labels_and_proof/README.md) | Step 5: how Claude (AI) made the T1-T3 test labels (method, tools, counts), the rules written before the run, the one test run of V2 / V4 / V5 and its results | `D:\498R\V5_Night_Work` (`7_Proof_run`, `tools`) |
| [`3_v5_training/`](3_v5_training/README.md) | Steps 1-3: V2 hash freeze, training data build and leak check (0 leaks), the Kaggle detector and reader notebooks, the 60-epoch detector re-run, and the real Kaggle outputs (`5_Kaggle_training/kaggle_outputs/`: executed notebooks, logs, val analyses) | `D:\498R\V5_Night_Work` |

The NightLPD-BD night dataset used here is on Mendeley Data (bnw8r23dgf, CC BY 4.0); the 6 night-vision papers the
plan lists are named in the plan, not copied (publisher licences).

**Not in the repo, on purpose:**
- **Frames, plate crops and the training pack from the YouTube videos.** The videos belong to their makers, so their
  frames stay inside the team (team Drive). Only code, counts and results are here.
- **The test label packs** (T1 YouTube crops, T3 frames): they hold video frames, and the test must stay unseen.
- **The teammate's 98 night phone photos, their labels and per-photo results:** photos of private cars. The method
  and scripts are in `3_v5_training/6_Teammate_test/`; the totals (V5 48, V4 47, V2 45 of 56 sure plates, not
  significant) are in [`system/V5/README.md`](../../system/V5/README.md).
- **Kaggle weights and output zips:** the chosen weights are in `system/V5/models/weights/`; the rest are on the team Drive.
- **Per-epoch training logs** (2-7 MB each): the executed notebooks and the val analyses hold the results.

**AI help:** Claude Code (an AI assistant) wrote most of the scripts, checked the collected crops, boxed the 350
training frames (job D) and labelled the teammate photos, as the READMEs inside say. On 7 Dec 2026 it also made **the test labels T1-T3**
(one blind labeller per set; see `4_test_labels_and_proof/`), so the test numbers are against AI labels.
