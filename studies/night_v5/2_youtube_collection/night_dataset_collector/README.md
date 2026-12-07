# Night dataset collector

This folder keeps only night plates whose number has been checked against the plate image. Each night video goes
through the same steps: Kaggle notebook, then a check (your review.html marks and/or Claude's eye check), then this
collector. The training-ready dataset built from it is in `training_set_v1/` (see its README). Since 5 Dec 2026
there is also `training_set_v1_cap4/`: the same set with at most 4 crops per plate number, so that cars seen in many
frames do not outweigh the others.

## What is in it now (5 Dec 2026, all 9 videos: v01 + Group 1 + Group 2)

| Video | Boxes found by V4 | Marked | **Clear plates** | Hard plates | Different numbers (clear) | Not-a-plate crops |
|---|---|---|---|---|---|---|
| v01_gulshan_night ("What Is Dhaka Like at Night? Gulshan 4K POV") | 989 | 125 (23 you, 102 Claude) | **26** (7 you, 19 Claude) | 12 | 15 | 67 |
| v02_banani_gulshan1_51min ("51 Minutes in Dhaka's Night Traffic \| Banani to Gulshan 1") | 3,106 | 1,117 (Claude) | **355** | 219 | 67 | 543 |
| v03_banani11_gulshan2 ("Dhaka 4K ASMR POV Drive \| Banani 11 to Gulshan 2") | 1,079 | 452 (Claude) | **58** | 56 | 30 | 338 |
| v04_gulshan1_hatirjheel ("Dhaka 4K ASMR POV Night Drive \| Gulshan 1 to Hatirjheel & Banani") | 1,002 | 350 (Claude) | **92** | 51 | 13 | 207 |
| v05_gulshan1_mirpur12 ("Dhaka Night Ride ASMR POV \| Gulshan 1 to Mirpur 12") | 1,629 | 545 (Claude) | **81** | 105 | 21 | 359 |
| v06_driving_dhaka_night ("Driving Through Dhaka at Night \| 4K City Ambience") | 1,734 | 406 (Claude) | **111** | 18 | 11 | 277 |
| v07_gulshan_evening ("Exploring Dhaka at Evening \| Gulshan 4K ASMR POV Drive") | 892 | 224 (Claude) | **29** | 44 | 14 | 151 |
| v08_gulshan_mirpur_dohs ("Is This the Wildest City at Night? Dhaka POV Ride \| Gulshan to Mirpur DOHS") | 1,318 | 495 (Claude) | **61** | 58 | 18 | 376 |
| v09_dhanmondi_walk ("MODERN DHAKA CITY DHANMONDI NIGHT LIFE - night walking street 4K") | 1,034 | 632 (Claude) | **0** | 0 | 0 | 632 |
| **Total** | 12,783 | 4,346 | **813** | 563 | 189 | 2,950 |

- **Clear plate** = the number is certain **and** every character can be read in this crop by itself. These are in
  `all_plates.csv` and `videos/<id>/plates/`.
- **Hard plate** = the number is certain (the same car is read clearly in nearby frames), but this crop alone is
  blurred, washed out, or has a cut or covered character. These are in `all_hard_plates.csv` and
  `videos/<id>/hard_plates/`. Use them **for training only**, never for a test.
- Not-a-plate crops are false boxes: shop signs, crossing signs, the YouTube SUBSCRIBE button, and similar.
- **Group 2 is complete** (5 Dec 2026): v03 came from the first Kaggle run; v04, v08 and v09 came from the second
  run (after Google Drive refused v04 in the first one). All four were checked the same way as Group 1.
- **v09 (Dhanmondi walk) gave no plate.** All 632 marked boxes are false boxes (shop and bank signs, windows,
  posters); they are kept as not-a-plate crops. 7 groups that may be plates were too blurred to read and are left out.

## How the 4 new videos (Group 1) were checked (5 Dec 2026)

You asked Claude to check every image itself. So for v02, v05, v06 and v07 Claude's marks are the only marks, and
the collector was run with `--accept-claude-fixes`. With that flag, Claude's "Wrong + correct number" marks count
too. v01 was collected without the flag and keeps its old rule.

The check had five steps:
1. **Grouped by car.** Readings within 4 s of each other that differ by at most 2 tokens form one group
   (`tools/group_plates.py`).
2. **Check sheets.** Every group with a crop at least 100 px wide was shown with up to 6 crops, widest first. Small
   crops were checked only for "not a plate". Marks are in `checks/work/<vNN>_marks.txt`:
   - A = the reading is right.
   - W = the reading is wrong, and the number read by eye is given.
   - N = not a plate.
3. **Zoom pass.** Groups that were unsure were shown again at the crops' native size. Groups that stayed unsure were
   left out. They are written as comments in the marks files.
4. **Propagation sheets.** Crops of an accepted group that were not on the check sheet, and that have the same model
   reading, were all looked at (`checks/work/<vNN>_prop_marks.txt`). 175 of 300 were kept.
5. **Quality pass.** Every accepted Claude crop was looked at once more and marked clear or hard
   (`checks/work/<vNN>_quality_marks.txt`).

What the check found:
- **Model readings are not ground truth.** In the clear set, 17 of the plates in these 4 videos were read wrong by
  the model and have Claude's corrected number (`model_was_right = 0`).
- **Letter mix-ups:** গ/ঘ, ব/গ, ব/ট and হ/ঘ.
- **Groups left out as unsure.** The ga/gha car (seen at 0:00 and 48 min in v02) and 3 v06 groups (G638, G639, G677) were
  left out because the letter after মেট্রো cannot be read.
- **One mistake by Claude was caught.** The first marks parser cut Bangla numbers short: in Python, `\d` also
  matches Bangla digits. This was found and fixed before collecting. All checks files were rebuilt.

## Folder layout

```
Night dataset collector/
  all_plates.csv / all_hard_plates.csv   every clear / hard plate of every video (paths relative to this folder)
  collector_summary.csv     one line per video (counts)
  training_set_v1/          the training-ready dataset (ocr/, recognition/, negatives/, README.md)
  checks/<video>__claude_checks.json     Claude's marks per video (same / wrong + fix / notplate, quality)
  checks/work/              groups, sheet indexes and the mark files behind the JSONs (README.txt = mark format)
  tools/                    collect_night_plates.py, group_plates.py, make_check_sheets.py, make_zoom_sheets.py,
                            marks_to_checks.py, quality_check.py, build_training_set.py, vocab.py (copy of V4's)
  videos/<video_id>/
    plates/ + labels.csv            clear plates: image, Bangla + English number, frame, time, box in the 4K frame,
                                    model reading, model_was_right, checked_by (user/claude), quality, note
    hard_plates/ + hard_labels.csv  hard plates, same columns
    frames_4k/              the full 4K frames that hold a clear or hard plate
    frame_boxes.csv         EVERY model box in those frames with its check (accepted / not a plate / not checked)
    not_plates/ + not_plates.csv    boxes marked "Not a plate"
    all_checks.csv          every mark and what the script did with it
    video_info.json         source run folder, checks files, all counts, date
```

## Rules the collector uses

| Mark | Goes in? | Label |
|---|---|---|
| Your **Same** | yes (clear), if the reading is a whole plate | model reading |
| Your **Wrong** + full correct number | yes (clear) | your typed number |
| Your **Wrong** with a missing or half number | no (listed as "incomplete") | |
| **Unreadable** / **Not a plate** | no (not-a-plate crops are kept in `not_plates/`) | |
| Claude's **Same** | yes; clear or hard by its quality mark | model reading |
| Claude's **Wrong** + full number | only with `--accept-claude-fixes` (Group 1 videos); clear or hard by its quality | Claude's number |
| Claude mark without a quality mark, when the checks file has had a quality pass | no ("quality not checked") | |
| No mark, even if the model said "verified" | no | |

Your marks win over Claude's. A whole plate means district, optional মেট্রো, one letter and 6 digits, the same
check V4 uses.

**v01 only:** Claude marked 7 plates Wrong and suggested numbers. They are still not in the collector. To confirm
them, import `checks\v01_gulshan_night__claude_checks.json` into your `Save info\review.html` (**⬆ Import notes**),
delete the `[Claude check]` note text of each suggestion you agree with, **💾 Save notes into HTML**, then run the v01
command below.

## Adding more videos later

1. Unzip each video's two zips into `Google YT Video\After Train 8 videos\` so that each gets
   `<video id>\night_plates\`.
2. Either mark the plates yourself in each `review.html` and pass it with `--notes`, or ask Claude to check them the
   same way as Group 1. That makes `checks\<video id>__claude_checks.json` with quality marks.
3. Collect each video, from the `tools` folder (example for one video):

```powershell
cd "D:\498R\Google YT Video\Night dataset collector\tools"
```

```powershell
python collect_night_plates.py --run "..\..\After Train 8 videos\v03_xxx\night_plates" --video-id v03_xxx --title "Video title" --claude-checks "..\checks\v03_xxx__claude_checks.json" --accept-claude-fixes
```

4. Put each new video into `SPLIT` at the top of `tools\build_training_set.py` (train, val or test), then rebuild the
   training set: `python build_training_set.py`.

Running the collector again for the same id rebuilds that video's folder. `all_plates.csv`,
`all_hard_plates.csv` and `collector_summary.csv` are rebuilt every time.

**The commands that made the current folder (5 Dec 2026).** Run them from `tools`; they need the
`_dataset_build` venv only for the check tools, not for the collector:

```powershell
python collect_night_plates.py --run "..\..\after Train\night_plates" --video-id v01_gulshan_night --title "What Is Dhaka Like at Night? Gulshan 4K POV" --notes "..\..\Save info\review.html" --claude-checks "..\checks\v01_gulshan_night__claude_checks.json"
```

```powershell
python collect_night_plates.py --run "..\..\After Train 8 videos\v02_banani_gulshan1_51min\night_plates" --video-id v02_banani_gulshan1_51min --title "51 Minutes in Dhaka's Night Traffic | Banani to Gulshan 1" --claude-checks "..\checks\v02_banani_gulshan1_51min__claude_checks.json" --accept-claude-fixes
```

(v03 to v09 are the same with their own folder, id and title; the titles are in `collector_summary.csv`.)

**v03 notes (5 Dec 2026).** 780 car groups; 25 big and 7 small check sheets, 51 groups in the zoom pass (24 accepted,
27 left out as not sure), 1 propagated crop. Left out on purpose: G116, an English-script plate ("DHAKA METRO-GA
30-1811"; the readers are Bangla-only), and G667/G668, a "00-0..." plate in a non-standard font. Many false boxes in
this video are the "At A Glance" title overlay, shop signs, LED screens and TO-LET boards.

**v04, v08, v09 notes (5 Dec 2026).**
- **Sheets:** v04 655 car groups (23 big + 6 small check sheets), v08 927 groups (25 + 11), v09 781 groups (29 + 4).
- **Zoom pass:** 63 groups (v04 24, v08 32, v09 7) on `zoom_038`-`zoom_053`. Many of them had clear digits but an
  unsure series letter (ঘ / গ / খ at night look alike). Those got one more step: the letter enlarged next to the
  same letter from already-checked clear plates and next to the printed letters (`checks/work/sheets/zoom/
  letters_group2/`). Accepted: v04 3, v08 12, v09 0. The other 48 stay out as "not sure".
- **Propagation:** 46 crops (v04 35, v08 11), all kept.
- **Quality:** v04 92 clear + 51 hard, v08 61 clear + 58 hard.
- **Audit of the clear crops V4 reads wrong** (they become test and val labels): the 21 such crops were looked at once
  more. Every label was right (V4 mostly misreads district names: জয়পুরহাট as জামালপুর, ঝালকাঠি, ...). 5 crops did not show
  every character by themselves (a cut first digit, a faint series letter), so they were moved to hard.
- **Numbers:** no number of v04 or v08 is in any other video.
- Plates of interest in v08: a ফরিদপুর-ল plate (V4 read জামালপুর), CNG plates (ঢাকা মেট্রো-থ), a ঢাকা মেট্রো-ট and a
  ঢাকা মেট্রো-ক plate. Old-style "ঢাকা-?" plates (G600, G782) were left out: the letter could not be read for sure.

## Before you use it in a paper

- **Labels:** apart from v01's 7 plates, every label comes from Claude's eye check, not from a person on the team.
  Before you report test numbers, look through the test plates yourself: `training_set_v1/ocr/test.csv`, 171 crops.
- **Detector data is not ready.** `frame_boxes.csv` holds the model's boxes only. A frame can train a detector only
  after every plate in it is boxed: remove the not-a-plate boxes and add the plates the model missed.
- **Licence:** the frames come from YouTube channels. Check each video's licence, or ask the channel, before you
  share the frames or show them in a paper.
