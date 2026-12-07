# Last one week: night / low-light plan (Wed 25 Nov – Tue 1 Dec 2026)

**Task from the supervisor:** improve the app and the model, and show that they find and read licence plates in low
light / at night.
**Prepared:** 25 Nov 2026, from the team's own files and one new public dataset. Every number below comes from a
file; the file is named. Owners are suggestions: change them as you like.

---

## 0. In one minute: what we do this week

1. **Today: start the night training on Kaggle.** The notebook is ready (`2_Night_training_kit`). It trains our plate
   detector and character reader with more night images: the real night images repeated, plus synthetic night made
   from day photos. About 6 h on Kaggle GPU T4 x2.
2. **Use a new night dataset as a fair test.** NightLPD-BD (Daffodil International University, July 2026): 401 night
   photos from Dhaka with 436 plates. **None of its photos is in our dataset** (checked 25 Nov). It has plate boxes but
   no plate text, so we type the texts on a labelling page that is ready: `3_NightLPD-BD_dataset/LABEL_PLATES.html`.
   First result (26 Nov): today's system finds 89.9 % of its plates, but only 48.8 % of the small, far plates.
3. **Take our own night photos and videos on two evenings** (Thu 26 and Sat 28 Nov) at different places. Photos from
   places that no model trained on are the real proof the supervisor wants.
4. **Test the app on real phones at night** (it has never run on a real phone), put in the better models if they win
   on val, and record a night demo video.
5. **Read 6 papers, 2 per person** (`1_Papers_to_read`). They explain synthetic night training, night detection and
   multi-frame reading; we cite them in the night report.

---

## 1. Where we stand today (25 Nov 2026)

| Fact | Value | From |
|---|---|---|
| Night share of our training data | detector 301 of 8,574 photos (3.5 %); reader 168 of 5,465 crops (3.1 %) | Night_Training_Guide.md |
| V2 on whole test photos | night 83.33 % (60 photos) vs day 96.53 % (144 photos) | NIGHT_MODE_RESULTS.md |
| V2 on plate crops | night 84.62 % (65 crops) vs clear 95.00 % (480 crops) | BanglaLPR_System/docs/IMPROVEMENT_GUIDE.md |
| V3 night mode (22 Nov, no training) | night crops 84.62 → 86.15 % (1 plate fixed, p = 1.0); night photos 83.33 → 83.33 %; about 3x slower | NIGHT_MODE_RESULTS.md |
| Brightening the photo first (HVI-CIDNet, CLAHE, gamma; study of 26 Oct) | no more night plates found (64 of 71 photos with and without each method); no significant gain in reading night plates; HVI-CIDNet on every crop lost 20 of 586 day plates (p = .007) | HVI-CIDNet_Study_Report.pdf |
| Night training kit | built and smoke-tested on the PC on 22 Nov; **not run on Kaggle yet** | 2_Night_training_kit |
| Android V3 app with night switch and phone light | built 22 Nov; **never run on a real phone**; night reading on the PC CPU = 166 ms per plate | parity_v2_night.txt |
| **New (26 Nov):** V3 finding plates on NightLPD-BD, all 401 photos | 89.9 % of 436 plates (val 90.5 %, test 84.3 %); night mode finds the same; dark photos 89.8 % vs lit 90.0 % | `V3/results/night_test/nlpd_before_detection_2026-11-26/summary.md` |
| **New (26 Nov):** small, far plates (box < 100 px wide, 43 plates) | 48.8 % found, against 94.4 % for larger plates: size and blur, not darkness, cause the misses | same file |
| **New (26 Nov):** V3 detector mAP50 on NightLPD-BD | val 87.96, test 89.37 (98.96 on our own test set) | `V3/results/night_test/nlpd_map_p18_v8n_576_2026-11-26/summary.json` |
| **New (26 Nov):** NightLPD-BD labels | 9 of the 10 photos the authors left without a box do show a plate (checked by eye), so "extra boxes" there are mostly unlabelled plates | same detection file |

**What this tells us.** On our own night test the reader, not the detector, loses most night plates, and brightening
the photo does not fix it. On the new NightLPD-BD photos the detector also misses about 1 plate in 10, mostly small,
far or blurred plates (darkness alone makes no difference there). Our own night test is small (60 photos, 65 crops)
and mostly from NightLPBD, the same source as many night training images. So this week we need (a) more night training
data, with small and blurred plates in it, (b) night tests from new sources and new places, and (c) a real phone test
at night.

---

## 2. What we show the supervisor on Tue 1 Dec

**Table to fill on Day 5** (plate read fully right, %, with the 95 % interval and a paired test against V2):

| System | Old night test: 60 NightLPBD photos (same source as training) | NightLPD-BD test: 60 photos (new source) | Our own night photos, walk 2 (new places) | Day photos (144, must not drop) |
|---|---|---|---|---|
| V2 (before) | 83.33 % | … | … | 96.53 % |
| V3 night mode (22 Nov) | 83.33 % | … | … | 97.92 % |
| + night-trained models (round 1) | … | … | … | … |
| + new real night data (round 2, if done) | … | … | … | … |

Also show:
- **Plates found at night:** NightLPD-BD, all 401 photos, against the authors' boxes (before / after).
- **Phone light off vs on:** the same vehicles photographed both ways on the photo walks.
- **A 1-2 minute demo video:** the V3 app on a real phone in a real street at night.
- **A 2-4 page night report** (papers named, true run dates, only numbers from files) and the updated 1-page sheet.

---

## 3. The four tracks

| Track | What | Suggested owner |
|---|---|---|
| **A. Train** (Kaggle) | Round 1 (Day 1): the night kit as it is: arms `base` / `real` / `night`, readers 3 seeds, detectors 2 seeds. Round 2 (Day 4, if the texts are typed): the best round-1 arm + NightLPD-BD train (281 photos, 303 plates; leave out photo 327). If the texts are late: detector only (its boxes are ready). | Rakibul runs, Rokib checks |
| **B. New night test data** | Type the 436 NightLPD-BD plate texts (val and test plates by two people without looking at each other). Two photo walks with all four members. | Tashfia leads, all help |
| **C. App** | Real phone test (Day 1-2); put in the winners (Day 3 and Day 6); rebuild the APK and re-check it against the PC; demo video. Live scan multi-frame vote is built (26 Nov): test it on the phone. | Rokib, Yousuf helps |
| **D. Papers** | 2 papers each, a 5-line note per paper ("what we can use"), which becomes the related-work part of the night report. | Everyone |

---

## 4. Day by day

| Day | Date | Work | Who |
|---|---|---|---|
| 1 | Wed 25 Nov | Kaggle: import `paper35night_kaggle.ipynb`, run `FAST = True` (15-20 min), look at the cell-3 pictures, then `FAST = False` → Save & Run All (about 6 h). Follow `Night_Training_Guide.md` sections 1-3. | Rakibul |
| 1 | Wed 25 Nov | Install `BanglaLPR_V3.apk` on 2-3 Android phones. Copy about 10 NightLPD-BD photos to each phone and read them in the Photo tab; at night try Live scan with **Light on** and Night **On**. Write down: does it open or crash, the "ms per frame" shown on the camera screen, phone model. If it fails: use the web app (`start_web_app.bat`, `--phone`). | Rokib, Yousuf |
| 1 | Wed 25 Nov | Start typing NightLPD-BD plate texts on `LABEL_PLATES.html` (section 8). Read your 2 papers. Agree on walk-1 places and pairs. | All |
| 2 | Thu 26 Nov | **Photo walk 1**, 19:00-22:00 (rules in section 7). | All |
| 2 | Thu 26 Nov | When Kaggle ends: download, check with guide section 4 (all `code=0`, `70/70` and `60/60` epochs, NightAug only in the night arms), read the "mean difference over seeds" table. | Rokib |
| 2 | Thu 26 Nov | Merge the two blind label files of the val/test plates (`merge_labels.py`); a third person settles each disagreement on the page ("Load disagreements"). | Tashfia |
| 3 | Fri 27 Nov | **Before numbers, reading:** `night_test.py nlpd --labels ...` (plate finding was already measured on 26 Nov) and `night_test.py walk` on the walk-1 photos. | Rokib |
| 3 | Fri 27 Nov | If a round-1 arm passes the rule (section 9): put it into V3 (`models/config.json`), re-run `tools/night_mode_eval.py`, run it on NightLPD-BD val. | Rokib |
| 3 | Fri 27 Nov | Type the texts of the walk-1 photos (walk pack from `make_label_pack.py walk`, two people per photo). Paper notes due. | All |
| 3 | Fri 27 Nov | Build the round-2 notebook (round-1 best arm + NightLPD-BD train). | Rokib / Claude |
| 4 | Sat 28 Nov | Kaggle round 2 (about 3-4 h): best arm alone vs best arm + new real night data, same seeds. | Yousuf or Rakibul |
| 4 | Sat 28 Nov | **Photo walk 2 at NEW places.** These photos are the final test: nobody trains or tunes on them. | All |
| 5 | Sun 29 Nov | Type walk-2 texts (blind pairs). Choose the final system **on val only**. Then run **once** on the four test sets of the section-2 table. 95 % intervals + paired tests. | Tashfia (texts), Rokib (run) |
| 5 | Sun 29 Nov | Night videos from the walks: V3 video mode (one vote per vehicle) before / after; light off vs on table. | Rakibul |
| 6 | Mon 30 Nov | Put the final models into the V3 web app and APK (ONNX export, `gradle assembleV3Release`, PC parity check). Record the demo on a real phone at night. | Rokib, all for the demo |
| 6 | Mon 30 Nov | Live scan multi-frame vote (built 26 Nov, in the new APK): on the phone, check that plates get 1/3, 2/3, ✓ and are saved; note how long it takes at night. | Yousuf |
| 7 | Tue 1 Dec | Night report (2-4 pages) + updated 1-page sheet + demo video. Upload: GitHub (Rokib commits), Drive (weights, photos: private). Rehearse. | All |

---

## 5. Data: what to train on, what to test on

| Data | Use this week | Why |
|---|---|---|
| Our dataset's night part (301 photos / 168 crops) | training (already in) | only 3.5 % / 3.1 % of all training data |
| Synthetic night made from day images (`NightAug` in the kit: dark, glare, flat light, colour cast, noise, blur) | round 1 | many images for free; the same idea as NightAug in the 2PCNet paper; realism can be checked against MAET |
| Real night images repeated 3 times | round 1 | gives the rare real night images more weight |
| **NightLPD-BD** (new): train 281 / val 60 / test 60 photos | train → round 2 only; val → choosing settings; test → final test, once | new source, darker than ours (median grey 52.7; 58 % below our night rule of 60), 0 copies of our photos |
| **Our own night photos and videos** | walk 1 → test now (training only if round 2 needs it); walk 2 → final test only | new phones, new places: the real proof |
| Night road vlogs (YouTube), or our own night ride videos (section 7b) | this week: 1-2 videos as an extra test; training: after this week | moving traffic, small plates, glare: exactly where the system is weak; needs permission and care with near-copy frames |
| Foreign night plates (e.g. the dark/bright part of the Chinese CCPD set) | not this week | other letters and plate shapes, a big download, and the detector is not the main gap |
| Kaggle "Bangla Plate Reading" set | not for night | our audit (22 Nov) found it repacks our sources and holds 214 of our 302 test plates |
| Ready `27lite` kit (pseudo-labelled plates) | only if a second Kaggle account is idle | adds 2,615 plates new to reader training; not night-specific |

**Rule for any new data:** check for near-copies of our val/test photos before training on it (done for NightLPD-BD:
dHash ≤ 10 and NCC ≥ 0.90 against all 10,623 of our detection photos found none).

**NightLPD-BD facts (checked 25 Nov 2026):** 401 photos, all 1024 x 1024 (the authors' export; some look stretched),
436 plates (train 303 / val 63 / test 70), 10 photos with no plate. Plate box width median 229 px (10 % are under
100 px). Inside the set, train photo 327 is a near-copy of test photo 326, so leave 327 out of any training.
Licence CC BY 4.0: credit the authors (section 13). Zip SHA-256 `7643143030f3…2518`, same as on Mendeley.

---

## 6. Papers to read (in `1_Papers_to_read`)

| # in folder | Paper | Why it matters for us | Take away | Reader |
|---|---|---|---|---|
| 1 | **2PCNet**: Two-Phase Consistency Training for Day-to-Night Unsupervised Domain Adaptive Object Detection (Kennerley et al., CVPR 2023) | Introduces **NightAug**: random glare, blur and noise put on day images so a detector stops relying on daytime looks. Our kit's synthetic night (also called NightAug) is the same idea. | Compare their augmentations with ours; cite it in the method. | Rokib |
| 2 | **MAET**: Multitask AET with Orthogonal Tangent Regularity for Dark Object Detection (Cui et al., ICCV 2021) | Makes low-light images in a physically realistic way (sensor noise model and camera processing: gamma, white balance). | A more realistic synthetic night for round 2: add camera noise and colour the way a real sensor makes them, not only darkness. | Rokib |
| 3 | **YOLA**: You Only Look Around, Illumination-Invariant Features for Low-light Object Detection (Hong et al., NeurIPS 2024) | A small learned module placed before the detector that removes the effect of lighting. | Idea for after this week (code is for mmdetection, not Ultralytics); report it as future work. | Yousuf |
| 4 | **IA-YOLO**: Image-Adaptive YOLO for Object Detection in Adverse Weather Conditions (Liu et al., AAAI 2022) | Learns the image correction together with the detector, instead of a fixed brightening. | Explains our HVI-CIDNet result: an enhancer made for human eyes does not help a reader; any enhancer must be trained for the task. | Yousuf |
| 5 | **UFPR-SR-Plates**: Toward Advancing License Plate Super-Resolution in Real-World Scenarios (Nascimento, Laroca et al., JBCS 2025) | Reads the same plate in 5 frames and votes per character (MVCP); the vote raises recognition clearly (abstract: 31.1 % → 44.7 %). | Our V3 video mode already votes once per vehicle; Live scan does not yet. Use it for the night videos. | Rakibul |
| 6 | **Zero-DCE++**: Learning to Enhance Low-Light Image via Zero-Reference Deep Curve Estimation (Li et al., TPAMI 2021) | A tiny enhancer (10 K parameters) fast enough for a phone. | Optional 1-2 h zero-shot test on night crops, the same way as the HVI-CIDNet study. Expect little, after that study. | Tashfia |

Also read (not downloaded, already part of our work): **NightLPBD** (Hasan & Ahsan, IEEE COMPAS 2025; IEEE Xplore
through the NSU library) — Rakibul; and our own **HVI-CIDNet study report** (`4_App_and_results_so_far`) — everyone.

**Note format (5 lines per paper):** problem · method in one sentence · their main result · what we can use this
week · what we cannot use and why.

---

## 7. Night photo walk: rules

- **Places:** at least 4 different places per walk, and **walk 2 at places not used in walk 1** (a main road with
  headlights, a lane with street lamps, a dark parking area, a petrol pump or shop front).
- **What to shoot:** start with parked vehicles (safe and still). Front and rear plates, 2-6 m away, straight and at an
  angle. For about 20 vehicles per walk take **two photos: phone light off, then on**, and give both the same pair id
  in the log (this gives the light off/on result). Also 3-5 videos of 10-20 s walking past parked vehicles or of slow
  traffic from the footpath.
- **Far plates on purpose:** also shoot some plates from 8-12 m and write the distance in the log. On NightLPD-BD the
  system found only 48.8 % of small plates (26 Nov), so distance is where the field test can show a real limit.
- **On the spot:** at a few vehicles, run the app's Live scan (Night On, Light on) and screen-record it for the demo.
- **Target per walk (whole team):** at least 150 photos with a plate a person can read, and at least 5 videos.
- **Name files** `<place>_<dd-mm>_<name>_<nnn>.jpg` and fill `5_Night_field_test/night_field_log_TEMPLATE.csv`
  (place, light type, pair id, distance, vehicle, phone). Plate texts are NOT typed in the log: they are typed blind on
  the labelling page (section 8).
- **Safety and privacy:** go in pairs, stay on the footpath, never shine the light into drivers' eyes, ask before
  shooting in private parking. Plates are personal data: keep the photos in the team Drive only, and blur faces in
  anything shown outside the team.

---

## 7b. Night road vlogs as data (question of 27 Nov)

**Can frames from night road vlogs improve the model? Yes, probably for finding plates, if they are used carefully.**
They show what our data lacks: moving traffic, far and small plates, headlight glare, blur. On NightLPD-BD the
system found only 48.8 % of small plates. But:

1. **Permission.** YouTube videos are the vlogger's work, and YouTube's terms do not allow downloading without
   permission. Ask the vlogger (comment or e-mail), or use videos marked Creative Commons (YouTube search filter), and
   keep frames inside the team (never publish plates). **Best: record our own night rides** (a phone fixed on a
   motorbike or in a car, 10-20 min on 2-3 roads). Same kind of video, no permission problem.
2. **Near-copies.** Frames one after another are almost the same picture. Take at most 1 frame per second, and put a
   whole video in ONE split: train or test, never both. Test videos must come from other roads or other vloggers.
3. **Only plates a person can read help the reader.** In vlog frames like the sample (dusk, plates about 60-70 px
   wide in a 1632 px frame, compressed by YouTube) many plates are unreadable: mark them "No" (still useful as boxes
   for the detector).
4. **Labelling:** V3 video mode (`python predict.py clip.mp4`) follows each plate and votes once per vehicle; its
   boxes can propose frames to label. Test frames are typed blind on the labelling page (walk pack, photo mode).
5. **Measure it:** train base vs base + vlog frames on Kaggle (same seeds), score both with `night_test.py` on held-out
   videos and NightLPD-BD. Report it even if it does not help.

**This week:** collect 2-3 videos (with permission, or our own rides) and use 1-2 only as an extra night test.
**After this week** (for the final paper): a training round with frames from other videos.

**Vehicle + plate in the database (built 27 Nov):** every saved plate now also saves the picture of its vehicle (see
the V3 README, "Vehicle picture"). A COCO YOLOv8s finds car / motorcycle / bus / truck / bicycle; the vehicle that
holds the plate is saved to `records/vehicle_images/` with its type, in the CSV, database and export. Chosen on val
photos: plates inside a found vehicle on our val day 90.3 %, our val night 81.2 %, NightLPD-BD val 69.8 %. COCO has
no CNG or rickshaw class, so the type is rough; when no vehicle holds the plate, the area around the plate is saved
(type "not found"). Plate finding and reading are unchanged (re-checked: NightLPD-BD 89.9 % found, same as before).
Web app, command line, video mode and the Android app have it (Android: same answers as the PC on 202 val plates;
the APK in `4_App_and_results_so_far` has it, 261 MB; not yet run on a phone).

---

## 8. Typing the plate texts (labels)

- **The page:** double-click `3_NightLPD-BD_dataset/LABEL_PLATES.html` (works offline in Chrome or Edge), type your
  name, choose the set, press **Help** for the rules. A teammate without this folder gets
  `NightLPD-BD_labelling_pack.zip` (7.4 MB): unzip it and double-click `LABEL_PLATES.html`.
- **What you do per plate:** press the district (or type it, e.g. *dhaka*), tick মেট্রো if it is on the plate, press the
  letter, type the 6 digits (English digits are fine). The page builds the text, e.g. `ঢাকা মেট্রো-হ ৪৬-৬৭৮৭`. Then
  Readable: **Yes** (sure) / **Partly** (best guess) / **No** (cannot read), and **Enter** = save and next.
  "Brighter view" and zoom help on dark plates. No model reading is ever shown.
- **Val and test plates (133, set `valtest`): typed twice, blind.** Two people label the whole set on their own
  computers, press **Download my CSV** and send the file. Nobody looks at the other file.
- **Train plates (303, set `train`): typed once** (needed only for round 2).
- **Merge** (plain Python, no packages), in `6_Night_tools`:
  `python merge_labels.py --a labels_valtest_A.csv --b labels_valtest_B.csv --single labels_train_C.csv --out NightLPD-BD_labels_final.csv`.
  It writes the agreed plates and `to_resolve.csv`. The third person presses **Load disagreements** on the page, picks
  `to_resolve.csv`, settles each plate, downloads their CSV; then run the merge again with `--resolved <that CSV>`.
  The agreement rate of the two people is a result too (how hard these plates are for people).
- **Walk photos:** `python make_label_pack.py walk <photo folder> --name walk1` makes `walk1_pack.zip` (the page +
  smaller copies of the photos). On each photo type **every** plate a person can read (**+ Another plate**), or tick
  **No plate in this photo**. Two people per walk, blind, then the same merge.
- Plates a person cannot read (`no`) are kept out of the main score and reported separately as "unreadable to a person".
  Plates marked `partly` are scored but also shown on their own line.
- Split the work: 303 + 2 x 133 = 569 typings for NightLPD-BD, about 140 per person, roughly 45-60 min each.
  (`NightLPD-BD_plate_text_sheet.csv` + Excel + Avro is a fallback if the page cannot be used.)

---

## 9. Rules fixed before seeing the results

1. A round-1 reader arm counts as better only if it beats `base` on **val night in every seed**; the day score must not
   drop by more than about 1 point (rule from the night guide).
2. A detector counts as better only if it finds at least as many night plates on val and does not add many false boxes
   on plate-free photos.
3. All choices (arm, night-mode rule, thresholds) are made on **val** (our val + NightLPD-BD val). The four test sets
   are run **once**, on Day 5.
4. Every result is reported, also "no gain". Report the 95 % interval and the paired test, and name the test set.

---

## 10. Risks and honest expectations

- **Small night tests:** 60-70 plates give about ±10 points of uncertainty; a 2-3 point change can be noise. Pool
  NightLPD-BD test + walk 2 for a bigger set and use paired tests.
- **Synthetic night may not help reading.** If round 1 gives nothing, round 2 (new real night data) is the main hope.
  Say it plainly if neither helps.
- **The phone app has never run on a real phone.** On the PC CPU the Java night reading takes 166 ms per plate and a
  whole photo 168 ms (6 FPS, 8 threads); a phone will be slower. If Live scan is too slow, keep night mode for Photo
  and use the phone light in Live scan.
- **Some night plates are unreadable even to a person** (blur, glare). That is a camera limit, not a model error:
  report them separately. Real roadside systems use an infrared lamp for this; we can only mention it.
- **Kaggle quota:** check the GPU hours left on the account before starting (round 1 about 6 h, round 2 about 3-4 h).
  Use a second account if needed.

---

## 11. Tools (built and tested 26 Nov) and how to run them

| Tool | Where | What it does |
|---|---|---|
| Labelling page | `6_Night_tools/LABEL_PLATES.html` (ready copy in `3_NightLPD-BD_dataset/`) | blind typing of plate texts, crop or whole-photo mode, saves in the browser, CSV out and in, "Load disagreements" |
| Pack builder | `6_Night_tools/make_label_pack.py` | `nlpd <dataset folder>` or `walk <photo folder> --name walk1`: page + list + pictures, zipped |
| Label merge | `6_Night_tools/merge_labels.py` | two blind files → agreed labels + `to_resolve.csv`; adds settled and one-person files |
| Night test scorer | `D:\498R\BanglaLPR_System\V3\tools\night_test.py` | plates found, plates read right (whole photo and reader only), dark / lit / small plates, light off vs on pairs, 95 % intervals, paired tests |
| Model variant | `D:\498R\BanglaLPR_System\V3\tools\make_variant.py` | a copy of V3 with night-trained weights swapped in (V3 itself is untouched) |

Run the scorer from `D:\498R\BanglaLPR_System\V3` with the project Python `D:/498R/_dataset_build/venv/Scripts/python.exe`:

```
python tools/night_test.py nlpd --labels "<folder>/NightLPD-BD_labels_final.csv" --splits val --name before_val
python tools/make_variant.py night_r1 --detector <night detector best.pt> --reader p11_chars_v8n=<night reader best.pt>
python tools/night_test.py nlpd --labels ... --splits val --systems V3,V3+night,variants/night_r1,variants/night_r1+night --name r1_val
python tools/night_test.py nlpd --labels ... --splits test --systems <the final choice> --name final_test
python tools/night_test.py walk --photos <walk2 photos> --labels walk2_labels_final.csv --log night_field_log.csv --systems ... --name walk2
python tools/night_test.py map --weights <detector .pt> --splits val,test
```

Each run writes `results/night_test/<name>/`: `summary.md` (the tables), `summary.json`, `per_plate.csv`,
`per_photo.csv`, and with labels `errors.html` (a picture of every plate a system got wrong). Without labels nothing
writes plate text, so the typing stays blind. Choose on `--splits val`; run `test` once, on Day 5. The scorer unpacks
NightLPD-BD once to `D:\498R\_cache\NightLPD-BD`.

**Already run (26 Nov):** `nlpd_before_detection_2026-11-26` (V3 and V3 night mode, all 401 photos, plate finding)
and `nlpd_map_p18_v8n_576_2026-11-26` (the V3 detector's mAP50); numbers in section 1.
**Also built 26 Nov:** the Android Live scan multi-frame vote. A plate is saved only when 3 camera frames of the same
plate box read the same text (label shows 1/3, 2/3, ✓); `android/app/src/main/java/bd/nsu/banglalpr/core/FrameVote.java`,
PC test `android/desktop-test/src/FrameVoteTest.java` (13 cases pass). The APK in `4_App_and_results_so_far` has it; it
is not yet tried on a phone. Same idea as the UFPR-SR-Plates paper's vote and our video mode.
**Still offered (ask Claude):** round-2 notebook (Day 3), night report PDF (Day 7).

---

## 12. What is in this folder, and where the rest lives

| Folder / file | What |
|---|---|
| `PLAN_Night_Week_25Nov-1Dec_2026.md` / `.pdf` | this plan |
| `1_Papers_to_read/` | the 6 papers of section 6 (PDF, from arXiv) |
| `2_Night_training_kit/` | `paper35night_kaggle.ipynb` (upload to Kaggle), `Night_Training_Guide.md`, `night_preview/` (real vs synthetic night examples) |
| `3_NightLPD-BD_dataset/` | `License_Plate_Detection.zip` (the dataset, 108 MB), `LABEL_PLATES.html` + `items.js` (labelling page, ready), `NightLPD-BD_labelling_pack.zip` (to send), `plates_to_label/` (436 plate pictures), `NightLPD-BD_examples.jpg`, `NightLPD-BD_plate_text_sheet.csv` (empty sheet, fallback) |
| `4_App_and_results_so_far/` | `BanglaLPR_V3.apk` (install on phones), `NIGHT_MODE_RESULTS.md`, `BanglaLPR_Night_Results.pdf` (1-page sheet of 22 Nov), `HVI-CIDNet_Study_Report.pdf` |
| `5_Night_field_test/` | `night_field_log_TEMPLATE.csv` (photo walk log: place, light, pair id, distance) |
| `6_Night_tools/` | `LABEL_PLATES.html`, `make_label_pack.py`, `merge_labels.py` (section 11) |

**Not copied (too big, or code that must stay in place):** dataset v1.1 `D:\498R\dataset` (the Kaggle notebook
downloads it itself) · V3 system `D:\498R\BanglaLPR_System\V3` (web app `start_web_app.bat`, `predict.py --night`,
`tools/night_mode_eval.py`) · whole-system evaluation `D:\498R\BanglaLPR_System\eval\system_eval.py` · Android source
`D:\498R\BanglaLPR_System\android` · night kit source `D:\498R\docs\Rokib Hasna\new5\35_HVI - A New Color Space for
Low-light Image Enhancement\` (rebuild with `build_kits.py 35night`).

---

## 13. References

- NightLPD-BD: Md. Jobayer Ahmed, Md Ali Emam Al Mamun, Md Naimul Islam Nuhash (Daffodil International University).
  *NightLPD-BD: Annotated Bangladeshi Nighttime Vehicle License Plate Dataset*, Mendeley Data, V1, 23 Jul 2026.
  doi:10.17632/bnw8r23dgf.1 — https://data.mendeley.com/datasets/bnw8r23dgf/1 (CC BY 4.0).
- Kennerley, Wang, Veeravalli, Tan. 2PCNet. CVPR 2023. https://arxiv.org/abs/2303.13853 — code github.com/mecarill/2pcnet
- Cui, Qi, Gu, You, Zhang, Harada. Multitask AET with Orthogonal Tangent Regularity for Dark Object Detection. ICCV
  2021. https://arxiv.org/abs/2205.03346 — code github.com/cuiziteng/ICCV_MAET
- Hong, Cheng, Huang, Fan, Liu. You Only Look Around: Learning Illumination Invariant Feature for Low-light Object
  Detection. NeurIPS 2024. https://arxiv.org/abs/2410.18398 — code github.com/MingboHong/YOLA
- Liu, Ren, Yu, Guo, Zhu, Zhang. Image-Adaptive YOLO for Object Detection in Adverse Weather Conditions. AAAI 2022.
  https://arxiv.org/abs/2112.08088
- Nascimento, Laroca, et al. Toward Advancing License Plate Super-Resolution in Real-World Scenarios: A Dataset and
  Benchmark. Journal of the Brazilian Computer Society, 2025. https://arxiv.org/abs/2505.06393
- Li, Guo, Loy. Learning to Enhance Low-Light Image via Zero-Reference Deep Curve Estimation (Zero-DCE++). IEEE TPAMI
  2021. https://arxiv.org/abs/2103.00860
- Hasan, Ahsan. Paper of the NightLPBD dataset, IEEE COMPAS 2025 (dataset on Kaggle: thasan3003, "NightLPBD - Nighttime
  License Plates of Bangladesh"; part of our dataset since October).
- Yan, et al. HVI: A New Color Space for Low-light Image Enhancement (HVI-CIDNet). CVPR 2025 (our study of 26 Oct).
