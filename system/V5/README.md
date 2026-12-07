# BanglaLPR V5 (V4 + night-trained readers and detector)

V5 is V4 with models trained again with night plates (6 Dec 2026). Built 6 Dec 2026. On 7 Dec 2026 the dark-zoom
detector was replaced by the same arm trained for the full 60 epochs (same val pick). Everything else is V4: the
app, the screens, records, low-light assist and options (described below).

| Part | V4 | V5 | Chosen by |
|---|---|---|---|
| The two always-on character readers | p11_chars_v8n, p27_chars_v8n | **v5_chars_v8n_s1, v5_chars_v8n_s2** (Kaggle arm `v5hard`, seeds 1 and 2) | Kaggle val rule (`../../V5_Night_Work/5_Kaggle_training/STEP3_RESULTS.md`), then val against V4 |
| Main plate detector (all photos) | p18_v8n_576 | p18_v8n_576 (unchanged) | val: the V5 detector as main finds no more night val plates than V4 and loses 7-14 day val plates |
| Dark zoom (photos with mean grey < 60) | p18 again at 960, conf 0.25 | **v5_det60_v8n_576_s1 at 576, conf 0.5** (Kaggle arm `v5`, 60 epochs, seed 1; 7 Dec 2026) | val against V4 (`results/V5_VAL_RESULTS.md`) |
| Helpers, retry chain, night mode, skip blurry 641.7 | | unchanged (skip blurry re-chosen with the V5 readers: same value) | val |

Training data of the new weights: the main training set, NightLPD-BD train, synthetic night copies (NightAug), and
night plate crops and boxed frames from YouTube night videos (team-only, licence: `D:\498R\V5_NIGHT_PLAN.md`).

**Validation** (`results/V5_VAL_RESULTS.md`, rules fixed in `tools/v5_val_check.py` before the run; no test set read):

| Check | V4 | V5 |
|---|---|---|
| Night val plates found (143) | 138 | 139 (+2 / -1, p = 1) |
| Day val plates found (770) | 747 | 747 |
| Extra boxes, our 896 val photos | 49 | 50 |
| Night val crops read exactly, normal reading (164) | 87.20 % | **90.85 %** (+8 / -2, p = 0.11) |
| YouTube val crops (118) | 88.98 % | **94.92 %** (+7 / -0, p = 0.016) |
| Day val crops (720) | 90.14 % | 90.00 % |
| Night val crops, night reading (vote10) | 90.85 % | 90.85 % |
| Main val night crops, night reading (46) | 86.96 % | 80.43 % (0 / 3, p = 0.25) |

**Teammate night photos** (98 phone photos, 6 Dec 2026, labels by Claude, blind:
`../../V5_Night_Work/6_Teammate_test/RESULTS.md`): 56 sure plates (28 distinct) read exactly, night mode
**V5 48 (85.7 %)**, V4 47, V2 45 (normal). V5 against V4: +1 / -0 (p = 1). The V5 dark-zoom detector added no plate
there. The gain is from the readers. (Run 6 Dec with the 27-epoch dark-zoom detector; not run again with the
60-epoch one.)

**Night test sets, step 5 (7 Dec 2026, one run):** [`studies/night_v5/4_test_labels_and_proof`](../../studies/night_v5/4_test_labels_and_proof/README.md). The rules
were fixed before the run. **The test labels were made by Claude (AI), not by the team**: one blind labeller per set.

| Test set (main metric) | V2 | V4 night | **V5 night** | V5 night vs V2 | V5 night vs V4 night |
|---|---|---|---|---|---|
| T1: 84 YouTube night test crops, read exactly | 82.14 % | 83.33 % | **84.52 %** | +2 / -0, p = 0.5 | +1 / -0, p = 1 |
| T2: NightLPD-BD test, 43 readable plates, found and read | 88.37 % | 88.37 % | 86.05 % | +2 / -3, p = 1 | +1 / -2, p = 1 |
| T3: 225 hand-boxed plates in 150 night 4K frames, found | 13.78 % | 21.78 % | **20.89 %** | **+16 / -0, p < 0.001** | +7 / -9, p = 0.80 |

**What the table shows:**
- **V5 finds clearly more night plates than V2** in real 4K video (T3).
- That gain comes from V4's dark zoom. V5's night-trained dark-zoom detector is not better than V4's (T3, V5 against
  V4).
- The reading gains seen on validation are small on test and not significant (T1). On T2, V5 is 1 plate below V2.
- Day test T4 was not run. Day was checked on val only.

**Detector re-run (7 Dec 2026):** the 6 Dec V5 detector had stopped at the Kaggle 3 h time cap after 27 of 60
epochs. The arm was trained again for the full 60 epochs. It passes the Kaggle rule again, with seed 1 the best.
Step 4's val check against V4 (`tools/v5_val_check.py`, rules unchanged) gave the same pick and the same val numbers,
so only the detector file changed: config, ONNX, APK, and Java parity again on val (163 / 163 photos same boxes).
Details: `V5_Night_Work\5_Kaggle_training\STEP3_RESULTS.md`. The 6 Dec val results are kept as
`results/*_2026-12-06_det27ep.*`, and the 6 Dec APK as `../android/apk/BanglaLPR_V5_2026-12-06_det27ep.apk`.

## YouTube / screen video mode (added 7 Dec 2026)

V5 can read the plates in a video that **plays on the screen**, for example YouTube, the same way as from the live
camera: the boxes and readings are drawn on top of the video, full screen. It is the same engine and the same frame
rules as the camera mode (night mode, skip blurry, one save per plate per 10 s), and the plates go to the same records
and CSV, with **Source = `screen`**. **Nothing is downloaded**: only the picture on the screen is read, on the PC or
phone. (A YouTube player can not be read directly by a web page, and the project does not download YouTube videos.)

**Web app (Chrome or Edge on a PC):**

1. Start the web app (`start_web_app.bat`) and open the **YouTube / screen** tab.
2. Open the video in another tab and press play. You can paste the link in the box and press **Open in a new tab**;
   the link (or any name you type) goes into the CSV's *File name* column. Pick 1080p quality if you can.
3. Press **Share a tab or window**. Chrome asks what to share: pick the **tab** with the video and press **Share**.
   This page stays in front (Chrome would otherwise jump to the shared tab).
4. Press **Full screen** (or **F**; Esc to leave). The video fills the screen with the plate boxes, the Bangla reading
   and English on a coloured tag, the last 3 saved plates top right, a tip line and the speed. Double-click also works.
5. Stop with **Stop** or Chrome's *Stop sharing* bar. The saved plates are in **Saved records** and `records/plates.csv`.

Share a tab or a window, not the whole screen with this page on it: the page would then read its own boxes (the page
warns when a whole screen is shared). Phones cannot share a tab in Chrome: use the Android app. Frames are sent at up to
1920 px wide, about 3 per second (one at a time; the next one is taken when the last one is read).

**Android app (`BanglaLPR_V5.apk`, new **Screen** tab):**

1. Tap **Start reading the screen**. The first time, Android asks to allow notifications (for the Stop button) and
   **Display over other apps** (to draw the boxes over YouTube; "Without boxes" also works).
2. Android asks to share the screen. On Android 14 or newer choose **A single app** and then YouTube (or *Entire
   screen*), then Start. YouTube opens by itself.
3. Play the video full screen (phone sideways). The boxes and readings are drawn over the video. A plate is saved when
   3 frames read the same text (shown as 1/3, 2/3, ✓), then at most once per 10 s, as in Live scan.
4. Stop with the **■ Stop** chip at the top of the screen (drag it out of the way), **Stop** in the notification, or
   the Screen tab. The Screen tab shows the last frame read with its boxes (tap for full screen) and the last plate saved.

How it works on the phone: a foreground service (`android/app/src/v4/java/bd/nsu/banglalpr/app/ScreenCaptureService.java`,
type `mediaProjection`) holds the screen capture; each frame (screen scaled to 1280 px on the long side, like Live
scan's 1280 x 720) goes through `V4Activity.readFrame` + `saveConfirmed`, the same code as Live scan. The boxes window is
hidden for about 70 ms each time a frame is taken, so the app never reads its own boxes or labels: the boxes blink a
little (switch **Boxes over the video** off to stop it; then the boxes show only in the app). Reading pauses while the
BanglaLPR app itself fills the screen (it would read itself); in split screen it goes on. The app still has **no
INTERNET permission**.

**Checked (7 Dec 2026):** the web mode in the browser preview of this app. The preview does not allow screen sharing
(it answers "Permission denied", and the page shows its "Sharing was cancelled or is not allowed" message), so the
shared tab was replaced by a stand-in: a 1920 x 1080 stream of 3 **training** photos (`dataset/detection/images/train`,
6 s each) given to the page in place of `getDisplayMedia`. With it: the plates were boxed on the right spot with the
Bangla + English tag, read (about 55-90 ms model time, 115-200 ms round trip after the first frames), saved once per
10 s each, and stored with Source `screen` and the typed name as *File name* (29 rows, then deleted); **Stop** and the
"Stop sharing" end of the stream both stop it. The full screen look (Stop / Exit top left, tip top centre, last 3
plates top right) was checked by giving the view the same rules at 1280 x 720, because the preview does not allow
full screen either. Also checked: the APK build (`assembleV5Release`, lint passed; the merged manifest has the
service and still no INTERNET permission). **Not checked:** a real Chrome tab share of a YouTube video, real full
screen, and the Android app on a phone (no phone or emulator here), so the screen mode has not run on a phone yet.
**Not measured:** how well V5 reads plates
in YouTube videos (compression, small plates); the YouTube val crops above are frames the team collected, not a test.
Records made from a YouTube video hold frames of that video: keep them for your own use.

| Run | How |
|---|---|
| Web app | `start_web_app.bat`, then http://127.0.0.1:8501 (records in `records/`); **YouTube / screen** tab for screen videos |
| Command line | `predict.py <photo>` |
| Android | `BanglaLPR_V5.apk` (= `../android/apk/BanglaLPR_V5.apk`, flavor `v5`, package `bd.nsu.banglalpr.v5`, 300 MB; built again 7 Dec 2026 with the Screen tab). Phone engine vs PC engine on val (`../android/desktop-test/`): same text on 883 / 884 crops (normal) and 162 / 164 night crops (night reading; Java CLAHE), same dark-zoom boxes on 163 / 163 photos (checked again 7 Dec with the 60-epoch detector). Not run on a phone yet. |

---

# The V4 base (unchanged in V5)

V4 is V3 with help for **night and dark scenes** (30 Nov 2026). The readers and weights are unchanged (no new
training). Day photos are read exactly as in V3.

| New in V4 | Where | Measured? |
|---|---|---|
| **Light: Auto / On / Off**: the phone light goes on by itself after about one second of dark camera frames (mean grey < 60) | Live camera (web: Chrome on Android) and Live scan (Android app) | needs the night walk (Light Off vs Auto pairs) |
| **Exposure boost** in a dark scene (exposure compensation to the maximum) | same | needs the night walk |
| **Bright view**: the preview on screen is shown brighter so the user can aim; the model is not changed by it | same | — |
| **Focus + exposure on the plate** once it is found, and on a tap | same | needs a phone |
| **Tips**: "move closer", "hold still", "too dark" | same + photo results | — |
| **Dark zoom**: on a dark picture the plate detector looks again at input size 960, so far plates keep more pixels | engine (web, command line, Android) | yes: `results/LOWLIGHT_RESULTS.md` |
| **Night shot / Night photo** (1 Dec): Android phones that offer the CameraX NIGHT extension (the maker's own night mode) take one Night-mode photo and read it; other phones and the web app average 8 camera frames (~1 s, hold still). In a dark live scan Android also asks for the camera's night scene or longest auto exposure | Live camera / Live scan | needs a phone at night |
| **Auto zoom** On/Off (1 Dec): the camera zooms in on a small, far plate and back out when no plate is seen | same | needs a phone |
| **Skip blurry** On/Off (1 Dec): a plate in a blurry frame is shown but not saved and is no vote; threshold 641.7 picked on val | same | yes: `results/SHARPNESS_IR_RESULTS.md` (test: skipped crops 67.5 % right, kept 93.3 %) |
| **Correct "Check manually" plates** On/Off (1 Dec): type the right text; the record says "Corrected by user", the CSV keeps the model reading, and `records/corrections/corrections.csv` collects the pairs for training | Photo results, Saved records (web + Android) | — |
| **IR gate camera guide** (1 Dec): what to buy and how to mount a fixed camera with an IR lamp | `docs/IR_GATE_CAMERA_GUIDE.md` | grey crops read 90.94 vs 91.71 % (test, p = 0.36) |

What we measured (`results/LOWLIGHT_RESULTS.md`, choices on val, test once):

| Check (plates found; IoU >= 0.5) | V3 | V4 |
|---|---|---|
| Val, all night plates (our night + NightLPD-BD), 143 | 137 | 138 |
| Val, a brightened (gamma) copy instead of / as well as the photo | 137 | 137 (no gain, every variant) |
| **Test, all night plates, 141** | **122** | **123** (1 found only by V4, 0 only by V3, p = 1.0) |
| Test, NightLPD-BD night plates, 70 | 84.29 % | 85.71 % |
| Test, our night photos, 71 | 88.73 % | 88.73 % |
| Test, all our photos (day + night), 1,011 | 97.92 % | 97.92 % |
| Test, extra boxes on our 1,153 test photos | 80 | 81 |
| Phone engine vs PC engine, 163 photos (`../android/desktop-test/parity_v4_darkzoom.txt`) | | same boxes on 163 / 163 |

In plain words: **the software side can not see in the dark**. Brightening the picture found no extra plate, and the
dark zoom adds one plate in 141 (not significant). The real gain at night has to come from **light on the plate**
(the auto light), **a closer, larger plate** (the tips) and **night training data**. The light and exposure controls
can only be measured on a phone at night (Light Off vs Auto pairs on the same plates).

App improvement ideas for night, ordered by expected effect: `docs/APP_IMPROVEMENTS_NIGHT.md`.

The V2 numbers below still hold for V4 on day photos (`results/summary.json`).

| Measured with the V2 engine on the team PC (dataset v1.1 test, 31 Oct 2026) | |
|---|---|
| Whole plate exact, 204 test photos | 92.65 % |
| Character accuracy, 204 test photos | 96.79 % |
| Whole plate exact / char accuracy, 651 test crops | 91.71 % / 98.71 % |
| Speed, whole photo: GPU RTX 5060 Ti / CPU only | 41.7 / 20.0 FPS |

V4 web app: **`start_web_app.bat`** or `app/server.py`, then http://127.0.0.1:8500 (V3 stays on 8499). Android:
`BanglaLPR_V4.apk` (installs next to V3 as `bd.nsu.banglalpr.v4`; not yet run on a phone).

What V3 added (still in V4):

1. **Every plate is saved with its picture.** Each plate gets a picture in `records/plate_images/` and a row in
   `records/plates.csv`. The CSV's **Plate image** column names that picture.
2. **One-click export**: a zip with `results.csv`, `plate_images/`, and `results.html`, a printable page that shows
   every row next to its plate picture.
3. **New, simpler screens** in the web app and in the Android app.

## Web app (PC)

Double-click **`start_web_app.bat`**, or run:

```bash
D:/498R/_dataset_build/venv/Scripts/python.exe app/server.py
```

Then open http://127.0.0.1:8500. Options: `--phone` (https on the Wi-Fi so a phone can use its camera), `--cpu`, `--port`.

| Tab | What it does |
|---|---|
| Read a photo | Drop photos, choose them, or paste one with Ctrl+V. Each plate shows big in Bangla and English, with a status, a Copy button and "Saved as record #N". |
| Video | One saved record per vehicle, with its best plate picture. |
| Live camera | Saves a plate once per 10 s. |
| Saved records | Stats, search, status and date filters, card or table view, delete one record. **Export CSV + pictures (.zip)**, **Download CSV**, **Open folder**. |
| Watchlist | Matching plates are shown in red and get `YES` in the CSV's *Watchlist match* column. |
| Help & model | How to use, what each status means, the measured numbers. |

## Command line

```bash
python predict.py car.jpg                 # photos, a folder, or a video; add --cpu without a GPU
```

This writes `predictions/plates.csv`, `predictions/plate_images/`, `predictions/annotated/` and `results.json`.
Running it again with the same `--out` folder adds rows to the same CSV.

## Night mode (added 22 Nov 2026)

A **Night: Auto / On / Off** switch sits in the header of the web app and of the Android app. Auto = on from 18:00 to
06:00 by the device clock. A photo alone does not tell night reliably (many night photos are lit by a flash or
headlights), so the app never switches by itself; it only offers **Read again in night mode** for a clearly dark
photo.

| Night mode does | Measured on the held-out test set (`results/NIGHT_MODE_RESULTS.md`) |
|---|---|
| every reader also reads a CLAHE (contrast-boosted) copy of the plate; all 10 readings vote; the status counts the 5 readings of the plate itself | night plate crops 84.62 → 86.15 % (1 plate, p = 1.0); whole night photos 83.33 → 83.33 %; about 3x the reading time |
| live camera: switches the phone light on (Android app; Chrome on Android in the web app) | not measurable on photos |
| Android Live scan (26 Nov): a plate is saved only when 3 frames read the same text (`core/FrameVote.java`) | PC test of the rule only (`android/desktop-test/src/FrameVoteTest.java`); not yet measured on a phone |
| records: a **Night mode** column (on / off) in plates.csv and a tag on each card | |

Honest summary: a small help, not a fix. Real night gains need night training data (Kaggle notebook
`paper35night_kaggle.ipynb`) and light on the plate. Command line: `python predict.py photo.jpg --night`.
Re-run the measurement: `python tools/night_mode_eval.py`.

## Vehicle picture (added 27 Nov 2026)

Every saved plate also saves the picture of **its vehicle**: `records/vehicle_images/<date>/<no>_<PLATE>.jpg`, with the
type in the CSV (**Vehicle type**, **Vehicle image** columns), the database and the export zip (`vehicle_images/`,
shown in `results.html`). The web app shows the vehicle next to the plate in the results and in Saved records.

- Detector: Ultralytics COCO YOLOv8s (`models/weights/coco_yolov8s.pt`, config `"vehicle"`), classes car,
  motorcycle, bus, truck, bicycle. A plate belongs to the smallest vehicle box that holds its centre and at least
  60 % of its area. 640 px, confidence 0.15, chosen on val photos: plates inside a found vehicle on our val day
  90.3 %, our val night 81.2 %, NightLPD-BD val night 69.8 % (YOLOv8n 0.25: 84.8 / 58.8 / 55.6 %; 960 px was worse).
- COCO has **no CNG auto-rickshaw or rickshaw class**: these show up as car, truck, motorcycle or bicycle, or are
  not found. When no vehicle holds the plate, the area around the plate is saved and the type is "not found".
- It does not change plate finding or reading (it runs after them; `process(..., vehicles=False)` skips it, as
  `evaluate.py` and the night tools do). About 8-30 ms more per photo on the GPU.
- Video mode finds the vehicle on the frame where the plate was largest.
- Android app (27 Nov): the same rule in Java (`android/app/src/main/java/bd/nsu/banglalpr/core/Vehicles.java`,
  ONNX); on 202 val plates it gives the same type and box as this PC engine (`android/desktop-test/parity_vehicles.txt`).
  Not yet run on a phone.

## Records folder

```
records/
  plates.csv                               one row per plate (UTF-8 with BOM, so Excel shows Bangla)
  plate_images/<date>/<no>_<PLATE>.jpg     the cut-out plate of each row
  vehicle_images/<date>/<no>_<PLATE>.jpg   the vehicle of that plate (or the area around it)
  photos/<date>/run<no>_<kind>.jpg         the whole photo with plate boxes
  videos/                                  annotated videos
  exports/export_<time>/ + .zip            results.csv + plate_images/ + results.html
  lpr.db                                   search index for the web app (same rows as plates.csv)
```

CSV columns: No, Date, Time, Plate (Bangla), Plate (English), Status, BRTA layout OK, Read confidence, Detector
confidence, Source, File name, **Plate image** (relative to the CSV), Plate image (full path), Vehicle photo,
Watchlist match, Model. Deleting records from the app rewrites the CSV and removes the pictures, so the folder,
the CSV and the app always agree.

## Android app: `BanglaLPR_V4.apk` (V3 notes below still apply)

`BanglaLPR_V5.apk` is on the repo's [Releases page](https://github.com/Rokib-Hasan-Oli/CSE498R/releases/tag/apps-2026-12-08) (300 MB, too big for a normal GitHub file). The `records/` folder is not in the repo: the app makes it on first use.

The app works fully offline on Android 7 or newer (it has no internet permission). It installs next to V1 and V2
(`bd.nsu.banglalpr.v3`). It has four tabs: **Photo**, **Live scan**, **Records** and **Help**.

- Every plate is saved on the phone, as a picture plus a row in `plates.csv`, in
  `Android/data/bd.nsu.banglalpr.v3/files/records/`. A PC can see this folder over USB.
- **Export CSV + pictures** builds a zip (CSV, pictures and `results.html`). On Android 10 and newer, the zip is also
  copied to **Download/BanglaLPR** (open it with the Files app). **Share zip** and **Share CSV** send the files to
  Drive, WhatsApp, Gmail and so on.
- The reading engine is the V2 Java engine. On the PC it gave the same text as the Python system on all 651 test
  crops and all 204 test photos (`../android/desktop-test/parity_v2.txt`). Speed on a real phone has not been
  measured.

Rebuild: `gradle assembleV3Release` in `../android` (see `../android/README.md`). The V3 code is in
`../android/app/src/v3/` (`V3Activity.java` for the screens, `Records.java` for the CSV, pictures and export).

| Path | What |
|---|---|
| `app/` | the V3 web app (`server.py`, `static/`) |
| `lpr/records.py` | plate pictures, CSV, export bundle (used by the web app and predict.py) |
| `lpr/store.py` | SQLite index that keeps the CSV in step |
| `lpr/` (rest) | the V2 engine, unchanged |
| `models/` | V2's config (renamed V3) and weights |
