# BanglaLPR V4 (V3 + low-light assist)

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

`BanglaLPR_V4.apk` is on the repo's [Releases page](https://github.com/Rokib-Hasan-Oli/CSE498R/releases/tag/apps-2026-12-08) (261 MB, too big for a normal GitHub file). The `records/` folder is not in the repo: the app makes it on first use.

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
