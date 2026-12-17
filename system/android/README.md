# BanglaLPR Android apps (V1, V2, V3, V4, V5): run fully on the phone, no internet

Three APKs from one code base. Each carries its own models and runs them **on the phone** with ONNX Runtime. The app
has **no INTERNET permission**, so photos, plates and history never leave the phone. (One exception since 16 Dec 2026:
**Street Eye** has location and INTERNET: since 1.2 for the place of each camera plate and a small Google map on a
record page, and since 1.3 for an online trial check that sends only the device status (ANDROID_ID, model, app
version, times); since 1.4 it may also use the microphone for the Video tab, whose videos stay in the phone's
gallery; see its row below and `app/src/streeteye/SECURITY.md`.)

| APK | Model | Inside |
|---|---|---|
| `BanglaLPR_V1.apk` | V1: Bangla cascade (papers 3, 20, 18, 11, 2, 8, 10) | YOLOv8n-576 detector, char-YOLOv8n + LPNR YOLO12n + slot OCR (fallback), CRNN second opinion, two character CNNs |
| `BanglaLPR_V2.apk` | V2: V1 + papers 27, 28, 21, 35, 23, 6, 19, 34 | V1's detector + YOLOv8s retry (+ CLAHE), two char-YOLOv8n readers always, LPNR + SVTRv2-S/T when they disagree |
| `BanglaLPR_V3.apk` | V3: the V2 engine and models unchanged | plus records (each plate saved as a picture + a row in plates.csv), export zip (CSV + pictures + results.html, copied to Download/BanglaLPR), new screens (`src/v3/`); since 22 Nov 2026 a night mode (Auto / On / Off switch, phone light on Live scan, night reading rule, Night mode CSV column: `V3/results/NIGHT_MODE_RESULTS.md`) |
| `BanglaLPR_V4.apk` | V4: V3 + low-light assist (30 Nov 2026) | Live scan: Light Auto / On / Off (phone light on by itself after ~1 s of dark frames), exposure boost, Bright view (brighter preview, screen only), focus + exposure on the found plate and on a tap, one tip at a time; engine: dark zoom (p18 detector again at 960 on pictures with mean grey < 60). Code in `src/v4/` (`V4Activity.java`), `core/Pipeline.enableDarkZoom` (off in V1-V3). 1 Dec: Night shot uses the CameraX NIGHT extension (`androidx.camera:camera-extensions:1.3.4`, the phone maker's night mode) where offered, else averages 8 frames; Auto zoom, Skip blurry (`Img.sharpness`, `desktop-test/parity_v4_sharpness.txt`) and Correct plates switches. Results: `V4/results/LOWLIGHT_RESULTS.md` |
| `BanglaLPR_V5.apk` | V5: V4 + night-trained models (6 Dec 2026) | the V4 app and screens (flavor `v5` builds `src/v4/` with `BuildConfig.MODEL = "v5"`: `V4Activity.V5`, title, CSV Model column and exports say V5); engine `Pipeline("v5")`: the two always-on char-YOLO readers are `v5_chars_v8n_s1` / `s2` (in the places of p11 / p27), and the dark zoom uses the night-trained `v5_det60_v8n_576_s1` at 576, conf 0.5 (`Pipeline.enableDarkZoom(file, ...)`; 60-epoch detector since 7 Dec 2026, the 6 Dec APK with the 27-epoch `v5_det_v8n_576_s2` is kept as `apk/BanglaLPR_V5_2026-12-06_det27ep.apk`). Models in `src/v5/assets/` (exported by `V5/tools/export_onnx_v5.py`). Phone engine vs PC engine on **val** (no test set): same text 883 / 884 crops normal, 162 / 164 night crops with the night reading (Java CLAHE), same dark-zoom boxes 163 / 163 photos, checked again 7 Dec (`desktop-test/parity_v5_read.txt`, `parity_v5_darkzoom.txt`; `src/ReadParity.java`). 300 MB (V2 p11 / p27 files are still inside, unused). Results: `V5/README.md`. Not run on a phone yet |
| `StreetEye.apk` | Street Eye: the V5 engine and models in a new, simple app (9-17 Dec 2026, version 1.5) | flavor `streeteye` (`src/streeteye/`, package `bd.nsu.streeteye`): navy and gold screens (Home, Live camera / Take photo, gallery photos and videos, Records with search and CSV export, image cards, a guide on every page, About); engine `Pipeline("v5")` + the V5 dark zoom, unchanged for photos, gallery and video; Live camera frames skip the night vote and the retry detector and save after 2 sharp Verified frames and run the helper readers only for plates (PC: 83 ms against 301 ms a frame at night, `desktop-test/livebench_teammate.txt`; USB camera in BlueStacks: 10 of 10 plates saved, median 1.9 s, against 3 of 10 within 20 s); blurry Live plates are saved marked blurry and replaced by a sharp Verified reading. English (default) and Bangla. 10 Dec: new logo; Live saves every Verified reading at once (check 1, 2, 3, blurry ones too); zoom by hand (+ / −, no auto zoom) and a Live FPS button; a photo button on the side of Live; Home buttons in a tile style; the export zip also holds `results.html` (No, Date, Time, Full image, LP image, LP text); landscape (camera frames, photos and videos turned upright and the boxes mapped back; USB camera in BlueStacks landscape: 5 of 5 plates saved, all right); records moved to app-private storage, shared files checked (`content://` + picture / video type), no backup, CSV formula guard, background errors no longer close the app (`app/src/streeteye/SECURITY.md`); degraded val pictures and edge cases: `desktop-test/degrade_streeteye.txt`. 11 Dec (1.1, Street Eye only): new logo; Live keeps one record per plate number per 20 s with the best reading (Verified blurry < Verified 1 < 2 < 3; a better reading replaces the record's text and pictures); *Moving cars* switch: a 1/500 s shutter with a higher ISO where the camera allows manual exposure (eased to 1/125 s in dim light, auto in the dark); 1920x1080 Live frames (1280x720 on low-memory phones). Val-only PC test of moving plates (`desktop-test/moving_bench.txt`): read right 7 % at 1/60 s, 55 % at 1/500 s; 1080p +1-2 points; a passing car gets 1.05 records instead of 2.96, with the same cars right. 16 Dec (1.2, Street Eye only): each plate from the camera (Live, side photo, Take photo) saves the phone's place (latitude, longitude, accuracy, fix time; GPS + network, at most 2 min old; asked once, plates still saved if the user says no) and a street address; the record page shows a Location card (address, coordinates, a small Google map, *Open in Google Maps*, *Copy location*) and a Note card (add, edit, delete, up to 1,000 characters); Records shows the place and note and searches them; `plates.csv` gets 8 columns and `results.html` Location and Note columns; gallery, video and shared pictures get no place. The Google Maps key comes from the git-ignored `local.properties` (`MAPS_API_KEY`), never from git. Unit tests 110 / 110; checked in BlueStacks (place, address, Maps link, note, search); the map itself did not draw there because the key's Google Cloud project has no billing yet. 16 Dec afternoon (1.3, Street Eye only): an online trial switch on the Firebase free plan (anonymous sign-in + Firestore; code in `src/streeteyeOnline/`, and a do-nothing copy in `src/streeteyeOffline/` for Street Eye Auto, which gets no Firebase and no new permission). The app checks at start, every hour, when the network comes back and on *Check again*, and locks plate reading (Home, Live, photo, gallery, video) only when the server says the phone is blocked, the trial is off, ended (by the server's time) or all device places are taken, never on an error; records can still be opened and exported. Only the device status goes online (ANDROID_ID, model, app version, times); plates, photos and GPS stay on the phone. Live keeps one record per plate per 45 s (normalized number; grade, then confidence, then sharpness). Database version 5 (`ALTER TABLE`: uuid, captured_at, device_id, sync_status). New build types for Street Eye only: `r8` (R8 with keep rules for ONNX Runtime, 171.6 MB) and `emutest` (talks to the Firebase emulators on the PC). The dashboard and the security rules are in the repository Street_Eye_Trial_Control. The Firebase settings come from the git-ignored `local.properties`; without them the check is off. The engine's results on 87 pictures are identical before and after; unit tests 110 / 110 and 94 / 94, database 26 / 26; checked in BlueStacks with the Firebase emulators (block, off, end date with a wrong phone clock, device limit, lock kept offline and after a restart, export while locked). Also in 1.3: Records rows open on the first tap after the page is shown again (an older list bug, fixed for Street Eye only). 16 Dec evening (1.4, Street Eye only): a Video tab in the camera (*Live scan | Photo | Video*): the red button records a video with sound while plates are read and saved as in Live (preview + frame reader + `VideoCapture`, FHD else HD else SD; a camera that cannot give all three records only), saved in the phone gallery `Movies/Street Eye` (MediaStore on Android 10+, a file plus the media scanner on Android 9 and older); the microphone is asked on the first record tap (no microphone: a silent video), storage only on Android 9 and older; leaving the tab or page saves the video. The saved count moved from the Live card to under the Records button. New: `RECORD_AUDIO`, `WRITE_EXTERNAL_STORAGE` (max SDK 28), `androidx.camera:camera-video`; build switches `VIDEO_MODE` and `COUNT_ON_RECORDS` (off in Street Eye Auto, which compiles a do-nothing `VideoRec`). The 1.4 APK carries the live Firebase project's settings, so the trial check is on. Unit tests 110 / 110 and 94 / 94; checked in BlueStacks (three videos in the gallery album, silent video when the microphone is denied). 17 Dec (1.5, Street Eye only): the camera page like a phone camera: no corner marks in Live; a small camera button by the shutter saves a plain photo (not read, no record) in the phone gallery `Pictures/Street Eye`; the gallery button shows the newest Street Eye photo or video and opens it; a zoom bar with a round knob above the tabs (log scale, 0.1x steps, a tap on the knob for 1x) instead of + / −; *Moving cars* as a car chip in the top bar; a *Take photo* picture with no plate goes to the gallery too (the camera's full-size JPEG, upright by its EXIF tag; on Android 9 and older the storage permission is asked first). No new permission or library; build switch `PHONE_CAMERA_UI` (off in Street Eye Auto). Unit tests 116 / 116 and 94 / 94; checked in BlueStacks (the photo button, the last photo opening in the viewer, the zoom bar, a no-plate photo in the gallery, the storage question denied and allowed). 176.7 MB in 1.5 and 1.4 (176.6 MB in 1.3, 172.8 MB in 1.2; no p11 / p27 / COCO files, compressed models, ARM only). PC parity of the photo path = V5 (883 / 884, 162 / 164, 163 / 163, `desktop-test/parity_streeteye_*.txt`). Run in BlueStacks (Android 9, x86_64 test build, USB camera); not run on a phone. Student research prototype (NSU CSE498R), supervised by Dr. Md. Mansur ul Mulk (MSLK). Guide: `app/src/streeteye/README.md`. APK: GitHub Releases, tag `apps-2026-12-17` (1.1: `apps-2026-12-11`) |
| `StreetEyeAuto.apk` | Street Eye Auto: Street Eye plus the auto photo in Live (10 Dec 2026; not changed on 11 or 16 Dec: the 10 Dec Live rules, logo and APK, no place, no note, no internet) | flavor `streeteyeauto` (the same `src/streeteye/` code, `BuildConfig.AUTO_PHOTO`, package `bd.nsu.streeteye.auto`, own name, icon, records and phone folders): when Live sees a plate it cannot verify, a full photo is taken by itself (at most one every 3 s) and read like Take photo; valid new plates are saved as *Auto photo*; Auto On / Off switch in Live. USB camera in BlueStacks: 2 of 5 plates saved by auto photo while Live showed only a blurry box (1 right, 1 one digit wrong). 173.2 MB. Not run on a phone. Guide: `app/src/streeteye/README.md` |

All can be installed side by side (`bd.nsu.banglalpr.v1`, `.v2`, `.v3`, `.v4`, `.v5`, and Street Eye `bd.nsu.streeteye`, Street Eye Auto `bd.nsu.streeteye.auto`).

**YouTube / screen video mode (V5 only, 7 Dec 2026):** a **Screen** tab reads the plates in a video that plays on the
phone (YouTube or any app), the same way as Live scan. Tap *Start reading the screen*, allow the screen share (Android
14+: *A single app* → YouTube), and play the video full screen: the boxes and readings are drawn over it, and a plate is
saved when 3 frames agree (Source `screen` in `plates.csv`). Stop with the ■ chip at the top, the notification, or the
Screen tab. Code: `src/v4/java/bd/nsu/banglalpr/app/ScreenCaptureService.java` (foreground service, type
`mediaProjection`, the boxes window over other apps) and `V4Activity` (`buildScreen`, `screenTick`, `screenFrame`); each
frame goes through `readFrame` + `saveConfirmed`, the same code Live scan now uses. The V5 flavor has its own manifest
(`src/v5/AndroidManifest.xml` = V4's plus `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_MEDIA_PROJECTION`,
`SYSTEM_ALERT_WINDOW`, `POST_NOTIFICATIONS`, the service, and a `<queries>` entry to open YouTube); still **no INTERNET
permission**, and nothing is downloaded. V4's manifest and screens are unchanged (the tab is shown only when
`BuildConfig.MODEL` is `v5`). The boxes window hides for ~70 ms each time a frame is taken, so the app never reads its own
boxes (they blink a little; *Boxes over the video: Off* avoids it). Reading pauses while this app fills the screen.
Built and lint-checked; **not run on a phone or emulator yet**. Previous V5 build: `apk/BanglaLPR_V5_2026-12-07_before_screen.apk`.
How to use: `../V5/README.md`.

**Night mode on the phone is slow:** on the PC CPU the night reading takes about 166 ms per plate against about 24 ms
normally (`desktop-test/parity_v2_night.txt`: same text as the PC engine on 99.23 % of test crops and 99.51 % of
photos; the few differences come from the Java CLAHE). On a phone expect about a second or more per photo at night.
The V3 APK built on 22 Nov 2026 has not been run on a phone yet; the 13 Nov build is kept as
`apk/BanglaLPR_V3_2026-11-13_before_night.apk`.

**Live scan multi-frame vote (V3, 26 Nov 2026):** Live scan now saves a plate only when 3 camera frames of the same
plate box read the same text (up to the last 8 readings; the box is followed by overlap; the label shows 1/3, 2/3, ✓).
One noisy night frame can give a wrong plate that still looks valid; the vote stops it from being saved. Code:
`app/src/main/java/bd/nsu/banglalpr/core/FrameVote.java` (plain Java) used in `src/v3/.../V3Activity.java`; PC test
`desktop-test/src/FrameVoteTest.java` (13 scripted cases, all pass). Not measured on a phone or on real video yet: the
night photo walks are the test. Photo mode and the V3 video mode are unchanged (video already votes per vehicle).
The 22 Nov build is kept as `apk/BanglaLPR_V3_2026-11-22_before_framevote.apk`.

**Vehicle picture (V3, 27 Nov 2026):** every saved plate also saves the picture of its vehicle and its type, in
`records/vehicle_images/`, the CSV (Vehicle type / Vehicle image columns), the database (version 3) and the export
zip; the Photo result and the Records list show it. Same rule as the PC (`V3/lpr/vehicles.py`): COCO YOLOv8s
(`src/v3/assets/coco_yolov8s.onnx`, 42.6 MB, 640 px, conf 0.15), smallest vehicle box holding the plate; no CNG /
rickshaw class; "not found" = area around the plate. Code `core/Vehicles.java`. PC check against Python on 202
val plates: same type and box 100 % (`desktop-test/parity_vehicles.txt`, `src/VehicleParity.java`); 61 ms per photo
on the PC CPU, so expect a few hundred ms on a phone. It runs once per photo with plates, and in Live scan only
when a plate is saved. APK 261 MB (was 216). Not run on a phone yet. The 26 Nov build is kept as
`apk/BanglaLPR_V3_2026-11-26_before_vehicles.apk`.

## Install on an Android phone (Android 7.0 or newer, ARM 32/64-bit)

1. Copy `BanglaLPR_V1.apk` and/or `BanglaLPR_V2.apk` to the phone (USB cable, Google Drive, Bluetooth...).
2. Open the file on the phone. Android asks to allow installing from this source (Files / Drive / Chrome): allow it.
3. Install. Android or Play Protect may warn that the app is from an unknown developer. That is because it is signed
   with a development key, not published on the Play Store. Tap **Install anyway**.
4. Open **BanglaLPR V1** / **BanglaLPR V2**. The model loads in a few seconds. Allow the camera when you tap
   **Start scanning**.

With a USB cable and developer mode on, you can also install from the PC:
```bash
D:/498R/_android/sdk/platform-tools/adb.exe install -r BanglaLPR_V2.apk
```

## What the app does

- **Scan:** live back camera. Boxes and Bangla text appear over the video, colour-coded verified / likely / review.
  The time per frame is shown at the top. A new readable plate is saved once per 10 s and the phone vibrates; a
  watchlist plate gives a long vibration and an alert.
- **Photo:** take a photo or pick one from the gallery. You get the annotated photo, every plate (Bangla, English,
  status) and what each reader saw. The result is saved.
- **History:** every saved plate with its crop, a search box, a watchlist (stolen / wanted plates), Export CSV
  (share), and Delete all.
- **About:** which papers and models are inside, and the results measured on the team PC.

## How it was checked (and what was not)

- The reading engine (`app/src/main/java/bd/nsu/banglalpr/core/`) is plain Java. The **same classes** were run on the
  PC with desktop ONNX Runtime on the 498R v1.1 test sets (`desktop-test/`, results in `desktop-test/parity_v*.txt`):

  | | V1 (Java engine) | V2 (Java engine) | Python system |
  |---|---|---|---|
  | 651 test crops, plate exact | 90.02 % | 91.71 % | 90.02 % / 91.71 % |
  | same text as Python, crops | 100 % | 100 % | – |
  | 204 test photos, plate exact | 89.22 % | 92.65 % | 89.22 % / 92.65 % |
  | same text as Python, photos | 99.51 % (203 / 204) | 100 % | – |

- **Not measured:** speed on a phone. The PC CPU runs about 17-18 photos per second with this engine, and a phone will
  be slower (it depends on the chip). The Scan screen shows the real time per frame on your phone.
- **Run on an emulator (1 Nov 2026):** both apps read photos on BlueStacks (Android 9, x86_64). The first V1 build
  crashed there in the character-CNN check: the XNNPACK execution provider ignored the batch size. XNNPACK is now off,
  so the phone uses the same CPU engine that was checked on the PC, and V1 works. Not yet tried on a physical
  phone; any error is shown on screen with the code line.

## Rebuild

```bash
# models (ONNX) from the team's weights
D:/498R/_dataset_build/venv/Scripts/python.exe BanglaLPR_System/tools/export_onnx_mobile.py
# APKs (JDK 17 + Android SDK 34 + Gradle 8.7 in D:/498R/_android)
set JAVA_HOME=D:\498R\_android\jdk17
set GRADLE_USER_HOME=D:\498R\_android\gradle-home
D:\498R\_android\gradle-8.7\bin\gradle.bat assembleV1Release assembleV2Release assembleV3Release assembleV4Release assembleV5Release assembleStreeteyeRelease assembleStreeteyeautoRelease
```
Street Eye also has `assembleStreeteyeR8` (the R8 build) and `assembleStreeteyeEmutest` (a test build for the Firebase emulators); see the Street Eye guide, Rebuild. The APKs land in `app/build/outputs/apk/<flavor>/release/` (copied to `apk/BanglaLPR_V<n>.apk`, Street Eye to `apk/StreetEye.apk`, Street Eye Auto to `apk/StreetEyeAuto.apk`). V5 models: `V5/tools/export_onnx_v5.py`, then copy the three `v5_*.onnx` files from `onnx/` to `app/src/v5/assets/`.
