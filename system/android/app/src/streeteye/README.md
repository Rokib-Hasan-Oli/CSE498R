# Street Eye (Android): the BanglaLPR V5 engine in a new, simple app

Street Eye is the `streeteye` flavour of this Android project (9 Dec 2026, updated 10 Dec). It uses the **V5 reading engine and
the V5 models** behind a new navy and gold interface that has only the features listed here. Photos, gallery pictures
and videos are read exactly as in V5. Live camera frames are read with a faster setting (see
[Live camera: speed and blurry plates](#live-camera-speed-and-blurry-plates)). It was first built as "Street Eye BD"
and renamed to Street Eye the same day (app label, logo, screens, APK, package `bd.nsu.streeteye` and phone folders).

> **Student research prototype (NSU CSE498R).** This line is shown on the splash, the first welcome page, Home,
> About, every image card and the share text.
>
> **Research supervised by:** Dr. Md. Mansur ul Mulk (MSLK), Assistant Professor, Dept. of ECE, North South University.
> About shows this card above *Developed by*.

![Street Eye screens (BlueStacks, Android 9)](screens_public.png)

| | |
|---|---|
| APK | `apk/StreetEye.apk`: **172.8 MB** (172,767,481 bytes = 164.8 MiB, built 10 Dec 2026, 07:46). For comparison, `BanglaLPR_V5.apk` is 299.8 MB |
| Package | `bd.nsu.streeteye`, version 1.0 (V5 engine). It installs next to BanglaLPR V1-V5 |
| Phones | Android 7.0 or newer, ARM 64-bit or 32-bit. Home, Records and About stay upright; the camera, photo result and video pages also turn to landscape |
| Permissions | Camera and vibrate only. There is **no INTERNET permission**, so nothing can leave the phone unless the user shares it. Security review: [SECURITY.md](SECURITY.md) |
| Engine | `Pipeline("v5")` + `enableDarkZoom("v5_det60_v8n_576_s1.onnx", 576, 0.5, 60)`, the same as the V5 app. Live camera frames skip the night vote and the retry detector (below) |
| Languages | English (the default) and Bangla (বাংলা). Switch on the welcome pages or in About; the choice is kept |

## How to use it

1. **Install** `StreetEye.apk` (allow "install unknown apps" for the file manager or browser that opens it).
2. **First start:** a short splash, then 4 welcome pages (Skip on each). The button at the top left of the welcome
   pages switches the app to বাংলা (or back to English). The reading engine loads in the background as soon as the app
   opens. Home shows *Engine ready* when it is done.
3. **Read a plate** with the three buttons on Home (tap anywhere on a tile):
   - **Live camera:** point the phone at vehicles. Each plate gets a box with a progress mark: 1/2 for a Verified
     reading (both V5 char readers agree), else 1/3, 2/3. A plate is saved when **2 sharp frames read it as Verified**,
     or when 3 sharp frames read the same text (the V5 rule), and the phone vibrates. The same plate is saved at most
     once every 10 s. A plate seen only in blurry frames is saved marked **blurry**, and a sharp Verified reading of it
     within 2 minutes replaces that record (see below). Pause is at the bottom. The **Photo** button on the right side
     takes a photo while Live goes on: the photo is read like *Take photo*, and each plate in it is saved with it
     (source *Camera photo*). In the dark, the phone light turns on by itself (V4/V5 low-light rules). Tap the picture
     to focus on a spot.
   - **Take photo:** one picture. Every plate in it is read and saved.
   - **From gallery:** a photo or a video. A video is read at 4 frames a second, and a plate is saved when 3 frames agree.
     A picture or video can also be shared to Street Eye from another app.
4. **Each saved plate** keeps the original picture, the plate picture, the plate number (Bangla and English), its
   status (Verified / Likely / Check manually), the date and time, where it came from, and whether it was saved from
   blurry Live frames.
5. **Records:** search by any part of the number (Bangla or English digits), open a record, then:
   - **Share:** one image card (original picture, plate picture, number, date and time) through the Android share sheet.
   - **Save image card:** to the gallery (`Pictures/StreetEye`).
   - **Copy number**, **Edit number** (the engine's first reading stays in the CSV), **Delete**.
6. **Export:** Records -> Export makes one zip with `plates.csv`, **`results.html`** and the `plate_images/` and
   `original_images/` pictures. Each CSV row names its two pictures. `results.html` (since 10 Dec 2026) is a page with
   one row per plate: **No, Date, Time, Full image, LP image, LP text** (the Bangla text, with the English spelling
   under it). Unzip the zip and open the page in any browser; it works offline, and a tap on a picture opens it full
   size. *Save to phone* puts the zip in `Download/StreetEye`. *Share…*
   sends it with any app.
   - On Android 9 and older, without a storage permission, the zip goes to the app folder instead
     (`Android/data/bd.nsu.streeteye/files/exports/`), and image cards go to `.../files/image_cards/`.
7. **Help:** every page has an **i** button that replays that page's guide (each guide also runs once on a page's first
   visit). About holds the language switch, the user manual, where the files are, *Research supervised by*,
   *Developed by*, and *Show the welcome guide again*.

All saved plates are kept in the app's **private** folder (`/data/user/0/bd.nsu.streeteye/files/StreetEye/`, since
10 Dec 2026). It holds `plates.csv` (UTF-8 with BOM, so Excel shows Bangla), `plate_images/<date>/` and
`original_images/<date>/`. Other apps and a USB cable cannot reach it: use Export to take the plates off the phone.
Records from the 9 Dec build (in `Android/data/bd.nsu.streeteye/files/StreetEye/`) are moved there once, on the
first start. Uninstalling the app deletes them, so export first.

CSV columns: No, Date, Time, Plate number (Bangla), Plate number (English), Status, Source, File name, Plate image,
Original image, Plate box in original (x1 y1 x2 y2), Night mode, Edited by user, Engine reading, Engine, Blurry
(`yes` for a Live plate saved from blurry frames). The CSV keeps English column names and English status words in
both app languages, so files from phones set to English and to Bangla are the same. An older `plates.csv` gets the
new column the first time the app opens (the saved records stay; the database goes from version 1 to 2).

## Language: English and বাংলা

- **English is the default.** Bangla is chosen on the welcome pages (the button at the top left) or in
  About → Language · ভাষা. The choice is kept in the app's settings, and the page reopens in the new language.
- **What is translated:** every screen text, button, message, the 4 welcome pages, all page guides and the user
  manual in About: 277 texts in `res/values-bn/strings.xml` (`res/values/strings.xml` holds the English ones).
  Dates and counts use Bangla digits (৯ ডিসেম্বর ২০২৬).
- **What stays as it is:** plate numbers (the Bangla plate text and its English spelling are shown as read), the
  app name, the developers' and the supervisor's names, and the CSV and file names.
- Android's own pieces (the share sheet, the camera permission dialog) follow the phone's language, not the app's.


## What is not in Street Eye (on purpose: "no extra features")

These V5 features are left out:
- the Screen / YouTube tab;
- Bright view, Night shot, the Light / Auto zoom / Skip blurry / Correct plates switches (their automatic versions
  stay on: auto light, exposure boost, plate focus, auto zoom and skip-blurry run by themselves);
- vehicle pictures (COCO YOLOv8s, 44.7 MB);
- the Auto / On / Off night switch (night reading follows the clock, 18:00-06:00, which is V5's *Auto*).

## Why it is smaller and should stay smooth

**APK size (172.8 MB against 299.8 MB):**
- the two V2 readers that V5 never runs (`p11_chars_v8n`, `p27_chars_v8n`, 13.4 MB each) are left out;
- the vehicle model is not used, so it is not packed;
- the 8 models are stored compressed (172.2 MB -> 137.1 MB in the APK);
- the phone APK has only ARM libraries: arm64 18.5 MB and armeabi-v7a 13.1 MB, with no x86_64.

`app/build.gradle` does this for the `streeteye` flavour only, through the Variant API (`ignoreAssetsPatterns`,
`noCompress`, `jniLibs.excludes`). The models themselves are the V5 files, byte for byte (md5-checked).

**Smooth on low-end and high-end phones:**
- **One engine, loaded once:** the engine loads once when the app process starts, is warmed up on two grey frames
  (no test photo inside the app), and stays loaded. ONNX Runtime uses 2-4 threads, plain CPU, the same as V5.
- **Never on the UI thread:** all reading runs on one engine thread, and disk work runs on a second thread.
- **Live camera frames:** 1280x720 RGBA, `KEEP_ONLY_LATEST`, plus at least 20 ms between frames (60 ms before the
  Live speed change; frame skipping and back-pressure). The frame bitmaps are reused.
- **Pictures and video:** gallery and camera pictures are capped at 1600 px. Video frames are capped at 1280 px and
  taken one at a time.
- **Downscaled lists:** list thumbnails are downscaled and kept in a small memory cache (at most 48 MB).

## Live camera: speed and blurry plates

Added on 9 Dec 2026 after the first camera test ("the Live camera is too slow"). **Only Live camera frames change.**
Take photo, gallery photos and gallery videos still run the V5 engine exactly as before.

**Why Live was slow.** V5 read every Live frame like a photo:
- at night (18:00-06:00) it ran the night vote: all 5 readers on the plate and on a CLAHE copy, 10 readings a plate;
- on a frame with no plate it ran the main detector, then the bigger p06 YOLOv8s detector twice (plain and CLAHE);
- 3 sharp frames had to agree before a plate was saved, and blurry frames did not count.

**What changed** (`CameraScreen.java`, and two new overloads in `core/Pipeline.java`,
`process(img, night, retryOnEmpty)` and `process(img, night, retryOnEmpty, helpersOnlyForPlates)`; the old
`process(img, night)` calls them with `true, false`, so V2-V5 and the other Street Eye paths are unchanged):
- Live reads every frame with the day rule (the two V5 night-trained char readers; the three helpers only when the
  two disagree), also at night;
- no retry detector on a Live frame without a plate (the next frame comes a moment later);
- the three helper readers run only when one of the two V5 readers sees a valid plate, so a box that is not a plate
  (a light, a sign) costs 2 small readers instead of 5. This came from the USB camera test below, where frames with
  2-3 such boxes took up to 958 ms;
- a plate is saved after 2 sharp Verified frames, or after 3 sharp frames with the same text (the V5 rule);
- at least 20 ms between frames (was 60 ms);
- the automatic light, exposure, zoom and tips keep V5's timing. They counted frames, so faster frames made them
  change sooner (the zoom went in and out in the camera test). Each rule now also needs the time it took in V5: the
  light and exposure after 1 s of dark, exposure back after 5 s of light, zoom in after 1 s of a small plate, zoom
  out after 4 s with no plate, the dark tips after 2-3 s.

**PC timing** (`desktop-test/src/LiveBench.java`, PC CPU with BlueStacks running, the 98 teammate night photos
scaled to 1280 px, the same engine and dark zoom as the app; full log `desktop-test/livebench_teammate.txt`):

| per frame | V5 Live at night (before) | V5 Live by day (before) | Street Eye Live (now) |
|---|---|---|---|
| frame with a plate | 301 ms | 121 ms | **83 ms** |
| frame with no plate | 336 ms | 324 ms | **35 ms** |
| photos read right in one frame (80 with a label) | 52 | 50 | 50 |

The new setting found 104 plates against 107, and gave the same box and the same text on 83 of them. Running the
helpers only for plates (column C against D in the log: 100 -> 83 ms) skipped them on 19 of 47 plates and read the
same photos right. One frame reads 2 of 80 labelled photos less often right than the night vote did. Live reads many
frames, and the 2-frame save needs both char readers to agree on both frames.

**Through a camera** (BlueStacks with a USB camera pointed at the PC monitor, 5 plates from the teammate photos shown
on the monitor one by one, twice, at night; `D:\498R\StreetEyeBD\work\camera_test_2026-12-09.md`): with the V5
Live rules 3 of 10 plates were saved within 20 s (after 9.0-14.7 s); with the new Live **10 of 10, median 1.9 s**
(0.56-13.0 s), all 10 with the right text and Verified. A frame with a plate took 482-715 ms with the V5 rules and
120-153 ms with the new Live.

**Blurry plates** (asked for on 9 Dec: "save blurry green detected number plate as blurry"):
- a plate read as Verified (green) in 2 frames that are blurry (3 until 10 Dec) is saved with the mark **blurry**: on the Live card,
  in Records, on the record page (*Picture: Blurry*), on the image card and in the CSV (`Blurry` = `yes`);
- if a sharp Verified reading of the same plate number follows within 2 minutes, the blurry record (its row, its
  plate picture, and its original picture if no other plate uses it) is deleted and the new one is saved; the Live
  card says *replaced the blurry one*;
- a blurry plate is not saved again within 30 s of any save of the same number.

## 10 Dec 2026 (later): 2 Verified checks, side photo in Live

- **2 Verified checks** (asked: "verified image check will be 2 time instead of 3 times"): Live now saves a plate
  after **2 Verified readings in blurry frames too** (was 3). Sharp Verified readings already needed 2. Readings that
  are not Verified still need 3 sharp frames with the same text (the V5 rule): a BlueStacks test with 2 for every
  reading saved a wrong text, ঢাকা মেট্রো-ব ১২-**৭**৮৩৫ (Check manually) for ১২-৪৮৩৫, after 2 frames. With the
  final rule, the 5 test plates on the monitor (USB camera, landscape) were all saved within 0.70-2.16 s, all with
  the right text and Verified. Gallery videos and the screen mode still use 3 frames.
- **Photo button in Live:** a round camera button on the right side of Live (portrait and landscape; it sits between
  the top texts and the bottom panel). It takes a full photo (the camera's photo stream, about 3 MP, with Live's
  1280x720 frames) without leaving Live. The photo is read on the engine thread between Live frames, and every plate
  found is saved with the photo, as *Take photo* does. Live does not save the same number again for 10 s. A spinner
  shows on the button while it works, then a message: *Photo read: 1 plate saved* or *No plate found in the photo*. A
  camera that cannot give Live frames and photos together uses the next Live frame as the photo. In BlueStacks the
  photo of plate 72 was saved as *Camera photo*, Verified and right, while Live kept running; its original is a full
  4:3 camera photo.

## 10 Dec 2026: Home buttons, supervisor card, landscape, security and tests

**Home buttons.** *Live camera*, *Take photo* and *From gallery* are in the same places, now drawn as buttons, in
the style of a tile dashboard:
- each tile has its title at the top, a big icon on a soft circle at the bottom left, and a round go button at the
  bottom right (gold on Live camera);
- a tap shows a ripple, the tile sinks a little while pressed, and the phone gives a short tap feel;
- screen readers say "button". The whole tile is the button.

**Supervisor card (About).** It shows "Dr. Md. Mansur ul Mulk (MSLK)", "Assistant Professor, Dept. of ECE" and
"North South University", with a gold graduation cap on a navy circle (the size of the developer pictures) and a
navy bar on the left. CSE498R is no longer on this card. The mail button appears once `SUPERVISOR_EMAIL` in
`AboutScreen.java` holds the address: it is **empty for now**, and needs the supervisor's real e-mail.

**Landscape.**
- The camera, photo result and video pages turn with the phone, without restarting the camera and without losing
  the session's saved count.
- Camera frames are turned upright before reading, using the frame's rotation and the screen's turn. The boxes are
  then mapped back onto the screen (`Rot.java`, unit-tested).
- If the phone's auto-rotate is off, the camera page keeps the screen upright but still turns the frames by how the
  phone is held.
- Gallery photos are turned by their EXIF tag. Video frames come upright from Android, and the video's rotation tag
  is used to size them.
- Home, Records, the record page and About stay upright.

**USB camera in BlueStacks, landscape** (`D:\498R\StreetEyeBD\work\camera_test_2026-12-09.md`): the same 5
monitor plates as the portrait test.
- With the final code, **5 of 5 plates were saved, all with the right text**, after 0.66-2.75 s.
- In two earlier landscape runs, 10 of 10 were saved, 9 with the right text.
- In portrait on 9 Dec, 10 of 10 were saved, all right, median 1.9 s. The camera stood in a different place, so the
  times cannot be compared directly.
- Turning BlueStacks from landscape to portrait while reading gives sideways frames. BlueStacks' webcam does not turn
  with the emulator's screen (its natural screen is landscape). A real phone's camera turns with the phone, so this
  is an emulator limit. It saved one junk record in that test.
- A *Take photo* picture in landscape came out upright, but no plate was found in it. The plate was small and soft
  in the full camera picture, while Live read it from the same spot.

**Security** (`SECURITY.md` lists every check and its result):
- the records moved to app-private storage;
- a shared file must be `content://` with a picture or video type taken from the system;
- the FileProvider has three narrow folders;
- there is no cloud backup or device transfer;
- there is a CSV formula guard;
- no plate texts appear in the logs.

Limits: R8 is off, the APK is signed with a debug key, and nothing was tested on a real phone.

**Crashes:**
- An error on the engine or saving thread is logged and no longer closes the app.
- When the phone storage is full, the app now says "Could not save the plate: the phone storage may be full".

**Degraded pictures** (`desktop-test/src/DegradeBench.java`; 150 **val** pictures only, never the T1-T3 test sets;
the model is unchanged; full table in `desktop-test/degrade_streeteye.txt`). The 110 plates read exactly were read
again after each change:

| Change to the picture | Read again exactly |
|---|---|
| low light / low light + noise | 72.7 % / 36.4 % |
| motion blur 15 px / 31 px | 18.2 % / 0 % |
| defocus blur 9 px | 28.2 % |
| tilted ±15° / +30° / -30° | 79.1 % / 46.4 % / 52.7 % |
| sideways or upside down (90 / 180 / 270), not turned back | 0 % |
| the same, turned upright as the app now does | 100 % |
| angled shot (keystone 0.7 / 0.5) | 86.4 % / 83.6 % |
| far away (half / quarter size) | 80.0 % / 35.5 % |
| JPEG quality 30 / 10 | 84.5 % / 71.8 % |

**Weak:** blur, low light with noise, tilts past 15° and quarter-size (far) plates. The edge cases (no plate, a
4-plate grid, 1x1 and 32x24 pictures, 8000x6000, a panorama, a half JPEG, random bytes) all ran without a crash. A
32x24 picture gave one plate, which is likely junk.

**Unit tests** (`desktop-test/src/streeteye/StreetEyeUnitTest.java`, run on the PC): 41 of 41 pass. They cover the
landscape box mapping, the CSV cells and the export page `results.html` (columns, pictures, escaped texts;
`desktop-test/unit_streeteye.txt`). Given a folder, the test also writes a sample `results.html` to look at.

**New logo (10 Dec 2026):** the app icon, splash, Home header, welcome pages, About and the image card use
`D:\498R\StreetEyeBD\StreetEye_logo Update.png` (made into the Android pictures with `work\make_res.py`). An export
made in BlueStacks with this build gave 61 plates, 61 plate pictures and 61 originals. The zip could not be copied out
of the emulator, so `results.html` was checked with the PC unit test and a sample page.

## How it was checked (9 Dec 2026), and what was not

**PC parity of the reused engine.** These used the 8 ONNX files that are in the APK, and the `core/` code from
`app/src/main`. The full logs are in `desktop-test/parity_streeteye_*.txt`.
- `ReadParity` (V5, **val** crops): same text as the Python V5 engine on **883 / 884** normal crops and **162 / 164**
  night crops (exact right: Java 797 / Python 797, night Java 150 / Python 149).
- `DarkZoomParity` (V5): same dark-zoom decision and the same boxes on **163 / 163** photos (168 / 168 boxes).
- `FrameVoteTest`: all 14 rules pass.
- This is the same result as the V5 check of 7 Dec 2026 (`parity_v5_read.txt`, `parity_v5_darkzoom.txt`).

**Emulator run, BlueStacks 5.22 (Android 9, x86_64, `-PstreeteyeX86` build).** No real phone was available.
- The app installed and opened. The splash, the 4 welcome pages, Skip, Home and *Engine ready* all appeared.
- Every page guide ran and replayed from its **i** button. Off-screen parts are scrolled into view.
- **Gallery photo:** a car photo already on the emulator gave 1 plate (Verified), and the reading looks the same as the
  plate in the picture. It was saved to Records with its original picture and plate picture.
- **Gallery video:** a 7.5 s test video made from 3 photos of the dataset's end-to-end test set (made only for this
  check, not in the app or the repo) gave 3 plates saved, and **all 3 match their labels**.
- **Records, Record and Export:**
  - Records: the list works, and search by English digits ("2817") finds the Bangla plate.
  - Record page: shows the original picture with the gold box.
  - Image card: made (1080x1728) and checked by eye.
  - Share sheet: opens.
  - Export zip: made with 5 plates, 5 plate pictures and 5 originals.
- **After the rename,** the renamed build was installed fresh and run through the same pages again:
  - the splash, welcome pages, Home, About, the image card and the export path all show Street Eye;
  - the gallery photo again gave the same plate in 0.1 s;
  - the test video again gave the same 3 plates;
  - the export zip had 4 plates, 4 plate pictures and 4 originals.
- **Fixed during this run:**
  - the first-visit guide on Result and Record could start at step 2 or 3, because the page content loads later. It
    now starts after the content, and only a full tap on the guide moves it on;
  - the camera error is now a plain message;
  - the app no longer lists itself in its own share sheet;
  - on Android 9 the saved export no longer stays in the cache;
  - the Skip button is bigger;
  - CSV cells starting with `=`, `+` or `@` get a leading `'`.

**Camera in BlueStacks (9 Dec 2026 evening).** A USB camera on the PC made the camera work in BlueStacks (x86_64
test build, Android 9). It was pointed at the PC monitor.
- Live camera ran; the stat line showed 31-46 ms per frame without a plate and 120-153 ms with one.
- Live camera timing, V5 rules against the new Live, 5 plates shown on the monitor, twice: see
  [Live camera: speed and blurry plates](#live-camera-speed-and-blurry-plates). All 10 new saves had the right text.
- **Blurry plates:** 4 of the 10 were saved marked blurry. Once a blurry record was replaced by a sharp Verified
  reading of the same plate within about a second (the Live card said *replaced the blurry one*). Your own tests
  that evening also saved plates marked blurry.
- Not checked with the camera: the phone light (BlueStacks has none), tap focus, and a real street.

**Not tested:**
- **Any real phone.** Speed, memory and heat on low-end phones are unknown.
- **The camera on a phone.** In the first run BlueStacks' camera could not start (CameraX: "format 0xf43e9da0 was
  not defined"). Later on 9 Dec a USB camera on the PC made it work in BlueStacks (see *Camera in BlueStacks* above),
  but the phone light, exposure, tap focus and auto zoom have still not run on a real phone.
- **The ARM build.** Only the x86_64 test build ran. The ARM APK was checked with `aapt2` and `apksigner` only.
- **Android 10 and newer.** This means the `Download` and `Pictures` copies and the Android 12 splash screen.
- **The CSV inside the zip.** The zip could not be copied out of the emulator, so only its counts and the code were
  checked.
- **Other app flows:** sharing into another app, sharing a picture into Street Eye, *Edit number* and *Delete*.

## Rebuild

```bat
set JAVA_HOME=D:\498R\_android\jdk17
set GRADLE_USER_HOME=D:\498R\_android\gradle-home
cd D:\498R\BanglaLPR_System\android
D:\498R\_android\gradle-8.7\bin\gradle.bat assembleStreeteyeRelease
rem emulator (x86_64) test copy:
D:\498R\_android\gradle-8.7\bin\gradle.bat assembleStreeteyeRelease -PstreeteyeX86
```

Degraded pictures and unit tests on the PC (from `desktop-test`, in PowerShell; Git Bash breaks the `;` class path):

```bat
javac -encoding UTF-8 -cp D:/498R/_android/dl/onnxruntime-1.20.0.jar -d out/db ../app/src/main/java/bd/nsu/banglalpr/core/*.java src/DegradeBench.java
java -Xmx6g -cp "out/db;D:/498R/_android/dl/onnxruntime-1.20.0.jar" DegradeBench ../onnx D:/498R/dataset/detection/images/val 150
javac -encoding UTF-8 -nowarn -cp "D:/498R/_android/sdk/platforms/android-34/android.jar;D:/498R/_android/dl/onnxruntime-1.20.0.jar" -sourcepath "../app/src/main/java;../app/src/streeteye/java" -d out/ut ../app/src/streeteye/java/bd/nsu/banglalpr/streeteye/Rot.java src/streeteye/StreetEyeUnitTest.java
java -cp "out/ut;D:/498R/_android/sdk/platforms/android-34/android.jar" bd.nsu.banglalpr.streeteye.StreetEyeUnitTest
```

Live camera timing on the PC (from `desktop-test`; the 4th argument, labels, is optional):

```bat
javac -encoding UTF-8 -cp D:/498R/_android/dl/onnxruntime-1.20.0.jar -d out/lb ../app/src/main/java/bd/nsu/banglalpr/core/*.java src/LiveBench.java
java -cp "out/lb;D:/498R/_android/dl/onnxruntime-1.20.0.jar" LiveBench ../onnx "D:/498R/New Dataset From Teammat" 200 "D:/498R/V5_Night_Work/6_Teammate_test/labels.csv"
```

- **Output:** `app/build/outputs/apk/streeteye/release/app-streeteye-release.apk` (copy it to `apk/StreetEye.apk`).
- **Models:** the flavour reads `app/src/v2/assets/` and `app/src/v5/assets/`, as V5 does. To fill them, see the main
  README, Rebuild.
- **Code:** `java/bd/nsu/banglalpr/streeteye/` (one activity with simple screen objects, no new libraries). Texts:
  `res/values/strings.xml` (English) and `res/values-bn/strings.xml` (Bangla).
  - The engine is in `Engine.java`; saving, the CSV and export are in `PlateStore.java`; the image card is in `Cards.java`.
  - The page guides are in `CoachMarks.java`.
- **Logo:** the app logo is the team's Street Eye logo with the ribbon text changed to "NSU · CSE498R". It was made by
  `D:\498R\StreetEyeBD\work\make_logo.py`, and `make_res.py` turns it into the Android pictures.
