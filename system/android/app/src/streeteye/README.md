# Street Eye (Android): the BanglaLPR V5 engine in a new, simple app

Street Eye is the `streeteye` flavour of this Android project (9 Dec 2026, updated 10 Dec; **version 1.1 on 11 Dec**:
a new logo and three Live camera changes, see [11 Dec 2026](#11-dec-2026-street-eye-11-one-record-per-plate-per-20-s-moving-cars-full-size-live-frames-new-logo);
**version 1.2 on 16 Dec**: each camera plate saves the phone's place, and the user can add a note to a record, see
[16 Dec 2026](#16-dec-2026-street-eye-12-place-and-note); **version 1.3 the same afternoon**: an online trial switch
that the development team controls from a web dashboard, and one Live record per plate per 45 s, see
[Street Eye 1.3](#16-dec-2026-afternoon-street-eye-13-online-trial-control); **version 1.4 the same evening**: a
Video tab in the camera that records with sound while Live reads, and the saved count under the Records button, see
[Street Eye 1.4](#16-dec-2026-evening-street-eye-14-video-tab-and-saved-count); **version 1.5 on 17 Dec**: the camera
page works like a phone camera (no corner marks, a photo button for the gallery by the shutter, the last photo on the
gallery button, a zoom bar, Moving cars in the top bar), and a *Take photo* picture with no plate goes to the phone
gallery, see [Street Eye 1.5](#17-dec-2026-street-eye-15-a-camera-page-like-a-phone-camera)). It uses the **V5 reading engine and
the V5 models** behind a new navy and gold interface that has only the features listed here. Photos, gallery pictures
and videos are read exactly as in V5. Live camera frames are read with a faster setting (see
[Live camera: speed and blurry plates](#live-camera-speed-and-blurry-plates)). It was first built as "Street Eye BD"
and renamed to Street Eye the same day (app label, logo, screens, APK, package `bd.nsu.streeteye` and phone folders).

**Street Eye Auto** (10 Dec 2026, flavour `streeteyeauto`) is a second app built from the same code: Street Eye plus
the **auto photo** in Live (a full photo is taken by itself when Live sees a plate it cannot verify; see
[Street Eye Auto](#10-dec-2026-1615-street-eye-auto-auto-photo)). It has its own name, icon (the logo with a gold
AUTO badge), package `bd.nsu.streeteye.auto`, records and phone folders, and installs next to Street Eye. Street Eye
itself has no auto photo. **The 11 Dec and 16 Dec changes are in Street Eye only** (user: "update only StreetEye app not
StreetEyeAuto"): Street Eye Auto keeps the 10 Dec Live rules, logo and APK, with no place, no note, no trial check, no
Video tab and no internet.

> **Student research prototype (NSU CSE498R).** This line is shown on the splash, the first welcome page, Home,
> About, every image card and the share text.
>
> **Research supervised by:** Dr. Md. Mansur ul Mulk (MSLK), Assistant Professor, Dept. of ECE, North South University.
> About shows this card above *Developed by*.

![Street Eye screens (BlueStacks, Android 9)](screens_public.png)

| | |
|---|---|
| APK | `apk/StreetEye.apk`: **176.7 MB** (176,687,825 bytes = 168.5 MiB, built 17 Dec 2026, 17:14; 1.5, with the Firebase settings of the team's live project, so the trial check is on; 31 KB more than 1.4). The R8 build of the same code, `apk/StreetEye_R8.apk`, is 171.8 MB (171,837,527 bytes). For comparison, `BanglaLPR_V5.apk` is 299.8 MB. The 1.4 builds of 16 Dec 20:50 (176.7 and 171.8 MB) are kept in `D:\498R\StreetEyeBD\work\old_apk_1_4`, the 1.3 builds of 16 Dec 14:44 (176.6 and 171.6 MB, trial check off) are kept in `D:\498R\StreetEyeBD\work\old_apk_1_3`, the 1.2 build of 16 Dec 09:11 (172.8 MB) in `old_apk_2026-12-16`, the 1.1 build of 11 Dec (172.3 MB) in `old_apk_2026-12-11`, the 10 Dec build (173.2 MB) in `old_apk_2026-12-10` |
| Street Eye Auto | `apk/StreetEyeAuto.apk`: 173.2 MB (173,195,070 bytes, built 10 Dec 2026, 16:14), package `bd.nsu.streeteye.auto`, version 1.0 (V5 engine, auto photo). Camera and vibrate only. **Not changed on 11 or 16 Dec** (not rebuilt) |
| Package | `bd.nsu.streeteye`, version **1.5** (V5 engine), versionCode 6, signed with the same key, so it installs over the 1.0-1.4 builds and keeps their records (1.2: the database moves to version 4 with empty place and note columns; 1.3: to version 5, with a record id, capture time, device id and sync state filled in for old records). It installs next to BanglaLPR V1-V5 |
| Phones | Android 7.0 or newer, ARM 64-bit or 32-bit. Home, Records and About stay upright; the camera, photo result and video pages also turn to landscape |
| Permissions | Camera, vibrate and, **since 1.2**, location (fine + coarse) and internet. The internet is used for the small Google map on a record page (it sends the record's latitude and longitude to Google) and, **since 1.3**, for the trial check, which sends only the device status (ANDROID_ID, model, app version, check times). The Firebase libraries add `READ_GSERVICES` (no prompt). **Since 1.4**: the microphone (asked the first time a video is recorded; without it the video has no sound) and, on Android 9 and older only, storage (to write the video in `Movies/Street Eye`). **1.5 adds none:** the camera's photos for the gallery (`Pictures/Street Eye`) use the same storage permission on Android 9 and older, asked when a photo is saved. Plate texts, pictures, notes, videos, gallery photos and the CSV leave the phone only when the user shares or exports them. Security review: [SECURITY.md](SECURITY.md) (1.2: checks 1, 11, 14 and 16; 1.3: checks 1, 10, 11, 14 and 17; 1.4: checks 1, 11, 14 and 18; 1.5: checks 1, 14 and 19) |
| Engine | `Pipeline("v5")` + `enableDarkZoom("v5_det60_v8n_576_s1.onnx", 576, 0.5, 60)`, the same as the V5 app. Live camera frames skip the night vote and the retry detector (below) |
| Languages | English (the default) and Bangla (বাংলা). Switch on the welcome pages or in About; the choice is kept |

## How to use it

1. **Install** `StreetEye.apk` (allow "install unknown apps" for the file manager or browser that opens it).
2. **First start:** a short splash, then 4 welcome pages (Skip on each). The button at the top left of the welcome
   pages switches the app to বাংলা (or back to English). The reading engine loads in the background as soon as the app
   opens. Home shows *Engine ready* when it is done.
3. **Read a plate** with the three buttons on Home (tap anywhere on a tile):
   - **Live camera:** point the phone at vehicles. Each plate gets a box. **Every Verified reading** (both V5 char
     readers agree; green) is saved at once with its own picture, up to 3 times per plate: **check 1, 2, 3** (the box
     shows ✓ 1/3, ✓ 2/3, ✓ 3/3). Readings from blurry frames are saved too, marked **blurry**. A plate not read as
     Verified for 10 s starts again at check 1. A Likely or Check-manually reading is saved when 3 sharp frames read
     the same text (1/3, 2/3; the V5 rule), at most once every 10 s. The phone vibrates on each save. Pause is at the bottom.
     **Since 1.5** the small camera button next to Pause takes a plain photo for the phone gallery (`Pictures/Street Eye`;
     it is not read and makes no record), the round picture at the bottom left shows the newest photo or video Street
     Eye saved (a tap opens it), zoom is the bar above the tabs, and *Moving cars* is the car chip at the top. Before
     1.5 (and still in Street Eye Auto) a **Photo** button on the right side took a photo that was read like *Take
     photo*, each plate saved with it (source *Camera photo*). In the dark, the phone light turns on by itself (V4/V5 low-light rules). Tap the picture
     to focus on a spot. **Since 1.4** the number of plates saved since the camera opened shows under the Records
     button (bottom right), not in the Live card.
   - **Video (1.4):** the third tab at the bottom of the camera. The red button starts a video with sound and the square
     stops it (the time shows at the top). Plates are read and saved while it records, as in Live. The video goes to
     the phone gallery, `Movies/Street Eye`.
   - **Take photo:** one picture. Every plate in it is read and saved. **Since 1.5** a picture with no plate (or one that
     cannot be read) goes to the phone gallery, `Pictures/Street Eye`, so it is not lost.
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
  stay on: auto light, exposure boost, plate focus and skip-blurry run by themselves; the auto zoom was removed on
  10 Dec, see below: zoom is now by hand);
- vehicle pictures (COCO YOLOv8s, 44.7 MB);
- the Auto / On / Off night switch (night reading follows the clock, 18:00-06:00, which is V5's *Auto*).

## Why it is smaller and should stay smooth

**APK size (172.3 MB against 299.8 MB; 173.2 MB on 10 Dec, the 11 Dec logo pictures are smaller):**
- the two V2 readers that V5 never runs (`p11_chars_v8n`, `p27_chars_v8n`, 13.4 MB each) are left out;
- the vehicle model is not used, so it is not packed;
- the 8 models are stored compressed (172.2 MB -> 137.1 MB in the APK);
- the phone APK has only ARM libraries: arm64 18.5 MB and armeabi-v7a 13.1 MB, with no x86_64.

`app/build.gradle` does this for the `streeteye` and `streeteyeauto` flavours only, through the Variant API (`ignoreAssetsPatterns`,
`noCompress`, `jniLibs.excludes`). The models themselves are the V5 files, byte for byte (md5-checked).

**Smooth on low-end and high-end phones:**
- **One engine, loaded once:** the engine loads once when the app process starts, is warmed up on two grey frames
  (no test photo inside the app), and stays loaded. ONNX Runtime uses 2-4 threads, plain CPU, the same as V5.
- **Never on the UI thread:** all reading runs on one engine thread, and disk work runs on a second thread.
- **Live camera frames:** 1920x1080 RGBA in Street Eye since 11 Dec (1280x720 on phones with little memory and in
  Street Eye Auto), `KEEP_ONLY_LATEST`, plus at least 20 ms between frames (60 ms before the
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
  out after 4 s with no plate, the dark tips after 2-3 s. (The auto zoom was removed on 10 Dec 2026.)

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

## 17 Dec 2026: Street Eye 1.5 (a camera page like a phone camera)

The user's request (17 Dec, with three marked screenshots of the Live page and a sample camera app): *"1st image remove
those border, 2nd image change the position of the camara near that "Live Camara" location (when anyone click that
camara is take image and save in gallery, no need instead detection ) , also image in the gallery button show show like
real mobile camara. 3 rd image removed that zoom icon make new one like in the sample."* Their answers to three
questions: a tap on the gallery picture **opens the last photo**; the photo button goes to the **bottom row, by the
shutter**; *Moving cars* becomes a **chip in the top bar**. Later the same afternoon: *"in photo mode any image capture
that don't detected in license plate save in gallery"*. **Street Eye only**, behind one new build switch,
`PHONE_CAMERA_UI` (true in `streeteye`, false in `streeteyeauto`, which keeps its 10 Dec camera page).

**1. No corner marks.** The four gold corners in the middle of the Live picture are gone (`PlateOverlay`). Plate boxes
are drawn as before.

**2. A photo button by the shutter, for the gallery.** The side *Photo* button and the *Moving cars* line under it are
gone. A small round camera button sits right of the big Live button (Live tab only; an empty space of the same size on
the left keeps the big button in the middle). A tap takes a **plain photo that is not read** and saves it in the phone
gallery, `Pictures/Street Eye/StreetEye_yyyyMMdd_HHmmss.jpg`; a toast says *Photo saved in Pictures/Street Eye*. It
is the camera's full photo (CameraX writes it straight to the gallery); a camera that gives no photo stream next to Live
gives the next Live frame instead (JPEG, quality 92). Live goes on, and the photo makes no record. Android 10 and newer:
MediaStore, no permission. Android 9 and older: a file plus the media scanner, with the storage permission (asked on the
first tap; the photo is then taken by itself when the camera is back, within 15 s).

**3. The gallery button shows the last photo**, like a phone camera: a round picture of the newest photo or video
Street Eye saved (`Pictures/Street Eye` or `Movies/Street Eye`). A tap opens it in the phone's own photo viewer or video
player. With none (or, on Android 9 and older, without the storage permission, which the app needs to see the gallery)
it shows the old icon and opens *From gallery* as before. It is updated when the camera page opens, after a photo and
after a video.

**4. Moving cars in the top bar:** the same switch, now a chip with a car icon and *On* / *Off*, next to the location
and FPS chips (Live only). It works as before (a camera that cannot set its shutter shows the same message).

**5. A zoom bar like a phone camera.** The + / 1.0x / − column on the left is gone. A line above the *Live scan | Photo
| Video* tabs has a round white knob that shows the zoom (*1.0x*, *1.9x*, …). Slide the knob to zoom, tap the line to
jump there, tap the knob to go back to 1x; pinching with two fingers still works and moves the knob. Small dots mark the
+ / − steps of before (1x, 1.5x, 2x, 3x, …) as far as the camera goes. The scale is logarithmic (the middle of 1x-10x is
3.2x), in 0.1x steps (`LiveZoom.toPos` / `fromPos`). The app still never zooms by itself.

**6. A *Take photo* picture with no plate goes to the gallery** (the user's second request). When a photo from the
camera's Photo tab has no plate (or cannot be read), it is saved in `Pictures/Street Eye` like a phone camera photo, and
a note under the result says *No plate was found, so this photo is saved in the phone gallery (Pictures/Street Eye),
like a normal camera photo.* It is the camera's own full-size JPEG (the app reads a copy of at most 1600 px); its EXIF
orientation tag is set so the gallery shows it upright (`Rot.exifOrientation`), and the pixels stay as the camera gave
them. A photo with plates is saved as records, as before, not in the gallery. Gallery and shared pictures are not
copied. On Android 9 and older without the storage permission the result page asks for it: allowed, the photo is saved;
denied, the note says it is not in the gallery.

**7. Version 1.5** (versionCode 6). The camera page guides have new keys (`camera_live_15`, `camera_photo_15`,
`camera_video_15`), so each shows once more with the new steps (*Photo for the gallery*, *Last photo*, the zoom bar, the
car chip). The About manual's Live and *Take photo* entries describe the new buttons. English and Bangla.

Existing files changed (their 1.4 copies are in `D:\498R\StreetEyeBD\work\pre_1_5`):

| File | Why |
|---|---|
| `app/build.gradle` | version 1.5 (6); `PHONE_CAMERA_UI` (Street Eye true, Street Eye Auto false) |
| `src/streeteye/location/AndroidManifest.xml` | a comment only: the photos use the 1.4 storage permission (no new permission) |
| `CameraScreen.java` | the photo button, the last-photo picture, the zoom bar, the car chip, the full-size JPEG of a *Take photo* picture, the new guide steps and keys |
| `ResultScreen.java` | a camera photo with no plate (or not readable) goes to the gallery, with the note and, on Android 9 and older, the storage question |
| `PlateOverlay.java` | no corner marks in Street Eye |
| `LiveZoom.java` | `toPos` / `fromPos`: the zoom bar's log scale |
| `Rot.java` | `exifOrientation`: the EXIF tag of a turned camera JPEG |
| `AboutScreen.java` | the *Take photo* manual entry adds the gallery sentence (Street Eye only) |
| `res/layout/screen_camera.xml` | the car chip, the zoom bar, the photo button and its spacer (all hidden until the code shows them) |
| `res/values/strings.xml`, `res/values-bn/strings.xml` | the 1.5 texts; the Live manual text (`se_man_x1_v2`) and the place manual text (`se_man_x8`), both used only by Street Eye |
| `desktop-test/src/streeteye/StreetEyeUnitTest.java` | 6 new checks: the zoom bar's scale and the EXIF tag |

New: `ZoomBar.java` (the zoom line and knob), `GalleryShots.java` (photos into `Pictures/Street Eye`, the newest photo or
video, its small picture, opening it), `res/drawable/ic_car.xml` (the car icon, a Material Design icon, Apache 2.0).

**How it was checked (17 Dec 2026).**
- Both apps compile (`compileStreeteyeReleaseJavaWithJavac`, `compileStreeteyeautoReleaseJavaWithJavac`); PC unit tests
  **116 of 116** (6 new) and the 1.3 tests **94 of 94**. No reading code changed.
- APKs (`aapt2`, `apksigner`): version 1.5, versionCode 6, the same signing key, the same 11 permissions as 1.4.
- BlueStacks (Android 9, x86 build, the USB camera pointed at the PC screen; pictures in
  `D:\498R\StreetEyeBD\work\test_1_5`, **team only**): installed over 1.4, records kept (138). The Live guide's 12
  steps (photo button, car chip, zoom bar, last photo); no corner marks. The photo button saved a photo (*Photo saved in
  Pictures/Street Eye*, about 3 s in BlueStacks) and the round picture showed it; a tap opened it in the phone's viewer.
  The zoom bar: a drag gave 1.9x, a tap on the line 2.1x, a tap on the knob 1.0x. The car chip gives the same message as
  before (BlueStacks' camera cannot set its shutter). The Photo tab: the guide's new text; a picture with no plate gave
  *No plate found* and the gallery note, and the photo opened upright in the viewer. A 10 s video: the round picture
  opened it in the video player. The gallery's albums: *Street Eye* 4 items (videos) and *Street Eye* 2 items (photos).
  With storage switched off in Android settings: the round picture shows the gallery icon; a no-plate photo asks for
  storage; *Deny* gives *This photo is not in the gallery…*, *Allow* saves it and the round picture comes back. The
  saved-plate count did not change (plain and no-plate photos make no records).
- **Not checked:** Android 10 and newer (the MediaStore path, which most phones use) and a real phone; landscape
  (BlueStacks showed the page sideways after turning, as Android's auto-rotate is off there); *Moving cars* On on a
  camera that allows it; the Live-frame fallback of the photo button (BlueStacks gave a photo stream); the storage
  question from the photo button (Android 9 and older; only the *Take photo* one was tried); Street Eye Auto on a
  device (it compiles; `PHONE_CAMERA_UI` is false there); the R8 APK on a device.

## 16 Dec 2026 (evening): Street Eye 1.4 (Video tab and saved count)

The user's request (16 Dec, with a screenshot of the Live page and a sketch of "Live scan | Photo | Video" tabs):
*"The Total saved number will only be show under list button. also Add video recored option"*, and to rebuild the APK.
Their answers to four questions: keep the gallery button; **record while Live reads**; save the video in the **phone
gallery**; **with sound** (ask for the microphone the first time). **Street Eye only**, behind two new build switches,
`VIDEO_MODE` and `COUNT_ON_RECORDS` (true in `streeteye`, false in `streeteyeauto`). Street Eye Auto compiles a
do-nothing `VideoRec` (`src/streeteyeOffline`) and gets no video library and no new permission.

**1. The saved count under the Records button.** The gold "*N* saved" pill left the Live card; the same count (plates
saved since the camera opened: Live, the side photo and Video) is now a small gold line under the Records button at the
bottom right, in every tab. A tap on it opens Records, like the button. The Live card has more room for the plate text.

**2. The Video tab** (`VideoRec.java` in `src/streeteyeOnline`, `CameraScreen.java`):
- The camera's tabs are now *Live scan | Photo | Video*. In Video the title is *Record video*, the shutter shows a red
  dot; a tap starts recording, the shutter turns into a red square, and a red **● REC m:ss** chip counts the time in the
  top bar. Another tap stops and saves; a toast says *Video saved in Movies/Street Eye (0:19)* (or *without sound*).
- **Plates are read while it records.** The camera binds three streams: the preview, Live's frame reader (the same
  1920x1080 frames, else 1280x720) and the video (FHD, else HD, else SD, as the camera allows next to the others).
  Plates are saved exactly as in Live (the 45 s rule, the Live card, the count). A camera that cannot give the three
  streams together records only, and the tip says *This phone cannot read plates while it records: video only*.
- **Where:** `Movies/Street Eye/StreetEye_yyyyMMdd_HHmmss.mp4` in the phone gallery. Android 10 and newer: through
  MediaStore, no storage permission. Android 9 and older: written as a file, then added to the gallery by the media
  scanner; this needs the storage permission (`WRITE_EXTERNAL_STORAGE`, `maxSdkVersion 28`).
- **Sound:** the first record tap asks for the microphone (and, on Android 9 and older, storage). No microphone: the
  video is recorded without sound and a toast says so. No storage on Android 9 and older: no video, a toast says why.
  The permission dialog pauses the app, which stops the camera; the video then starts by itself once the camera is back
  (within 15 s).
- **A video is never lost:** switching to Live scan or Photo, leaving the camera (Back, Records, Home), the app going to
  the background, or the trial lock page stops and saves it first. The screen stays on while it records.
- In Video the side photo, *Moving cars* (manual shutter) and the FPS button are hidden, and the night *long exposure*
  (a slow 7-15 FPS range) is not used, so the video stays smooth; the light, the night scene mode and zoom work as in Live.
- Page guide (6 steps on its first visit) and a new About manual entry, *9. Record a video*; English and Bangla.

**3. Version 1.4** (versionCode 5), and the APKs now carry the Firebase settings of the team's live
project (from `local.properties`, set up on 16 Dec evening), so the trial check is on. While the project has no
`config/app` document (the dashboard's *Seed* not yet run), a check gets no answer, which never locks and writes
nothing.

Existing files changed (their 1.3 copies are in `D:\498R\StreetEyeBD\work\pre_1_4`):

| File | Why |
|---|---|
| `app/build.gradle` | version 1.4 (5); `VIDEO_MODE` and `COUNT_ON_RECORDS` (Street Eye true, Street Eye Auto false); `androidx.camera:camera-video` for Street Eye only |
| `src/streeteye/location/AndroidManifest.xml` | `RECORD_AUDIO`, `WRITE_EXTERNAL_STORAGE` with `maxSdkVersion 28`, microphone not required (Street Eye only) |
| `CameraScreen.java` | the Video mode (`VIDEO = 2`), `bindVideo` (three streams, else record only), the record button, the REC chip, permissions, the saved count under Records; Live's preview and frame reader are built by two small helpers that Live and Video share (the same settings as before) |
| `StreetEyeActivity.java` | `needPermissions`: ask for several permissions, then go on with the answers |
| `AboutScreen.java` | the manual entry *9. Record a video* (Street Eye only) |
| `res/layout/screen_camera.xml` | the Video tab, the REC chip, the count under the Records button (all hidden until the code shows them) |
| `res/values/strings.xml`, `res/values-bn/strings.xml` | the 1.4 texts in English and Bangla |

New: `src/streeteyeOnline/.../VideoRec.java` (the recorder), `src/streeteyeOffline/.../VideoRec.java` (Street Eye
Auto's do-nothing copy), `res/drawable/ic_rec.xml`, `ic_stop.xml`, `rec_chip.xml`.

**How it was checked (16 Dec 2026, evening).**
- Both apps compile (`compileStreeteyeReleaseJavaWithJavac`, `compileStreeteyeautoReleaseJavaWithJavac`); PC unit tests
  **110 of 110** and the 1.3 tests **94 of 94**. No reading code changed.
- APKs (`aapt2`, `apksigner`): version 1.4, versionCode 5, the same signing key as 1.3; the two new permissions above; the
  live project's Firebase id in the build.
- BlueStacks (Android 9, x86 build, the USB camera pointed at a plate picture on the PC screen; pictures in
  `D:\498R\StreetEyeBD\work\test_1_4`, **team only**): installed over 1.3, records kept; *0 saved* under the
  Records button, no pill in the card, the gallery button kept; the Video tab and its 6-step guide; a 19 s video with
  sound while plates were read and saved (*3 saved*, about 10 frames read a second during the recording); the video
  in the gallery's *Street Eye* album; switching to Live while recording saved the second video; with the microphone
  and storage switched off in Android settings: both questions (*1 of 2*, *2 of 2*), microphone denied and storage
  allowed → *recording without sound*, and the video started by itself after the dialog; Back while recording saved
  the third video (album: 3 items). The 1.4 build signed in anonymously to the real Firebase project (Authentication
  shows one anonymous user), which proves the settings in the APK.
- **Not checked:** a real phone (BlueStacks granted every permission at install, so the questions were tested by
  switching them off); the record-only fallback (BlueStacks gave all three streams); Android 10 and newer (MediaStore
  path); Street Eye Auto on a device (it compiles; its screens do not use the new code); the R8 APK on a device.

## 16 Dec 2026 (afternoon): Street Eye 1.3 (online trial control)

The team's request (16 Dec): a trial switch that the development team controls online from a simple web dashboard, on
the Firebase free plan (Spark: Authentication + Firestore), and one Live record per plate per 45 s. **Street Eye
only.** The rule the app keeps:

> **Only device status goes online (ANDROID_ID, model, app version, times). Plates, photos and GPS stay on the phone.**

The server side (the Firestore security rules, the dashboard for Vercel, their tests and the setup steps) is in its own
repository, **Street_Eye_Trial_Control** (`D:\Github\Street_Eye_Trial_Control`). This section is the app side.

**What did not change.** No model file; no reading step, threshold, grade or Verified check; no screen (one exception, the Records list fix in
the table below); no CSV or
`results.html` column; nothing in V1-V5 or Street Eye Auto. The engine read the same 87 pictures (every 11th val photo
and the 5 USB camera test plates, by day, at night and as a Live frame) before and after the changes
(`desktop-test/detect_before_1_3.txt`, `detect_after_1_3.txt`, made by `src/streeteye/DetectBaseline.java`): **the two
files are identical**, byte for byte (527 lines), and a third run on the final code matched too.

Existing files changed, each with the smallest hook (their 1.2 copies are in `D:\498R\StreetEyeBD\work\pre_1_3`):

| File | Why |
|---|---|
| `app/build.gradle` | version 1.3; the `streeteyeOnline` / `streeteyeOffline` source sets; Firebase, Security Crypto and Guava for Street Eye only; the `r8` and `emutest` build types (Street Eye only); the three Firebase settings read from `local.properties` |
| `StreetEyeApp.java` | one call: start the trial check (`Online.start`) |
| `StreetEyeActivity.java` | four one-line hooks: `Online.attach` (the lock page appears when a check locks the app), `Online.afterStart` (the lock page instead of Home at start), and `Online.blocked` before a page that reads plates opens and before the gallery picker |
| `LiveBest.java`, `CameraScreen.java` | the 45 s rule: the window, the normalized key and the confidence step (two `offer` calls get the confidence) |
| `PlateStore.java` | database version 5: `SyncColumns` calls on create, upgrade and insert, and when a better Live reading replaces a record (it keeps its uuid) |
| `src/streeteye/location/AndroidManifest.xml` | removes Firebase Authentication's two exported sign-in redirect activities (not needed for anonymous sign-in) |
| `RecordsScreen.java` | added later on 16 Dec (the team's choice), Street Eye only: the Records list asks for a new layout each time the page is shown, so a tap on a row opens the record at once. Before, after Records → Home → Records (or About → Records) a tap did nothing until the list was scrolled. The bug is older than 1.3 (Street Eye Auto's 10 Dec build has it too); the line runs only when `BuildConfig.FLAVOR` is `streeteye`, so Street Eye Auto keeps its behaviour |
| `res/values/strings.xml`, `res/values-bn/strings.xml` | the Live camera texts (the rule line, the page guide, the Home guide and the About manual) say 45 s instead of 20 s, and the Live card's *"…, sharper picture"* now says *"…, better reading"*, because a reading can now win on confidence, not only on sharpness. These texts show in Street Eye only |

**1. The trial check** (`src/streeteyeOnline/`: `Online`, `TrialFlow`, `TrialRules`, `TrialState`, `TrialStore`,
`TrialPacer`, `FirestoreServer`, `LockScreen`).
- No login screen and no key. The app signs in to Firebase **anonymously**; that user id is the phone's document id
  (`devices/{uid}`). Firebase is set up in code with `FirebaseOptions` (no `google-services.json`), as its own named app.
- **When:** at start, every 60 minutes while the app is open, when the network comes back (not sooner than 30 s after
  the last check) and on *Check again*. The app works fully offline, with no limit: only a check that the server
  answers can change anything.
- **One check:** read the admin's settings (`config/app`), then this phone's document. A known phone reports in
  (`last_seen` = the server's time, with its model and app version). A new phone reads the counter (`stats/devices`);
  if there is room it registers itself in one batch (its document with ANDROID_ID, model, app version, `first_seen` and
  `last_seen`, and the counter + 1). Then it reads its document back: `last_seen` is **the server's time of this check**.
- **Lock only on a server answer**, in this order: this phone is blocked > the trial is switched off (`is_active`
  false) > the end date has passed (`lifetime` false and `expires_at` before the server's time; **the phone clock is
  never used**) > all device places are taken (a new phone, `unlimited_devices` false, counter >= `max_devices`).
  **Any error = no answer**: no network, a timeout (20 s per step), the free-plan quota, a refused write, a missing or
  wrong document, Firebase not set up. The app then keeps its last state, so an error never locks.
- **When locked,** Home, Live camera, Take photo, From gallery, a shared picture or video, and a photo's result show the
  lock page instead: *"Trial period has ended. Please contact the development team to renew."*, the reason (blocked /
  switched off / ended on … (server time) / all device places taken), the last check time, *Open records* and *Check
  again*. Records, a record page (place, note) and About still open, and **old records can still be exported**. A
  photo that is already being read when the lock arrives is finished and saved.
- The lock state is kept in `EncryptedSharedPreferences`, so it stays after a restart, a reboot or with no network.
  When the admin turns the phone or the trial back on, the next answered check unlocks it (*"Trial renewed. Plate
  reading is on again."*) and opens Home.
- Texts in English and Bangla (`src/streeteyeOnline/res/values*/strings_online.xml`, `layout/screen_lock.xml`).

**2. Street Eye only.** The Firebase code is in its own source set, `src/streeteyeOnline/`, built only into Street Eye.
Street Eye Auto compiles a do-nothing `Online` from `src/streeteyeOffline/` and gets no Firebase library and no new
permission (still camera and vibrate only); the V1-V5 apps never compile any of this code. `INTERNET` was already in
Street Eye 1.2, for the map.

**3. One Live record per plate per 45 s** (was 20 s; `LiveBest`, `PlateKey`). The window is per **normalized plate
number**: Bangla digits as English digits, no spaces or dashes, for the key only (the record keeps its Bangla text).
The better reading is chosen by grade (Verified blurry < Verified 1 < 2 < 3), then reader confidence (at least 0.02
surer wins, at least 0.02 less sure loses), then sharpness (at least 15 % sharper): the 1.1 order with the confidence
step added.

**4. Database version 5** (the request said "v4", but 1.2 already made it version 4). `ALTER TABLE` only
(`SyncColumns`): `uuid` (a random id, unique), `captured_at` (= the record's time), `device_id` (ANDROID_ID) and
`sync_status` (`PENDING`), filled in for old records. The 1.2 place columns `lat` and `lon` are used as they are (the
request said `lat`, `lng`). Nothing is uploaded: there is no upload feature yet. Old records, the CSV and the export
page are unchanged. Street Eye Auto stays at version 4.

**5. Two new build types, Street Eye only.**
- `r8`: the release build shrunk and obfuscated by R8, with keep rules for ONNX Runtime's JNI classes
  (`proguard-streeteye.pro`): 171.6 MB instead of 176.6 MB. Tested in BlueStacks: the models load, Live reads and
  saves, a gallery photo is read and saved, and export works. `StreetEye.apk` stays the plain release build.
- `emutest`: the `r8` build pointed at the Firebase emulators on the PC (`10.0.2.2`, a check every 2 minutes), for
  tests only and never shipped.

**Firebase settings.** Three lines in `android/local.properties` (git-ignored), from the Firebase console (*Project
settings → Your apps →* the Android app `bd.nsu.streeteye`, or its `google-services.json`):
`FIREBASE_API_KEY=…` (`current_key`), `FIREBASE_APP_ID=…` (`mobilesdk_app_id`) and `FIREBASE_PROJECT_ID=…`
(`project_id`). Then rebuild (below). **Without them the trial check is off and the app never locks.** The
`StreetEye.apk` of 16 Dec is built that way, because the team's Firebase project does not exist yet. How to set up the
project, the rules and the dashboard: the README of Street_Eye_Trial_Control.

**Limits** (by design or not solved):
- A phone that never goes online is never checked. A phone clock so wrong that secure connections fail counts as no
  network too.
- Clearing the app's data or reinstalling gives a new anonymous user id: the same phone (same ANDROID_ID) shows twice
  in the dashboard and takes a second place. *Remove* the old row to free its place.
- *Remove* deletes a phone's row and frees its place; the phone registers again at its next check if there is room.
  To keep a phone out, use *Block*.
- Phones can read the device counter (they need it for the limit), not the device list.
- A rooted phone can change the app or its saved state: this is a trial switch, not copy protection.

**How it was checked (16 Dec 2026).**
- PC unit tests: the 1.2 tests **110 of 110** (`unit_streeteye.txt`) and the new 1.3 tests **94 of 94**
  (`unit_streeteye_1_3.txt`: the plate key, the 45 s window and the confidence step, the lock rules, one check against
  a fake server with an error at every step, the kept state, the timing of checks). Database version 5 on SQLite with
  the app's own SQL: **26 of 26** (`db_v5_streeteye_1_3.txt`: 250 old records and every value kept, the new columns
  filled, version 1 → 5).
- Detection before and after: identical (above).
- Server side (Street_Eye_Trial_Control): 158 of 158 tests, 47 of them for the security rules on the Firebase emulator.
- APKs (`aapt2`, `apksigner`): version 1.3, versionCode 4, the same signing key, the model files the same as in 1.2;
  Street Eye Auto still camera and vibrate only, with no Firebase class.
- **BlueStacks** (Android 9, the x86_64 `emutest` build, the Firebase emulators on the PC), installed over 1.2 with its
  129 records:
  - the records were kept (database 4 → 5) and the models loaded under R8;
  - the phone registered by itself (ANDROID_ID, model, app version) and showed in the dashboard;
  - **Block** → locked at the next check ("This phone was blocked by the development team."). Live camera and From
    gallery showed the lock page; Records and a record opened; **Export** made the zip (129 plates and their pictures)
    while locked; *Check again* said "Still locked."; **Unblock** → *Check again* unlocked it;
  - **Switch off** → locked at start. The Home tab also showed the lock page (fixed during this test: before, the Home
    tab brought the reading buttons back). **On** → unlocked;
  - **Expire now** while the phone had no network → locked 4 s after the network came back ("The trial ended on
    16 Dec 2026, 2:01 PM (server time)."); **+1 month** → unlocked;
  - the phone clock a year ahead (16 Dec 2027) with the trial running → stayed unlocked and reported in; the phone clock
    a day behind (15 Dec 2026) after *Expire now* → locked. The end date is judged by the server's time;
  - **device limit:** the phone removed and 2 places taken by test phones → "All device places are taken (2 of 2).";
    3 places → *Check again* registered it again and unlocked it;
  - the lock **stayed** with the server stopped and after the app was restarted; *Check again* said "No answer from the
    server…"; an empty server (no settings) did not unlock it; after *Seed*, *Check again* unlocked it;
  - **server stopped, app unlocked:** it stayed unlocked after a restart and a timer check, and Live camera (USB camera)
    and a gallery photo were read and saved;
  - the final `StreetEye.apk` code (x86_64 copy, no Firebase settings) started over the test build with all 131 records;
  - **Records list fix** (the final x86_64 build): Records → Home → Records, About → Records, Back from a record, two
    more Home ↔ Records rounds, and a fresh start with the list scrolled down: every tap opened the right record at
    once, and the list kept its scroll position (`D:\498R\StreetEyeBD\work\test_1_3\13_records_tap_after_home_fixed.png`).
- **Not checked:** a real phone; a real Firebase project (not created yet: everything ran on the Firebase emulators);
  the Bangla lock texts on screen (built, not looked at); Take photo under R8 (Live, a gallery photo and export were).

## 16 Dec 2026: Street Eye 1.2 (place and note)

The user's request: *"when User take license plate image is also save there current location along side date and
time. Also user can add note/ comment related that image when he check image"*, with a Google Maps API key.
**Street Eye only**: everything sits behind `BuildConfig.LOCATION_NOTES` (true in `streeteye`, false in
`streeteyeauto`). Only Street Eye's manifest gets the location and internet permissions and the Maps key
(`src/streeteye/location/AndroidManifest.xml`, set for `streeteyeDebug` / `streeteyeRelease` in `build.gradle`).

**1. The place of each camera plate** (`Where.java`).
- The camera page (Live and Take photo) asks for location **once**, after the camera opens. If the user says no,
  plates are still saved, with no place. A chip at the top shows the state: *Off*, *…* (waiting), *±N m* or *On*.
  Tapping it asks again, opens the app's Android settings, or opens the location settings.
- The phone's GPS and network places are read every 2 s while the camera page is open, and the better one is kept
  (newer by more than 10 s wins; otherwise the more accurate one). Listening stops when the user leaves the page.
- When a plate is saved (Live, side photo, Take photo), the newest place is saved with it: latitude, longitude,
  accuracy (m) and the time of the fix. A place older than **2 minutes** is not saved. In Live, when a better reading
  replaces a record (1.1 rule), the place is updated too, and the note is kept.
- Plates from the **gallery, a video or Share get no place**: the phone's place now is not where that picture was taken.
- A street address is looked up in English with Android's Geocoder, on its own thread, and stored once.

**2. The record page.**
- **Location** card: the address, the coordinates, *about N m*, and *fix at …* when the fix is more than
  10 s older than the plate. It shows a small Google map with a pin (lite mode). Tap the map or *Open in Google Maps*
  to open the Maps app, or the browser if Maps is not installed. *Copy location* copies the address, the coordinates
  and a Maps link. If the map has not drawn after 10 s, the card says *The map did not load…*; the place is still saved.
- **Note** card: *Add note* / *Edit note* opens a box (up to 1,000 characters) with *Save*, *Cancel* and *Delete note*.
  The note's time is shown. Notes are kept in the same database.
- **Records** and the Home *Recent plates* list show a second line with a pin (address or coordinates) and a note
  icon (the start of the note). The search box now finds a plate, a **note or a place**.

**3. Export and share.**
- `plates.csv` gets 8 new columns at the end: *Latitude, Longitude, Location accuracy (m), Location time, Location
  address, Google Maps link, Note, Note time*. The header changed, so the CSV is rewritten once.
- `results.html` gets *Location* (address, link to Google Maps, accuracy) and *Note* columns, HTML-escaped.
- The image card gets a LOCATION part (address and coordinates), and the share text gets the Maps link. The note is
  **not** on the card or in the share text, because it may be private.
- Texts in English and Bangla; the About manual has a new item and the page guides have new steps.

**4. The Google Maps key.** The key is **not in the code or in git**. `build.gradle` reads `MAPS_API_KEY=…` from
`android/local.properties` (git-ignored) into the manifest. Without that line the app builds with no map
(`HAS_MAPS_KEY=false`). Everything else works the same. Checked from the PC on 16 Dec: the key is valid, but Google said
*"You must enable Billing on the Google Cloud Project"* (Geocoding web API), and the Static Maps API was not turned on.
So the map **did not draw in BlueStacks**: the card showed the grid and the *did not load* message. **To make the map
work:** in Google Cloud Console, turn on billing for the key's project, enable **Maps SDK for Android**, and restrict
the key to Android apps (package `bd.nsu.streeteye`, debug key SHA-1
`7A:9D:31:09:24:10:BD:E8:BA:A7:59:8D:D2:30:F4:35:C1:BD:6D:54`) and to that one API (see [SECURITY.md](SECURITY.md),
check 11). The place, address, *Open in Google Maps* and the note do not need the key.

**How it was checked (16 Dec 2026).**
- `compileStreeteyeReleaseJavaWithJavac compileStreeteyeautoReleaseJavaWithJavac`: both compile. Merged manifests:
  Street Eye has location + internet + the key; Street Eye Auto still has camera and vibrate only.
- Unit tests on the PC: **110 of 110 passed** (`desktop-test/unit_streeteye.txt`). The 21 new tests cover the place
  rule, the coordinates and Maps link in a Bangla locale, the 25 CSV columns, quoting, the formula guard on a note, and
  HTML escaping of the note and address on the export page.
- BlueStacks (Android 9, the x86_64 build of the same code), installed over 1.1:
  - The 118 old records were still there after the update (database 3 → 4).
  - The camera chip showed *±1 m*. Live read a plate shown to the PC's USB camera and saved it. The record had a
    street address, coordinates and *about 1 m*.
  - *Open in Google Maps* opened the place (in the browser; BlueStacks has no Maps app).
  - A note was added, edited and deleted, and its time shown. Records showed the place and note line; the search
    found the record by a word of the note and by part of the address.
  - The map stayed empty and the *did not load* message came up, as expected without billing.
  - The place came from BlueStacks's own location, not a real GPS.
- **Not checked:**
  - a real phone (GPS outdoors, Android 10+ "only this time" / approximate location);
  - the Android permission dialog itself (in BlueStacks location was already allowed);
  - a map that draws (needs billing);
  - *Take photo* with a place: in BlueStacks the still picture from the USB camera was a different, glare-filled
    frame and no plate was found, so no record was made (Live was not affected);
  - the Bangla texts on screen (built, not looked at).

## 11 Dec 2026: Street Eye 1.1 (one record per plate per 20 s, Moving cars, full-size Live frames, new logo)

The user's request: *"when live camara take number plate if the number plate same of 20s then most verified (verified
blurry < verified 1 < verified 2 < verified 3) will be selected"*, a faster shutter for moving cars, reading the plate
from the full-size frame, and a new logo from their sample. **Street Eye only**: all three Live changes sit behind
`BuildConfig.LIVE_V2` (true in `streeteye`, false in `streeteyeauto`), so Street Eye Auto runs the 10 Dec rules.

**1. One record per plate per 20 s, the best reading kept** (`LiveBest.java`, `PlateStore.replace`).
- The same plate number (the same normalised text; a reading one character off counts as another plate, as before)
  gets **one record** in the 20 s from its first reading.
- The record keeps the best reading so far: **Verified blurry < Verified 1 < Verified 2 < Verified 3**. Verified *n* is
  the *n*-th Verified reading of that number (both V5 readers agree) in a sharp frame; a Verified reading in a blurry
  frame is Verified blurry. A Likely / Check manually reading (3 sharp frames agree) is below all of them.
- A better reading **replaces** the record's text, plate picture and frame picture in the same row (no second record).
  The old pictures are deleted, and the CSV and the export hold only the final reading. A record the user has edited is
  not replaced. On the same grade, a frame at least 15 % sharper wins (so the picture does not change every frame).
- The Live card shows the change, e.g. *Verified 1 → Verified 3*, or *Verified 3, sharper picture*; the saved count
  goes up only for new records, and the phone vibrates only for them.
- After 20 s the next reading of the number starts a new record. A plate that stays in view gets one record per 20 s.

**2. Moving cars: a short shutter** (`Shutter.java`, Camera2 interop in `CameraScreen`).
- A **Moving cars: On / Off** switch sits under the side Photo button in Live (On at first, kept in the settings).
- On a camera that lets apps set the shutter (Camera2 `MANUAL_SENSOR`), Live reads the auto exposure's own choice
  (exposure time x ISO) and asks for **1/500 s** with the ISO raised to keep the same brightness, inside the camera's
  real ranges (`SENSOR_INFO_EXPOSURE_TIME_RANGE`, `SENSOR_INFO_SENSITIVITY_RANGE`). In dim light, at the highest ISO,
  the shutter is eased back, at most to **1/125 s**. While it is set by hand, the frame's mean grey is kept where it was
  (one step every 0.4 s, at most x0.7 .. x1.4).
- It is **not used** in the dark (frame grey < 60, the V4 rule), with the light on, with the phone's night mode, or
  when even 1/125 s at the highest ISO is too dark: then the phone's auto exposure and the V4/V5 night rules work as
  before. The line under the tip shows the shutter in use, e.g. *1/500 s · ISO 833*.
- A camera without manual exposure (BlueStacks' camera, some phones) keeps the auto exposure; the switch shows
  *Off*, and a tap says *This camera does not let apps set the shutter, so the phone sets it*.

**3. Full-size Live frames.** Live asks the camera for 1920x1080 frames instead of 1280x720 (phones with Android's
low-RAM flag or under 192 MB per app keep 1280x720). The detector letterboxes every frame to its own small input size
so it finds the plate on a small copy, and the plate is then cut from the full-size frame for the readers: 1.5x the
plate's width and height in pixels (2.25x the pixels). The boxes are mapped with the frame's own size, in portrait and landscape. The blurry rule
needs no change: the sharpness of a plate is measured on its crop scaled to 64 px high. Saved frame pictures are
1920x1080 JPEGs (larger files). Photos, gallery and video are unchanged.

**4. New logo** (from the user's sample: green corner brackets, a white plate "ঢাকা মেট্রো-গ / ১১-২৩৪৫" with a red scan
line, "Street" white and "Eye" green, "BANGLA LICENCE PLATE DETECTION"). The sample picture was not on disk, so it was
redrawn in HTML (`D:\498R\StreetEyeBD\work\logo_v3\logo.html`, rendered with Chrome because the Python picture
library cannot shape Bangla) and turned into the Android pictures by `work\logo_v3\make_res_v3.py`
(`res_logo/`: launcher icon, adaptive icon on #0E1A16, splash and Home pictures). Street Eye Auto keeps its 10 Dec
logo and AUTO icon (`res_auto/`).

**Tests (11 Dec 2026).** Unit tests 89 of 89 (`desktop-test/unit_streeteye.txt`; 18 new for LiveBest and Shutter).

*PC test with moving plates* (`desktop-test/src/streeteye/MovingBench.java`, `desktop-test/moving_bench.txt`). Only
**val** pictures: 120 daylight val plate crops with their typed texts, pasted into 69 val photos with no plate, at
1920x1080 (never T1-T3 or other test pictures). Motion blur = car speed in the picture x shutter time; sensor noise
grows as the shutter gets shorter (a higher ISO), sigma 2.0 grey at 1/60 s to 5.8 at 1/500 s, with no phone noise
reduction (a worst case). Each frame read at 1920x1080 and at 1280x720 (the old Live size).

| One frame, read right (all sizes 110/160/230 px and speeds 600/1200/2400 px/s) | 1280x720 | 1920x1080 |
|---|---|---|
| 1/60 s (blur 20 px at 1200 px/s) | 7.0 % | 7.1 % |
| 1/125 s | 23.6 % | 23.8 % |
| 1/250 s | 41.4 % | 43.2 % |
| 1/500 s (blur 2.4 px) | 54.8 % | 55.7 % |

- The short shutter is the big gain on moving plates (7 % -> 55 %), even with the extra noise.
- The full-size frame adds little: +2 to +3 points on small (110 px) plates, nothing on big ones. On the PC a frame
  took 38 ms against 36 ms (the camera copy on a phone is not in this time).

| A passing car (80 val plates, 14 frames 150 ms apart, 853 px/s, plate 100 -> 230 px) | cars read right in a frame | records per car, old rule -> new rule | cars with a right record | wrong-text records, old -> new |
|---|---|---|---|---|
| old Live (720p, 1/60 s) | 22 of 80 | 0.64 -> 0.34 | 18 -> 18 | 13 -> 9 |
| new Live (1080p, Moving cars 1/500 s) | 72 of 80 | 2.96 -> 1.05 | 72 -> 72 | 31 -> 12 |
| 720p, 1/500 s | 71 of 80 | 3.00 -> 1.08 | 71 -> 71 | 35 -> 15 |

- The 20 s rule keeps every car that had a right record and cuts the records per car about 3x (and the wrong-text
  records about 2.5x). Each car's record was replaced ~3 times on average while it passed (new pictures each time).

*Still plates* (the same 120 val plates, not moving; `desktop-test/moving_bench_still.txt`): read right at 1/60 s
59.2 % (1080p) / 56.9 % (720p), at 1/500 s with its higher-ISO noise 57.8 % / 57.8 % (360 frames each). The short
shutter costs still plates at most ~1.4 points here, within the noise of this test, so **Moving cars is On at first**
(and is not used in the dark anyway).

*BlueStacks with the PC's USB camera* (x86_64 test build, Android 9; `D:\498R\StreetEyeBD\work\camera_test_2026-12-09.md`):
- the new icon on the BlueStacks home screen and the new logo on Home;
- Live in landscape at 33-45 ms a frame (9.5-11.5 frames read a second);
- Moving cars: the BlueStacks camera has no manual exposure, so the switch shows Off and gives the message above;
- plate 44 held still for 25 s: **one record** for the right text (Verified 1 -> 2 -> 3 within about a second, then
  one sharper picture); a Check manually misreading (one digit off) got its own record, as under the old rule;
- plate 77 sliding back and forth (about 300 px/s on the monitor) for 25 s: read right; one record upgraded to
  Verified 3, then a second record when the 20 s ended (old rule: 3 records).

**Not checked:** a real phone. So the short shutter itself (a camera with manual exposure), its brightness and grain in
real light, and the speed and memory of 1920x1080 frames on a low-end phone are untested. BlueStacks captured the USB camera
at 1280x720 (its log), so the full-size frames could not really be seen there.

## 10 Dec 2026 (16:15): Street Eye Auto (auto photo)

In your street videos a moving car was not verified in Live, but a photo of it was read. You asked for Live to take
a full photo by itself when it sees a plate it cannot verify, **as another app**: **Street Eye Auto**. It is the same
code as Street Eye (`src/streeteye`, flavour `streeteyeauto` in `app/build.gradle`, `BuildConfig.AUTO_PHOTO = true`;
Street Eye has `false`), with:
- its own **name** *Street Eye Auto* (Home, About, the image card, the mail subject), **icon** (the logo with a gold
  AUTO badge, `mipmap/ic_launcher_auto*`), package `bd.nsu.streeteye.auto` (own records, settings and private
  folder), and phone folders `Download/StreetEyeAuto` and `Pictures/StreetEyeAuto` (export and image card names
  start with `StreetEyeAuto_`), so the two apps never mix;
- **auto photo** in Live (`AutoPhoto.java`): when a frame has a plate box (detector score 0.5 or more) whose reading
  is not Verified and whose number has no Verified check saved yet, the app takes a full photo with the camera (the
  same photo as the *Photo* button) and reads it like *Take photo* (full V5 engine). At most one every 3 s after the
  last one ended, and never while a photo is being taken or read. Each **valid** plate read in it is saved with the
  photo, source **Auto photo** (Records, the record page, the image card, `plates.csv`, `results.html`), unless the
  same number was saved in the last 10 s or already has a Verified check. A photo with nothing new saves nothing;
- an **Auto: On / Off** switch under the Photo button (Live only, kept for next time, On at first), and texts in the
  Live guide and the user manual (About), in English and Bangla.

Checked: unit tests 71 of 71 (7 new for the auto photo rules). Both apps built; Street Eye still has no auto photo
switch. Street Eye Auto in BlueStacks with the USB camera (the camera looked at the monitor from further away this
time, so plates were small and blurry): 5 plates, all saved. 3 by Live as before (check 1-3; 44 read ১১-৪৮৩৫, the
blurry misreading), and 2 by **auto photo** while Live showed only a red *blurry* box: 97 read **right**
(ঢাকা মেট্রো-চ ১৯-৩৪৮০; Live read it wrong), 72 read ১২-৮৯৭৯ (right is ২২-৮৯৭৯). Records showed *Auto photo* for
both, and the record page the whole photo. With the switch Off, 72 and 97 were saved by Live only. Not tried on a
phone: a real phone's photo is sharper than BlueStacks' USB camera photo, but each auto photo also pauses Live
while it is read (about 0.5-2 s on a phone).

## 10 Dec 2026 (16:00): zoom by hand, Live FPS

You sent a second street video (12:32-12:33, 62 s). In it the V4 **auto zoom** went to 2x and then 4x on a far
plate ("The plate is far away: zooming in"); at 4x the passing car left the picture and the view showed only the
ground, and frames took 0.6-1.8 s. You asked to remove the auto zoom, to add zoom in / out, and to let the user set
the FPS (10, 15, 30, 45, 60, and more based on the phone). Now:
- **no auto zoom.** Zoom is by hand: **+** and **−** on the left of the camera page (Live and Photo; steps 1x, 1.5x,
  2x, 3x, 4x, 6x, 8x, 10x, within what the camera offers), two fingers (pinch), and a tap on the number goes back to
  1x (`LiveZoom.java`). The far-plate tip now says *tap + to zoom in, or move closer*;
- **FPS button** at the top of Live: *Auto* (the phone decides, as before), or **10, 15, 30, 45, 60** plus every
  other top rate the phone's camera lists (for example 24 or 120) (`LiveFps.java`). The camera is asked for the rate
  it offers nearest the choice; where it cannot run a rate, the list says so, e.g. *60 FPS ... (this camera: 30 FPS)*.
  Live also reads **at most** that many frames a second. The choice is kept for next time. While a fixed FPS is set,
  the night long-exposure range is not used (the night scene mode still is, where the phone has it);
- the line under the tip now shows the frames read a second, e.g. *114 ms per frame · 6.0 read a second*, so the
  camera FPS and the reading speed can be told apart.

**Does a low or a high FPS help a moving car?** The phone reads only as many frames as it can: in your videos a
frame took 0.2-1.8 s, so Live read about 0.5-5 frames a second whatever the camera FPS. A lower FPS does not make a
frame read better; it lets the camera expose each picture longer, so a moving car blurs **more** (brighter at night).
A fixed 30 or higher keeps each exposure at 1/30 s or shorter, so a moving car blurs less; in bright daylight the
exposure is already short, so the gain there is small. **Why the photo reads better:** a photo is a 2048x1536
picture (about 2x the plate pixels of a 1280x720 Live frame, more in portrait), made by the phone's photo pipeline,
and read with the full V5 engine (retry detector, all 5 readers); Live trades that for speed. Not measured on your
phone; BlueStacks' camera only offers 30 FPS.

Checked (BlueStacks, USB camera): unit tests 64 of 64; + / − (2.0x, back to 1.0x; − greyed at 1x); FPS list
*Auto, 10, 15, 30, 45 (this camera: 30), 60 (this camera: 30)*. 30 FPS: 5 of 5 plates saved right, first save
0.42-2.91 s, 6-14 frames read a second. 10 FPS: 3.7-7.6 read a second (the limit works), 4 of 5 right; plate 97 was
saved as the blurry misreading ঢাকা মেট্রো-চ ১১-৩৪৮০ (seen before, at 11:58). Pinch was not tried (no touch screen).

## 10 Dec 2026 (11:xx): every Verified detection saved (check 1, 2, 3)

You sent a phone video of Live on the street (11:15-11:16). Several plates showed a green Verified label such as
ঢাকা মেট্রো-ঘ ১৫-৫৭৮১ · blurry 1/2, but the card stayed at **0 saved**. The phone took 210-1,390 ms a frame, so a
passing plate was read as Verified in one frame only, and the rule waited for a second one. You asked for every
detection to be saved, with its kind (blurry, Verified 1, 2, 3), with all the pictures. Now:
- every Verified reading in Live is saved at once with its own frame and plate picture, sharp or blurry, as check 1, 2
  and 3 of that plate number (`LiveChecks.java`, unit-tested); after 3 checks the number waits until it has not been
  read as Verified for 10 s;
- blurry records are kept: a sharp reading no longer deletes them;
- Likely and Check-manually readings keep the 3-frame rule (your choice earlier today);
- the check number is stored in the database (version 3, column `checks`), shown on the Live card, in Records, on the
  record page (*Verified check: check 2 of 3*), on the image card, in `plates.csv` (new last column *Verified check*,
  e.g. `2 of 3`) and on the export page `results.html` (a label such as *Verified · check 2 of 3 · blurry*).

Checked: unit tests 52 of 52; the database upgrade in BlueStacks (all 77 older records still there). USB camera in
BlueStacks (11:58, the camera working again): the 5 plates on the monitor were all saved with the right number, the
first save after 0.39-4.78 s, and Records grew from 77 to 92 (for example ঢাকা মেট্রো-গ ২২-৮৯৭৯ as check 1, 2 and 3;
ঢাকা মেট্রো-চ ১৯-৩৪৮০ as checks 1-3, blurry). Because every Verified reading is now kept, a misreading in a blurry
frame is kept too: ঢাকা মেট্রো-চ **১১**-৩৪৮০ was saved as check 1 and 2 next to the right ১৯-৩৪৮০. The record page shows
*Verified check* and *Picture: Blurry*.

## 10 Dec 2026 (later): 2 Verified checks, side photo in Live

*Changed again at 11:xx (above): Verified readings are now saved at once as checks 1-3.*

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

**New logo (10 Dec 2026; Street Eye got the 11 Dec logo above, Street Eye Auto keeps this one):** the app icon, splash, Home header, welcome pages, About and the image card use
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
  The user ran Live on a real phone on 10 Dec (two street videos); the zoom buttons, the FPS choice, the light and
  tap focus have not been checked on a phone by us.
- **The ARM build.** Only the x86_64 test build ran. The ARM APK was checked with `aapt2` and `apksigner` only.
- **Android 10 and newer.** This means the `Download` and `Pictures` copies and the Android 12 splash screen.
- **The CSV inside the zip.** The zip could not be copied out of the emulator, so only its counts and the code were
  checked.
- **Other app flows:** sharing into another app, sharing a picture into Street Eye, *Edit number* and *Delete*.

## Rebuild

For the map in Street Eye 1.2, put the Google Maps key in `android/local.properties` (this file is git-ignored; never
commit the key): `MAPS_API_KEY=AIza...`. Without it the app builds and works, with no map on the record page. For the
1.3 trial check, add `FIREBASE_API_KEY=…`, `FIREBASE_APP_ID=…` and `FIREBASE_PROJECT_ID=…` to the same file (see
[Street Eye 1.3](#16-dec-2026-afternoon-street-eye-13-online-trial-control)). Without them the trial check is off.

```bat
set JAVA_HOME=D:\498R\_android\jdk17
set GRADLE_USER_HOME=D:\498R\_android\gradle-home
cd D:\498R\BanglaLPR_System\android
D:\498R\_android\gradle-8.7\bin\gradle.bat assembleStreeteyeRelease assembleStreeteyeautoRelease
rem (11 and 16 Dec: only assembleStreeteyeRelease was copied out; StreetEyeAuto.apk is the 10 Dec build)
rem emulator (x86_64) test copies:
D:\498R\_android\gradle-8.7\bin\gradle.bat assembleStreeteyeRelease assembleStreeteyeautoRelease -PstreeteyeX86
rem 1.3 (16 Dec), Street Eye only: the R8 build, and the emulator test build for the Firebase emulators on the PC
D:\498R\_android\gradle-8.7\bin\gradle.bat assembleStreeteyeR8
D:\498R\_android\gradle-8.7\bin\gradle.bat assembleStreeteyeEmutest -PstreeteyeX86 -PemuHost=10.0.2.2 -PemuEveryMin=2
```

The R8 APK lands in `app/build/outputs/apk/streeteye/r8/`, the test build in `.../emutest/`. On 16 Dec Google's Maven
server could not be reached from the team PC, so the builds added `-I D:\498R\_android\google-cdn-init.gradle`
(Google's own download mirror for Google's libraries) and, once everything was downloaded, `--offline`.

Degraded pictures and unit tests on the PC (from `desktop-test`, in PowerShell; Git Bash breaks the `;` class path):

```bat
javac -encoding UTF-8 -cp D:/498R/_android/dl/onnxruntime-1.20.0.jar -d out/db ../app/src/main/java/bd/nsu/banglalpr/core/*.java src/DegradeBench.java
java -Xmx6g -cp "out/db;D:/498R/_android/dl/onnxruntime-1.20.0.jar" DegradeBench ../onnx D:/498R/dataset/detection/images/val 150
javac -encoding UTF-8 -nowarn -cp "D:/498R/_android/sdk/platforms/android-34/android.jar;D:/498R/_android/dl/onnxruntime-1.20.0.jar" -sourcepath "../app/src/main/java;../app/src/streeteye/java;../app/build/generated/source/buildConfig/streeteye/release" -d out/ut ../app/src/streeteye/java/bd/nsu/banglalpr/streeteye/Rot.java src/streeteye/StreetEyeUnitTest.java
java -cp "out/ut;D:/498R/_android/sdk/platforms/android-34/android.jar" bd.nsu.banglalpr.streeteye.StreetEyeUnitTest
```

Since 1.2 (16 Dec), `PlateStore` reads `BuildConfig.LOCATION_NOTES`, so build any `streeteye` task once first: the
unit test compiles against Street Eye's generated `BuildConfig` (the third `-sourcepath` folder).

The unit test needs the Live rule files on its list (11 Dec): `Rot.java LiveChecks.java LiveZoom.java LiveFps.java
AutoPhoto.java LiveBest.java Shutter.java` from `../app/src/streeteye/java/bd/nsu/banglalpr/streeteye/`.

Street Eye 1.3 checks (16 Dec; PowerShell, from `desktop-test`): the trial check and 45 s rule tests, database version
5 on SQLite with the app's own SQL, and the engine's results to compare before and after a change (35 s):

```bat
javac -encoding UTF-8 -nowarn -cp "D:/498R/_android/sdk/platforms/android-34/android.jar;D:/498R/_android/dl/onnxruntime-1.20.0.jar" -sourcepath "../app/src/main/java;../app/src/streeteye/java;../app/src/streeteyeOnline/java;../app/build/generated/source/buildConfig/streeteye/release" -d out/ut13 src/streeteye/OnlineUnitTest.java
java -cp "out/ut13;D:/498R/_android/sdk/platforms/android-34/android.jar" bd.nsu.banglalpr.streeteye.OnlineUnitTest
javac -encoding UTF-8 -nowarn -cp D:/498R/_android/sdk/platforms/android-34/android.jar -sourcepath "../app/src/main/java;../app/src/streeteye/java;../app/build/generated/source/buildConfig/streeteye/release" -d out/sd src/streeteye/SyncSqlDump.java
java -cp "out/sd;D:/498R/_android/sdk/platforms/android-34/android.jar" bd.nsu.banglalpr.streeteye.SyncSqlDump | Out-File -Encoding ascii out/sync_steps.json
python sync_columns_test.py out/sync_steps.json ../app/src/streeteye/java/bd/nsu/banglalpr/streeteye/PlateStore.java
javac -encoding UTF-8 -nowarn -cp "D:/498R/_android/dl/onnxruntime-1.20.0.jar;D:/498R/_android/sdk/platforms/android-34/android.jar" -sourcepath "../app/src/main/java;../app/src/streeteye/java" -d out/dbl src/streeteye/DetectBaseline.java
java -Xmx3g -cp "out/dbl;D:/498R/_android/dl/onnxruntime-1.20.0.jar;D:/498R/_android/sdk/platforms/android-34/android.jar" bd.nsu.banglalpr.streeteye.DetectBaseline ../app/src D:/498R/dataset/detection/images/val D:/498R/StreetEyeBD/work/camera_plates | Out-File -Encoding utf8 out/detect_now.txt
(Get-FileHash out/detect_now.txt).Hash -eq (Get-FileHash detect_after_1_3.txt).Hash
```

Moving plates on the PC (11 Dec; val pictures only; about 15 minutes, then 5 for still plates):

```bat
javac -encoding UTF-8 -nowarn -cp "D:/498R/_android/dl/onnxruntime-1.20.0.jar;D:/498R/_android/sdk/platforms/android-34/android.jar" -sourcepath "../app/src/main/java;../app/src/streeteye/java" -d out/mb src/streeteye/MovingBench.java
java -Xmx3g -cp "out/mb;D:/498R/_android/dl/onnxruntime-1.20.0.jar;D:/498R/_android/sdk/platforms/android-34/android.jar" bd.nsu.banglalpr.streeteye.MovingBench ../onnx D:/498R/dataset 120 80 > moving_bench.txt
java -Xmx3g -Dspeeds=0 -cp "out/mb;D:/498R/_android/dl/onnxruntime-1.20.0.jar;D:/498R/_android/sdk/platforms/android-34/android.jar" bd.nsu.banglalpr.streeteye.MovingBench ../onnx D:/498R/dataset 120 0 > moving_bench_still.txt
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
- **Logo:** Street Eye (11 Dec): `res_logo/`, redrawn from the user's sample (`D:\498R\StreetEyeBD\work\logo_v3\logo.html`,
  `make_res_v3.py`). Street Eye Auto: `res_auto/`, the team's Street Eye logo with the ribbon text "NSU · CSE498R"
  (`work\make_logo.py`, `make_res.py`) and the AUTO icon.
