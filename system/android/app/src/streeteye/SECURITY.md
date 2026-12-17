# Street Eye: security and robustness review (10 Dec 2026)

Claude (AI) did this review at the team's request. It is a code and build review, not an outside audit or a
penetration test. It does **not** show the app is "fully secure". Each line says what was checked, what was found,
what changed, and what is still a limit.

Checked on: `StreetEye.apk` built 10 Dec 2026, 16:14 (`assembleStreeteyeRelease`, ARM 64 + 32 bit, 173.2 MB). The same
holds for `StreetEyeAuto.apk` (`assembleStreeteyeautoRelease`, same code and manifest, package `bd.nsu.streeteye.auto`,
the same permissions and `allowBackup=false`, checked with aapt2); its auto photo saves pictures in the same private folder.
The release APK was read with `aapt2 dump badging`, `aapt2 dump xmltree` and `apksigner verify --print-certs`.
There was no real phone, so the app was run only in BlueStacks (Android 9, x86_64 build of the same code).

**11 Dec 2026, Street Eye 1.1** (`StreetEye.apk` built 11 Dec 21:06, 172.3 MB, checked again with `aapt2 dump
badging` / `xmltree`): still `CAMERA` and `VIBRATE` only, no `INTERNET`, `allowBackup=false`, not debuggable, same
debug signing key. The new Live code adds no permission: the short shutter uses Camera2 settings through CameraX (the
camera permission it already has). Saved Live frames are now 1920x1080 JPEGs in the same private folder; a better
reading replaces a record's pictures and deletes the old ones, and the CSV is rewritten. `StreetEyeAuto.apk` was not
rebuilt (the 10 Dec file).

**16 Dec 2026, Street Eye 1.2: place and note** (`StreetEye.apk` built 16 Dec 09:11, 172.8 MB, version code 3, checked
with `aapt2 dump badging` / `xmltree` and `apksigner`). This build **changes checks 1 and 11** (below) and adds check 16.
- New permissions: `ACCESS_FINE_LOCATION` and `ACCESS_COARSE_LOCATION` (the place of each camera plate),
  `INTERNET` (only for the small Google map on a record page), and `ACCESS_NETWORK_STATE`, which the Google Maps library adds.
  Location is asked once, after the camera opens. If the user says no, plates are still saved, with no place.
- New third-party code: Google Play services Maps 19.0.0. It adds `GoogleApiActivity` (`exported=false`), an optional
  `org.apache.http.legacy` library and a `<queries>` entry for the Google Maps app. **No new component is exported.**
- `allowBackup=false`, not debuggable and the same debug signing key, as before.
- Only these flavours get the new permissions: the Street Eye manifest overlay is set for `streeteyeDebug` and
  `streeteyeRelease` in `build.gradle`. **Street Eye Auto is unchanged and was not rebuilt.**

**16 Dec 2026 (afternoon), Street Eye 1.3: online trial control** (`StreetEye.apk` built 16 Dec 14:44, 176.6 MB,
version code 4, checked with `aapt2 dump badging` / `xmltree` and `apksigner`: the same debug signing key,
`allowBackup=false`, not debuggable). This build **changes checks 1, 10, 11 and 14** and adds check 17.

> **Only device status goes online (ANDROID_ID, model, app version, times). Plates, photos and GPS stay on the phone.**

- **What goes online, and when.** At start, every 60 minutes while the app is open, when the network comes back (at
  most once per 30 s) and on *Check again*, the app signs in to Firebase **anonymously** (a random user id, with no
  name, email or phone number) and talks to one Firestore project (Firebase Spark plan). It reads the admin's settings
  (`config/app`), its own device document and, before it registers, the device counter (`stats/devices`). It writes
  only its own device document, `devices/{user id}`: `device_id` (ANDROID_ID), `model` (maker and model),
  `app_version`, and `first_seen` / `last_seen`, which the server's clock fills in. Like every Firebase app, the
  requests also carry the app's package name, its signing-key fingerprint and the Firebase library versions. The trial
  code (`src/streeteyeOnline`) never reads the records: **no plate text, plate or original picture, place, address,
  note, record count or CSV is sent.** The 1.2 record map is separate: opening a record that has a place still asks
  Google for a map of that place (check 1).
- **What the lock is, and is not.** The app locks only when the server answers: this phone is blocked, the trial is
  switched off, the end date has passed (judged by the server's time of the check, never the phone's clock), or all
  device places are taken. No network, a timeout, the free-plan quota, a refused write or bad data never lock: the
  app keeps its last state. The lock state is kept in `EncryptedSharedPreferences` (AES-256, key in the Android
  Keystore), so it survives restarts and time with no network. It is a trial switch for honest users, **not copy
  protection**: a phone that never goes online is never checked; clearing the app's data or reinstalling gives a new
  anonymous id, so the phone registers again as a new one if there is room; a rooted phone can change the app or its
  saved state.
- **New permission:** `com.google.android.providers.gsf.permission.READ_GSERVICES`, added by the Firebase libraries (a
  normal permission: Android does not ask the user). `INTERNET` and `ACCESS_NETWORK_STATE` were already in 1.2.
- **New third-party code:** Firebase (BoM 33.1.2: Authentication and Cloud Firestore, with gRPC, protobuf-lite and
  Guava) and AndroidX Security Crypto 1.0.0, **in Street Eye only**. Firebase Authentication's two sign-in redirect
  activities (`GenericIdpActivity`, `RecaptchaActivity`, both exported) are removed from the manifest
  (`tools:node="remove"` in `src/streeteye/location/AndroidManifest.xml`), because the app signs in anonymously only.
  The one new exported component, Google Play services' `RevocationBoundService`, needs the `REVOCATION_NOTIFICATION`
  permission, which only Google Play services holds.
- **Firebase settings in the APK.** The Web API key, app id and project id are put into `BuildConfig` from
  `android/local.properties` (git-ignored: `FIREBASE_API_KEY`, `FIREBASE_APP_ID`, `FIREBASE_PROJECT_ID`). As with the
  Maps key, anyone with the APK can read them. That is normal for Firebase: what a phone may read or write is decided
  by the Firestore security rules (`firestore.rules` in the Street_Eye_Trial_Control repository). Phones may read the
  settings, the counter and their own document, create and update only their own document (never `is_blocked`), and
  cannot list devices; only the admin user ids may change the settings, block, rename or remove a phone. Without the
  three lines the app builds with the trial check switched off, and it never locks.
- **Street Eye Auto and V1-V5 are unchanged.** They compile a do-nothing `Online` (`src/streeteyeOffline`) and get no
  Firebase library and no new permission. A 16 Dec Street Eye Auto build still asks for `CAMERA` and `VIBRATE` only
  (`aapt2`); the shipped `StreetEyeAuto.apk` is still the 10 Dec file.
- **Test build only:** the `emutest` build type talks to the Firebase emulators on the PC over plain HTTP, allowed for
  `10.0.2.2` and `127.0.0.1` only (`src/emutest/`). It is never shipped.

**16 Dec 2026 (evening), Street Eye 1.4: Video tab** (`StreetEye.apk` built 16 Dec 20:50, 176.7 MB, version code 5,
checked with `aapt2 dump badging` and `apksigner`: the same debug signing key, `allowBackup=false`, not debuggable). This
build **changes checks 1, 11 and 14** and adds check 18.

- **New permissions:** `RECORD_AUDIO` (a dangerous permission: Android asks the user the first time they tap record)
  and `WRITE_EXTERNAL_STORAGE` with `maxSdkVersion 28` (asked on Android 9 and older only; Android adds the matching
  `READ_EXTERNAL_STORAGE`, also up to 28). The microphone is declared *not required*, so phones without one can still
  install the app. Both are in Street Eye's own manifest part (`src/streeteye/location/AndroidManifest.xml`).
- **New third-party code:** `androidx.camera:camera-video` 1.3.4 (the same CameraX version as before), Street Eye only.
- **The trial check is now on in the shipped APK:** it is built with the Firebase settings of the team's live
  project from `local.properties` (check 11). What it sends is unchanged from 1.3.
- **Street Eye Auto and V1-V5 are unchanged.** Street Eye Auto compiles a do-nothing `VideoRec`
  (`src/streeteyeOffline`); the two build switches `VIDEO_MODE` and `COUNT_ON_RECORDS` are false for it.

**17 Dec 2026, Street Eye 1.5: a camera page like a phone camera** (`StreetEye.apk` built 17 Dec 17:14, 176.7 MB,
version code 6, checked with `aapt2 dump badging` and `apksigner`: the same debug signing key and the same 11
permissions as 1.4). This build **changes checks 1 and 14** and adds check 19.

- **No new permission and no new library.** The camera's plain photos (the small button by the shutter) and the *Take
  photo* pictures with no plate go to the shared gallery, `Pictures/Street Eye`, like the 1.4 videos: MediaStore on
  Android 10 and newer (no permission), a file plus the media scanner on Android 9 and older (the 1.4 storage
  permission, asked when a photo is saved). Android's own `ExifInterface` sets the photo's orientation tag.
- **Nothing more leaves the phone.** The photos are not sent anywhere; no new web address is called.
- **Street Eye Auto and V1-V5 are unchanged.** The new build switch `PHONE_CAMERA_UI` is false for Street Eye Auto,
  which keeps its 10 Dec camera page and saves nothing in the gallery.

## Checks

| # | Check | Result | Change on 10 Dec |
|---|---|---|---|
| 1 | **No network** | The APK asks for `CAMERA` and `VIBRATE` only. The third entry, `DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION`, is an AndroidX signature permission. There is no `INTERNET` permission, so the app cannot send anything off the phone. The supervisor/developer mail buttons only open the user's own mail app (`mailto:`). **16 Dec (1.2): no longer true.** Street Eye 1.2 has `INTERNET` for the map on a record page. The map sends that record's latitude and longitude, the API key and the package name to Google, and Google sends back map tiles. Android's Geocoder turns the place into a street address; on most phones Google Play services does this lookup on the internet. **No plate text, plate picture, note or CSV is sent anywhere**: the code calls no other web address. Street Eye Auto still has no `INTERNET`. **16 Dec (1.3):** the online trial check uses the internet too, and sends only the device status listed above (ANDROID_ID, model, app version and the check times); plates, pictures, places and notes are not sent. **16 Dec (1.4):** videos are not sent either: they are written to the phone's gallery only (check 18), and no new web address is called. **17 Dec (1.5):** the camera's gallery photos are not sent either (check 19); no new web address. | 16 Dec: map only; 1.3: trial check; 1.4: no change; 1.5: no change |
| 2 | **Only the launcher activity is exported** | `StreetEyeActivity` is exported (launcher + Share for `image/*` and `video/*`). The FileProvider, the CameraX service and the AndroidX start-up provider are `exported=false`. AndroidX `ProfileInstallReceiver` is exported but needs `android.permission.DUMP`, which only the system and `adb shell` hold. | none needed |
| 3 | **Share-target input** | Before: any `Uri` from another app was opened. Now only `content://` is accepted, and the type comes from the system (`ContentResolver.getType`) rather than the sender's claim. It must be `image/*` or `video/*`, else the message "This is not a picture or a video the app can open" is shown. `file://` is refused, so another app cannot point Street Eye at a file path. A broken share extra no longer crashes the start. The shared file's name is kept only as text (database and CSV) and is never used as a file path. | fixed |
| 4 | **FileProvider paths** | Before: the whole external files folder. Now three folders only: `cache/share/` (image cards and export zips for the share sheet), `files/StreetEye/` (one plate picture when the user shares it) and external `image_cards/` (Android 9 copies). The provider is not exported. A file is given to another app only through one share, with `FLAG_GRANT_READ_URI_PERMISSION`. | fixed |
| 5 | **Private storage** | Before: records sat in `Android/data/bd.nsu.streeteye/files/StreetEye`. On Android 10 and older, other apps with a storage permission can read that folder, and so can anyone with a USB cable. Now records (database, `plates.csv`, plate and original pictures) are in app-private `files/StreetEye`. Old records are moved once on the first start; in BlueStacks 43 records moved and opened. Only copies the user asks for leave the app (Export, Save image card). | fixed |
| 6a | **Export page `results.html`** | Every text on the page (plate text, English spelling, picture paths) is HTML-escaped, so a shared file name or an edited plate cannot add a script or a link. The page loads only the zip's own pictures, with no web address. Unit-tested. | added 10 Dec |
| 6 | **CSV formula injection** | A cell that starts with `=`, `+`, `-`, `@`, tab or CR now gets a leading `'`, so Excel or Sheets shows it as text and does not run it. Cells with a comma, quote, newline or CR are quoted. Plate texts are Bangla only, but the shared file name and the "file name" column come from outside the app. Unit-tested (`desktop-test/unit_streeteye.txt`). | fixed |
| 7 | **SQL injection** | Search uses `LIKE ?` with arguments, and updates and deletes use `id = ?`. The one built query adds a `long` id. No string from the user is put into SQL. | none needed |
| 8 | **Backup and device transfer** | `allowBackup=false`, `fullBackupContent=false`, and `dataExtractionRules` (Android 12+) exclude every domain from both cloud backup and device-to-device transfer. Plates and pictures stay on this phone. | fixed |
| 9 | **Not debuggable** | The release APK has no `android:debuggable` flag (`aapt2 dump xmltree`). | none needed |
| 10 | **R8 / minify** | Left **off**. The release build settings are shared by the V2–V5 apps. ONNX Runtime reaches Java classes from native code, so R8 needs keep rules, and a mistake there crashes only at run time. We have no real phone to catch that. Effect: the code is easier to read after decompiling. It holds no secrets (check 11), so the risk is low. **16 Dec (1.3):** a separate `r8` build type, for Street Eye only, shrinks and obfuscates the release build with keep rules for ONNX Runtime's JNI classes (`proguard-streeteye.pro`); the V2-V5 release settings are not changed. Its APK was run in BlueStacks: the models load, Live read and saved a plate, a gallery photo was read and saved, and export worked while locked. `StreetEye.apk` stays the plain release build. | 16 Dec: `r8` build type added |
| 11 | **No secrets in the app** | A search of the code, resources and manifest found no API keys, passwords, tokens or server addresses. The model files are the team's research models and are not secret. **16 Dec (1.2):** the Google Maps API key is now inside the APK (manifest `com.google.android.geo.API_KEY`), as Google's Maps SDK requires, so anyone with the APK can read it. It is **not** in the source code or the public repository: `build.gradle` reads `MAPS_API_KEY` from `android/local.properties`, and that file is git-ignored. Without the line, the app builds with no map (`HAS_MAPS_KEY=false`). **To do in Google Cloud Console:** restrict the key to *Android apps* (package `bd.nsu.streeteye`, SHA-1 `7A:9D:31:09:24:10:BD:E8:BA:A7:59:8D:D2:30:F4:35:C1:BD:6D:54`, the debug key in check 12) and to the *Maps SDK for Android* API, so a copied key cannot be used elsewhere. **16 Dec (1.3):** the Firebase Web API key, app id and project id are in the APK too, read from `local.properties` (see 1.3 above). Restrict that key the same way: Android apps (the same package and SHA-1) and only the *Identity Toolkit*, *Token Service* and *Cloud Firestore* APIs. The admin's password is never in the app or the repository. **16 Dec (1.4):** the shipped APK now carries the live project's three Firebase values; they still come only from the git-ignored `local.properties`. The recording code adds no key, token or address. | 16 Dec: key restrictions still to do |
| 12 | **Signing key** | Signed with the build PC's **Android debug key** (`CN=Android Debug`, SHA-256 `6168ced1…bb3f879`). That is fine for side-loading a student prototype. For Play Store, or for any real use, make a release keystore, keep it secret, and sign with it. A phone with this debug-signed build must uninstall it before installing a release-signed one. | not changed (limit) |
| 13 | **No plate texts in logs** | The app logs only `Log.e` / `Log.w` with fixed words ("photo", "video frame", "engine task") and the error's stack trace. No plate text, file name or picture path is written to the log; the failed picture writes that could carry a plate name in their path are caught without logging. Checked by reading the code only: there is no `adb` here to read a phone's log. | none needed |
| 14 | **Third-party code** | ONNX Runtime 1.20.0, CameraX 1.3.4, AndroidX core/activity. There is no analytics, ads or crash-report library. **16 Dec (1.2):** adds Google Play services Maps 19.0.0 (Street Eye only; Street Eye Auto only compiles against it and does not include it). The location and address code logs fixed words only ("location provider", "address", "map"), never a latitude, longitude or address. **16 Dec (1.3):** adds Firebase Authentication and Cloud Firestore and AndroidX Security Crypto (Street Eye only). No Firebase Analytics or Crashlytics. The trial code logs fixed words and the check's result only (for example "trial check (timer): ok"), never the user id or ANDROID_ID. **16 Dec (1.4):** adds CameraX `camera-video` 1.3.4 (Street Eye only). The recording code logs fixed words ("video start", "video stop", "video" with Android's error number) and the error's stack trace, never a plate text; a stack trace from Android's recorder could name the video file. **17 Dec (1.5):** no new library (Android's own `ExifInterface` sets a photo's orientation tag). The gallery code logs fixed words ("gallery photo") and the error's stack trace, never a plate text; a stack trace could name the photo file. | 16 Dec: Maps library; 1.3: Firebase; 1.4: CameraX video; 1.5: none |
| 15 | **Task hijacking (StrandHogg)** | Not changed. Android 10 and later block the known form. On Android 7–9 a harmful app could show a fake Street Eye screen, but the app has no login or payment to steal. | not changed (limit) |
| 16 | **Place and note data (1.2)** | A record's latitude, longitude, accuracy, fix time, street address and note are kept in the same private database and `plates.csv` (check 5), with no backup (check 8). They leave the phone only when the user exports or shares: the CSV and `results.html` get Location and Note columns, and the image card and share text get the place, but not the note. A note is up to 1,000 characters and is used only as text. It goes into SQL as an argument (check 7), into the CSV with the formula guard (check 6), and onto the export page HTML-escaped (check 6a, unit-tested). The Google Maps link in the CSV and on the page is built from two numbers, never from user text. Location is read only while the camera page is open, and listening stops when the user leaves it. A fix older than 2 minutes is not saved. A plate from the gallery, a video or Share gets no place, because the phone's place now is not where that picture was taken. | added 16 Dec |
| 17 | **Trial control (1.3)** | Lock only on a server answer (blocked, switched off, end date passed by the server's time, device places full); every error keeps the last state. Unit tests on the PC: `OnlineUnitTest` 94 of 94 (the rules, the check flow against a fake server, the timing of checks, the saved state; `desktop-test/unit_streeteye_1_3.txt`). Security rules: 47 tests on the Firebase emulator (Street_Eye_Trial_Control repository). BlueStacks with the Firebase emulators: the phone registered by itself; block, switch off, end date (also with the phone clock a year ahead and a day behind), device limit and Remove all worked; the lock page stopped Home, Live camera and the gallery while Records, a record and Export still opened; the lock stayed with the server down and after the app was restarted; renewing unlocked it; with the server down and the app unlocked, it stayed unlocked and read plates. | added 16 Dec |
| 18 | **Video recording (1.4)** | A video starts only when the user taps the red button on the Video tab and stops on the second tap, or when the user leaves the tab or the camera page, or the app goes to the background or locks; the red **● REC** chip and its timer show the whole time, and the screen stays on. Sound is recorded only if the user allowed the microphone; without it the video is made without sound and a toast says so. The microphone is used only while recording, never in Live or Photo. **Unlike the plate records (check 5), videos are not private:** they go to the shared gallery (`Movies/Street Eye/StreetEye_<date>_<time>.mp4`), where the user and the gallery app can see, share or delete them, and on Android 9 and older other apps with a storage permission can read them too. That is what the team asked for (*Phone gallery*). They are not in the app's records, the CSV, Export or backups, and they stay when the app is uninstalled. Video frames read in Video mode are saved as plate records exactly as in Live. Checked in BlueStacks (Android 9): the questions appear on the first record tap, a denied microphone gives a silent video, and leaving the tab or page saves the video. Not checked on a real phone or Android 10 and newer. | added 16 Dec |
| 19 | **Gallery photos (1.5)** | Two kinds of photo go to the shared gallery, `Pictures/Street Eye/StreetEye_<date>_<time>.jpg`: a plain photo, only when the user taps the small camera button by the shutter (a toast says so; it is not read), and a *Take photo* picture in which no plate is found or which cannot be read (the note under the result says so). Like the videos (check 18) they are **not private**: the user and the gallery app can see, share or delete them, on Android 9 and older other apps with a storage permission can read them, and they stay when the app is uninstalled. That is what the user asked for (*save in gallery*). Street Eye writes no plate text, place, note or device id into them, and sets no location on the capture; they keep the camera's usual photo details, and the app only sets the orientation tag (on a temporary copy in its own cache, deleted at once). Pictures with plates stay private records as before (check 5); gallery and shared pictures are not copied. The gallery button reads only the newest item in `Pictures/Street Eye` and `Movies/Street Eye` (on Android 10 and newer only items this app saved itself; on Android 9 and older only with the storage permission) and keeps its small picture in memory; a tap opens that one item in the phone's viewer with a read grant for it alone. Checked in BlueStacks (Android 9): the toast, the note, the photos in the gallery's *Street Eye* album, and the storage question (denied: not saved, and the note says so; allowed: saved). Not checked on a real phone or Android 10 and newer. | added 17 Dec |

## Crashes and edge cases

The degraded-picture and edge-case runs are in `desktop-test/degrade_streeteye.txt`, made with
`desktop-test/src/DegradeBench.java` on 150 **val** pictures only (never the T1–T3 test sets). The model was not
changed.

| Case | How it was checked | Result |
|---|---|---|
| No plate, many plates, tiny (1x1, 32x24), huge (8000x6000), panorama, half-cut JPEG, random bytes | engine on the PC (same Java code as the app) | no crash in any case. One weak spot: a 32x24 picture gave 1 "plate", which is likely junk |
| Background errors | code | Before: an error on the engine or saving thread closed the app. Now both threads log the error and go on (`Engine.safe`), and each screen still shows its own error message. |
| Storage full | code (no full phone to test on) | Saving uses `insertOrThrow`. A failed save now shows "Could not save the plate: the phone storage may be full" (Live: a toast; video: once; photo: on the result) instead of a silent error |
| Video with no frames or no length | code | "no length" shows the open-failed message. Frames that cannot be read are skipped, and the reading ends at the video's end |
| Camera permission denied | code (not tried in BlueStacks) | The app asks once. If the user says no, the camera page shows "The camera is off for this app. Allow it in Android settings…", and gallery, records and export still work |
| Turning the phone while reading | BlueStacks + unit tests | No restart, and the saved count is kept. See "Landscape" in the app README |

## Architecture (kept simple, no risky rewrite)

- **One inference thread.** `Engine.worker` (`streeteye-engine`) runs every reading one at a time: Live frames,
  photos and video frames. Saving and exports run on one I/O thread (`Engine.io`). The UI thread never reads plates.
- **One repository.** `PlateStore` is the only code that touches the database, the CSV and the picture files.
- **Screens.** Each page is a `Screen` object on one activity. Turning the phone does not recreate the activity
  (`configChanges`), so screens keep their state without a ViewModel. If Android ends the app in the background,
  the open page is lost, but every saved plate is already in the database.
- The reading engine (`bd.nsu.banglalpr.core`) is the unchanged V5 code, shared with the V2–V5 apps.
