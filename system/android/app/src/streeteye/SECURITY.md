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

## Checks

| # | Check | Result | Change on 10 Dec |
|---|---|---|---|
| 1 | **No network** | The APK asks for `CAMERA` and `VIBRATE` only. The third entry, `DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION`, is an AndroidX signature permission. There is no `INTERNET` permission, so the app cannot send anything off the phone. The supervisor/developer mail buttons only open the user's own mail app (`mailto:`). **16 Dec (1.2): no longer true.** Street Eye 1.2 has `INTERNET` for the map on a record page. The map sends that record's latitude and longitude, the API key and the package name to Google, and Google sends back map tiles. Android's Geocoder turns the place into a street address; on most phones Google Play services does this lookup on the internet. **No plate text, plate picture, note or CSV is sent anywhere**: the code calls no other web address. Street Eye Auto still has no `INTERNET`. | 16 Dec: map only |
| 2 | **Only the launcher activity is exported** | `StreetEyeActivity` is exported (launcher + Share for `image/*` and `video/*`). The FileProvider, the CameraX service and the AndroidX start-up provider are `exported=false`. AndroidX `ProfileInstallReceiver` is exported but needs `android.permission.DUMP`, which only the system and `adb shell` hold. | none needed |
| 3 | **Share-target input** | Before: any `Uri` from another app was opened. Now only `content://` is accepted, and the type comes from the system (`ContentResolver.getType`) rather than the sender's claim. It must be `image/*` or `video/*`, else the message "This is not a picture or a video the app can open" is shown. `file://` is refused, so another app cannot point Street Eye at a file path. A broken share extra no longer crashes the start. The shared file's name is kept only as text (database and CSV) and is never used as a file path. | fixed |
| 4 | **FileProvider paths** | Before: the whole external files folder. Now three folders only: `cache/share/` (image cards and export zips for the share sheet), `files/StreetEye/` (one plate picture when the user shares it) and external `image_cards/` (Android 9 copies). The provider is not exported. A file is given to another app only through one share, with `FLAG_GRANT_READ_URI_PERMISSION`. | fixed |
| 5 | **Private storage** | Before: records sat in `Android/data/bd.nsu.streeteye/files/StreetEye`. On Android 10 and older, other apps with a storage permission can read that folder, and so can anyone with a USB cable. Now records (database, `plates.csv`, plate and original pictures) are in app-private `files/StreetEye`. Old records are moved once on the first start; in BlueStacks 43 records moved and opened. Only copies the user asks for leave the app (Export, Save image card). | fixed |
| 6a | **Export page `results.html`** | Every text on the page (plate text, English spelling, picture paths) is HTML-escaped, so a shared file name or an edited plate cannot add a script or a link. The page loads only the zip's own pictures, with no web address. Unit-tested. | added 10 Dec |
| 6 | **CSV formula injection** | A cell that starts with `=`, `+`, `-`, `@`, tab or CR now gets a leading `'`, so Excel or Sheets shows it as text and does not run it. Cells with a comma, quote, newline or CR are quoted. Plate texts are Bangla only, but the shared file name and the "file name" column come from outside the app. Unit-tested (`desktop-test/unit_streeteye.txt`). | fixed |
| 7 | **SQL injection** | Search uses `LIKE ?` with arguments, and updates and deletes use `id = ?`. The one built query adds a `long` id. No string from the user is put into SQL. | none needed |
| 8 | **Backup and device transfer** | `allowBackup=false`, `fullBackupContent=false`, and `dataExtractionRules` (Android 12+) exclude every domain from both cloud backup and device-to-device transfer. Plates and pictures stay on this phone. | fixed |
| 9 | **Not debuggable** | The release APK has no `android:debuggable` flag (`aapt2 dump xmltree`). | none needed |
| 10 | **R8 / minify** | Left **off**. The release build settings are shared by the V2–V5 apps. ONNX Runtime reaches Java classes from native code, so R8 needs keep rules, and a mistake there crashes only at run time. We have no real phone to catch that. Effect: the code is easier to read after decompiling. It holds no secrets (check 11), so the risk is low. | not changed (limit) |
| 11 | **No secrets in the app** | A search of the code, resources and manifest found no API keys, passwords, tokens or server addresses. The model files are the team's research models and are not secret. **16 Dec (1.2):** the Google Maps API key is now inside the APK (manifest `com.google.android.geo.API_KEY`), as Google's Maps SDK requires, so anyone with the APK can read it. It is **not** in the source code or the public repository: `build.gradle` reads `MAPS_API_KEY` from `android/local.properties`, and that file is git-ignored. Without the line, the app builds with no map (`HAS_MAPS_KEY=false`). **To do in Google Cloud Console:** restrict the key to *Android apps* (package `bd.nsu.streeteye`, SHA-1 `7A:9D:31:09:24:10:BD:E8:BA:A7:59:8D:D2:30:F4:35:C1:BD:6D:54`, the debug key in check 12) and to the *Maps SDK for Android* API, so a copied key cannot be used elsewhere. | 16 Dec: key restriction still to do |
| 12 | **Signing key** | Signed with the build PC's **Android debug key** (`CN=Android Debug`, SHA-256 `6168ced1…bb3f879`). That is fine for side-loading a student prototype. For Play Store, or for any real use, make a release keystore, keep it secret, and sign with it. A phone with this debug-signed build must uninstall it before installing a release-signed one. | not changed (limit) |
| 13 | **No plate texts in logs** | The app logs only `Log.e` / `Log.w` with fixed words ("photo", "video frame", "engine task") and the error's stack trace. No plate text, file name or picture path is written to the log; the failed picture writes that could carry a plate name in their path are caught without logging. Checked by reading the code only: there is no `adb` here to read a phone's log. | none needed |
| 14 | **Third-party code** | ONNX Runtime 1.20.0, CameraX 1.3.4, AndroidX core/activity. There is no analytics, ads or crash-report library. **16 Dec (1.2):** adds Google Play services Maps 19.0.0 (Street Eye only; Street Eye Auto only compiles against it and does not include it). The location and address code logs fixed words only ("location provider", "address", "map"), never a latitude, longitude or address. | 16 Dec: Maps library |
| 15 | **Task hijacking (StrandHogg)** | Not changed. Android 10 and later block the known form. On Android 7–9 a harmful app could show a fake Street Eye screen, but the app has no login or payment to steal. | not changed (limit) |
| 16 | **Place and note data (1.2)** | A record's latitude, longitude, accuracy, fix time, street address and note are kept in the same private database and `plates.csv` (check 5), with no backup (check 8). They leave the phone only when the user exports or shares: the CSV and `results.html` get Location and Note columns, and the image card and share text get the place, but not the note. A note is up to 1,000 characters and is used only as text. It goes into SQL as an argument (check 7), into the CSV with the formula guard (check 6), and onto the export page HTML-escaped (check 6a, unit-tested). The Google Maps link in the CSV and on the page is built from two numbers, never from user text. Location is read only while the camera page is open, and listening stops when the user leaves it. A fix older than 2 minutes is not saved. A plate from the gallery, a video or Share gets no place, because the phone's place now is not where that picture was taken. | added 16 Dec |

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
