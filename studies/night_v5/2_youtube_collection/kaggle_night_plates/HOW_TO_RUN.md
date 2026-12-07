# Night plates from 4K night videos: how to run it on Kaggle

## The 8 new videos (notebook `night_plates_8videos_kaggle.ipynb`, 4 Dec 2026)

The videos are in Drive: **498 R night dataset / Video 4K**. Their file ids are already in the notebook.

1. **Engine.** Upload the new `BanglaLPR_V4_engine.zip` from this folder (130.6 MB; it adds the slice detector
   `p36_det_v8s_sf.pt`) as a **new version** of the old engine zip in Drive:
   right-click the old zip, **File information**, **Manage versions**, **Upload new version**.
   The link stays the same, and that link is already in `ENGINE_LINK`.
   If you upload it as a new file instead, paste its link into `ENGINE_LINK`.
2. **Kaggle.** Import `night_plates_8videos_kaggle.ipynb`. Turn on GPU T4 and Internet.
3. **Test.** Keep `QUICK_TEST = True` and press **Run All**. This reads the first 2 minutes of one video, about
   10 minutes in all.
4. **Run 1.** Set `QUICK_TEST = False`, `RUN_GROUP = 1`, then **Save Version, Save & Run All (Commit)**.
   - Videos v02, v05, v06 and v07: 2 h 18 min of video.
   - Expected run time is about 4-5 h. This is a guess from run 1 (0.52 frames/s on a T4); the slice pass adds GPU
     work.
5. **Run 2.** The same with `RUN_GROUP = 2`: videos v03, v04, v08 and v09.
6. **Output.** Each video gives `v0N_..._review.zip` and `v0N_..._4k_frames.zip`. Unzip all of them into
   `Google YT Video\After Train 8 videos\`, so each video gets `v0N_...\night_plates\review.html`.
7. **Check and collect.** Check the plates on each review page. Then add the checked ones with
   `Night dataset collector\tools\collect_night_plates.py` (see the collector README).

**Safety and settings:**
- The notebook stops reading at `MAX_HOURS = 11.3` and still saves what it read.
- Videos whose zips are already in Output are skipped. That happens only when you press Run All again in the same
  session. A new version starts with an empty Output.
- To run single videos, use `RUN_GROUP = ['v07_gulshan_evening']`.
- **Drive download limit (seen 5 Dec 2026, Group 2).** Drive refused v04 with *"Too many users have viewed or
  downloaded this file recently"*. The old notebook then stopped, so v08 and v09 never started. Since 5 Dec, a failed
  download no longer stops the run: the other videos go on, and the failed one is tried once more at the end. If it
  still fails, it is listed under **NOT DONE**, with the `RUN_GROUP = [...]` line for a later run.
- **Slice pass (new):** the team's slice-fine-tuned YOLOv8s on 640 px slices of the 4K frame. Its extra boxes are
  kept only when the 5 readers agree on the number. The reasons and numbers are in `detector_check/RESULTS.md`:
  - On labelled night plates at video size: 89.7 % found, against 85.8 % for run 1's setup.
  - On 60 real Gulshan frames: no new readable plate.

---

## Run 1: the Gulshan video (notebook `night_plates_kaggle.ipynb`)

The notebook takes **one frame every second** from the 4K night video, finds every number plate in the frame, reads it
with your **BanglaLPR V4** engine (same weights as the app, no new training), and makes a **review page**. On that page
you check each reading against the plate image and write notes.

## Files in this folder

| File | What it is |
|---|---|
| `night_plates_kaggle.ipynb` | the Kaggle notebook (upload this to Kaggle) |
| `BanglaLPR_V4_engine.zip` | the V4 engine: `lpr/` code + 8 V4 weight files, copied from `BanglaLPR_System\V4`, + the slice detector `p36_det_v8s_sf.pt` (130.6 MB since 4 Dec; works with both notebooks) |
| `night_plates_8videos_kaggle.ipynb` | the notebook for the 8 new videos (two runs of 4) |
| `detector_check/` | the detector comparison behind the slice pass (`RESULTS.md`) |
| `sample_output_22s_clip/` | example output from 22 seconds of the video, made on this PC (open `night_plates/review.html`) |
| `src/` | source code: `night_plates_core.py`, `review_template.html`, `build_notebook.py`, `make_engine_zip.py` |

## Steps

**1. Put the engine on Google Drive.**
Upload `BanglaLPR_V4_engine.zip` into your Drive folder **498 R night dataset** (any place inside it).
Right-click it, then **Share**, set General access to **Anyone with the link**, and **Copy link**.
The video is already in `498 R night dataset / Video 4K` and shared publicly; the notebook downloads it by itself.

**2. Open the notebook on Kaggle.**
kaggle.com, then **Create**, **New Notebook**, then **File**, **Import Notebook**, and choose
`night_plates_kaggle.ipynb`. In the right panel (Session options): **Accelerator = GPU T4** (or P100) and **Internet = On**.
Internet needs a phone-verified Kaggle account.

**3. Paste the engine link** into `ENGINE_LINK` in the settings cell (the second cell).

**4. Test run.** Keep `QUICK_TEST = True` and press **Run All**. This reads only the first 2 minutes of the video.
Most of the time goes on downloading the 4.1 GB video. At the end you get `night_plates_review_test.zip` in Output.

**5. Whole video.** Set `QUICK_TEST = False`, then **Save Version**, then **Save & Run All (Commit)**. It runs in the
background, so you can close the browser.
- Time on Kaggle is not measured yet. On this PC (RTX 5060 Ti) one frame takes about 0.5 s, so the whole video
  (about 1,430 frames) would take about 12 minutes.
- Kaggle's 4-core CPU decodes 4K AV1 video more slowly, so expect up to about 1 hour there.

**6. Download and open.** From the version's **Output**, download `night_plates_review.zip` and
`night_plates_4k_frames.zip`. **Unzip both into the same folder** (both contain the folder `night_plates/`), then open
`night_plates/review.html` in **Chrome or Edge**.

## The review page

- **Frames are grouped.** Each card is one video frame with all its plates. The numbers on the frame picture match the
  rows of the table.
- **Box colours** show the model's own status: green = verified, orange = likely, red = review (the model is unsure).
- **Reading matches plate?** Choose one of four marks:
  - **✓ Same**: the number is right.
  - **✗ Wrong**: the number is wrong. Type the correct number in the box.
  - **? Unreadable**: nobody can read this plate.
  - **⊘ Not a plate**: the box is not a number plate.
- **Keyboard:** click a row, then press `1` `2` `3` `4` (`0` clears the mark). `↓` and `↑` move to the next or previous plate.
- **Filters:** Not checked yet, Marked wrong, Model unsure, Found by tile pass, and so on. The search box finds a number
  or a frame.
- **"Same reading in N other frames"** means the same number was read in other frames. Click it to see all of them
  together.
- **Saving:**
  - Your marks save in the browser by themselves.
  - **💾 Save notes into HTML** writes them into the file. In Chrome and Edge, pick `review.html` in the same folder to
    replace it. Other browsers download a copy: move it into the `night_plates` folder.
- **⬇ Export CSV** gives `plate_checks.csv`: every plate with the model's reading, your mark, the correct number and your note.

## Settings (second cell)

| Setting | Default | Meaning |
|---|---|---|
| `QUICK_TEST` | True | first 2 minutes only; set False for the whole video |
| `EVERY_SEC` | 1.0 | one frame every N seconds (0.5 = twice as many frames of the same cars) |
| `START_SEC`, `END_SEC` | 0, None | read only part of the video (seconds) |
| `NIGHT_READING` | True | V4 night reading rule `vote10` (all 5 readers on the crop and on a CLAHE copy) |
| `TILE_PASS` | True | extra search on 2x2 tiles of the 4K frame, for far or small plates (see below) |
| `MAX_PLATES` | 12 | most plates kept per frame |
| `SAVE_FULL_FRAMES` | True | also save the 4K frames + YOLO box files (for training data) |

## What the 22-second test showed (this PC, 4 Dec 2026)

- **Counts:** 23 frames read, 13 with plates, 17 boxes. The model was sure on 3 and unsure ("review") on 14.
- **False boxes from the video itself:** the "plate" in frame 0 is the YouTube **SUBSCRIBE** button, read as a
  number. This video has a channel logo and Subscribe pop-ups, so expect some boxes like that: mark them **Not a plate**.
- **Tile pass:** I looked at 16 frames from across the video. The tile pass found some far or blurred plates that V4
  alone missed, plus one false box (a fruit stall). This was not measured with labels.
- **Engine speed:** V4 alone took 0.13–0.36 s per 4K frame here.

## If something goes wrong

- **"download failed" or "Too many users have viewed or downloaded this file"** (Drive limit): upload the video and
  the engine zip as a **Kaggle Dataset** (Create, then New Dataset), and add it to the notebook (**Add Input**). The
  notebook finds both in `/kaggle/input` by itself.
- **"No ffmpeg with an AV1 decoder"**: the notebook first tries to download a static ffmpeg build itself. If that also
  fails, convert the video on your PC and upload the `.mp4` instead:
  `ffmpeg -i video.mkv -c:v libx264 -crf 18 -preset fast -an video.mp4` (a big file).
- **The run stopped half way:** press **Run All** again in the same session. It continues after the last saved frame.

## Before you use the frames for training or a paper

- The readings and the `labels_yolo/` boxes come from the model, so they are **not ground truth**. Delete the boxes you
  marked *Not a plate*, add plates the model missed, and use your typed numbers as the text labels.
- Keep **all frames of this one video in one split** (train or val or test). Neighbouring frames show the same cars.
- The video belongs to a YouTube channel. Check its license, or ask the channel, before you share its frames or
  show them in a paper.

## Rebuilding (only if you change the code)

```
python src/make_engine_zip.py      # re-pack the engine from BanglaLPR_System\V4
python src/build_notebook.py       # rebuild the notebook from src/night_plates_core.py + src/review_template.html
python src/build_notebook_8videos.py   # rebuild the 8-video notebook (same core + page)
```
