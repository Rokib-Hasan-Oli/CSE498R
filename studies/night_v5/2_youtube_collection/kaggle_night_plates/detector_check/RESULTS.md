# Which detector for the night 4K videos? (checked 4 Dec 2026, RTX 5060 Ti)

Files: `compare_detectors.py` produced `results/detector_compare.json` and `results/example_test_frame.jpg`.
`real_frames_check.py` ran the real-frame check.

## 1. Labelled night plates at video size

- **Test frames:** the 401 NightLPD-BD night photos (Dhaka, boxes by the dataset authors, never used to train our
  models) were resized to 540 px and tiled 7 x 4 into 15 frames of 3840 x 2160. This gives 436 plates, about as many
  pixels as the plates in the 4K YouTube videos.
- **Found** = IoU ≥ 0.5 with the authors' box. **Small** = narrower than 100 px. **Extra** = a box that matches no
  labelled plate. Some extra boxes are real plates the authors did not box.

| Setup | Found (of 436) | Small found (of 147) | Extra boxes | ms / 4K frame |
|---|---|---|---|---|
| A: V4 whole frame (p18 @576 + dark zoom) | 59.9 % | 28.6 % | 6 | 23 |
| **B: V4 + 2x2 tiles p18 @960 (run 1, Gulshan)** | **85.8 %** | 66.0 % | 13 | 51 |
| C: V4 + 3x3 tiles p18 @960 | 86.9 % | 69.4 % | 13 | 93 |
| D: V4 + 2x2 tiles p06 YOLOv8s | 84.2 % | 65.3 % | 14 | 54 |
| E: V4 + 2x2 tiles p35 YOLOv8s | 86.0 % | 66.7 % | 13 | 51 |
| F: V4 + 2x2 tiles p02 YOLOv12s | 85.3 % | 64.6 % | 12 | 70 |
| G: V4 + 2x2 tiles YOLO26s | 86.9 % | 68.0 % | 15 | 63 |
| H: V4 + 2x2 tiles YOLO26n-P2 | 87.4 % | 70.7 % | 13 | 65 |
| I: V4 + 2x2 tiles p36 YOLOv8s-1280 @1280 | 79.1 % | 54.4 % | 10 | 71 |
| **J: V4 + SAHI 640 px slices, p36 slice-fine-tuned YOLOv8s** | **89.7 %** | **76.2 %** | 16 | 219 |
| K: J + 2x2 tiles YOLO26n-P2 | 90.1 % | 76.9 % | 17 | 289 |
| L: J + B | 90.1 % | 76.2 % | 19 | 271 |
| M: V4 + SAHI slices with p18 (no slice-fine-tuned model) | 89.7 % | 76.2 % | 25 | 208 |
| N: J, with boxes cut by a slice edge dropped | 89.4 % | 75.5 % | 14 | 224 |

- **J against B, on the same plates:** J found 19 plates that B missed, and B found 2 that J missed (exact McNemar
  p ≈ 0.0002). Nearly all of the gain is on small plates.
- On plates 100 px or wider, B and J are almost equal.
- K and L add only 2 more plates for more time.

## 2. Real Gulshan 4K frames (60 random frames from run 1, no labels)

- **Raw boxes:** B gave 72 and J gave 102. J found 40 boxes that B did not.
- **Eye check of those 40 crops:** most were shop signs, trees, buildings, car backs and tiny blurred plates (13-61 px
  wide). None could be read in full.
- **Reading filter tried first:** keep a slice box only if the readers return a whole-plate number. That kept 13 boxes,
  4 of them signs or buildings. The night reading rule produces a plate-shaped number even for non-plates.
- **Reading filter used:** keep a slice box only if the readers agree on it (model status verified or likely). That
  kept 0 of 29, with no false boxes. Total time with all three passes: 0.44 s per 4K frame on this PC.

## Choice for the 8-video notebook

The notebook runs the slice pass (setup J) after V4 and the 2x2 tile pass. A slice-only box is kept only if the readers
agree on its number.

- **What to expect:** on labelled photos it finds more plates, mainly small ones. On the 60 real Gulshan frames it
  added no plate at all.
- **Why the real gain may be small:** in these videos, readable plates are mostly found by V4 and the tile pass
  already. Blur and plate size limit what can be read more than detection does.
- **How to judge it:** count the `found_by = slice pass` plates in each `review.html` (filter "Found by slice pass").
  If a video shows no useful ones, set `SLICE_PASS = False` to save time.
