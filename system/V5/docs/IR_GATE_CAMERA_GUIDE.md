# IR lamp + fixed gate camera for BanglaLPR (1 Dec 2026)

A phone in someone's hand is the hardest case at night. A **fixed camera at a gate** (campus, parking, toll, factory)
with its own **infrared (IR) lamp** removes most night problems: the light is always on the plate, the distance and
angle are always the same, and nobody's hand shakes. This guide says what to buy, how to mount it, and how to use it
with BanglaLPR today. It is a hardware plan: nothing here was tested with a real IR camera yet.

## 1. What we measured that matters here

| Fact | Source |
|---|---|
| An IR camera gives **grey** pictures. Our readers on grey copies of the plate crops: test 90.94 % plate exact against 91.71 % in colour (7 vs 12 plates, p = 0.36); val 87.34 % against 89.69 % (p = 0.003). So the readers lose about 1 to 2 points without colour. | `V4/results/SHARPNESS_IR_RESULTS.md` |
| A grey copy is **not** a real IR picture: paint, plates and number print reflect IR differently. Real IR photos must be tested before use. | same |
| Far, small plates are the main failure at night: V3 finds 48.8 % of NightLPD-BD plates narrower than 100 px, 94.4 % of bigger ones. | `V3/results/night_test/` |
| Blurry plate crops are read right far less often (test: 67.5 % against 93.3 %). | `V4/results/SHARPNESS_IR_RESULTS.md` |

So the gate camera must give: **light on the plate, a big plate (150 px wide or more), a short shutter**.

## 2. What to buy (one lane)

| Part | What to look for | Why |
|---|---|---|
| Camera | IP camera (RTSP stream), 2 MP (1920 × 1080) or more, **day/night with a switchable IR-cut filter**, manual shutter setting, a varifocal lens (2.8-12 mm or similar) | RTSP lets a PC read the stream; the lens zoom makes the plate big at the chosen distance; the IR-cut filter gives colour by day |
| IR lamp | Separate IR illuminator, **850 nm**, beam angle about 30°, range at least 2 × the camera-to-plate distance, 12 V | 850 nm is brighter for the camera than 940 nm (940 nm is invisible to people but weaker); a separate lamp is stronger than the camera's built-in LEDs |
| Optional | A dedicated "LPR / ANPR" camera that has the IR lamp and short shutter built in | simplest, costs more |
| PC | Any PC that runs the V4 web app (GPU not needed for one lane: V2 engine ran about 20 photos per second on CPU) | |

Number plates in Bangladesh (BRTA digital plates) are made retro-reflective, so they send the lamp's light straight
back to the camera: the plate looks bright and the background dark. Check this with a real plate before buying many units.

## 3. How to mount it

```
                camera + IR lamp (same pole, lamp just below or beside the camera)
                   |\
       height      | \   angle down 15-30 degrees
       2.5-3.5 m   |  \
                   |   \_____________ plate, 4-8 m away, car slowed by a speed bump or barrier
```

- **Angle**: at most about 30° up/down and 30° sideways from straight at the plate; more than that skews the text.
- **Distance**: 4 to 8 m. Zoom the lens until the plate is **at least 150 px wide** in the picture (about 1/12 of a
  1920 px frame).
- **Where cars stop or slow**: next to a barrier or speed bump, so the plate is in view for a second or more.
- **Lamp beside the camera, pointing the same way**: retro-reflective plates return light toward the lamp; if the
  lamp is far from the camera, the plate looks dark.
- **Shutter**: 1/500 s or shorter at night (stops motion blur); the IR lamp makes up for the short shutter.
- **Night picture mode**: switch the camera to "black and white at night" (IR-cut filter out); turn **off** "smart IR"
  or auto-exposure modes that brighten the whole scene, because they burn the plate out. If the plate is white with no
  letters, lower the lamp power or the exposure.

## 4. Use it with BanglaLPR today

| Way | How | Status |
|---|---|---|
| Recorded clip | Save a clip from the camera (NVR or its app), open the V4 web app, **Video** tab: one record per vehicle with its best plate picture | works now |
| Folder of snapshots | Many cameras can save a JPEG on motion. Run `python predict.py <folder>` in `V4/`: CSV + plate pictures | works now |
| Live stream (RTSP) | The web app or a small script reads `rtsp://user:pass@camera-ip/...` with OpenCV and sends frames to the V4 engine | **not built yet** (a follow-up: a "Gate camera" tab with the stream URL, skip-blurry and the vote per vehicle) |

## 5. Before trusting it

1. Record one night with the real camera and lamp (both lanes, rain if possible).
2. Type the true plates for 100 or more vehicles (the labelling page in `Last one week Task/6_Night_tools/`).
3. Measure found and read-right on those videos, as for the night walks, and compare with the day numbers.
4. If grey IR plates read clearly worse than colour, fine-tune the readers on grey (IR) crops: the team's night
   training data can be turned grey for training at no cost.
