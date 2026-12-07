# Night model search: find the best model for night plates

**Written 1 Dec 2026 · Owner: ____________ · About 5 days · Hand in: one page with a table and a recommendation**

**Goal:** find which plate **detector** and **reader** work best on **our** night photos. A paper's own numbers do
not count; only results on our night **val** split count.

## 1. Where we are now (from result files)

| What (test, run once) | Now | File |
|---|---|---|
| Plate found, our night photos | 63/71 = **88.7 %** | `BanglaLPR_System/V4/results/LOWLIGHT_RESULTS.md` (30 Nov) |
| Plate found, NightLPD-BD (new Dhaka night set) | 60/70 = **85.7 %** | same |
| Small plates (< 100 px wide) found, all 436 NightLPD-BD plates | **48.8 %** (wider plates 94.4 %) | `BanglaLPR_System/V3/results/night_test/` (26 Nov) |
| Full plate number read right, night photos | **83.3 %** (day 96.5 %) | `BanglaLPR_System/V3/results/NIGHT_MODE_RESULTS.md` (22 Nov) |
| Reading on NightLPD-BD | **not measured yet**: plate texts are not typed | `3_NightLPD-BD_dataset/` |

**So search for two things only:** (1) **reading** dark, blurry, small plates; (2) **finding small plates** in the dark.

## 2. Already tested by the team: do not repeat

| Tried | Result on our data | Report |
|---|---|---|
| YOLO26 and 4 other YOLO detectors | all tie at about 98 % plates found | YOLO26 study report |
| SVTRv2 reader | 81.26 % vs CRNN 73.43 %, below our character-YOLO reader | SVTRv2 study report |
| HVI-CIDNet, gamma, CLAHE brightening | no more night plates found; HVI-CIDNet on every crop lost 20 of 586 day plates | `4_App_and_results_so_far/HVI-CIDNet_Study_Report.pdf` |
| SAHI slicing | hurts overall (AP50 97.3 → 91.6); slice fine-tuning +11.8 small-plate mAP50 | SAHI study report |
| V4 gamma and bigger input on dark photos | gamma 0 more plates; input 960 on dark photos +1 plate | `LOWLIGHT_RESULTS.md` |

## 3. Steps

**Day 1: read.** The 6 papers in `1_Papers_to_read` (2PCNet, MAET, YOLA, IA-YOLO, UFPR-SR-Plates, Zero-DCE++).
5 lines per paper: problem · method in one sentence · their result · what we can use · code link (yes/no).

**Days 2-3: search and shortlist.** Start from the candidates in section 4, plus Google Scholar "cited by" of the
NightLPD-BD dataset, 2PCNet and YOLA. Put every candidate in `model_shortlist.csv` (one row each).
**Keep a candidate only if:** code and pretrained weights exist, it trains on a Kaggle T4, and it is fast and small
enough for the phone app. Keep **3 at most**.

**Day 4: test the top 3 on our data.** Train or fine-tune on our dataset plus the new night data, then run in
`BanglaLPR_System/V3`:

```
python tools/make_variant.py <name> --detector "<path>/best.pt"
python tools/night_test.py nlpd --splits val --systems V3,variants/<name>
```

`make_variant.py` takes **Ultralytics YOLO weights only** (a detector, or a character-YOLO reader with `--reader` /
`--add-reader`). For any other kind of model, ask for an adapter first; do not write your own scoring. Reading is
scored only after the NightLPD-BD texts are typed (`--labels`).

**Day 5: hand in one page.** Table: model · night found % · night read % · day % · ms per photo · model size (MB) ·
runs on Android (yes/no). End with a recommendation and why.

## 4. Candidates to check first (confirm venue and year before citing)

| Area | Candidates |
|---|---|
| Reading dark, blurry, small plates (our biggest gap) | PARSeq (ECCV 2022) · MAERec, "Revisiting Scene Text Recognition: A Data Perspective" (ICCV 2023) · [Layout-Independent LPR via Vision and Language Models](https://arxiv.org/pdf/2510.10533) · plate super-resolution (UFPR-SR-Plates, in folder) |
| Finding plates in the dark | YOLA (NeurIPS 2024, in folder) · FeatEnHancer (ICCV 2023) · PE-YOLO · DAI-Net (CVPR 2024) · [YOLO-LLTS](https://arxiv.org/abs/2503.13883v4) (code on GitHub) · RT-DETR · D-FINE |
| Bangla and night plates (related work) | [NightLPD-BD dataset](https://data.mendeley.com/datasets/bnw8r23dgf/1) · [Night-time ANPR paper](https://core.ac.uk/outputs/739512658) · [Bangla two-stage LPR](https://arxiv.org/pdf/2603.10267) · [YOLO Tiny + Haar, BRTA plates](https://arxiv.org/pdf/2609.06507) |

## 5. Rules

1. Choose on **val only**. Never open the test split; it is run once, at the end, by the person making the final choice.
2. Reject a model if **day** accuracy drops by more than 1 point.
3. Skip papers that only brighten the image; our study showed this does not help.
4. A model too slow or big for the phone can still help as a "teacher" that pre-labels data, but it cannot be the app model.
5. In reports, name papers by short name and full title, never by our kit numbers. Use only numbers from real result files, with the true run date.
