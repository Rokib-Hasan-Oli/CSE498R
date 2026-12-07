# New-dataset training (started 22 Nov 2026)

**Results (Kaggle run 23 Nov 2026, checked 24 Nov):** `results/NewData_Results_Report.md` / `.pdf`. Best single
readers tie (LPNR char-YOLO12n 83.88 %, char-YOLOv8n 83.37 % exact on the fair test); V2-style vote 89.01 % (+5.4
points per plate, 95 % CI +3.1 to +7.9); the published split reads seen plates +12.0 points better.

The team's best plate readers, trained again on the **new dataset** (`D:\498R\New Dataset\archive.zip`, Kaggle
"raahad/bangla-plate-reading"). This is a separate study. The old All-in-One dataset, the old Kaggle runs, the paper
kits and the BanglaLPR V1/V2/V3 systems are **not changed**.

## Why there are two splits

The audit (`D:\498R\New Dataset\NEW_DATASET_AUDIT.md`) found that the dataset's own split leaks: 258 of its 659 test
plate numbers are also in its train split. So every reader is trained on a **fair** re-split, and one reader
(char-YOLOv8n) is also trained on the **published** split to measure how much the leaky split inflates the score
(the same idea as the team's Near-Duplicates study).

| Version | Train | Val | Test | Test plates also in train |
|---|---|---|---|---|
| `data/published` (the dataset's own split) | 5,825 (907 synthetic) | 1,371 | 740 (182 synthetic) | 258 of 659 |
| `data/fair` (grouped re-split, seed 42) | 5,976 (1,429 synthetic) | 976 real | 974 real (268 plates) | 0 |

Cleaning (same rules as the 498R dataset build): BLPD class names -> Bangla tokens; 549 crops that are not exactly
one BRTA plate removed; "চট্টগ্রাম" boxes on 129 "চট্ট মেট্রো" plates relabelled চট্ট (the plates print চট্ট,
checked on crops); synthetic template plates kept in train only. Classes: the 101 classes of our recognition set
(same ids) + কুষ্টিয়া, মেহেরপুর = 103.

Note: this dataset has no full vehicle photos with plate boxes, so the **plate detector cannot be trained on it**.
Scores here are on this dataset's test plates, so they are **not comparable** with V1/V2 numbers on our test set,
and 71 % of our test plates are inside this dataset, so these models must not be scored on our test set either.

## Where it runs

**On Kaggle** (the user's choice, 22 Nov 2026): follow `kaggle/KAGGLE_STEPS.md`. Since 23 Nov the notebook
`kaggle/newdata_kaggle.ipynb` reads the raw Kaggle dataset "Bangla Plate Reading" directly (Add Input), cleans it like
`scripts/build_data.py` and rebuilds the checked split from the table embedded by `kaggle/make_split_table.py`
(SHA-1 test against this PC's build); the upload zip `kaggle/BanglaLPR_NewData_v1.zip` is no longer needed. A local
queue (`scripts/run_jobs.py`) was started on this PC first and stopped at epoch 29 of the first run; that partial run
was deleted, so no local results exist.

## Runs (same recipes as the original Kaggle kit runs)

| Run | Reader | From the study |
|---|---|---|
| `runs/fair/chars_v8n` | char-YOLOv8n, 320 px, 70 epochs | YOLOv10 / Video-LPR |
| `runs/published/chars_v8n` | the same, published split | split-leak check |
| `runs/fair/chars_v10n` | char-YOLOv10n, 320 px, 70 epochs | YOLOv10 |
| `runs/fair/lpnr_v12n` | LPNR char-YOLO12n, 640 px, 70 epochs | Cascaded YOLO |
| `runs/fair/crnn` | CRNN-CTC, 60 epochs | Super-resolution / LPLCv2 |
| `runs/fair/svtrv2_t_msr`, `svtrv2_s_msr` | SVTRv2-T / -S, MSR, English weights, 60 epochs | SVTRv2 |

Each run folder holds `weights/best.pt` (or `best.pt`), `results.json`, `ocr_preds_val.csv`, `ocr_preds_test.csv`.
Logs: `logs/<split>_<run>.log`, `logs/jobs.jsonl` (start, end, minutes, exit code). `runs/smoke` = 1-epoch tests only.

## Folder layout and how to re-run

| Path | What |
|---|---|
| `scripts/build_data.py` | builds `data/published` and `data/fair` from `New Dataset/extracted` |
| `scripts/run_jobs.py` | trains the queue (skips runs that already have results.json) |
| `scripts/report.py` | writes `results/RESULTS.md`, `results_table.csv`, `results.json` |
| `kit/` | snapshot of the team kit (`docs/_kit/lprkit` + `p34_svtrv2.py`) used for these runs |
| `yaml/` | Ultralytics data files with absolute paths |
| `openocr/`, `svtrv2_*_u14m/` | OpenOCR code (pinned commit) and the SVTRv2 English weights |

```powershell
D:\498R\_dataset_build\venv\Scripts\python.exe D:\498R\NewData_Training\scripts\run_jobs.py
```

```powershell
D:\498R\_dataset_build\venv\Scripts\python.exe D:\498R\NewData_Training\scripts\report.py
```
