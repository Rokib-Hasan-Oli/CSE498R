"""Build kaggle/v5_detector_60ep_kaggle.ipynb: the 60-epoch re-run of the chosen detector arm (made 6 Dec 2026).

  D:/498R/_dataset_build/venv/Scripts/python.exe D:/498R/V5_Night_Work/5_Kaggle_training/make_det60_notebook.py

Why: in the 6 Dec Kaggle run the `night` and `v5` detector runs hit the 3 h time cap after 27-37 of 60 epochs
(STEP3_RESULTS.md, caveat 1). The kit's own rule: "A run cut by the time cap is not comparable: re-run only that arm and
seed." This notebook is the 6 Dec notebook (v5_detector_kaggle.ipynb, same code, same data, same seeds, same 60-epoch
recipe) with only these changes:
  - it trains ONE arm (RERUN_ARM, default "v5"), seed 1 on GPU 0 and seed 2 on GPU 1 at the same time;
  - the time cap is 10.5 h per run instead of 3 h (Kaggle stops a session at 12 h); expected about 7 h;
  - the analysis cell writes only the table of runs (base is not in this session): the decision is made afterwards
    against the 6 Dec base runs, by the rule written before the runs;
  - the output zips are named v5det60_<arm>_outputs.zip / _results.zip.
"""
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
K = os.path.join(HERE, 'kaggle')
SRC = os.path.join(K, 'v5_detector_kaggle.ipynb')
OUT = os.path.join(K, 'v5_detector_60ep_kaggle.ipynb')

nb = json.load(open(SRC, encoding='utf-8'))
cells = nb['cells']


def text(i):
    return ''.join(cells[i]['source'])


def put(i, s):
    cells[i]['source'] = s.splitlines(True)
    if cells[i]['cell_type'] == 'code':
        cells[i]['outputs'], cells[i]['execution_count'] = [], None


def must(i, start):
    assert text(i).startswith(start), (i, text(i)[:80])


# ---- 0: title and what changes
must(0, '# BanglaLPR V5 night training on Kaggle T4 x2, part 1: the plate detector')
put(0, '''# BanglaLPR V5: the plate detector again, full 60 epochs (re-run of the time-capped arm)
On 6 Dec 2026 the detector notebook (`v5_detector_kaggle.ipynb`) chose arm **`v5`** on validation. But its `night`
and `v5` runs stopped at the 3 h time cap after 27-37 of the 60 planned epochs, so their weights are not fully trained
(`STEP3_RESULTS.md`, caveat 1). The kit's rule for that case: *re-run only that arm and seed.*

This notebook is the 6 Dec notebook with **only these changes**:

| | 6 Dec run | This run |
|---|---|---|
| Arms | base, night, v5 (x 2 seeds, 3 jobs per GPU in turn) | **one arm**, `RERUN_ARM` (default `v5`), seed 1 on GPU 0 and seed 2 on GPU 1 at the same time |
| Time cap per run | 3 h | **10.5 h** (Kaggle stops a session at 12 h); expected about 7 h for 60 epochs |
| Code, data, seeds, recipe (YOLOv8n 576, 60 epochs, NightAug p = 0.4) | | the same |
| Analysis | arms against base + decision | only the table of runs: `base` is not in this session |

**Only validation is scored** (`det.py --no-test`). The test sets of the V5 plan are run once, in step 5.

**What happens after the run (fixed before it):**
- The new runs are compared with the `base` runs of 6 Dec (same seeds, same code) by the same rule as on 6 Dec.
- If only `v5` is re-run, arm `v5` stays the chosen arm, and the new seed-2 weights take the place of the time-capped
  ones.
- If `night` is re-run too (optional, a second session with `RERUN_ARM = "night"`, about 6 h), the whole rule is
  applied again to the full-length runs. That includes "a simpler arm within 1.0 point is taken instead".
- Then step 4's validation check against V4 (`BanglaLPR_System/V5/tools/v5_val_check.py`, rules unchanged) decides
  again how V5 uses the detector.
''')

# ---- 1: setup: the arm to re-run and the time text
s = text(1)
must(1, '# ===== 0. Setup')
a = 'FAST = False\n'
assert s.count(a) == 1
s = s.replace(a, a + 'RERUN_ARM = "v5"      # "v5" = the needed re-run; "night" = optional second session (another account)\n'
              'assert RERUN_ARM in ("v5", "night"), "RERUN_ARM must be v5 or night"\n', 1)
a = 'planned about about 5-6 h.'
assert s.count(a) == 1
s = s.replace(a, 'arm " + RERUN_ARM + ", seeds 1 and 2 at the same time, planned about 7 h (cap 10.5 h).')
put(1, s)

# ---- 12: v5_night.py = the kit file (adds analyse --table-only; nothing else changed)
must(12, '%%writefile /kaggle/working/lprkit/v5_night.py')
put(12, '%%writefile /kaggle/working/lprkit/v5_night.py\n' + open(os.path.join(K, 'v5_night.py'), encoding='utf-8').read())

# ---- 16: the comment above V5_DATA_LINK (the link is the 6 Dec file; the code is unchanged)
s = text(16)
a = ('# V5_night_data.zip on the team Drive (first version 5 Dec 2026: 115,716,966 bytes, without the boxed frames). An attached\n'
     '# Kaggle dataset is used first. After a rebuild, replace the Drive file with "Manage versions" so this link stays the same.\n')
assert s.count(a) == 1
s = s.replace(a, '# V5_night_data.zip of 6 Dec 2026 on the team Drive (427,784,606 bytes, with the boxed YouTube train frames): the\n'
                 '# same file as the 6 Dec run. An attached Kaggle dataset with the zip is used first.\n')
put(16, s)

# ---- 17 / 18: train one arm, both seeds at once, 10.5 h cap
must(17, '## 4. Train 6 detectors')
put(17, '## 4. Train arm `RERUN_ARM` for the full 60 epochs (seed 1 on GPU 0, seed 2 on GPU 1, at the same time)\n')
s = text(18)
for a, b in (('imgsz=576, hours=3.0, extra=note)', 'imgsz=576, hours=10.5, extra=note)'),
             ('    Q0 = [("base", 1), ("v5", 1), ("night", 2)]\n    Q1 = [("night", 1), ("base", 2), ("v5", 2)]\n',
              '    Q0 = [(RERUN_ARM, 1)]\n    Q1 = [(RERUN_ARM, 2)]\n')):
    assert s.count(a) == 1, a
    s = s.replace(a, b)
a = '''            print(n, "| night val found",'''
assert s.count(a) == 1
s = s.replace(a, '''            r = common.load_json(f"{RUNS}/{n}/results.json")
            print(n, "| epochs", r.get("epochs_run"), "/", r.get("epochs_planned"),
                  "" if r.get("epochs_run") == r.get("epochs_planned") else "<- STOPPED EARLY (time cap): tell Claude")
            print(n, "| night val found",''')
put(18, s)

# ---- 19 / 20: table of runs only
must(19, '## 5. Compare the arms on val')
put(19, '## 5. The table of runs (the arm comparison is made after the run, with the 6 Dec `base` runs)\n')
s = text(20)
a = '"--out", f"{WORK}/v5_{PART}_val_analysis"]'
assert s.count(a) == 1
s = s.replace(a, '"--out", f"{WORK}/v5_{PART}60_{RERUN_ARM}_val_analysis", "--table-only"]')
put(20, s)

# ---- 22 / 23: outputs
s = text(22)
a = 'report.pack(WORK, f"v5{PART}", extra_globs=("v5_*.json",))'
assert s.count(a) == 1
put(22, s.replace(a, 'report.pack(WORK, f"v5{PART}60_{RERUN_ARM}", extra_globs=("v5_*.json",))'))
must(23, 'Download `v5det_outputs.zip`')
put(23, 'Download `v5det60_v5_outputs.zip` (weights) and `v5det60_v5_results.zip` from the **Output** tab (with '
        '`RERUN_ARM = "night"`: `v5det60_night_...`). Put them in '
        '`D:\\498R\\V5_Night_Work\\5_Kaggle_training\\kaggle\\After Train 60ep\\` (see `STEP3B_60EP_GUIDE.md`).\n')

for c in cells:
    if c['cell_type'] == 'code':
        c['outputs'], c['execution_count'] = [], None
json.dump(nb, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('wrote', OUT)
