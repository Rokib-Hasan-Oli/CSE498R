# Training the best readers on the new dataset: Kaggle steps

The notebook trains on the Kaggle dataset **Bangla Plate Reading** (raahad/bangla-plate-reading) directly. Its data
cell cleans the labels the same way as the team's check on 22 Nov 2026 and rebuilds the checked fair and published
splits. A SHA-1 test stops the notebook if the rebuild is not exactly the checked split.

Files in `D:\498R\NewData_Training\kaggle\`:

| File | What |
|---|---|
| `newdata_kaggle.ipynb` | the notebook: data rebuild, 7 training runs on 2 GPUs, results table, outputs zip |
| `make_split_table.py`, `split_table.json` | the checked split of every image (embedded in the notebook) |
| `build_notebook.py` | rebuilds the notebook from `NewData_Training/kit` and `scripts/report.py` |
| `BanglaLPR_NewData_v1.zip` | the same cleaned data as a zip; **not needed any more** |

## 1. Open the notebook

1. kaggle.com -> **Code** -> **New Notebook** -> **File** -> **Import Notebook** -> choose `newdata_kaggle.ipynb`
   (or, in a notebook you already imported: **File** -> **Import Notebook** again to replace it with this version).
2. Right panel: **Add Input** -> search `Bangla Plate Reading` (by raahad) -> **Add**.
   `BanglaLPR NewData v1` is not used; you can remove it.
3. **Session options**: Accelerator **GPU T4 x2**, Internet **On** (needs a phone-verified account).

## 2. Quick test first (about 15-20 min)

1. In cell 0 set `FAST = True`.
2. **Run All**.
3. Check:
   - cell 2b prints `raw data: ... 8520 images`, then `fair: rebuild = the checked split (SHA-1 ... matches, 7926
     crops)` and `published: rebuild = the checked split (... 7936 crops)`, then the counts
     fair `{'train': 5976, 'val': 976, 'test': 974}` and published `{'train': 5825, 'val': 1371, 'test': 740}`;
   - the training cell prints 7 lines `[done] ... code=0` (scores near 0 in a quick test are normal);
   - the last cell prints `packed .../newdata_outputs.zip`.
4. If a cell stops with `STOP: ...` or a line says `----- <run> failed`, stop here and send a screenshot.

## 3. Full run (about 5-6 h)

1. Set `FAST = False` in cell 0.
2. **Save Version** -> **Save & Run All (Commit)**. You can close the browser; it runs on Kaggle.
3. It uses about 5-6 h of your weekly GPU quota.

## 4. After the run

1. Open the saved version -> **Output** tab -> download `newdata_outputs.zip`.
2. Put it in `D:\498R\NewData_Training\kaggle_results\` and ask Claude to check it. The numbers are checked
   against the run files before they go into any report.
3. Upload it to the team Drive (`498R / weights / newdata / <date> /`) if the team wants the weights.

## What the run gives

- Test plate exact %, character accuracy, val score and speed of each reader on the **fair** test (974 real crops
  of 268 plates, no plate seen in training), with a per-plate 95 % interval.
- A V2-style vote of the readers (which readers vote is chosen on val; test is scored once).
- char-YOLOv8n on the **published** split, with its test split into plates seen / not seen in its own train split:
  this shows how much the published split inflates scores.

## Why not train on the raw split as it is

The raw dataset's own split repeats 258 of its 659 test plate numbers in train, has 1,439 computer-made template
plates (182 of them in its test split), 549 crops that are not one complete plate, and labels 129 "চট্ট মেট্রো"
plates as "চট্টগ্রাম". The notebook still trains one model on the raw split (published) so the team can show the
difference; all other numbers use the fair split.

## What not to claim

- These scores are on this dataset's test plates. They are **not comparable** with V1/V2 numbers (our test set).
- These models must not be scored on our old test set: 214 of its 302 plates are inside this dataset.
- This dataset has no full vehicle photos, so no plate detector is trained here.
