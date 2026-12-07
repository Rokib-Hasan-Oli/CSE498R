"""Build kaggle/newdata_kaggle.ipynb: the 7 new-dataset training runs on Kaggle (GPU T4 x2).

The notebook writes the kit files (NewData_Training/kit = snapshot of docs/_kit/lprkit + p34_svtrv2.py) and
scripts/report.py into /kaggle/working, rebuilds data/fair + data/published from the RAW Kaggle dataset
"Bangla Plate Reading" (raahad/bangla-plate-reading) with the same cleaning as scripts/build_data.py and the audited
split (embedded from kaggle/split_table.json, checked by SHA-1), into /tmp (not saved as notebook output), trains
on both GPUs, writes results/RESULTS.md and newdata_outputs.zip.
Usage: python make_split_table.py && python build_notebook.py
"""
import json
import os
import sys

sys.path.insert(0, 'D:/498R/docs/_kit')
import nbtools as nbt  # noqa: E402

R = 'D:/498R/NewData_Training'
KIT_FILES = ['common.py', 'vocab.py', 'metrics.py', 'report.py', 'det.py', 'rec.py', 'seq.py', 'p34_svtrv2.py']


def writefile(src, target):
    return nbt.code(f'%%writefile {target}\n' + open(src, encoding='utf-8').read())


cells = [nbt.md('''
# BanglaLPR: the team's best plate readers trained on the new dataset (Kaggle, GPU T4 x2)

Data: the Kaggle dataset **Bangla Plate Reading** (raahad/bangla-plate-reading), attached as Input. Cell 2 cleans
it exactly like the team's check on 22 Nov 2026 (`NewData_Training/README.md`: Bangla class names, 549 crops that
are not one BRTA plate removed, চট্টগ্রাম -> চট্ট on 129 "চট্ট মেট্রো" plates, synthetic template plates in train
only) and rebuilds the checked split; a SHA-1 test proves it is the same split. Two splits:
- **fair**: no plate number in two splits, val/test are real plates only. **All 7 readers train here.**
- **published**: the dataset's own split (258 of its 659 test plate numbers are also in its train split). Only
  char-YOLOv8n trains here, to measure how much the leaky split inflates the score.

| GPU | Runs (one after the other) |
|---|---|
| 0 | char-YOLOv8n (fair) -> LPNR char-YOLO12n 640 px (fair) |
| 1 | char-YOLOv8n (published) -> char-YOLOv10n -> CRNN -> SVTRv2-T -> SVTRv2-S (fair) |

**Before running:** Add Input -> **Bangla Plate Reading** (the upload `BanglaLPR NewData v1` is no longer needed);
Session options ->
Accelerator **GPU T4 x2**, Internet **On**. First run with `FAST = True` (about 15-20 min) to check every cell, then
set `FAST = False` and **Save Version -> Save & Run All (Commit)** (about 5-6 h). Download `newdata_outputs.zip`
from the Output tab.
'''),
         nbt.code('''
# ===== 0. Setup =====================================================================================================
# FAST = True  -> quick test (1 epoch, ~3 % of the images, a few test images). The numbers mean NOTHING; it only
#                 proves that every cell works. Then set FAST = False and use Save Version -> Save & Run All.
FAST = False
import os, sys, json, glob, time, subprocess, shutil, csv
WORK = os.environ.get("LPR_WORK", "/kaggle/working")
KIT = f"{WORK}/lprkit"; RUNS = f"{WORK}/runs"
DATA = "/tmp/newdata" if os.path.exists("/kaggle") else f"{WORK}/data"     # not saved as notebook output
os.makedirs(KIT, exist_ok=True); os.makedirs(RUNS, exist_ok=True); sys.path.insert(0, KIT)
os.environ["LPR_WORK"] = WORK
!pip -q install ultralytics==8.4.170 gdown
import torch
print("torch", torch.__version__, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
if not os.environ.get("LPR_LOCAL_TEST"):
    assert torch.cuda.device_count() >= 2, "Session options -> Accelerator: GPU T4 x2 (and Internet: On)"
G0, G1 = (0, 1) if torch.cuda.device_count() >= 2 else (0, 0)   # one queue per GPU; a single GPU runs them in turn
E = lambda full, fast=1: fast if FAST else full                   # epochs: full run vs quick test
FR = 0.03 if FAST else 1.0                                         # fraction of the training images
print("=" * 100)
print("QUICK TEST (FAST = True): numbers mean NOTHING. Set FAST = False and Save & Run All for the real results."
      if FAST else "FULL RUN (FAST = False): about 5-6 h. A training job that ends after a few minutes FAILED:\\n"
      "read the '----- ... failed' lines below the training cell and logs/<run>.log.")
print("=" * 100)
'''),
         nbt.md('## 1. The team kit (same code as the local tests) and the report script')]
for f in KIT_FILES:
    cells.append(writefile(f'{R}/kit/{f}', f'/kaggle/working/lprkit/{f}'))
cells.append(writefile(f'{R}/scripts/report.py', '/kaggle/working/lprkit/report_newdata.py'))
SPLIT_JSON = open(f'{R}/kaggle/split_table.json', encoding='utf-8').read()
assert "'''" not in SPLIT_JSON and '\\' not in SPLIT_JSON
cells += [nbt.md('## 2. Data: the RAW Kaggle dataset "Bangla Plate Reading" -> the checked fair and published splits\n\n'
                 'The next cell holds the checked split of every image (made on 22 Nov 2026 by '
                 '`NewData_Training/kaggle/make_split_table.py`). Do not edit it.'),
          nbt.code('# ===== 2a. The checked split (do not edit) ==========================================================\n'
                   "SPLIT = json.loads(r'''" + SPLIT_JSON + "''')\n"
                   'print(SPLIT["rows"], "images in the checked split table")'),
          nbt.code('''
# ===== 2b. Clean the raw labels and rebuild both splits (into /tmp) ================================================
import gzip, base64, hashlib, yaml
import vocab


def find_raw():
    root = os.environ.get("RAW_ROOT")                                         # local test
    if root and os.path.exists(f"{root}/data.yaml"):
        return root
    for y in sorted(glob.glob("/kaggle/input/**/data.yaml", recursive=True)):
        d = os.path.dirname(y)
        if (os.path.exists(f"{d}/classes.json") and os.path.isdir(f"{d}/images/train")
                and os.path.isdir(f"{d}/labels/train")):
            return d
    for z in glob.glob("/kaggle/input/**/archive.zip", recursive=True):       # zip not unpacked by Kaggle
        import zipfile
        zipfile.ZipFile(z).extractall("/tmp/raw_src")
        return "/tmp/raw_src"
    raise FileNotFoundError("STOP: Add Input -> the Kaggle dataset 'Bangla Plate Reading' (raahad/bangla-plate-reading)")


RAW = find_raw()
NAMES = yaml.safe_load(open(f"{RAW}/data.yaml", encoding="utf-8"))["names"]
NAMES = [str(NAMES[i]) for i in range(len(NAMES))]                       # digit names are ints in data.yaml
NAME_FIX = {"Coxs-Bazar": "Cox-s-Bazar", "Panchagarh": "panchagarh"}      # spellings missing from the BLPD map
n_raw = sum(len(os.listdir(f"{RAW}/images/{sp}")) for sp in ("train", "val", "test"))
print("raw data:", RAW, "|", n_raw, "images (the checked version has 8520)")
CLASSES = SPLIT["classes"]
CID = {c: i for i, c in enumerate(CLASSES)}
TABLE = [l.split("\\t") for l in gzip.decompress(base64.b64decode(SPLIT["table_gz_b64"])).decode("utf-8").splitlines()]
CHATTO, CHATTOGRAM = vocab.N("চট্ট"), vocab.N("চট্টগ্রাম")


def read_label(sp, f):
    boxes = []
    for line in open(f"{RAW}/labels/{sp}/{os.path.splitext(f)[0]}.txt", encoding="utf-8"):
        p = line.split()
        if len(p) != 5:
            continue
        n = NAMES[int(p[0])]
        tok = vocab.canon("blpd", NAME_FIX.get(n, n))
        if tok is None:
            continue
        x, y, w, h = map(float, p[1:])
        boxes.append([tok, x, y, w, h])
    if any(b[0] == vocab.METRO for b in boxes) and any(b[0] == CHATTOGRAM for b in boxes):
        for b in boxes:                                   # the plate prints "চট্ট মেট্রো" (checked on the crops)
            if b[0] == CHATTOGRAM:
                b[0] = CHATTO
    text, valid = vocab.plate_text([[t, x - w / 2, y - h / 2, x + w / 2, y + h / 2] for t, x, y, w, h in boxes])
    return boxes, text, valid


def build_all():
    rows = {v: {sp: [] for sp in ("train", "val", "test")} for v in ("fair", "published")}
    bad = missing = 0
    for osp, f, name, fair, pub, syn in TABLE:
        if not os.path.exists(f"{RAW}/images/{osp}/{f}"):
            missing += 1
            continue
        boxes, text, valid = read_label(osp, f)
        bad += not valid
        for v, sp in (("fair", None if fair == "-" else fair), ("published", osp if pub == "1" else None)):
            if sp is None:
                continue
            root = f"{DATA}/{v}"
            img = f"{root}/recognition/images/{sp}/{name}"
            for d in (f"{root}/recognition/images/{sp}", f"{root}/recognition/labels/{sp}", f"{root}/ocr/images/{sp}"):
                os.makedirs(d, exist_ok=True)
            shutil.copyfile(f"{RAW}/images/{osp}/{f}", img)
            with open(f"{root}/recognition/labels/{sp}/{name[:-4]}.txt", "w", encoding="utf-8") as fh:
                fh.write("".join(f"{CID[t]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\\n" for t, x, y, w, h in boxes))
            try:
                os.link(img, f"{root}/ocr/images/{sp}/{name}")
            except OSError:
                shutil.copyfile(img, f"{root}/ocr/images/{sp}/{name}")
            rows[v][sp].append(dict(file=name, text=text, tokens=" ".join(vocab.text_tokens(text)),
                                    source=f.split("__")[0], label_source="synthetic" if syn == "1" else "human",
                                    orig_split=osp, orig_file=f))
    assert missing == 0, f"STOP: {missing} images of the checked split are not in {RAW}: another dataset version"
    assert bad == 0, f"STOP: {bad} label files do not give one BRTA plate: another dataset version"
    for v in rows:
        root = f"{DATA}/{v}"
        lines = []
        for sp, rs in rows[v].items():
            with open(f"{root}/ocr/{sp}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rs[0].keys()))
                w.writeheader()
                w.writerows(rs)
            lines += [f"{sp}\\t{r['file']}\\t{r['text']}" for r in rs]
        sha = hashlib.sha1("\\n".join(sorted(lines)).encode("utf-8")).hexdigest()
        assert sha == SPLIT["check"][v]["sha1"], f"STOP: the {v} rebuild differs from the checked split"
        print(f"{v}: rebuild = the checked split (SHA-1 {sha[:12]} matches, {len(lines)} crops)")
        with open(f"{root}/classes_recognition.txt", "w", encoding="utf-8") as fh:
            fh.write("\\n".join(CLASSES) + "\\n")
        json.dump(dict(classes=CLASSES, kind={c: vocab.KIND[c] for c in CLASSES},
                       english={c: vocab.ENGLISH.get(c, c) for c in CLASSES}),
                  open(f"{root}/vocab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        with open(f"{root}/recognition/data.yaml", "w", encoding="utf-8") as fh:
            fh.write(f"path: {root}/recognition\\ntrain: images/train\\nval: images/val\\ntest: images/test\\n"
                     f"nc: {len(CLASSES)}\\nnames:\\n" + "".join(f'  {i}: "{c}"\\n' for i, c in enumerate(CLASSES)))
        tt = {sp: {vocab.norm_text(r["text"]) for r in rs} for sp, rs in rows[v].items()}
        counts = {sp: len(rs) for sp, rs in rows[v].items()}
        leak = dict(test_plates=len(tt["test"]), test_plates_also_in_train=len(tt["test"] & tt["train"]))
        json.dump(dict(version=f"newdata-{v}-1", source=RAW, counts=counts, leakage=leak),
                  open(f"{root}/dataset_manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{v:10s} {counts} | test plates also in train: {leak['test_plates_also_in_train']} of "
              f"{leak['test_plates']}")


if not all(os.path.exists(f"{DATA}/{v}/dataset_manifest.json") for v in ("fair", "published")):
    shutil.rmtree(DATA, ignore_errors=True)
    build_all()
else:
    print("data already built in", DATA)
ROOTS = {v: f"{DATA}/{v}" for v in ("fair", "published")}
YAML = {v: f"{ROOTS[v]}/recognition/data.yaml" for v in ROOTS}
import common
common.save_json(dict(common.env_info(), data=RAW, data_version="newdata-1, rebuilt from the raw dataset"),
                 f"{WORK}/environment.json")
'''),
          nbt.md("## 3. SVTRv2: the authors' code (OpenOCR, pinned commit) and their English weights"),
          nbt.code('''
# ===== 3. SVTRv2 setup ==============================================================================================
OCRD = os.environ.get("OPENOCR_DIR") or "/tmp/openocr"
r = subprocess.run([sys.executable, f"{KIT}/p34_svtrv2.py", "setup", "--dir", OCRD, "--fetch", "T", "S"],
                   capture_output=True, encoding="utf-8", errors="replace")
print(r.stdout[-2000:], r.stderr[-1500:])
assert r.returncode == 0, "STOP: OpenOCR could not be cloned (is Internet on?)"
'''),
          nbt.md('## 4. Train (both GPUs at once; each GPU runs its queue in order)'),
          nbt.code('''
# ===== 4. Train =====================================================================================================
PY = sys.executable
OCRMAX = ["--ocr-max", "40"] if FAST else []


def ENV(v, **kw):
    return dict({"DATASET_ROOT": ROOTS[v], "LPR_NO_DOWNLOAD": "1", "OPENOCR_DIR": OCRD}, **kw)


def REC(v, name, model, epochs, imgsz=320, batch=32, hours=None):
    cmd = [PY, f"{KIT}/rec.py", "--data", YAML[v], "--model", model, "--name", name, "--project", f"{RUNS}/{v}",
           "--epochs", E(epochs), "--imgsz", imgsz, "--batch", batch, "--fraction", FR, *OCRMAX,
           *(["--max-hours", hours] if hours and not FAST else [])]
    return (f"{v}_{name}", None, cmd, ENV(v))


def CRNN():
    cmd = [PY, f"{KIT}/seq.py", "--model", "crnn", "--name", "crnn", "--project", f"{RUNS}/fair", "--epochs", E(60),
           *(["--max-test", "40", "--real-fraction", "0.1"] if FAST else [])]
    return ("fair_crnn", None, cmd, ENV("fair"))


def SVTR(size):
    name = f"svtrv2_{size.lower()}_msr"
    cmd = [PY, f"{KIT}/p34_svtrv2.py", "train", "--size", size, "--pretrained", "--name", name, "--project",
           f"{RUNS}/fair", "--epochs", E(60), *(["--fraction", 0.05, "--max-test", 40] if FAST else ["--max-hours", 1.75])]
    return (f"fair_{name}", None, cmd, ENV("fair"))


def on(gpu, job):
    return (job[0], gpu, [str(c) for c in job[2]], job[3])


JOBS = [on(G0, REC("fair", "chars_v8n", "yolov8n.pt", 70, hours=1.5)),
        on(G0, REC("fair", "lpnr_v12n", "yolo12n.pt", 70, imgsz=640, batch=16, hours=4)),
        on(G1, REC("published", "chars_v8n", "yolov8n.pt", 70, hours=1.5)),
        on(G1, REC("fair", "chars_v10n", "yolov10n.pt", 70, hours=1.5)),
        on(G1, CRNN()), on(G1, SVTR("T")), on(G1, SVTR("S"))]
t0 = time.time()
codes = common.run_on_gpus(JOBS, f"{WORK}/logs")
print(f"training wall time {(time.time() - t0) / 3600:.2f} h")
for n, c in codes.items():
    v, run = n.split("_", 1)
    done = os.path.exists(f"{RUNS}/{v}/{run}/results.json")
    if c != 0 and done:
        print(f"note: {n} wrote its results.json, then exited with code {c} (a crash while closing; results kept)")
    elif c != 0 or not done:
        print(f"----- {n} failed (code {c}, results.json {'found' if done else 'MISSING'}); last lines of logs/{n}.log:")
        print(common.tail(f"{WORK}/logs/{n}.log", 25))
json.dump(codes, open(f"{WORK}/logs/exit_codes.json", "w"), indent=1)
'''),
          nbt.md('## 5. Results table, V2-style vote, published-split leak check'),
          nbt.code('''
# ===== 5. Report ====================================================================================================
env = dict(os.environ, NDT_KIT=KIT, NDT_RUNS=RUNS, NDT_OUT=f"{WORK}/results", NDT_DATA=DATA, PYTHONIOENCODING="utf-8")
r = subprocess.run([sys.executable, f"{KIT}/report_newdata.py"], env=env, capture_output=True, encoding="utf-8",
                   errors="replace")
print(r.stdout[-6000:], r.stderr[-3000:])
'''),
          nbt.md('## 6. Outputs zip (all runs with weights, results, logs)'),
          nbt.code('''
# ===== 6. Pack ======================================================================================================
import zipfile
out = f"{WORK}/newdata_outputs.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for top in ("runs", "results", "logs"):
        for dp, _, fs in os.walk(f"{WORK}/{top}"):
            for f in fs:
                p = os.path.join(dp, f)
                z.write(p, os.path.relpath(p, WORK))
    for f in ("environment.json",):
        if os.path.exists(f"{WORK}/{f}"):
            z.write(f"{WORK}/{f}", f)
print("packed", out, f"{os.path.getsize(out) / 1e6:.1f} MB")
'''),
          nbt.md('Download `newdata_outputs.zip` from the **Output** tab and put it in '
                 '`D:\\\\498R\\\\NewData_Training\\\\kaggle_results\\\\` so the results can be checked.')]

nb = nbt.notebook(cells)
nbt.save(nb, f'{R}/kaggle/newdata_kaggle.ipynb')
print('written', f'{R}/kaggle/newdata_kaggle.ipynb', len(cells), 'cells')
