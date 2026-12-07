"""Packs the BanglaLPR V4 engine (lpr/ code + models/ config, vocab, weights) into ../BanglaLPR_V4_engine.zip
for the Kaggle notebook. Nothing is changed or retrained: the files are copied as they are in BanglaLPR_System/V4.
Run:  python make_engine_zip.py"""
import glob
import hashlib
import os
import zipfile

V4 = r'D:\498R\BanglaLPR_System\V4'
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'BanglaLPR_V4_engine.zip')
TOP = 'BanglaLPR_V4_engine'
# slice detector for the notebook's slice pass: YOLOv8s fine-tuned on 640 px slices in the team's SAHI study
SLICE_SRC = r'D:\498R\docs\Rokib Hasna\new5\36_SAHI - Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection\After Train\github_upload\weights\paper36\MD.Rokib.Hasan.Oli\best_det_v8s_sf.pt'

README = """BanglaLPR V4 engine for Kaggle (copied from D:\\498R\\BanglaLPR_System\\V4, no new training)
lpr/       the engine code (pipeline.py = detect + read, readers.py, fusion.py, vocab.py, ...)
models/    config.json (which weights, thresholds, night rule), vocab.json (101 plate tokens), weights/
           + weights/p36_det_v8s_sf.pt = the slice-pass detector of the night notebook (team SAHI study, not used by V4)
Use:  sys.path.insert(0, '<this folder>'); from lpr.pipeline import LPRSystem; s = LPRSystem('<this folder>')
"""


def main():
    files = sorted(f for f in glob.glob(os.path.join(V4, 'lpr', '*.py')))
    files += [os.path.join(V4, 'models', 'config.json'), os.path.join(V4, 'models', 'vocab.json')]
    files += sorted(glob.glob(os.path.join(V4, 'models', 'weights', '*')))
    lines = []
    extra = {SLICE_SRC: f'{TOP}/models/weights/p36_det_v8s_sf.pt'}     # slice-pass detector (not part of V4 itself)
    with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr(f'{TOP}/README.txt', README)
        for f in files:
            arc = f'{TOP}/' + os.path.relpath(f, V4).replace(os.sep, '/')
            z.write(f, arc)
            lines.append(f'{hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]}  {os.path.getsize(f):>10}  {arc}')
        for f, arc in extra.items():
            z.write(f, arc)
            lines.append(f'{hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]}  {os.path.getsize(f):>10}  {arc}')
        z.writestr(f'{TOP}/FILES_sha256.txt', '\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('wrote', os.path.abspath(OUT), f'{os.path.getsize(OUT) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
