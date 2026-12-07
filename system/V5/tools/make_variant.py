"""Make a model folder that is V3 with some weights swapped (e.g. the night-trained detector or reader from Kaggle),
so night_test.py / night_mode_eval.py / the apps can run it next to V3 without touching V3 itself.

  python tools/make_variant.py night_r1 --detector "D:/.../night_det_night_s1/weights/best.pt"
  python tools/make_variant.py night_r1 --reader p11_chars_v8n="D:/.../night_rec_night_s2/weights/best.pt"
  python tools/make_variant.py night_r1 --add-reader night_v8n="D:/.../best.pt" [--add-imgsz 320]
  (options can be combined; run it again with the same name to rebuild the folder)

Writes variants/<name>/models/config.json + variants/<name>/models/weights/ (V3's weights are hard-linked, so they take
no extra space; new files are copied under a new name). Then:
  python tools/night_test.py nlpd --systems V3,variants/night_r1,variants/night_r1+night
The variant folder holds weights: keep it out of git (the GitHub copy has its own .gitignore).
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(HERE)


def link_or_copy(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name')
    ap.add_argument('--detector', help='new main plate detector (.pt)')
    ap.add_argument('--det-imgsz', type=int, help='image size of the new detector (default: keep V3s, 576)')
    ap.add_argument('--reader', action='append', default=[], help='NAME=file.pt: replace the weights of V3 reader NAME')
    ap.add_argument('--add-reader', action='append', default=[], help='NAME=file.pt: add a character-YOLO reader at the end')
    ap.add_argument('--add-imgsz', type=int, default=320)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(V3, 'models', 'config.json'), encoding='utf-8'))
    dst = os.path.join(V3, 'variants', a.name, 'models')
    wdir = os.path.join(dst, 'weights')
    os.makedirs(wdir, exist_ok=True)
    for f in os.listdir(os.path.join(V3, 'models', 'weights')):
        link_or_copy(os.path.join(V3, 'models', 'weights', f), os.path.join(wdir, f))
    changes = []

    def add_file(src, new_name):
        if not os.path.exists(src):
            sys.exit('not found: ' + src)
        shutil.copy2(src, os.path.join(wdir, new_name))
        return new_name

    if a.detector:
        old = cfg['detector']['file']
        cfg['detector']['file'] = add_file(a.detector, f'{a.name}_detector.pt')
        if a.det_imgsz:
            cfg['detector']['imgsz'] = a.det_imgsz
        cfg['detector']['why'] = f'variant {a.name}: {a.detector}'
        changes.append(f'detector {old} -> {a.detector}')
    names = [r['name'] for r in cfg['readers']]
    for spec in a.reader:
        nm, _, src = spec.partition('=')
        if nm not in names:
            sys.exit(f'no V3 reader called {nm}; V3 readers: {names}')
        r = cfg['readers'][names.index(nm)]
        if r['kind'] != 'charyolo' and src.endswith('.pt'):
            print(f'warning: {nm} is a {r["kind"]} reader; the new file must be the same kind')
        old = r['file']
        r['file'] = add_file(src, f'{a.name}_{nm}{os.path.splitext(src)[1]}')
        changes.append(f'reader {nm}: {old} -> {src}')
    for spec in a.add_reader:
        nm, _, src = spec.partition('=')
        cfg['readers'].append({'name': nm, 'kind': 'charyolo', 'file': add_file(src, f'{a.name}_{nm}.pt'),
                               'imgsz': a.add_imgsz, 'role': f'added by variant {a.name}'})
        changes.append(f'added reader {nm}: {src}')
    if not changes:
        sys.exit('nothing to change: give --detector, --reader or --add-reader')
    cfg['version'] = f'v3-{a.name}'
    cfg['name'] = f'BanglaLPR V3 variant {a.name}'
    cfg['variant_changes'] = changes
    json.dump(cfg, open(os.path.join(dst, 'config.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('variant', a.name, '->', os.path.dirname(dst))
    for c in changes:
        print('  ' + c)


if __name__ == '__main__':
    main()
