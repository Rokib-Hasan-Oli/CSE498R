"""Build a labelling pack: LABEL_PLATES.html + items.js (+ the pictures). The page works offline: double-click it.

  python make_label_pack.py nlpd  "D:/498R/Last one week Task/3_NightLPD-BD_dataset"
  python make_label_pack.py walk  <folder with the night photos of a walk> --name walk1 [--out <folder>]
  python make_label_pack.py crops <training_set_v1 folder> --name T1_youtube --out <folder>   (5 Dec 2026, V5 proof)

nlpd  uses <dataset folder>/plates_to_label/ (one picture per plate, made from the authors' boxes) and
      NightLPD-BD_plate_text_sheet.csv. Writes LABEL_PLATES.html + items.js into the dataset folder (so the page works
      in place) and NightLPD-BD_labelling_pack.zip (page + items.js + plates_to_label/, about 8 MB) to send to the team.
      Sets: valtest = val + test plates, typed by TWO people without seeing each other's work; train = train plates,
      typed once.
walk  copies every photo of the folder (long side cut to 1600 px, EXIF rotation applied; the file name is kept) to
      <out>/<name>_pack/photos/, writes the page + items.js there and zips it to <out>/<name>_pack.zip. Videos are
      listed but not packed. Keep the ORIGINAL photos for the scorer (night_test.py walk ...).

Only the Python standard library is needed (Pillow or OpenCV is used for the walk resize if present, else photos are
copied as they are). No model output is ever written into a pack: the labelling is blind.
"""
import argparse
import csv
import json
import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, 'LABEL_PLATES.html')
PHOTO = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
VIDEO = ('.mp4', '.mov', '.avi', '.mkv', '.3gp')


def write_items(folder, data):
    with open(os.path.join(folder, 'items.js'), 'w', encoding='utf-8') as f:
        f.write('// written by make_label_pack.py: the items of this labelling pack (no model output)\n')
        f.write('window.LABEL_DATA = ' + json.dumps(data, ensure_ascii=False, indent=0) + ';\n')


def zip_folder(zip_path, root, names):
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_STORED) as z:
        for rel in names:
            z.write(os.path.join(root, rel), rel.replace('\\', '/'))
    print('wrote', zip_path, f'({os.path.getsize(zip_path) / 2**20:.1f} MB)')


def plate_key(pid):
    """'val_102_p1' -> sort key (val, test, train; photo number; plate number)."""
    split, base, p = pid.split('_')
    return ({'val': 0, 'test': 1, 'train': 2}.get(split, 3), int(base) if base.isdigit() else 10**9, int(p[1:]))


def nlpd(folder):
    sheet = os.path.join(folder, 'NightLPD-BD_plate_text_sheet.csv')
    rows = list(csv.DictReader(open(sheet, encoding='utf-8-sig')))
    miss = [r['plate_id'] for r in rows if not os.path.exists(os.path.join(folder, r['crop_file']))]
    if miss:
        sys.exit(f'{len(miss)} plate pictures are missing, e.g. {miss[:3]}')
    rows.sort(key=lambda r: plate_key(r['plate_id']))
    vt = [[r['plate_id'], r['crop_file']] for r in rows if r['split'] in ('val', 'test')]
    tr = [[r['plate_id'], r['crop_file']] for r in rows if r['split'] == 'train']
    data = {'title': 'NightLPD-BD night plates', 'mode': 'crop',
            'sets': {'valtest': {'label': f'val + test plates ({len(vt)}): two people, blind', 'items': vt},
                     'train': {'label': f'train plates ({len(tr)}): one person', 'items': tr}}}
    shutil.copy2(PAGE, os.path.join(folder, 'LABEL_PLATES.html'))
    write_items(folder, data)
    print(f'items.js: valtest {len(vt)}, train {len(tr)} plates')
    names = ['LABEL_PLATES.html', 'items.js'] + [r['crop_file'] for r in rows]
    zip_folder(os.path.join(folder, 'NightLPD-BD_labelling_pack.zip'), folder, names)


def resize_copy(src, dst, long_side=1600):
    try:
        from PIL import Image, ImageOps
        im = ImageOps.exif_transpose(Image.open(src)).convert('RGB')
        im.thumbnail((long_side, long_side))
        im.save(dst, quality=90)
        return
    except ImportError:
        pass
    try:
        import cv2
        img = cv2.imread(src)                       # OpenCV applies the EXIF rotation when it reads a JPEG
        if img is not None:
            h, w = img.shape[:2]
            s = min(1.0, long_side / max(h, w))
            if s < 1:
                img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return
    except ImportError:
        pass
    shutil.copy2(src, dst)


def walk(src, name, out):
    files = sorted(f for f in os.listdir(src) if f.lower().endswith(PHOTO))
    vids = sorted(f for f in os.listdir(src) if f.lower().endswith(VIDEO))
    if not files:
        sys.exit('no photos in ' + src)
    pack = os.path.join(out, f'{name}_pack')
    os.makedirs(os.path.join(pack, 'photos'), exist_ok=True)
    items = []
    for i, f in enumerate(files, 1):
        stem = os.path.splitext(f)[0] + '.jpg'
        resize_copy(os.path.join(src, f), os.path.join(pack, 'photos', stem))
        items.append([f, 'photos/' + stem])
        if i % 50 == 0:
            print(f'  {i}/{len(files)} photos', flush=True)
    data = {'title': f'{name} night photos', 'mode': 'photo',
            'sets': {name: {'label': f'{name}: {len(items)} photos, two people, blind', 'items': items}}}
    shutil.copy2(PAGE, os.path.join(pack, 'LABEL_PLATES.html'))
    write_items(pack, data)
    print(f'{len(items)} photos packed' + (f'; {len(vids)} videos not packed: {", ".join(vids[:5])}' if vids else ''))
    names = ['LABEL_PLATES.html', 'items.js'] + [it[1] for it in items]
    zip_folder(os.path.join(out, f'{name}_pack.zip'), pack, names)


def crops(src, name, out):
    """Night YouTube crops (added 5 Dec 2026 for the V5 proof): <src> = a training_set folder with ocr/test.csv and
    ocr/val.csv. Only the picture is packed; the label column is never written into the pack (blind typing)."""
    pack = os.path.join(out, f'{name}_pack')
    os.makedirs(os.path.join(pack, 'crops'), exist_ok=True)
    sets_, names = {}, ['LABEL_PLATES.html', 'items.js']
    for split, who in (('test', 'two people, blind'), ('val', 'two people, blind')):
        rows = list(csv.DictReader(open(os.path.join(src, 'ocr', split + '.csv'), encoding='utf-8-sig')))
        items = []
        for r in sorted(rows, key=lambda r: r['file']):           # md5 names: cars are mixed, not in video order
            shutil.copy2(os.path.join(src, 'ocr', 'images', split, r['file']), os.path.join(pack, 'crops', r['file']))
            items.append([r['file'], 'crops/' + r['file']])
            names.append('crops/' + r['file'])
        sets_[split] = {'label': f'{split} crops ({len(items)}): {who}', 'items': items}
    data = {'title': f'{name}: night YouTube plate crops', 'mode': 'crop', 'sets': sets_}
    shutil.copy2(PAGE, os.path.join(pack, 'LABEL_PLATES.html'))
    write_items(pack, data)
    print(', '.join(f'{k} {len(v["items"])}' for k, v in sets_.items()), 'crops packed')
    zip_folder(os.path.join(out, f'{name}_pack.zip'), pack, names)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('kind', choices=['nlpd', 'walk', 'crops'])
    ap.add_argument('folder')
    ap.add_argument('--name', default='walk1')
    ap.add_argument('--out', default=None, help='walk: where the pack goes (default: next to the photo folder)')
    a = ap.parse_args()
    if a.kind == 'nlpd':
        nlpd(a.folder)
    elif a.kind == 'crops':
        crops(a.folder, a.name, a.out or os.path.dirname(os.path.abspath(a.folder)))
    else:
        walk(a.folder, a.name, a.out or os.path.dirname(os.path.abspath(a.folder)))


if __name__ == '__main__':
    main()
