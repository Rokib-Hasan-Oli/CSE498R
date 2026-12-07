"""Step 2 of the V5 night plan: put every night TRAINING / VAL file into one folder + zip for Kaggle.

  python build_night_data.py [--out ../3_Training_data/V5_night_data] [--zip]

Parts (each part is added only when its source exists; run again after the team finishes a labelling job):
  reader/      night YouTube plate crops, cap 4 per car (training_set_v1_cap4): ocr/ + recognition/ for
               train (v02, v06), train_hard (opt-in) and val (v01, v03, v04). Test (v05, v07, v08) is NOT copied.
               + NightLPD-BD TRAIN plate crops with texts, when the team's final label file has the train set.
  detector/nlpd/       NightLPD-BD photos + the authors' plate boxes (YOLO): train (minus photo 327, a near-copy of
                       test photo 326) and val. Test is NOT copied.
  detector/yt_frames/  4K frames of the TRAIN videos v02 / v06 (+ v09 background) that the team boxed
                       (../4_Train_frames_to_box/labels/*.txt), as full frames AND as 640 px slices
                       (slice_frames.py): plates in a 4K frame are too small at the app's 576 px input.
Writes MANIFEST.csv (every file, its source, md5). Test files of T1/T2/T3 are never copied; the leak
check (check_leaks.py) proves it.
"""
import argparse
import csv
import hashlib
import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
CAP4 = 'D:/498R/Google YT Video/Night dataset collector/training_set_v1_cap4'
NLPD = 'D:/498R/_cache/NightLPD-BD/License_Plate_Detection'
NLPD_TEXTS = 'D:/498R/Last one week Task/3_NightLPD-BD_dataset/NightLPD-BD_labels_final.csv'
NLPD_CROPS = 'D:/498R/Last one week Task/3_NightLPD-BD_dataset'
NLPD_SKIP = {('train', '327')}                    # near-copy of test 326 (checked 25 Nov 2026)
FRAMES = os.path.join(WORK, '4_Train_frames_to_box')
MAIN_YAML = 'D:/498R/dataset/recognition/data.yaml'


def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


def put(src, dst, man, source):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    man.append({'file': dst, 'source': source, 'from': src, 'md5': md5(dst)})


def reader(out, man):
    n = {}
    for split in ('train', 'train_hard', 'val'):
        rows = list(csv.DictReader(open(os.path.join(CAP4, 'ocr', split + '.csv'), encoding='utf-8-sig')))
        for r in rows:
            put(os.path.join(CAP4, 'ocr', 'images', split, r['file']),
                os.path.join(out, 'reader', 'ocr', 'images', split, r['file']), man, f'youtube_{split}')
        shutil.copy2(os.path.join(CAP4, 'ocr', split + '.csv'), os.path.join(out, 'reader', 'ocr', split + '.csv'))
        idir = os.path.join(CAP4, 'recognition', 'images', split)
        k = 0
        for f in sorted(os.listdir(idir)) if os.path.isdir(idir) else []:
            put(os.path.join(idir, f), os.path.join(out, 'reader', 'recognition', 'images', split, f), man,
                f'youtube_{split}_charboxes')
            lab = os.path.splitext(f)[0] + '.txt'
            put(os.path.join(CAP4, 'recognition', 'labels', split, lab),
                os.path.join(out, 'reader', 'recognition', 'labels', split, lab), man, f'youtube_{split}_charboxes')
            k += 1
        n[split] = (len(rows), k)
    shutil.copy2(MAIN_YAML, os.path.join(out, 'reader', 'recognition', 'classes_data.yaml'))
    # NightLPD-BD train crops with the team's texts (train set typed once), if they exist
    t = 0
    if os.path.exists(NLPD_TEXTS):
        sheet = {r['plate_id']: r for r in csv.DictReader(open(os.path.join(NLPD_CROPS, 'NightLPD-BD_plate_text_sheet.csv'),
                                                               encoding='utf-8-sig'))}
        with open(os.path.join(out, 'reader', 'ocr', 'nlpd_train.csv'), 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(['file', 'text', 'source', 'label_source'])
            for r in csv.DictReader(open(NLPD_TEXTS, encoding='utf-8-sig')):
                pid = r['item_id']
                if not pid.startswith('train_') or r.get('readable') != 'yes' or pid.split('_')[1] == '327':
                    continue
                src = os.path.join(NLPD_CROPS, sheet[pid]['crop_file'])
                f = 'nlpd_' + os.path.basename(src)
                put(src, os.path.join(out, 'reader', 'ocr', 'images', 'nlpd_train', f), man, 'nlpd_train_crop')
                w.writerow([f, r['text'], 'nightlpd_bd', 'team_typed'])
                t += 1
    print('reader:', {k: f'{a} crops, {b} with char boxes' for k, (a, b) in n.items()},
          f'| NightLPD-BD train crops with team texts: {t}' + ('' if t else ' (texts not typed yet)'))
    return n, t


def detector_nlpd(out, man):
    n = {}
    for split in ('train', 'val'):
        k = 0
        for f in sorted(os.listdir(os.path.join(NLPD, 'images', split))):
            base = f.split('_')[0]
            if (split, base) in NLPD_SKIP:
                continue
            lab = os.path.join(NLPD, 'labels', 'yolo26-detection', split, os.path.splitext(f)[0] + '.txt')
            name = f'nlpd_{split}_{base}'
            put(os.path.join(NLPD, 'images', split, f), os.path.join(out, 'detector', 'nlpd', 'images', split, name + '.jpg'),
                man, f'nlpd_{split}')
            dst = os.path.join(out, 'detector', 'nlpd', 'labels', split, name + '.txt')
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, 'w') as fh:                       # one class: plate = 0 (as the team's detectors)
                for line in open(lab, encoding='utf-8'):
                    t = line.split()
                    if len(t) >= 5:
                        fh.write('0 ' + ' '.join(t[1:5]) + '\n')
            man.append({'file': dst, 'source': f'nlpd_{split}_label', 'from': lab, 'md5': md5(dst)})
            k += 1
        n[split] = k
    print('detector nlpd:', n)
    return n


def detector_frames(out, man):
    lab_dir = os.path.join(FRAMES, 'labels')
    if not os.path.isdir(lab_dir) or not os.path.exists(os.path.join(FRAMES, 'TEAM_DONE.txt')):
        print('detector yt_frames: not added (the team has not finished boxing: ../4_Train_frames_to_box/TEAM_DONE.txt '
              'is written when they are done)')
        return 0
    sys.path.insert(0, HERE)
    from slice_frames import slice_folder
    k = 0
    for f in sorted(os.listdir(os.path.join(FRAMES, 'images'))):
        lab = os.path.join(lab_dir, os.path.splitext(f)[0] + '.txt')
        if not os.path.exists(lab):
            continue
        put(os.path.join(FRAMES, 'images', f), os.path.join(out, 'detector', 'yt_frames', 'full', 'images', 'train', f),
            man, 'yt_train_frame')
        put(lab, os.path.join(out, 'detector', 'yt_frames', 'full', 'labels', 'train', os.path.basename(lab)), man,
            'yt_train_frame_label')
        k += 1
    s = slice_folder(os.path.join(out, 'detector', 'yt_frames', 'full'), 'train',
                     os.path.join(out, 'detector', 'yt_frames', 'slices'))
    print(f'detector yt_frames: {k} boxed frames -> {s}')
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(WORK, '3_Training_data', 'V5_night_data'))
    ap.add_argument('--zip', action='store_true')
    a = ap.parse_args()
    if os.path.isdir(a.out):
        shutil.rmtree(a.out)
    man = []
    reader(a.out, man)
    detector_nlpd(a.out, man)
    detector_frames(a.out, man)
    with open(os.path.join(a.out, 'MANIFEST.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, ['file', 'source', 'from', 'md5'])
        w.writeheader()
        for m in man:
            w.writerow(dict(m, file=os.path.relpath(m['file'], a.out).replace(os.sep, '/')))
    print(len(man), 'files ->', a.out)
    if a.zip:
        z = a.out + '.zip'
        with zipfile.ZipFile(z, 'w', zipfile.ZIP_STORED) as zf:
            for d, _, fs in os.walk(a.out):
                for f in fs:
                    p = os.path.join(d, f)
                    zf.write(p, os.path.relpath(p, os.path.dirname(a.out)).replace(os.sep, '/'))
        print('zip', z, f'{os.path.getsize(z) / 2**20:.1f} MB')


if __name__ == '__main__':
    main()
