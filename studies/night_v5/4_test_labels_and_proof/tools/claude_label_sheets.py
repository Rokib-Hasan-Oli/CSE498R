"""Contact sheets for typing plate labels by eye (no model output on them).

Each item shows the crop twice, enlarged: as it is (top) and with CLAHE contrast (bottom), with a number and its id.
  python claude_label_sheets.py t1  -> 1_T1_YouTube_test_labels/claude_typing/sheets/t1_NN.jpg + items.csv
  python claude_label_sheets.py t2  -> Last one week Task/3_NightLPD-BD_dataset/claude_typing/sheets/t2_NN.jpg
Made 7 Dec 2026 when the user asked Claude to do the team's T1/T2 typing (see claude_typing/README.md).
"""
import csv, json, os, sys
import cv2
import numpy as np

W = 620          # width of each enlarged crop
PER = 4          # items per sheet (2 x 2)


def items_of(pack_dir, set_name):
    s = open(os.path.join(pack_dir, 'items.js'), encoding='utf-8').read()
    j = json.loads(s[s.index('{'):s.rindex('}') + 1])
    return [(i, os.path.join(pack_dir, p)) for i, p in j['sets'][set_name]['items']]


def tile(n, item_id, path):
    im = cv2.imread(path)
    h, w = im.shape[:2]
    s = W / w
    big = cv2.resize(im, (W, max(1, int(h * s))), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    lab = cv2.cvtColor(big, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(lab[..., 0])
    cl = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    head = np.full((34, W, 3), 255, np.uint8)
    cv2.putText(head, f'{n:03d}  {item_id}  ({w}x{h})', (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    gap = np.full((6, W, 3), 255, np.uint8)
    return np.vstack([head, big, gap, cl])


def sheet(tiles):
    rows = []
    for k in range(0, len(tiles), 2):
        pair = tiles[k:k + 2]
        hmax = max(t.shape[0] for t in pair)
        pair = [np.vstack([t, np.full((hmax - t.shape[0], W, 3), 255, np.uint8)]) for t in pair]
        if len(pair) == 1:
            pair.append(np.full((hmax, W, 3), 255, np.uint8))
        rows.append(np.hstack([pair[0], np.full((hmax, 12, 3), 200, np.uint8), pair[1]]))
        rows.append(np.full((14, 2 * W + 12, 3), 200, np.uint8))
    return np.vstack(rows)


def main():
    which = sys.argv[1]
    if which == 't1':
        pack = 'D:/498R/V5_Night_Work/1_T1_YouTube_test_labels/T1_youtube_pack'
        out = 'D:/498R/V5_Night_Work/1_T1_YouTube_test_labels/claude_typing'
        items = items_of(pack, 'test')
    else:
        pack = 'D:/498R/Last one week Task/3_NightLPD-BD_dataset'
        out = 'D:/498R/Last one week Task/3_NightLPD-BD_dataset/claude_typing'
        items = items_of(pack, 'valtest')
    os.makedirs(os.path.join(out, 'sheets'), exist_ok=True)
    with open(os.path.join(out, 'items.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['n', 'item_id', 'sheet'])
        for k in range(0, len(items), PER):
            name = f'{which}_{k // PER + 1:02d}.jpg'
            tiles = []
            for n, (iid, p) in enumerate(items[k:k + PER], k + 1):
                tiles.append(tile(n, iid, p))
                w.writerow([n, iid, name])
            cv2.imwrite(os.path.join(out, 'sheets', name), sheet(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(len(items), 'items ->', -(-len(items) // PER), 'sheets in', out)


if __name__ == '__main__':
    main()
