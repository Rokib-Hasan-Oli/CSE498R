"""T3 of the V5 night proof: pick 4K frames from the TEST videos at random times, for hand boxing.

  python pick_test_frames.py [--per-video 50] [--seed 498] [--out ../2_T3_detection_frames]

Why not the frames the Kaggle run saved: the run kept only frames where the model found a box, so a detection test
built from them would favour the old detector. Here each video is cut into N equal time bins and one random moment is
taken in each bin (fixed seed, so the pick can be repeated). The first and last 15 s are skipped (titles, end cards).
Frames are written as full-quality JPEG with no box and no model output (the boxing stays blind).
Output: images/<video>_t<seconds>.jpg, frames.csv (file, video_id, time_s, time), classes.txt.
"""
import argparse
import csv
import glob
import os
import random
import subprocess

DL = 'D:/498R/Google YT Video/downloads'
TEST = {                                    # video id -> start of the local file name (test split of training_set_v1)
    'v05_gulshan1_mirpur12': 'Dhaka Night Ride ASMR POV',
    'v07_gulshan_evening': 'Exploring Dhaka at Evening',
    'v08_gulshan_mirpur_dohs': 'Is This the Wildest City at Night',
}
FF = glob.glob(os.path.expandvars(r'%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*\*\bin'))


def tool(name):
    for d in FF:
        p = os.path.join(d, name + '.exe')
        if os.path.exists(p):
            return p
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-video', type=int, default=50)
    ap.add_argument('--seed', type=int, default=498)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                  '2_T3_detection_frames'))
    a = ap.parse_args()
    img_dir = os.path.join(a.out, 'images')
    os.makedirs(img_dir, exist_ok=True)
    rng = random.Random(a.seed)
    rows = []
    for vid, start in TEST.items():
        src = [f for f in glob.glob(os.path.join(DL, '*.mkv')) if os.path.basename(f).startswith(start)]
        assert len(src) == 1, (vid, src)
        dur = float(subprocess.run([tool('ffprobe'), '-v', 'error', '-show_entries', 'format=duration', '-of',
                                    'csv=p=0', src[0]], capture_output=True, text=True, check=True).stdout.strip())
        lo, hi = 15.0, dur - 15.0
        step = (hi - lo) / a.per_video
        for i in range(a.per_video):
            t = round(lo + step * i + rng.random() * step, 2)
            name = f'{vid[:3]}_t{int(t * 100):07d}.jpg'            # t in 1/100 s, e.g. v05_t0012345 = 123.45 s
            dst = os.path.join(img_dir, name)
            if not os.path.exists(dst):
                subprocess.run([tool('ffmpeg'), '-v', 'error', '-ss', f'{t:.2f}', '-i', src[0], '-frames:v', '1',
                                '-q:v', '2', '-y', dst], check=True)
            rows.append({'file': name, 'video_id': vid, 'time_s': f'{t:.2f}',
                         'time': f'{int(t // 3600):d}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}'})
        print(f'{vid}: {a.per_video} frames from {dur / 60:.1f} min', flush=True)
    with open(os.path.join(a.out, 'frames.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    open(os.path.join(a.out, 'classes.txt'), 'w').write('plate\n')
    print(len(rows), 'frames ->', img_dir)


if __name__ == '__main__':
    main()
