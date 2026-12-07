"""Night plate collector (core code of night_plates_kaggle.ipynb; the notebook builder copies this file into a cell).

video (4K AV1 from YouTube) --ffmpeg--> one frame every EVERY_SEC seconds
  -> BanglaLPR V4 engine (team weights, no new training): plate detector + dark zoom + retry, night reading (vote10)
  -> optional tile pass: the same detector on 2x2 tiles of the 4K frame, for far / small plates
  -> optional slice pass (SAHI): slice-fine-tuned YOLOv8s on 640 px slices; its extra boxes kept only if the readers agree
  -> per frame with plates: 4K frame, YOLO label file, marked frame (numbered boxes), plate crops, readings
  -> plates.csv, records.jsonl, review.html (checking page with notes), two zips
"""
import csv
import glob
import json
import os
import queue
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.request
import zipfile

import cv2
import numpy as np

STATUS_COLOURS = {'verified': (60, 180, 60), 'likely': (0, 165, 255), 'review': (60, 60, 230)}


# ------------------------------------------------------------------------------------------------ ffmpeg
def _can_decode_av1(ff):
    try:
        out = subprocess.run([ff, '-hide_banner', '-decoders'], capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return False
    return 'libdav1d' in out or 'libaom-av1' in out


def get_ffmpeg(work_dir, ffmpeg=None, ffprobe=None):
    """ffmpeg + ffprobe that can decode AV1 (YouTube 4K is AV1 or VP9). The system ffmpeg first; if it has no AV1
    decoder, a static Linux build is downloaded (BtbN GitHub build, then johnvansickle.com)."""
    ff, fp = ffmpeg or shutil.which('ffmpeg'), ffprobe or shutil.which('ffprobe')
    if ff and fp and _can_decode_av1(ff):
        return ff, fp
    print('System ffmpeg cannot decode AV1 -> downloading a static ffmpeg build ...')
    urls = ['https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz',
            'https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz']
    d = os.path.join(work_dir, 'ffmpeg_static')
    for u in urls:
        try:
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
            tar = os.path.join(d, 'ffmpeg.tar.xz')
            urllib.request.urlretrieve(u, tar)
            with tarfile.open(tar) as t:
                try:
                    t.extractall(d, filter='data')
                except TypeError:                      # Python without extraction filters
                    t.extractall(d)
            ffs = glob.glob(os.path.join(d, '**', 'ffmpeg'), recursive=True)
            fps_ = glob.glob(os.path.join(d, '**', 'ffprobe'), recursive=True)
            if ffs and fps_:
                for f in (ffs[0], fps_[0]):
                    os.chmod(f, 0o755)
                if _can_decode_av1(ffs[0]):
                    return ffs[0], fps_[0]
        except Exception as e:                         # network error, moved file, ...
            print('  ', u, 'failed:', e)
    raise RuntimeError('No ffmpeg with an AV1 decoder. Convert the video to H.264 MP4 on your PC (see the guide).')


def probe(ffprobe, path):
    """(width, height, fps, duration_s, codec) of the first video stream"""
    out = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=width,height,r_frame_rate,avg_frame_rate,codec_name:format=duration', '-of', 'json',
                          path], capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j['streams'][0]

    def rate(r):
        try:
            a, b = r.split('/')
            return float(a) / float(b) if float(b) else 0.0
        except Exception:
            return 0.0
    fps = rate(s.get('avg_frame_rate', '')) or rate(s.get('r_frame_rate', '')) or 30.0
    return int(s['width']), int(s['height']), fps, float(j.get('format', {}).get('duration', 0) or 0), s.get('codec_name')


def sampled_frames(ffmpeg, path, w, h, fps, every_s, start_s=0.0, end_s=None, log_path=None):
    """Yields (frame_number, BGR frame) for one frame every `every_s` seconds. ffmpeg decodes in its own process and
    a reader thread keeps up to 3 frames ready, so decoding and plate reading overlap."""
    step = max(1, int(round(fps * every_s)))
    first = int(round(start_s * fps))
    cmd = [ffmpeg, '-v', 'error', '-nostdin']
    if start_s:
        cmd += ['-ss', f'{start_s:.3f}']
    cmd += ['-i', path]
    if end_s:
        cmd += ['-t', f'{max(0.1, end_s - start_s):.3f}']
    # keep frames n = 0, step, 2*step ... ; setpts keeps the output timestamps dense (no duplicated frames)
    cmd += ['-an', '-sn', '-dn', '-vf', f'select=not(mod(n\\,{step})),setpts=N/FRAME_RATE/TB',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1']
    err = open(log_path or os.devnull, 'w')
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=0)
    q = queue.Queue(maxsize=3)
    size = w * h * 3

    def pump():
        # readinto a fresh frame buffer: a pipe gives 4-64 KB per call, and read(n) would allocate n bytes every
        # call (25 MB for a 4K frame) -> 14x slower in the local test
        k = 0
        try:
            while True:
                buf = bytearray(size)
                mv, pos = memoryview(buf), 0
                while pos < size:
                    got = p.stdout.readinto(mv[pos:])
                    if not got:
                        break
                    pos += got
                if pos < size:
                    break
                q.put((first + k * step, np.frombuffer(buf, np.uint8).reshape(h, w, 3)))
                k += 1
        finally:
            q.put(None)
    threading.Thread(target=pump, daemon=True).start()
    try:
        while True:
            item = q.get()
            if item is None:
                break
            yield item
    finally:
        if p.poll() is None:
            p.kill()
        p.wait()
        err.close()


# ------------------------------------------------------------------------------------------------ plates
def _ios(a, b):
    """intersection over the smaller box: a tile box of a plate V4 already found overlaps it almost fully even when
    the two boxes differ in size (IoU alone missed such duplicates in the test frames)"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    s = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix / s if s > 0 else 0.0


def tiles(img, nx=2, ny=2, overlap=0.15):
    h, w = img.shape[:2]
    tw, th = int(w / (nx - (nx - 1) * overlap)), int(h / (ny - (ny - 1) * overlap))
    for iy in range(ny):
        for ix in range(nx):
            x0, y0 = min(w - tw, int(ix * tw * (1 - overlap))), min(h - th, int(iy * th * (1 - overlap)))
            yield x0, y0, img[y0:y0 + th, x0:x0 + tw]


def slices(img, size=640, overlap=0.2):
    """size x size windows over the whole frame, overlapping by `overlap` (SAHI slicing)"""
    h, w = img.shape[:2]
    step = int(size * (1 - overlap))
    xs = sorted(set(list(range(0, max(1, w - size), step)) + [max(0, w - size)]))
    ys = sorted(set(list(range(0, max(1, h - size), step)) + [max(0, h - size)]))
    for y0 in ys:
        for x0 in xs:
            yield x0, y0, img[y0:y0 + size, x0:x0 + size]


SLICE_WEIGHTS = 'p36_det_v8s_sf.pt'     # YOLOv8s fine-tuned on 640 px slices (team's SAHI study), in models/weights


class PlateReader:
    """BanglaLPR V4 on one video frame.
    Plate finding, in three passes (a later box is kept only if it does not cover a kept box: intersection / smaller
    box < 0.5):
      1. V4's own detect(): main detector, retry on a miss, dark zoom on dark frames          found_by = 'V4'
      2. tile pass: the dark-zoom detector (p18 at 960) on 2x2 tiles of the 4K frame         found_by = 'tile pass'
      3. slice pass (SAHI): the slice-fine-tuned YOLOv8s on 640 px slices of the full 4K frame (20 % overlap)
                                                                                              found_by = 'slice pass'
         A slice-pass box is kept only if it is plate-shaped (width <= 420 px, width / height 0.9 - 3.5) AND the
         readers agree on it (model status verified or likely). Why: on 60 real Gulshan 4K frames (4 Dec 2026) the
         slice boxes the other passes missed were shop signs, trees, buildings and tiny blurred plates; the readers
         still gave a "whole plate" text for them, but every one had status "review". On labelled night photos
         tiled to 4K size, the slice pass found more plates (89.7 % vs 85.8 % of 436; detector_check/).
    Reading = V4 read_crops() with night=True -> the night rule of its config (vote10, chosen on val)."""

    def __init__(self, engine_dir, night=True, tile_pass=True, max_plates=12, tile_conf=0.25,
                 slice_pass=False, slice_conf=0.25, slice_size=640, slice_overlap=0.2):
        import sys
        if engine_dir not in sys.path:
            sys.path.insert(0, engine_dir)
        from lpr.pipeline import LPRSystem, PlateDetector, crop
        self.crop = crop
        self.s = LPRSystem(engine_dir)
        self.night, self.tile_pass, self.max_plates, self.tile_conf = night, tile_pass, max_plates, tile_conf
        self.tile_det = self.s.dark_zoom[0] if self.s.dark_zoom else self.s.detector
        self.slice_det = None
        if slice_pass:
            wfile = os.path.join(engine_dir, 'models', 'weights', SLICE_WEIGHTS)
            if not os.path.exists(wfile):
                raise FileNotFoundError(f'{wfile} is missing: use the new BanglaLPR_V4_engine.zip (it has the '
                                        f'slice detector) or set SLICE_PASS = False')
            self.slice_det = PlateDetector(SLICE_WEIGHTS, slice_size, slice_conf, None, os.path.dirname(wfile))
        self.slice_size, self.slice_overlap = slice_size, slice_overlap

    @staticmethod
    def _add(boxes, extra):
        for b in sorted(extra, key=lambda x: -x[4]):
            if all(_ios(b, k) < 0.5 for k in boxes):
                boxes.append(b)

    def find(self, img):
        boxes = [(*map(float, b[:5]), 'V4') for b in self.s.detect(img, night=self.night)]
        info = {'light': round(self.s._scene, 1), 'dark_zoom': bool(self.s._zoom_ran), 'retry': self.s._retried}
        if self.tile_pass:
            extra = []
            for x0, y0, t in tiles(img):
                extra += [(b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0, float(b[4]), 'tile pass')
                          for b in self.tile_det.detect(t, conf=self.tile_conf)]
            self._add(boxes, extra)
        if self.slice_det is not None:
            extra = []
            for x0, y0, t in slices(img, self.slice_size, self.slice_overlap):
                for b in self.slice_det.detect(t):
                    bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
                    if bw <= 420 and bh > 0 and 0.9 <= bw / bh <= 3.5:
                        extra.append((b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0, float(b[4]), 'slice pass'))
            self._add(boxes, extra)
        return boxes, info

    def __call__(self, img):
        boxes, info = self.find(img)
        boxes = [b for b in boxes if self.crop(img, b).size]
        raw, crops = [], []
        for b in boxes:
            c = self.crop(img, b)
            raw.append(c)
            if self.s.up_h and c.shape[0] < self.s.up_h:      # tiny plate: x2 bicubic before reading (as V4 does)
                c = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            crops.append(c)
        reads = self.s.read_crops(crops, night=self.night) if crops else []
        keep = [k for k, (b, r) in enumerate(zip(boxes, reads))
                if b[5] != 'slice pass' or (r.get('valid') and r.get('status') in ('verified', 'likely'))]
        info['slice_dropped'] = len(boxes) - len(keep)
        keep = keep[:self.max_plates]
        return [boxes[k] for k in keep], [raw[k] for k in keep], [reads[k] for k in keep], info


# ------------------------------------------------------------------------------------------------ saving
def _imwrite(path, img, q=90):
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        buf.tofile(path)


def mark_frame(img, boxes, reads, width=1600):
    s = width / img.shape[1]
    out = cv2.resize(img, (width, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    for k, (b, r) in enumerate(zip(boxes, reads), 1):
        x1, y1, x2, y2 = [int(round(v * s)) for v in b[:4]]
        c = STATUS_COLOURS.get(r['status'], (200, 200, 200))
        cv2.rectangle(out, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), c, 3)
        label = str(k)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        ly = y1 - 8 if y1 - th - 14 > 0 else y2 + th + 14
        cv2.rectangle(out, (x1 - 3, ly - th - 6), (x1 + tw + 7, ly + 6), c, -1)
        cv2.putText(out, label, (x1 + 2, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def fmt_time(t):
    t = int(round(t))
    return f'{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}' if t >= 3600 else f'{t // 60:02d}:{t % 60:02d}'


def run_video(reader, ffmpeg, ffprobe, video, out_dir, every_s=1.0, start_s=0.0, end_s=None,
              save_full_frames=True, resume=True, print_every=25, stop_at=None):
    """Main loop. Writes into out_dir: frames_4k/, labels_yolo/, frames_marked/, plates/, records.jsonl.
    stop_at: time.time() value; reading stops there (Kaggle time limit) and info['stopped_at_s'] says where.
    Returns (frame records, run info)."""
    w, h, fps, dur, codec = probe(ffprobe, video)
    end_s = min(end_s, dur) if end_s else dur
    print(f'Video: {os.path.basename(video)}  {w}x{h}  {fps:.2f} fps  {codec}  {fmt_time(dur)}')
    print(f'Reading {fmt_time(start_s)} -> {fmt_time(end_s)}, one frame every {every_s} s '
          f'(~{int((end_s - start_s) / every_s)} frames)')
    for sub in ('frames_4k', 'labels_yolo', 'frames_marked', 'plates'):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    jl = os.path.join(out_dir, 'records.jsonl')
    done = []
    if resume and os.path.exists(jl):
        done = [json.loads(x) for x in open(jl, encoding='utf-8') if x.strip()]
        if done:
            last = max(max(r['frame'] for r in done), int(open(jl + '.last').read()) if os.path.exists(jl + '.last') else 0)
            start_s = max(start_s, (last + max(1, int(round(fps * every_s)))) / fps)   # next frame on the same grid
            print(f'Resuming after frame {last} ({len(done)} frames with plates already saved)')
    else:
        open(jl, 'w').close()
    with open(os.path.join(out_dir, 'labels_yolo', 'classes.txt'), 'w') as f:
        f.write('license_plate\n')
    t0, n_read, n_plates = time.time(), 0, sum(len(r['plates']) for r in done)
    total = max(1, int((end_s - start_s) / every_s))
    frames_iter = sampled_frames(ffmpeg, video, w, h, fps, every_s, start_s, end_s,
                                 log_path=os.path.join(out_dir, 'ffmpeg_log.txt')) if start_s < end_s - 1e-3 else []
    stopped = None
    for n, img in frames_iter:
        if stop_at and time.time() > stop_at:
            stopped = round(n / fps, 1)
            print(f'Time limit: stopped at {fmt_time(n / fps)} of {fmt_time(end_s)}')
            break
        n_read += 1
        boxes, raw, reads, info = reader(img)
        if boxes:
            name = f'f{n:06d}'
            rec = {'frame': n, 't': round(n / fps, 2), 'time': fmt_time(n / fps), **info,
                   'marked': f'frames_marked/{name}.jpg', 'full': f'frames_4k/{name}.jpg' if save_full_frames else None,
                   'plates': []}
            if save_full_frames:
                _imwrite(os.path.join(out_dir, rec['full']), img, 92)
            with open(os.path.join(out_dir, 'labels_yolo', name + '.txt'), 'w') as f:
                for b in boxes:
                    f.write(f'0 {(b[0] + b[2]) / 2 / w:.6f} {(b[1] + b[3]) / 2 / h:.6f} '
                            f'{(b[2] - b[0]) / w:.6f} {(b[3] - b[1]) / h:.6f}\n')
            _imwrite(os.path.join(out_dir, rec['marked']), mark_frame(img, boxes, reads), 85)
            for k, (b, c, r) in enumerate(zip(boxes, raw, reads), 1):
                pid = f'{name}_p{k}'
                _imwrite(os.path.join(out_dir, 'plates', pid + '.jpg'), c, 95)
                rec['plates'].append({
                    'id': pid, 'k': k, 'img': f'plates/{pid}.jpg', 'box': [round(v, 1) for v in b[:4]],
                    'w': int(round(b[2] - b[0])), 'h': int(round(b[3] - b[1])), 'det_conf': round(b[4], 3),
                    'found_by': b[5], 'text': r['text'], 'text_en': r['text_en'], 'valid': bool(r['valid']),
                    'status': r['status'], 'readers': r.get('readers', {})})
            n_plates += len(boxes)
            done.append(rec)
            with open(jl, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        with open(jl + '.last', 'w') as f:
            f.write(str(n))
        if n_read % print_every == 0:
            el = time.time() - t0
            eta = el / n_read * max(0, total - n_read)
            print(f'  {fmt_time(n / fps)}  frames read {n_read}/{total}  with plates {len(done)}  plates {n_plates}'
                  f'  {n_read / el:.2f} frames/s  ETA {eta / 60:.0f} min', flush=True)
    if hasattr(frames_iter, 'close'):
        frames_iter.close()                              # stops ffmpeg when the loop ended early
    secs = time.time() - t0
    if n_read == 0 and frames_iter != [] and stopped is None:
        log = open(os.path.join(out_dir, 'ffmpeg_log.txt'), errors='replace').read()[-3000:]
        raise RuntimeError('ffmpeg gave no frames. Its messages:\n' + log)
    info = {'video': os.path.basename(video), 'width': w, 'height': h, 'fps': round(fps, 3), 'codec': codec,
            'duration_s': round(dur, 1), 'start_s': start_s, 'end_s': round(end_s, 1), 'every_s': every_s,
            'frames_read': n_read, 'frames_with_plates': len(done), 'plates': n_plates, 'seconds': round(secs, 1),
            'stopped_at_s': stopped}
    print(f'Done: {n_read} frames read in {secs / 60:.1f} min, {len(done)} with plates, {n_plates} plates')
    return sorted(done, key=lambda r: r['frame']), info


def write_csv(frames, path):
    cols = ['plate_id', 'frame', 'time', 'plate_no', 'plate_image', 'frame_image', 'frame_4k', 'box_x1', 'box_y1',
            'box_x2', 'box_y2', 'plate_w_px', 'det_conf', 'found_by', 'text_bangla', 'text_english', 'model_status',
            'valid_layout', 'scene_light']
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        for r in frames:
            for p in r['plates']:
                wr.writerow([p['id'], r['frame'], r['time'], p['k'], p['img'], r['marked'], r['full'] or '', *p['box'],
                             p['w'], p['det_conf'], p['found_by'], p['text'], p['text_en'], p['status'], p['valid'],
                             r['light']])


def make_html(frames, meta, template, path):
    data = json.dumps({'meta': meta, 'frames': frames}, ensure_ascii=False).replace('</', '<\\/')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(template.replace('__DATA_JSON__', data))


def zip_dir(out_dir, zip_path, subs, top='night_plates'):
    """subs: files / folders inside out_dir; stored under <top>/ so both zips unpack into the same folder"""
    n = 0
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for s in subs:
            p = os.path.join(out_dir, s)
            files = [p] if os.path.isfile(p) else sorted(glob.glob(os.path.join(p, '**', '*'), recursive=True))
            for f in files:
                if os.path.isfile(f):
                    arc = os.path.join(top, os.path.relpath(f, out_dir)).replace(os.sep, '/')
                    z.write(f, arc, zipfile.ZIP_STORED if f.lower().endswith('.jpg') else zipfile.ZIP_DEFLATED)
                    n += 1
    return n
