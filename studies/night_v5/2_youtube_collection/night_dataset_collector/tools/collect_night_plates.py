"""Add the checked plates of one night video to the "Night dataset collector" folder.

One video = one Kaggle run of night_plates_kaggle.ipynb (folder night_plates/ with records.jsonl, plates/, frames_4k/).
A plate goes into the collector only when a person (or Claude's eye check) has confirmed its number:

  * your mark "Same"                       -> label = model reading            (checked_by = user)
  * your mark "Wrong" + full correct number -> label = your typed number       (checked_by = user)
  * Claude's "Same" (from a checks .json)   -> label = model reading            (checked_by = claude)
  * Claude's "Wrong" + full number            -> label = Claude's number   (only with --accept-claude-fixes)
  Everything else stays out: Unreadable, Not a plate, Wrong with an incomplete number, Claude's "Wrong" suggestions
  (until you confirm them, or the run uses --accept-claude-fixes), and every plate nobody checked - even when the
  model said "verified".

Your marks win over Claude's. A mark whose note still starts with "[Claude check" counts as Claude's (it came from
importing the Claude checks file into review.html); delete that note text in review.html to make the mark your own.

Usage (run from anywhere; paths with spaces need quotes):
  python collect_night_plates.py --run "..\\..\\after Train\\night_plates" --video-id v01_gulshan_night ^
      --title "What Is Dhaka Like at Night? Gulshan 4K POV" --notes "..\\..\\Save info\\review.html" ^
      --claude-checks "..\\checks\\v01_gulshan_night__claude_checks.json"

  --notes         review.html you saved (notes inside it) or a plate_notes.json from "Export notes"; repeatable
  --claude-checks optional JSON with Claude's marks (same format)
  --accept-claude-fixes  also accept Claude's "Wrong" marks that carry a whole plate number (used from 5 Dec 2026 for
                  v02/v05/v06/v07, where you asked Claude to verify every crop itself); v01 was collected without it
  --url           optional YouTube link of the video

Quality (5 Dec 2026): when the Claude checks .json carries "quality_rule" (tools/quality_check.py), every Claude mark
has quality "clear" (every character readable in the crop by itself) or "hard" (number known from the clear crops of
the same car, but this crop alone is blurred, washed out, cut or covered). Clear plates go to plates/ + labels.csv,
hard plates to hard_plates/ + hard_labels.csv (training only, never a test set); a Claude mark without quality is left
out. Your own marks count as clear.

Re-running for the same --video-id rebuilds videos/<video-id>/ from scratch (it is made only by this script), then
rebuilds all_plates.csv and collector_summary.csv from every video folder.
"""
import argparse
import csv
import datetime
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                       # the "Night dataset collector" folder
sys.path.insert(0, HERE)
import vocab  # noqa: E402  (copy of BanglaLPR_System/V4/lpr/vocab.py)


# ------------------------------------------------------------------ plate text helpers (same rules as V4 lpr.metrics)
def tokens(text):
    t = vocab.N(text or '')
    try:
        return vocab.text_tokens(t)
    except Exception:
        return list(vocab.norm_text(t))


def is_full_plate(text):
    """True if the text is one whole BRTA plate: district [মেট্রো] letter + 6 digits."""
    kinds = [vocab.KIND.get(t, '?') for t in tokens(text)]
    return (kinds.count('district') == 1 and kinds.count('letter') == 1 and kinds.count('digit') == 6
            and kinds.count('metro') <= 1 and '?' not in kinds)


def to_english(text):
    t = vocab.N(text).translate(str.maketrans(''.join(vocab.DIGITS), '0123456789'))
    for k in sorted(vocab.ENGLISH, key=len, reverse=True):
        if not k.isdigit() and k in t:
            t = t.replace(k, vocab.ENGLISH[k])
    return t


def tidy(text):
    """Write a plate the way V4 does: 'ঢাকা মেট্রো-গ ১২-৩৪৫৬'."""
    return vocab.tokens_to_text(tokens(text)) if is_full_plate(text) else vocab.N(text or '').strip()


# ------------------------------------------------------------------ reading marks
def load_notes(path):
    """Notes dict {plate_id: {check, fix, note, at}} from a saved review.html or a notes .json."""
    txt = open(path, encoding='utf-8').read()
    if path.lower().endswith(('.html', '.htm')):
        m = re.search(r'<script id="saved-notes" type="application/json">(.*?)</script>', txt, re.S)
        if not m:
            sys.exit(f'No saved notes inside {path}. In review.html press "Save notes into HTML" first.')
        txt = m.group(1) or '{}'
    j = json.loads(txt)
    return j.get('notes', j)


def is_claude(n):
    return (n.get('note') or '').startswith('[Claude check')


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')    # Bangla text in a Windows console
    except Exception:
        pass
    ap =argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='night_plates folder of one Kaggle run')
    ap.add_argument('--video-id', required=True, help='short id, e.g. v02_banani_night (letters, digits, _)')
    ap.add_argument('--title', default='')
    ap.add_argument('--url', default='')
    ap.add_argument('--notes', action='append', default=[], help='your saved review.html or notes .json')
    ap.add_argument('--claude-checks', default='')
    ap.add_argument('--accept-claude-fixes', action='store_true',
                    help="accept Claude's Wrong marks that carry a whole plate number")
    a = ap.parse_args()
    if not re.fullmatch(r'v\d\d_[A-Za-z0-9_]+', a.video_id):
        sys.exit('--video-id must look like v02_banani_night')
    run = os.path.abspath(a.run)
    recs = [json.loads(l) for l in open(os.path.join(run, 'records.jsonl'), encoding='utf-8') if l.strip()]
    plates = {p['id']: (r, p) for r in recs for p in r['plates']}

    # ---- marks: Claude first, then the user's (user wins)
    marks = {}
    quality_done = False
    if a.claude_checks:
        quality_done = 'quality_rule' in json.load(open(a.claude_checks, encoding='utf-8'))
        for pid, n in load_notes(a.claude_checks).items():
            marks[pid] = dict(n, by='claude')
    for path in a.notes:
        for pid, n in load_notes(path).items():
            if n.get('check'):
                new = dict(n, by='claude' if is_claude(n) else 'user')
                old = marks.get(pid)
                if new['by'] == 'claude' and old and 'quality' in old and (old.get('check'), old.get('fix')) == (
                        new.get('check'), new.get('fix')):
                    new['quality'] = old['quality']          # same Claude mark imported into review.html
                marks[pid] = new
    unknown = [pid for pid in marks if pid not in plates]
    if unknown:
        sys.exit(f'{len(unknown)} marked plate ids are not in this run (e.g. {unknown[0]}): wrong --run or notes file?')

    # ---- decide every marked plate
    accepted, rows_all = [], []
    for pid, n in sorted(marks.items()):
        r, p = plates[pid]
        chk, fix, by = n.get('check', ''), (n.get('fix') or '').strip(), n['by']
        label, why = '', ''
        if chk == 'same':
            label, why = (p['text'], 'accepted') if is_full_plate(p['text']) else ('', 'reading is not a whole plate')
        elif chk == 'wrong':
            if by == 'claude' and not a.accept_claude_fixes:
                why = 'Claude suggestion, not confirmed by you'
            elif not is_full_plate(fix):
                why = 'correct number missing or incomplete'
            else:
                label, why = tidy(fix), 'accepted'
        elif chk == 'unreadable':
            why = 'unreadable'
        elif chk == 'notplate':
            why = 'not a plate'
        quality = 'clear' if by == 'user' else n.get('quality', '') if quality_done else 'clear'
        if label and not quality:
            label, why = '', 'quality not checked'
        elif label and quality == 'hard':
            why = 'accepted as hard (same car, crop not fully readable)'
        rows_all.append({'plate_id': pid, 'frame': r['frame'], 'time': r['time'], 'model_text': p['text'],
                         'model_status': p['status'], 'check': chk, 'fix': fix, 'checked_by': by,
                         'note': n.get('note', ''), 'result': why})
        if label:
            accepted.append((r, p, tidy(label), by, chk, quality))

    # ---- write videos/<id>/
    vdir = os.path.join(ROOT, 'videos', a.video_id)
    if os.path.isdir(vdir):
        shutil.rmtree(vdir)
    for d in ('plates', 'hard_plates', 'frames_4k', 'not_plates'):
        os.makedirs(os.path.join(vdir, d))
    pre = a.video_id.split('_')[0]
    lab_rows, hard_rows, frames = [], [], {}
    for r, p, label, by, chk, quality in sorted(accepted, key=lambda x: x[1]['id']):
        img = f'{"hard_plates" if quality == "hard" else "plates"}/{pre}_{p["id"]}.jpg'
        shutil.copy2(os.path.join(run, p['img']), os.path.join(vdir, img))
        frames[r['frame']] = r
        (hard_rows if quality == 'hard' else lab_rows).append({'image': img, 'text_bangla': label, 'text_english': to_english(label),
                         'video_id': a.video_id, 'plate_id': p['id'], 'frame': r['frame'], 'time': r['time'],
                         'frame_image': f'frames_4k/{pre}_f{r["frame"]:06d}.jpg',
                         'box_x1': p['box'][0], 'box_y1': p['box'][1], 'box_x2': p['box'][2], 'box_y2': p['box'][3],
                         'plate_w_px': p['w'], 'plate_h_px': p['h'], 'scene_light': r.get('light'),
                         'found_by': p['found_by'], 'model_text': p['text'], 'model_status': p['status'],
                         'model_was_right': int(chk == 'same'), 'checked_by': by, 'quality': quality,
                         'note': marks[p['id']].get('note', '')})
    for f, r in frames.items():
        shutil.copy2(os.path.join(run, r['full']), os.path.join(vdir, f'frames_4k/{pre}_f{f:06d}.jpg'))
    # every model box in the copied frames, with its check (so a later box-label step knows what is still unchecked)
    box_rows = []
    for f, r in sorted(frames.items()):
        for p in r['plates']:
            m = marks.get(p['id'], {})
            st = next((x['result'] for x in rows_all if x['plate_id'] == p['id']), 'not checked')
            box_rows.append({'frame_image': f'frames_4k/{pre}_f{f:06d}.jpg', 'plate_id': p['id'],
                             'box_x1': p['box'][0], 'box_y1': p['box'][1], 'box_x2': p['box'][2], 'box_y2': p['box'][3],
                             'plate_w_px': p['w'], 'model_text': p['text'], 'check': m.get('check', ''),
                             'result': st})
    np_rows = []
    for x in rows_all:
        if x['check'] == 'notplate':
            r, p = plates[x['plate_id']]
            img = f'not_plates/{pre}_{p["id"]}.jpg'
            shutil.copy2(os.path.join(run, p['img']), os.path.join(vdir, img))
            np_rows.append({'image': img, 'plate_id': p['id'], 'frame': r['frame'], 'time': r['time'],
                            'box_x1': p['box'][0], 'box_y1': p['box'][1], 'box_x2': p['box'][2], 'box_y2': p['box'][3],
                            'model_text': p['text'], 'found_by': p['found_by'], 'checked_by': x['checked_by']})

    def wcsv(name, rows, cols=None):
        cols = cols or (list(rows[0]) if rows else ['empty'])
        with open(os.path.join(vdir, name), 'w', newline='', encoding='utf-8-sig') as fh:
            w = csv.DictWriter(fh, cols)
            w.writeheader()
            w.writerows(rows)
    wcsv('labels.csv', lab_rows)
    wcsv('hard_labels.csv', hard_rows, list(hard_rows[0]) if hard_rows else (list(lab_rows[0]) if lab_rows else None))
    wcsv('frame_boxes.csv', box_rows)
    wcsv('not_plates.csv', np_rows)
    wcsv('all_checks.csv', rows_all)
    n_model_verified = sum(p['status'] == 'verified' for _, p in plates.values())
    checked_verified = [x for x in rows_all if x['model_status'] == 'verified' and x['check']]
    info = {'video_id': a.video_id, 'title': a.title, 'url': a.url, 'source_run': run,
            'notes_files': [os.path.abspath(x) for x in a.notes], 'claude_checks': os.path.abspath(a.claude_checks) if a.claude_checks else '',
            'collected_at': datetime.datetime.now().isoformat(timespec='seconds'),
            'claude_fixes_accepted': bool(a.accept_claude_fixes),
            'run_frames_read': None, 'run_frames_with_plates': len(recs), 'run_boxes': len(plates),
            'run_model_verified': n_model_verified,
            'marked': len(rows_all), 'marked_by_user': sum(x['checked_by'] == 'user' for x in rows_all),
            'marked_by_claude': sum(x['checked_by'] == 'claude' for x in rows_all),
            'accepted_plates': len(lab_rows), 'accepted_by_user': sum(x['checked_by'] == 'user' for x in lab_rows),
            'accepted_by_claude': sum(x['checked_by'] == 'claude' for x in lab_rows),
            'accepted_unique_numbers': len({x['text_bangla'] for x in lab_rows}),
            'accepted_where_model_was_wrong': sum(not x['model_was_right'] for x in lab_rows),
            'quality_checked': quality_done, 'hard_plates': len(hard_rows),
            'frames_copied': len(frames), 'not_plates': len(np_rows),
            'model_verified_checked': len(checked_verified),
            'model_verified_found_wrong': sum(x['check'] in ('wrong', 'notplate') for x in checked_verified)}
    readme = os.path.join(run, 'README.txt')
    if os.path.exists(readme):
        m = re.search(r'(\d[\d,]*) frames read', open(readme, encoding='utf-8').read())
        info['run_frames_read'] = int(m.group(1).replace(',', '')) if m else None
    json.dump(info, open(os.path.join(vdir, 'video_info.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    # ---- rebuild the combined files from every video folder
    allrows, allhard, summ = [], [], []
    vroot = os.path.join(ROOT, 'videos')
    for v in sorted(os.listdir(vroot)):
        lp = os.path.join(vroot, v, 'labels.csv')
        if not os.path.exists(lp):
            continue
        for name, dst in (('labels.csv', allrows), ('hard_labels.csv', allhard)):
            if not os.path.exists(os.path.join(vroot, v, name)):
                continue
            rows = [x for x in csv.DictReader(open(os.path.join(vroot, v, name), encoding='utf-8-sig')) if x.get('image')]
            for x in rows:
                x['image'] = f'videos/{v}/{x["image"]}'
                x['frame_image'] = f'videos/{v}/{x["frame_image"]}'
            dst += rows
        vi = json.load(open(os.path.join(vroot, v, 'video_info.json'), encoding='utf-8'))
        summ.append({k: vi.get(k) for k in ('video_id', 'title', 'run_boxes', 'marked', 'accepted_plates',
                                             'accepted_by_user', 'accepted_by_claude', 'accepted_unique_numbers',
                                             'accepted_where_model_was_wrong', 'hard_plates', 'not_plates',
                                             'collected_at')})
    for name, rows in (('all_plates.csv', allrows), ('all_hard_plates.csv', allhard)):
        if rows:
            cols = list(dict.fromkeys(k for x in rows for k in x))
            with open(os.path.join(ROOT, name), 'w', newline='', encoding='utf-8-sig') as fh:
                w = csv.DictWriter(fh, cols, restval='')
                w.writeheader()
                w.writerows(rows)
    with open(os.path.join(ROOT, 'collector_summary.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    print(f'{a.video_id}: {info["marked"]} marked plates ({info["marked_by_user"]} by you, {info["marked_by_claude"]} by Claude)')
    print(f'  accepted {info["accepted_plates"]} plates ({info["accepted_by_user"]} you, {info["accepted_by_claude"]} Claude), '
          f'{info["accepted_unique_numbers"]} different numbers, {info["frames_copied"]} frames, {info["not_plates"]} not-a-plate crops'
          f'; {len(hard_rows)} hard plates (hard_labels.csv)')
    left = [x for x in rows_all if x['result'] not in ('accepted', 'unreadable', 'not a plate',
                                                       'accepted as hard (same car, crop not fully readable)')]
    for x in left:
        print(f'  left out {x["plate_id"]}: {x["result"]} ({x["checked_by"]}: {x["check"]} {x["fix"]})')
    print(f'  collector total: {len(allrows)} clear plates from {len(summ)} video(s) -> all_plates.csv; '
          f'{len(allhard)} hard -> all_hard_plates.csv')


if __name__ == '__main__':
    main()
