"""Freeze the V2 baseline of the V5 night proof: hash every file of BanglaLPR_System/V2 (models, lpr code, scripts).

  python freeze_baseline.py write    writes ../0_Baseline_V2/V2_sha256.txt (once, 5 Dec 2026)
  python freeze_baseline.py check    re-hashes V2 and says if anything changed (run it before the proof run)
The APK and the PDF are hashed too, so the phone app of the field test is the same V2.
"""
import hashlib
import os
import sys

V2 = 'D:/498R/BanglaLPR_System/V2'
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '0_Baseline_V2', 'V2_sha256.txt')
SKIP_DIRS = {'__pycache__', 'results'}


def files():
    for d, ds, fs in os.walk(V2):
        ds[:] = sorted(x for x in ds if x not in SKIP_DIRS)
        for f in sorted(fs):
            p = os.path.join(d, f)
            yield os.path.relpath(p, V2).replace(os.sep, '/'), p


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    now = {rel: sha(p) for rel, p in files()}
    if sys.argv[1:] == ['write']:
        if os.path.exists(OUT):
            sys.exit('already written; the freeze is never rewritten (use check)')
        with open(OUT, 'w', encoding='utf-8') as fh:
            for rel, h in now.items():
                fh.write(f'{h}  {rel}\n')
        print(len(now), 'files hashed ->', OUT)
    else:
        old = dict(reversed(l.rstrip('\n').split('  ', 1)) for l in open(OUT, encoding='utf-8') if l.strip())
        bad = [r for r in sorted(set(old) | set(now)) if old.get(r) != now.get(r)]
        print('V2 unchanged:', len(now), 'files' if not bad else f'CHANGED: {bad}')
        sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
