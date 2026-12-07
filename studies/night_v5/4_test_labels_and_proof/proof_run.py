"""Step 5 proof run (7 Dec 2026): V2, V4 and V5 on T1, T2 and T3, each system on its own code. Rules: PROOF_RULES.md.

  python proof_run.py            all runs (about 20-40 min on the GPU)
  python proof_run.py --only T1  one set

BanglaLPR_System\V3\tools\night_test.py holds the scorer (crops = T1, nlpd = T2, frames = T3). It loads the lpr
package of the folder it sits in. So for each code root a copy is written to code/night_test_<code>.py: the same text
with only V3 (the code root) and OUT (results/<code>/) changed. V2 runs through the V3 engine, as in the 5 Dec 2026
before-numbers (V3 = V2's engine and weights).
"""
import argparse
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SYS = 'D:/498R/BanglaLPR_System'
SRC = SYS + '/V3/tools/night_test.py'
PY = 'D:/498R/_dataset_build/venv/Scripts/python.exe'
T1 = 'D:/498R/V5_Night_Work/1_T1_YouTube_test_labels/T1_labels_final.csv'
T1P = 'D:/498R/V5_Night_Work/1_T1_YouTube_test_labels/T1_labels_final_partly_as_yes.csv'
T2 = 'D:/498R/Last one week Task/3_NightLPD-BD_dataset/NightLPD-BD_labels_final.csv'
RUNS = {   # code root -> systems (V2 is resolved by the scorer to the frozen V2 folder)
    'V3': 'V2',
    'V4': f'{SYS}/V4,{SYS}/V4+night',
    'V5': f'{SYS}/V5,{SYS}/V5+night',
}
JOBS = {
    'T1': ['crops', '--split', 'test', '--labels', T1],
    'T1p': ['crops', '--split', 'test', '--labels', T1P],
    'T2': ['nlpd', '--splits', 'test', '--labels', T2],
    'T3': ['frames'],
}


def make_copy(code):
    s = open(SRC, encoding='utf-8').read()
    a, b = 'V3 = os.path.dirname(HERE)', "OUT = os.path.join(V3, 'results', 'night_test')"
    assert s.count(a) == 1 and s.count(b) == 1
    s = s.replace(a, f"V3 = r'{SYS}/{code}'   # proof run copy: code root").replace(
        b, f"OUT = r'{HERE}/results/{code}'   # proof run copy: output")
    os.makedirs(os.path.join(HERE, 'code'), exist_ok=True)
    p = os.path.join(HERE, 'code', f'night_test_{code}.py')
    open(p, 'w', encoding='utf-8').write(s)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    print('scorer', SRC, hashlib.sha256(open(SRC, 'rb').read()).hexdigest()[:16], flush=True)
    for job, args in JOBS.items():
        if a.only and job != a.only:
            continue
        for code, systems in RUNS.items():
            p = make_copy(code)
            cmd = [PY, p] + args + ['--systems', systems, '--name', f'{job}_{code}']
            print('\n>>>', job, code, flush=True)
            r = subprocess.run(cmd, cwd=f'{SYS}/{code}')
            if r.returncode:
                sys.exit(f'{job} {code} failed ({r.returncode})')


if __name__ == '__main__':
    main()
