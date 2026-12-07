"""Group the plates of one Kaggle run into "same car" groups, so one check covers every frame of a car.

Two plates join one group when they are at most GAP seconds apart (to the group's latest plate) and their readings
are close: plate-token edit distance <= 2 (district, মেট্রো, letter, 6 digits). Readings that are not a whole plate
are compared as plain strings (edit distance <= 3). The group's reading = the reading of its widest 'verified' plate,
else its most common reading. Grouping only proposes; every group is checked by eye before anything is accepted.

  python group_plates.py <night_plates dir> <out groups.json>
"""
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vocab  # noqa: E402

GAP = 4.0


def toks(t):
    t = vocab.N(t or '')
    try:
        return vocab.text_tokens(t)
    except Exception:
        return list(vocab.norm_text(t))


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def close(p, q):
    if p['valid'] and q['valid']:
        return lev(toks(p['text']), toks(q['text'])) <= 2
    return lev(vocab.norm_text(vocab.N(p['text'] or '')), vocab.norm_text(vocab.N(q['text'] or ''))) <= 3


def main():
    run, out = sys.argv[1], sys.argv[2]
    R = [json.loads(l) for l in open(os.path.join(run, 'records.jsonl'), encoding='utf-8') if l.strip()]
    plates = sorted(((r['t'], p) for r in R for p in r['plates']), key=lambda x: (x[0], x[1]['id']))
    groups = []                                  # each: {'last_t', 'members': [(t, p)]}
    for t, p in plates:
        best, bd = None, 9
        for g in groups:
            if t - g['last_t'] > GAP or t == g['last_t'] and any(m[1]['id'][:7] == p['id'][:7] for m in g['members']):
                continue                         # too old, or already has a plate from this frame
            for _, q in g['members'][-4:]:
                if close(p, q):
                    d = t - g['last_t']
                    if d < bd:
                        best, bd = g, d
                    break
        if best is None:
            best = {'last_t': t, 'members': []}
            groups.append(best)
        best['members'].append((t, p))
        best['last_t'] = t
    res = []
    for k, g in enumerate(groups, 1):
        ms = [p for _, p in g['members']]
        ver = sorted((p for p in ms if p['status'] == 'verified' and p['valid']), key=lambda p: -p['w'])
        text = ver[0]['text'] if ver else Counter(p['text'] for p in ms).most_common(1)[0][0]
        res.append({'g': k, 'text': text, 'n': len(ms), 'max_w': max(p['w'] for p in ms),
                    't0': g['members'][0][0], 't1': g['members'][-1][0],
                    'members': [{'id': p['id'], 'w': p['w'], 'text': p['text'], 'status': p['status'],
                                 'valid': p['valid'], 'img': p['img'], 'found_by': p['found_by']} for p in ms]})
    json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    big = [g for g in res if g['max_w'] >= 100]
    print(f'{len(plates)} plates -> {len(res)} groups; groups with a crop >= 100 px: {len(big)} '
          f'({sum(g["n"] for g in big)} plates); small-only groups: {len(res) - len(big)} '
          f'({sum(g["n"] for g in res if g["max_w"] < 100)} plates)')


if __name__ == '__main__':
    main()
