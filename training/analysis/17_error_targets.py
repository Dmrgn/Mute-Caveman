"""Where does the CTC model fail, and would more data of a given kind help? Input for the hour-2 script (runs/a1, takes 12+13).

Run from the repo root: .venv/bin/python training/analysis/17_error_targets.py
Prints: per-phone held-out accuracy vs training count, deletion by position / cluster / word type, per-word accuracy vs training
frequency, clip PER vs speaking rate and length. Writes data/interim/error_targets.json (per-phone weights used by script2.py).
"""
import json, sys
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, 'training/pipeline')
from lexicon import PHONES, word_phones

VOWELS = {p for p in PHONES if p[0] in 'AEIOU'}
FUNC = set("a an the of to and in on at for is are was were be it its this that i you he she we they my your our me us "
           "with from as by or if so but not do does can will would could should have has had just".split())
hyps = [json.loads(l) for s in ('val', 'test') for l in open(f'runs/a1/hyps_{s}.jsonl')]
slices = {s['id']: s for s in json.load(open('data/processed/vsr/slices.json'))}
train = [s for s in slices.values() if s['take'] <= 11]


def align(ref, hyp):
    """Levenshtein backtrace -> list of (ref_index or None, hyp token or None)."""
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), int); D[:, 0] = range(n + 1); D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    out, i, j = [], n, m
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            out.append((i - 1, hyp[j - 1])); i -= 1; j -= 1
        elif i and D[i, j] == D[i - 1, j] + 1:
            out.append((i - 1, None)); i -= 1
        else:
            out.append((None, hyp[j - 1])); j -= 1
    return out[::-1]


# reference phones with context: (phone, word, position in word, in a consonant cluster?, function word?)
rows = []  # (phone, word, pos, cluster, func, outcome) outcome in ok/sub/del
clip = []
for h in hyps:
    words = slices[h['id']]['words']
    ref, meta = [], []
    for w in words:
        ph = word_phones(w)
        for k, p in enumerate(ph):
            pos = 'initial' if k == 0 else 'final' if k == len(ph) - 1 else 'medial'
            nb = [ph[k - 1] if k else None, ph[k + 1] if k + 1 < len(ph) else None]
            cl = p not in VOWELS and any(x and x not in VOWELS for x in nb)
            ref.append(p); meta.append((w, pos, cl, w in FUNC))
    hyp = [t for t in h['hyp'].split() if t != '|']
    al = align(ref, hyp)
    err = 0
    for ri, ht in al:
        if ri is None: err += 1; continue
        out = 'del' if ht is None else 'ok' if ht == ref[ri] else 'sub'
        err += out != 'ok'
        rows.append((ref[ri], *meta[ri], out))
    dur = slices[h['id']]['t1'] - slices[h['id']]['t0']
    clip.append((err / len(ref), len(ref) / dur, len(ref), h['take']))

tr_ph = Counter(p for s in train for w in s['words'] for p in word_phones(w))
tr_w = Counter(w for s in train for w in s['words'])


def rate(sel):
    c = Counter(r[-1] for r in sel); n = sum(c.values())
    return n, c['ok'] / n, c['del'] / n


print("== per phone: held-out accuracy vs training count (takes 1-11)")
per = {}
for p in PHONES:
    sel = [r for r in rows if r[0] == p]
    if len(sel) >= 15:
        n, ok, dl = rate(sel); per[p] = (ok, dl, n, tr_ph[p])
for p, (ok, dl, n, t) in sorted(per.items(), key=lambda x: x[1][0]):
    print(f"  {p:3} held-out n={n:4d} acc={ok:.2f} del={dl:.2f}  train count={t}")
rho = spearmanr([v[3] for v in per.values()], [v[0] for v in per.values()])
print(f"  Spearman(train count, accuracy) = {rho.correlation:+.2f} (p={rho.pvalue:.2f})")

print("\n== consonants by position / cluster / word type (acc, del)")
cons = [r for r in rows if r[0] not in VOWELS]
for lab, f in [('word-initial', lambda r: r[2] == 'initial'), ('word-medial', lambda r: r[2] == 'medial'),
               ('word-final', lambda r: r[2] == 'final'), ('in cluster', lambda r: r[3]), ('singleton', lambda r: not r[3]),
               ('function word', lambda r: r[4]), ('content word', lambda r: not r[4])]:
    n, ok, dl = rate([r for r in cons if f(r)])
    print(f"  {lab:14} n={n:4d} acc={ok:.2f} del={dl:.2f}")
alv = [r for r in cons if r[0] in ('T', 'D', 'N', 'K', 'G', 'NG', 'Z', 'S')]
print("  tongue consonants T D N K G NG Z S:")
for lab, f in [('initial', lambda r: r[2] == 'initial'), ('final', lambda r: r[2] == 'final'), ('cluster', lambda r: r[3]),
               ('singleton', lambda r: not r[3])]:
    n, ok, dl = rate([r for r in alv if f(r)])
    print(f"    {lab:10} n={n:4d} acc={ok:.2f} del={dl:.2f}")

print("\n== words: phone accuracy inside a word vs how often the word was trained on")
wacc = defaultdict(list)
for r in rows: wacc[r[1]].append(r[-1] == 'ok')
buckets = [(0, 0), (1, 2), (3, 9), (10, 10 ** 6)]
for lo, hi in buckets:
    sel = [np.mean(v) for w, v in wacc.items() if lo <= tr_w[w] <= hi]
    ph = sum(len(v) for w, v in wacc.items() if lo <= tr_w[w] <= hi)
    print(f"  seen {lo}-{hi if hi < 10 ** 6 else 'inf'} times in training: {len(sel):3d} words, {ph:4d} phones, mean phone acc {np.mean(sel):.2f}")
x = [tr_w[w] for w in wacc]; y = [np.mean(v) for v in wacc.values()]
print(f"  Spearman(train freq, word phone acc) = {spearmanr(x, y).correlation:+.2f}")

print("\n== clips: PER vs speaking rate and length")
e, r, L, tk = map(np.array, zip(*clip))
print(f"  Spearman(PER, phones/s) = {spearmanr(e, r).correlation:+.2f}; Spearman(PER, #phones) = {spearmanr(e, L).correlation:+.2f}")
for q in (0, 1, 2):
    lo, hi = np.quantile(r, [q / 3, (q + 1) / 3])
    m = (r >= lo) & (r <= hi)
    print(f"  rate tercile {q + 1} ({lo:.1f}-{hi:.1f} ph/s): PER {e[m].mean():.2f}")

# weights for the hour-2 script: phones with low held-out accuracy get more weight (1 - acc), floor 0.15
w = {p: round(max(0.15, 1 - per[p][0]), 3) if p in per else 0.6 for p in PHONES}
json.dump({"phone_weight": w, "source": "runs/a1 takes 12+13, 1 - held-out phone accuracy"}, open('data/interim/error_targets.json', 'w'), indent=1)
print("\nwrote data/interim/error_targets.json")
