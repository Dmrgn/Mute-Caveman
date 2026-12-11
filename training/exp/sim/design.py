"""Step 4: vocabulary design. Pick N words from a candidate pool so that they stay distinguishable through the noisy viseme channel.

Confusability of a word pair comes from the channel itself (Bhattacharyya-style bound): for truth w, sample noisy strings o ~ channel(w);
conf(w, v) = mean_o exp(-(cost(o|v) - cost(o|w)) / 2) is the pairwise error bound for decoding v instead of w. Greedy forward selection then maximises
  gain(c) = p_c (1 - sum_{v in S} conf(c, v)) - sum_{w in S} p_w conf(w, c)          (p = usefulness weight, e.g. word frequency^gamma)
Baselines: top-N by frequency, random N from the pool. Everything is scored by *simulation* (fresh noise draws), not by the proxy.
Also a 26-word 'lip alphabet' (one word per letter, starting with that letter), by coordinate ascent on the summed pairwise conf.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import SIM, VIS, Channel, Lexicon, collapse, pron_dict  # noqa: E402
from wordfreq import top_n_list, zipf_frequency, word_frequency  # noqa: E402

NSAMP = 6
NATO = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu".split()


def build_pool(n_common=3000, per_letter=100):
    d = pron_dict()
    ok = lambda w: w in d and w.isalpha() and len(w) >= 2
    common = [w for w in top_n_list("en", 20000) if ok(w)][:n_common]
    pool = list(common); seen = set(pool)
    for L in "abcdefghijklmnopqrstuvwxyz":
        cand = [w for w in top_n_list("en", 60000) if w[0] == L and ok(w) and len(w) >= 3 and w not in seen][:per_letter]
        pool += cand; seen.update(cand)
    for w in NATO:
        if w in d and w not in seen: pool.append(w); seen.add(w)
    return pool


def conf_matrix(pool, chan, rng):
    lx = Lexicon(pool, None)
    first = [pron_dict()[w][0] for w in pool]
    n = len(pool)
    conf = np.zeros((n, n), np.float32)
    w_of_e = lx.e2w
    for a in range(n):
        acc = np.zeros(n, np.float64)
        for _ in range(NSAMP):
            o = collapse(chan.corrupt(list(first[a]), rng))
            if not o: continue
            span, K = lx.spans(o, chan)
            L = len(o)
            c = span[0, :, L] if L <= K else np.full(lx.E, 1e30, np.float32)
            wc = np.full(n, 1e30, np.float32); np.minimum.at(wc, w_of_e, c)
            acc += np.exp(-np.minimum((wc - wc[a]) / 2, 50)).clip(max=1e3)
        conf[a] = acc / NSAMP
        conf[a, a] = 0
        if a % 500 == 0: print("  conf row", a, "/", n, flush=True)
    return conf


def greedy(conf, p, cand_idx, N, start=None):
    S = list(start or []); A = np.zeros(len(p)); B = np.zeros(len(p))
    for s in S: A += conf[:, s]; B += p[s] * conf[s]
    avail = np.zeros(len(p), bool); avail[cand_idx] = True
    for s in S: avail[s] = False
    while len(S) < N:
        gain = p * (1 - A) - B
        gain[~avail] = -1e30
        c = int(gain.argmax()); S.append(c); avail[c] = False
        A += conf[:, c]; B += p[c] * conf[c]
    return S


def evaluate(words, chan, n_utt, rng):
    """ML isolated classification (uniform prior) over `words`; utterances uniform over the set. -> accuracy, confusion counter"""
    lx = Lexicon(words, None)
    first = [pron_dict()[w][0] for w in words]
    hits, pairs = 0, {}
    for k in range(n_utt):
        i = int(rng.integers(len(words)))
        o = collapse(chan.corrupt(list(first[i]), rng))
        if o:
            top, _ = lx.classify(o, chan, "none", 1)
            j = top[0]
            hits += j == lx.wid[words[i]]
            if lx.words[j] != words[i]: pairs[(words[i], lx.words[j])] = pairs.get((words[i], lx.words[j]), 0) + 1
    return hits / n_utt, pairs


def main():
    rng = np.random.default_rng(0)
    base = Channel.load()
    pool = build_pool()
    print("pool", len(pool))
    cache = SIM / "design_conf.npy"
    if cache.exists():
        conf = np.load(cache)
    else:
        conf = conf_matrix(pool, base, rng); np.save(cache, conf)
    idx = {w: i for i, w in enumerate(pool)}
    d = pron_dict()
    common = [w for w in top_n_list("en", 20000) if w in idx][:3000]
    ci = np.array([idx[w] for w in common])
    zipf = np.array([zipf_frequency(w, "en") for w in pool])
    freq = np.array([word_frequency(w, "en") for w in pool])
    out = {}
    print("\nA. N words from the 3000 most frequent (pool); isolated accuracy, uniform utterances, ML decoder, 3000 utterances per cell (+-0.01)")
    print(f"{'N':>4s} {'design':>24s} {'mean zipf':>9s} {'mean len':>8s} {'acc x1':>7s} {'acc x0.5':>9s} {'acc x0.25':>10s}")
    for N in (20, 50, 100, 300, 1000):
        sets = {}
        sets["top-N by frequency"] = [common[i] for i in range(N)]
        sets["random from pool"] = [common[i] for i in rng.choice(len(common), N, replace=False)]
        for g, name in ((0.0, "greedy separable (g=0)"), (0.5, "greedy, usefulness^0.5"), (1.0, "greedy, usefulness^1")):
            p = np.zeros(len(pool)); u = freq[ci] ** g; p[ci] = u / u.max()
            sets[name] = [pool[i] for i in greedy(conf, p, ci, N)]
        for name, ws in sets.items():
            accs = [evaluate(ws, base.scaled(s), 3000, rng)[0] for s in (1.0, 0.5, 0.25)]
            ml = np.mean([len(pron_dict()[w][0]) for w in ws]); mz = np.mean([zipf_frequency(w, "en") for w in ws])
            out[f"A|{N}|{name}"] = dict(acc=accs, zipf=mz, len=ml, words=ws[:60])
            print(f"{N:4d} {name:>24s} {mz:9.2f} {ml:8.1f} {accs[0]:7.3f} {accs[1]:9.3f} {accs[2]:10.3f}", flush=True)
    print("\nexample designed N=50 (g=0):", " ".join(out["A|50|greedy separable (g=0)"]["words"][:50]))
    print("example top-50 frequency:   ", " ".join(out["A|50|top-N by frequency"]["words"][:50]))

    print("\nB. 26-word lip alphabet: one word per letter, starting with the letter (length >= 3)")
    letters = "abcdefghijklmnopqrstuvwxyz"
    cands = {L: [idx[w] for w in pool if w[0] == L and len(w) >= 3] for L in letters}
    cands = {L: v for L, v in cands.items() if v}
    cur = {L: max(v, key=lambda i: freq[i]) for L, v in cands.items()}  # start: most frequent word per letter
    for sweep in range(6):
        for L in cands:
            others = [cur[m] for m in cands if m != L]
            score = np.array([conf[c, others].sum() + conf[others, c].sum() for c in cands[L]])
            cur[L] = cands[L][int(score.argmin())]
    alpha = [pool[cur[L]] for L in cands]
    freqtop = [pool[max(v, key=lambda i: freq[i])] for v in cands.values()]
    nato = [w for w in NATO if w in idx]
    randl = [[pool[int(rng.choice(v))] for v in cands.values()] for _ in range(10)]
    print(f"{'set':>26s} {'x1':>6s} {'x0.5':>6s} {'x0.25':>6s}   words")
    for name, ws in (("designed (letter-initial)", alpha), ("most frequent per letter", freqtop), (f"NATO ({len(nato)} letters)", nato)):
        accs = [evaluate(ws, base.scaled(s), 4000, rng)[0] for s in (1.0, 0.5, 0.25)]
        out[f"B|{name}"] = dict(acc=accs, words=ws)
        print(f"{name:>26s} {accs[0]:6.3f} {accs[1]:6.3f} {accs[2]:6.3f}   {' '.join(ws)}")
    accs = np.mean([[evaluate(ws, base.scaled(s), 1500, rng)[0] for s in (1.0, 0.5, 0.25)] for ws in randl], 0)
    print(f"{'random word per letter':>26s} {accs[0]:6.3f} {accs[1]:6.3f} {accs[2]:6.3f}   (mean of 10 draws)")
    out["B|random"] = dict(acc=list(accs))
    # unconstrained 26 words (any words), for comparison
    p = np.zeros(len(pool)); p[ci] = 1.0
    free26 = [pool[i] for i in greedy(conf, p, ci, 26)]
    accs = [evaluate(free26, base.scaled(s), 4000, rng)[0] for s in (1.0, 0.5, 0.25)]
    out["B|free26"] = dict(acc=accs, words=free26)
    print(f"{'26 free words (greedy)':>26s} {accs[0]:6.3f} {accs[1]:6.3f} {accs[2]:6.3f}   {' '.join(free26)}")
    # confusion of designed alphabet at nominal and 0.5x
    for s in (1.0, 0.5):
        acc, pairs = evaluate(alpha, base.scaled(s), 6000, rng)
        top = sorted(pairs.items(), key=lambda kv: -kv[1])[:8]
        print(f"designed alphabet x{s}: acc {acc:.3f}; most common confusions (true->decoded, count/6000): " + ", ".join(f"{a}->{b} {n}" for (a, b), n in top))
    json.dump(out, open(SIM / "design_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
