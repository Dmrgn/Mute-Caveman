"""Generative model of the lipreading CTC channel: true phones (+ word boundaries) -> noisy hypothesis, calibrated to real held-out output.

    python training/llm/noise.py            # fit on take 12 real hypotheses, check the simulated statistics against takes 12 and 13, save channel.json

What is modelled (all measured on real held-out hypotheses, see docs):
  * per-phone deletion / substitution rates (shrunk towards the viseme-group rate, because the raw per-phone matrix does not transfer between takes)
  * substitutions: mostly inside the viseme group (p/b/m, f/v, ...) plus "filler" vowels the model falls back on, empirical per-phone confusions as a small extra
  * insertions, dropped word boundaries, spurious boundaries
  * per-sentence severity (lognormal) and error bursts (two-state hazard), so PER varies between sentences and errors cluster like the real ones
`gamma` scales every rate and is set so the mean PER equals the real mean.
"""
import collections, glob, json, math, random, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "data/interim/llm3/real_hyps"
GROUPS = ["P B M", "F V", "TH DH", "S Z T D N L", "SH ZH CH JH", "K G NG HH", "R W ER Y", "AA AE AH AW AY", "EH EY IH IY", "AO OW OY UW UH"]
CLS = {p: i for i, g in enumerate(GROUPS) for p in g.split()}
PHONES = [p for g in GROUPS for p in g.split()]


def align(ref, hyp):
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), np.int32); d[:, 0] = np.arange(n + 1); d[0] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append((ref[i - 1], hyp[j - 1])); i -= 1; j -= 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            ops.append((ref[i - 1], None)); i -= 1
        else:
            ops.append((None, hyp[j - 1])); j -= 1
    return ops[::-1]


def words_of(s):
    out = [[]]
    for t in s.split():
        if t == "|": out.append([])
        else: out[-1].append(t)
    return [w for w in out if w]


def load_real(kind):
    """kind 'val' (take 12) or 'test' (take 13): list of (ref_words, hyp_words) over all saved runs."""
    rows = []
    for f in sorted(set(glob.glob(str(REAL / f"*_{kind}.jsonl")))):  # (an earlier version also globbed "*hyps_{kind}" and counted a1 twice)
        for l in open(f):
            r = json.loads(l); rows.append((words_of(r["ref"]), words_of(r["hyp"])))
    return rows


def stats(pairs):
    """Statistics of (ref_words, hyp_words) pairs; the same function is applied to real and simulated data."""
    per, runs, C = [], [], collections.Counter()
    bh = br = bt = 0
    for rw, hw in pairs:
        rp = [p for w in rw for p in w]; hp = [p for w in hw for p in w]
        ops = align(rp, hp); e = 0; run = 0
        for a, b in ops:
            bad = a != b; e += bad
            if bad: run += 1
            elif run: runs.append(run); run = 0
            C["del" if b is None else "ins" if a is None else "sub" if a != b else "ok"] += 1
        if run: runs.append(run)
        per.append(e / max(len(rp), 1))
        # boundaries: align full sequences with '|'
        rs = [t for i, w in enumerate(rw) for t in (w + ["|"] if i < len(rw) - 1 else w)]
        hs = [t for i, w in enumerate(hw) for t in (w + ["|"] if i < len(hw) - 1 else w)]
        for a, b in align(rs, hs):
            if a == "|" and b == "|": bh += 1
        br += len(rw) - 1; bt += len(hw) - 1
    per = np.array(per); nref = C["ok"] + C["sub"] + C["del"]
    return dict(per=per.mean(), per_sd=per.std(), per_q10=np.percentile(per, 10), per_q90=np.percentile(per, 90),
                dele=C["del"] / nref, sub=C["sub"] / nref, ins=C["ins"] / nref, brecall=bh / max(br, 1), bprec=bh / max(bt, 1),
                run=float(np.mean(runs)) if runs else 0.0, len_ratio=sum(len(w) for _, hw in pairs for w in hw) / sum(len(w) for rw, _ in pairs for w in rw))


class Channel:
    def __init__(self, d):
        self.__dict__.update(d)

    @staticmethod
    def fit(pairs, kappa=15.0, a=3.0):
        n, dele, sub = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
        ins, filler, bg, bdrop, btot, bspur, gaps = collections.Counter(), collections.Counter(), 0, 0, 0, 0, 0
        for rw, hw in pairs:
            rp = [p for w in rw for p in w]; hp = [p for w in hw for p in w]
            for x, y in align(rp, hp):
                if x is None: ins[y] += 1; filler[y] += 1
                else:
                    n[x] += 1
                    if y is None: dele[x] += 1
                    elif y != x: sub[x][y] += 1; filler[y] += 1
            rs = [t for i, w in enumerate(rw) for t in (w + ["|"] if i < len(rw) - 1 else w)]
            hs = [t for i, w in enumerate(hw) for t in (w + ["|"] if i < len(hw) - 1 else w)]
            for x, y in align(rs, hs):
                if x == "|": btot += 1; bdrop += (y != "|")
                elif x is None and y == "|": bspur += 1
            gaps += sum(len(w) - 1 for w in rw)
        cls_n, cls_d, cls_s = collections.Counter(), collections.Counter(), collections.Counter()
        for p in n: cls_n[CLS[p]] += n[p]; cls_d[CLS[p]] += dele[p]; cls_s[CLS[p]] += sum(sub[p].values())
        tot_n = sum(n.values()); g_d = sum(dele.values()) / tot_n; g_s = sum(sum(s.values()) for s in sub.values()) / tot_n
        d, s, T = {}, {}, {}
        ftot = sum(filler.values()); F = {q: filler[q] / ftot for q in PHONES}
        for p in PHONES:
            cd = cls_d[CLS[p]] / max(cls_n[CLS[p]], 1) if cls_n[CLS[p]] else g_d
            cs = cls_s[CLS[p]] / max(cls_n[CLS[p]], 1) if cls_n[CLS[p]] else g_s
            d[p] = (dele[p] + kappa * cd) / (n[p] + kappa); s[p] = (sum(sub[p].values()) + kappa * cs) / (n[p] + kappa)
            mates = [q for q in GROUPS[CLS[p]].split() if q != p]
            G = {q: 0.5 * F[q] + (0.5 / len(mates) if q in mates else 0) for q in PHONES}; z = sum(G.values()); G = {q: v / z for q, v in G.items()}
            t = {q: sub[p][q] + a * G[q] for q in PHONES if q != p}; z = sum(t.values()); T[p] = {q: v / z for q, v in t.items()}
        return Channel(dict(d=d, s=s, T=T, ins_rate=sum(ins.values()) / tot_n, F=F, b_keep=1 - bdrop / max(btot, 1), b_spur=bspur / max(gaps, 1),
                            gamma=1.0, gd=1.0, gs=1.0, sigma=0.3, beta=0.5, p_bad=0.35, persist=0.8, spur_boost=1.0, ins_boost=4.0))

    def sample(self, words, rng, sev=1.0):
        """words: list of phone lists (true) -> list of phone lists (noisy, may merge / lose words)."""
        m = sev * math.exp(rng.gauss(0, self.sigma) - self.sigma ** 2 / 2)
        pb = self.p_bad; bad = rng.random() < pb; hi = 1 + self.beta; lo = max(0.05, 1 - self.beta * pb / (1 - pb))
        out, keep_prev = [], None
        for wi, w in enumerate(words):
            nw = []
            for p in w:
                # two-state hazard: stay with prob `persist`, else redraw from the stationary distribution
                if rng.random() > self.persist: bad = rng.random() < pb
                k = m * (hi if bad else lo)
                dp, sp = min(0.92, k * self.gd * self.d[p]), min(0.92, k * self.gs * self.s[p]); z = dp + sp
                if z > 0.97: dp, sp = dp * 0.97 / z, sp * 0.97 / z
                r = rng.random()
                if r < dp: pass
                elif r < dp + sp:
                    q = rng.choices(list(self.T[p]), list(self.T[p].values()))[0]; nw.append(q)
                else: nw.append(p)
                if rng.random() < self.gamma * m * self.ins_rate * self.ins_boost * (hi if bad else lo):
                    nw.append(rng.choices(list(self.F), list(self.F.values()))[0])
            out.append(nw)
        # boundaries: whole-word deletions collapse their boundaries; each remaining boundary survives with b_keep; spurious ones inside words
        res, cur = [], []
        for wi, nw in enumerate(out):
            for j, p in enumerate(nw):
                cur.append(p)
                if j < len(nw) - 1 and rng.random() < self.b_spur * self.spur_boost:
                    res.append(cur); cur = []
            if wi < len(out) - 1:
                if nw and rng.random() < self.b_keep:
                    res.append(cur); cur = []
        res.append(cur)
        return [w for w in res if w]


def simulate(ch, refs, reps, seed=0, sev=1.0):
    rng = random.Random(seed)
    return [(rw, ch.sample(rw, rng, sev)) for rw in refs for _ in range(reps)]


def calibrate(ch, real_pairs, refs):
    """Grid over (sigma, beta); for each, iterate the deletion scale gd and substitution scale gs so the simulated deletion and substitution
    fractions equal the real ones; keep the (sigma, beta) whose per-sentence spread, quantiles, error-run length and boundary recall match best."""
    tgt = stats(real_pairs); best = None
    for sigma in (0.0, 0.3, 0.6):
        for beta in (0.0, 0.8, 1.6):
            ch.sigma, ch.beta, ch.gd, ch.gs = sigma, beta, 1.0, 1.0
            for _ in range(7):
                st = stats(simulate(ch, refs, 12))
                ch.gd *= (tgt["dele"] / st["dele"]) ** 0.8; ch.gs *= (tgt["sub"] / st["sub"]) ** 0.8
            st = stats(simulate(ch, refs, 25, seed=1))
            loss = sum(((st[k] - tgt[k]) / sc) ** 2 for k, sc in (("per", .02), ("per_sd", .03), ("per_q10", .05), ("per_q90", .05), ("dele", .03), ("sub", .03), ("run", .4), ("brecall", .05)))
            if best is None or loss < best[0]: best = (loss, sigma, beta, ch.gd, ch.gs)
    _, ch.sigma, ch.beta, ch.gd, ch.gs = best
    return best


if __name__ == "__main__":
    val, test = load_real("val"), load_real("test")
    ch = Channel.fit(val)
    refs_val = list({tuple(map(tuple, r)) for r, _ in val}); refs_val = [list(map(list, r)) for r in refs_val]
    refs_test = list({tuple(map(tuple, r)) for r, _ in test}); refs_test = [list(map(list, r)) for r in refs_test]
    print("fit on take 12:", len(val), "real hyps over", len(refs_val), "sentences")
    ch.spur_boost, ch.ins_boost = 8.0, 4.0  # the alignment under-counts spurious boundaries / insertions, so the raw fitted rates are boosted (tuned to match bprec / ins)
    print("calibration (loss, sigma, beta, gd, gs):", calibrate(ch, val, refs_val))
    keys = ["per", "per_sd", "per_q10", "per_q90", "dele", "sub", "ins", "brecall", "bprec", "run", "len_ratio"]
    print(f"{'':22}" + "".join(f"{k:>9}" for k in keys))
    for name, real, refs in (("take 12 real (fit)", val, refs_val), ("take 12 simulated", None, refs_val), ("take 13 real (held out)", test, refs_test), ("take 13 simulated", None, refs_test)):
        st = stats(real if real is not None else simulate(ch, refs, 40, seed=7))
        print(f"{name:22}" + "".join(f"{st[k]:9.3f}" for k in keys))
    json.dump({k: v for k, v in ch.__dict__.items()}, open(ROOT / "data/interim/llm3/channel.json", "w"))
