"""Steps 2-3: sweep vocabulary size x error scenario x boundary regime x language prior on simulated noisy viseme streams.

Simulation per test sentence: each word's (first-variant) viseme string goes through the derived token channel; words are joined with
boundary behaviour set by the regime:
  perfect : a pause + marker at every word boundary, no false markers (user-imposed pause, perfectly detected)
  b5      : boundary detected w.p. 0.95, false marker w.p. 0.02 per word-internal gap (~6% of multi-token words split)
  b15     : 0.85 / 0.05 (~15% dropped, ~15% of words split)
  pd70    : 0.70 / 0.05
  none    : no markers; a repeated viseme across the word boundary merges (as greedy collapse would do)
Decoders: beam segmentation over the lexicon (weighted edit distance from the channel NLLs) with language prior none|uni|bi;
plus isolated-word classification (perfect regime) with uniform / unigram prior.

    python sweep.py [--sizes 20,50,...] [--max-eval 250]
"""
import json
import multiprocessing as mp
import os
import sys
import time
import zlib
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import SIM, Channel, Lexicon, collapse, edit_ops, pron_dict  # noqa: E402
from wordfreq import word_frequency  # noqa: E402

SCALES = [1.0, 0.5, 0.25]
REGIMES = {"perfect": dict(pd=1.0, pf=0.0, dpd=0.999, dpf=0.001), "b5": dict(pd=0.95, pf=0.02, dpd=0.95, dpf=0.02),
           "b15": dict(pd=0.85, pf=0.05, dpd=0.85, dpf=0.05), "pd70": dict(pd=0.7, pf=0.05, dpd=0.7, dpf=0.05),
           "none": dict(pd=0.0, pf=0.0, dpd=0.5, dpf=0.5)}
LMS = ["none", "uni", "bi"]
DEV, NSAVE = 40, 60
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
SUF = "" if arg("--style", "natural") == "natural" else "_" + arg("--style", "natural")


def make_stream(words, chan, regime, rng):
    """-> (stream tokens, marks list (marks[p] for gap p), per-word noisy outputs, true boundaries as marks)"""
    pd_ = pron_dict()
    R = REGIMES[regime]
    outs = [collapse(chan.corrupt(list(pd_[w][0]), rng)) for w in words]
    stream, marks = [], [0]
    for o in outs:
        if not o: continue
        if stream:  # boundary gap between words
            pause = rng.random() < R["pd"]
            if not pause and stream[-1] == o[0]:
                o = o[1:]  # merge across the boundary when nothing separates the words
                if not o: continue
            marks.append(int(pause))
        for k, t in enumerate(o):
            if k > 0 or not stream: pass
            if k > 0:
                marks.append(int(rng.random() < R["pf"]))
            stream.append(t)
        # marks appended: boundary mark (if stream non-empty before) + internal gaps
    return stream, marks, outs


def prior_unigram(vocab, train):
    c = {}
    for s in train:
        for w in s: c[w] = c.get(w, 0) + 1
    wf = np.array([word_frequency(w, "en") for w in vocab]) + 1e-9
    cc = np.array([c.get(w, 0) + 0.5 for w in vocab])
    p = 0.5 * cc / cc.sum() + 0.5 * wf / wf.sum()
    return dict(zip(vocab, p))


def score(ref, hyp):
    h, s, d, i = edit_ops(ref, hyp)
    return [h, s, d, i, int(ref == hyp)]


def run_size(N):
    t0 = time.time()
    sets = json.load(open(SIM / f"sets{SUF}.json"))[str(N)]
    vocab, train, test = sets["vocab"], sets["train"], sets["test"]
    rng0 = np.random.default_rng(N)
    order = rng0.permutation(len(test))
    dev = [test[i] for i in order[:DEV]]
    ev = [test[i] for i in order[DEV:DEV + int(arg("--max-eval", 250))]]
    lex = Lexicon(vocab, prior_unigram(vocab, train))
    lex.set_bigram(train)
    base = Channel.load()
    rows, saves = [], []
    first = {}
    for w in lex.words: first.setdefault(tuple(pron_dict()[w][0]), []).append(w)
    homophene = sum(len(v) for v in first.values() if len(v) > 1)
    for scale in SCALES:
        chan = base.scaled(scale)
        # tune (lm weight, word penalty) on dev, regime 'none', per LM; the dev sentences are held out of the LM training data and of eval
        tuned = {}
        for lm in LMS:
            best = None
            for lmw in ([0.0] if lm == "none" else [0.5, 1.0, 2.0]):
                for wip in (0.0, 2.0, 4.0):
                    h = n = 0
                    for i, ref in enumerate(dev):
                        rng = np.random.default_rng(10_000 + i)
                        st, mk, _ = make_stream(ref, chan, "none", rng)
                        if not st: n += len(ref); continue
                        hyp = lex.decode(st, chan, None, lm=lm, lmw=lmw, wip=wip)[0]
                        h += edit_ops(ref, [lex.words[x] for x in hyp])[0]; n += len(ref)
                    if best is None or h > best[0]: best = (h, lmw, wip)
            tuned[lm] = best[1:]
        for regime, R in REGIMES.items():
            res = {lm: [] for lm in LMS}
            iso = {"uni": [], "prior": []}
            top5 = []
            for i, ref in enumerate(ev):
                rng = np.random.default_rng(zlib.crc32(f'{N}|{scale}|{regime}|{i}'.encode()))
                st, mk, outs = make_stream(ref, chan, regime, rng)
                if not st:
                    for lm in LMS: res[lm].append([0, 0, len(ref), 0, 0])
                    continue
                pre = lex.spans(st, chan)
                sv = {}
                for lm in LMS:
                    lmw, wip = tuned[lm]
                    nb = 8 if (lm == "uni" and i < NSAVE) else 1
                    hyps = lex.decode(st, chan, mk if regime != "none" else None, pd=R["dpd"], pf=R["dpf"], lm=lm, lmw=lmw, wip=wip, nbest=nb, pre=pre)
                    res[lm].append(score(ref, [lex.words[x] for x in hyps[0]]))
                    sv[lm] = [[lex.words[x] for x in h] for h in hyps]
                if regime == "perfect":
                    hits_u = hits_p = 0; slots = []
                    for w, o in zip(ref, outs):
                        cu = lex.classify(o, chan, "none", 5)[0] if o else []
                        cp = lex.classify(o, chan, "uni", 5)[0] if o else []
                        hits_u += bool(cu) and lex.words[cu[0]] == w
                        hits_p += bool(cp) and lex.words[cp[0]] == w
                        slots.append(dict(cand=[lex.words[x] for x in cp], true_in_top5=w in [lex.words[x] for x in cp], empty=not o))
                    iso["uni"].append([hits_u, len(ref)]); iso["prior"].append([hits_p, len(ref)])
                    top5.append(sum(s["true_in_top5"] for s in slots))
                if i < NSAVE:
                    saves.append(dict(N=N, scale=scale, regime=regime, i=i, ref=ref, slots=slots if regime == "perfect" else None,
                                      nbest=sv["uni"], bi=sv["bi"][0], uni1=sv["uni"][0], none1=sv["none"][0]))
            for lm in LMS:
                rows.append(dict(N=N, scale=scale, regime=regime, lm=lm, kind="seg", tuned=tuned[lm], per=res[lm]))
            if regime == "perfect":
                for k in ("uni", "prior"):
                    rows.append(dict(N=N, scale=scale, regime=regime, lm="iso-" + k, kind="iso", per=iso[k]))
                rows.append(dict(N=N, scale=scale, regime=regime, lm="top5", kind="iso", per=[[a, len(r)] for a, r in zip(top5, ev)]))
        print(f"N={N} scale={scale} done ({time.time() - t0:.0f}s) tuned={tuned}", flush=True)
    with open(SIM / f"sweep{SUF}_N{N}.json", "w") as f:
        json.dump(dict(N=N, rows=rows, saves=saves, n_eval=len(ev), homophene_words=homophene, V=lex.V, E=lex.E), f)
    return N


if __name__ == "__main__":
    sizes = [int(x) for x in arg("--sizes", "5000,1000,300,100,50,20").split(",")]
    with mp.Pool(int(arg("--procs", 3))) as p:
        for n in p.imap_unordered(run_size, sizes): print("finished", n, flush=True)
