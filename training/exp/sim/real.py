"""Step 5: decode the clip's *real* out-of-fold viseme streams with a lexicon = the words really in the clip + distractors.

This is the most optimistic lexicon possible (it contains every true word) - the question is how fast accuracy falls as distractors are added.
Channel costs are estimated cross-validated (6 blocks of sentences; each block decoded with a channel fitted on the other five), so the decoder
never sees the confusion statistics of the sentence it decodes. (The OOF ridge model itself was already 10-fold blocked.)
Compared against the same decoder on i.i.d.-simulated noise from the same fitted channel (does the simulator match reality?).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from channel import align  # noqa: E402
from common import NV, SIM, Channel, Lexicon, collapse, edit_ops, pron_dict  # noqa: E402
from wordfreq import top_n_list, word_frequency  # noqa: E402

NFOLD = 6


def fit_channel(sents, k=5.0):
    C = np.zeros((NV, NV)); dele = np.zeros(NV); n_true = np.zeros(NV); ins_c = np.zeros(NV); ins = 0
    for t, p in sents:
        for a, b in align(t, p):
            if a is None: ins_c[b] += 1; ins += 1
            elif b is None: dele[a] += 1; n_true[a] += 1
            else: C[a, b] += 1; n_true[a] += 1
    T = n_true.sum(); pool = C.sum(0) / C.sum(); pdl = dele.sum() / T
    P = np.zeros((NV, NV)); pdel = np.zeros(NV)
    for a in range(NV):
        cnt = np.append(C[a], dele[a]); prior = np.append(pool * (1 - pdl), pdl)
        r = (cnt + k * prior) / (cnt.sum() + k); P[a], pdel[a] = r[:NV], r[NV]
    return Channel(P, pdel, ins / T, (ins_c + 1) / (ins_c + 1).sum())


def main():
    words = json.load(open(SIM / "real_words.json"))
    words = [w for w in words if w["true"]]
    segs = sorted({w["seg"] for w in words})
    fold_of = {s: i * NFOLD // len(segs) for i, s in enumerate(segs)}
    chans = {f: fit_channel([(w["true"], w["pred"]) for w in words if fold_of[w["seg"]] != f]) for f in range(NFOLD)}
    prons = defaultdict(list)
    for w in words:
        t = tuple(w["true"])
        if t not in prons[w["word"]]: prons[w["word"]].append(t)
    types = sorted(prons)
    dct = pron_dict()
    top = [w for w in top_n_list("en", 60000) if w in dct and w.isalpha() and w not in prons]
    print(f"{len(words)} word instances, {len(types)} word types, {len(segs)} sentences, {NFOLD} channel folds")
    wf = lambda w: word_frequency(w, "en") + 1e-8
    rng = np.random.default_rng(0)
    out = {}

    def lexicon(V):
        vocab = types + top[:max(0, V - len(types))]
        lx = Lexicon(vocab, {w: wf(w) for w in vocab}, prons=dict(prons))
        return lx

    print("\nA. isolated words, true (acoustic) word boundaries; accuracy over all clip word instances")
    print(f"{'V':>6s} {'prior':>6s} {'real top1':>10s} {'real top5':>10s} {'sim top1':>9s} {'sim top5':>9s} {'shuffled top1':>14s} {'null-stream top1':>17s}")
    perm = rng.permutation(len(words))
    for V in (len(types), 300, 1000, 5000):
        lx = lexicon(V)
        for prior in ("none", "uni"):
            res = defaultdict(list)
            for i, w in enumerate(words):
                ch = chans[fold_of[w["seg"]]]
                for kind, stream in (("real", w["pred"]), ("shuf", words[perm[i]]["pred"]),
                                     ("sim", None), ("null", [])):
                    if kind == "sim":
                        hits = []
                        for r in range(3):
                            s = collapse(ch.corrupt(w["true"], rng))
                            top5, _ = lx.classify(s, ch, prior, 5) if s else ([], None)
                            hits.append((bool(top5) and lx.words[top5[0]] == w["word"], w["word"] in [lx.words[x] for x in top5]))
                        res["sim1"].append(np.mean([h[0] for h in hits])); res["sim5"].append(np.mean([h[1] for h in hits]))
                        continue
                    if kind == "null":
                        if i % 10: continue
                        top5 = list(np.argsort(lx.uni if prior == "uni" else np.zeros(lx.V))[:5]) if True else []
                        res["null1"].append(lx.words[top5[0]] == w["word"]); continue
                    top5, _ = lx.classify(stream, ch, prior, 5) if stream else ([], None)
                    res[kind + "1"].append(bool(top5) and lx.words[top5[0]] == w["word"])
                    res[kind + "5"].append(w["word"] in [lx.words[x] for x in top5])
            m = {k: float(np.mean(v)) for k, v in res.items()}
            out[f"A|{V}|{prior}"] = m
            print(f"{V:6d} {prior:>6s} {m['real1']:10.3f} {m['real5']:10.3f} {m['sim1']:9.3f} {m['sim5']:9.3f} {m['shuf1']:14.3f} {m['null1']:17.3f}")
    print(f"  n={len(words)} instances; 95% binomial half-width about +-0.05 at p=0.3, +-0.02 at p=0.02")

    print("\nB. whole sentences (36) from the real streams, beam segmentation; word accuracy (hits / reference words)")
    segw = defaultdict(list)
    for w in words: segw[w["seg"]].append(w)
    print(f"{'V':>6s} {'boundaries':>10s} {'lm':>5s} {'real acc':>9s} {'sim acc':>8s}")
    for V in (len(types), 1000, 5000):
        lx = lexicon(V)
        for bnd in ("true", "none"):
            for lm in ("none", "uni"):
                acc = {"real": [0, 0], "sim": [0, 0]}
                for kind in ("real", "sim"):
                    for seg, ws in segw.items():
                        ch = chans[fold_of[seg]]
                        for rep in range(1 if kind == "real" else 3):
                            stream, marks = [], [0]
                            for w in ws:
                                p = w["pred"] if kind == "real" else collapse(ch.corrupt(w["true"], rng))
                                if not p: continue
                                if bnd == "none" and stream and stream[-1] == p[0]: p = p[1:]
                                if not p: continue
                                if stream: marks.append(1)
                                for q, t in enumerate(p):
                                    if q: marks.append(0)
                                    stream.append(t)
                            ref = [w["word"] for w in ws]
                            if not stream: acc[kind][1] += len(ref); continue
                            hyp = lx.decode(stream, ch, marks if bnd == "true" else None, pd=0.999, pf=0.001, lm=lm, lmw=1.0, wip=0.0)[0]
                            acc[kind][0] += edit_ops(ref, [lx.words[x] for x in hyp])[0]; acc[kind][1] += len(ref)
                out[f"B|{V}|{bnd}|{lm}"] = {k: v[0] / v[1] for k, v in acc.items()}
                print(f"{V:6d} {bnd:>10s} {lm:>5s} {acc['real'][0] / acc['real'][1]:9.3f} {acc['sim'][0] / acc['sim'][1]:8.3f}")
    json.dump(out, open(SIM / "real_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
