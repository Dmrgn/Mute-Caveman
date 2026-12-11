"""Caveman-speak variant of the sentence-reconstruction experiment (word boundaries always present).

Targets are telegraphic ("caveman") versions of the existing sentence pool: articles, auxiliaries/copulas, most prepositions
and conjunctions are dropped. Inputs are noisy phoneme (variant A) or viseme (variant C) strings with '/' between words.
Extra condition: boundary errors (a true boundary is dropped, or a spurious one is inserted inside a word) at rate 0/5/15%.

  data/interim/llm2/cm/train_{A,C}.jsonl   {"input","output"}
  data/interim/llm2/cm/eval_{A,C}.jsonl    {"id","set","level","bnd","input","output","ter"}
     sets: cave300 (caveman, held out), clip36 (caveman-ified real clip sentences), norm100 (normal English, held out)
"""
import json, random, sys, zlib
import numpy as np
from common import *
from build_data import calibrate

CM = DATA / "cm"
ART = {"a", "an", "the"}
AUX = set("is are am was were be been being do does did have has had will would shall should can could may might must".split())
PREP = set("to of in on at for with by from as into onto about over under up out than then that this these those there its it's our their your his her".split())
CONJ = {"and", "or", "but", "so", "if", "because", "while", "when", "which", "who", "whom", "whose", "also", "very", "just"}


def caveman(sent, seed):
    """deterministic (per sentence) telegraphic rewrite; may return '' if too short."""
    r = random.Random(zlib.crc32((str(seed) + sent).encode()))
    out = []
    for w in sent.split():
        if w in ART: continue
        if w in AUX and r.random() < 0.95: continue
        if w in PREP and r.random() < 0.8: continue
        if w in CONJ and r.random() < 0.7: continue
        if w.endswith("'s") or w.endswith("'re") or w.endswith("'ll") or w.endswith("'ve"): w = w.split("'")[0]
        out.append(w)
    return " ".join(out)


def ok(t, d):
    w = t.split()
    return 2 <= len(w) <= 9 and all(x in d for x in w)


def boundary_noise(word_toks, unit, e, p, rng):
    """corrupt tokens (rate e) and then boundaries: each true boundary dropped w.p. p, spurious boundaries inserted so that their
    expected count equals p * (#boundaries). Returns the rendered token list (SEP between words, repeats collapsed inside words)."""
    nz = corrupt(word_toks, unit, e, rng) if e else [list(w) for w in word_toks]
    if p <= 0: return render(nz, True)
    nz = [w for w in nz if w]
    if not nz: return []
    nb = len(nz) - 1
    inner = sum(max(0, len(collapse(w)) - 1) for w in nz)
    q = min(1.0, p * nb / inner) if inner else 0.0
    words = [collapse(w) for w in nz]
    toks = []
    for i, w in enumerate(words):
        if i:
            if rng.random() >= p: toks.append(SEP)
            elif toks and w and toks[-1] == w[0]: w = w[1:]  # merged words: adjacent duplicate collapses
        for j, t in enumerate(w):
            if j and rng.random() < q: toks.append(SEP)
            toks.append(t)
    return toks


def main():
    d = load_dict()
    S = json.load(open(DATA / "sentences.json"))
    test_norm = S["test300"]; clip = S["clip36"]; clip_ph = S["clip36_phones"]
    # caveman targets
    cave_test = []
    for x in test_norm:
        c = caveman(x["text"], 1)
        if ok(c, d): cave_test.append((c, x["text"], x["src"]))
    cave_test = cave_test[:200] if len(cave_test) >= 200 else cave_test
    tset = {c for c, _, _ in cave_test}
    tw = [set(c.split()) for c in tset]
    def near(c):
        s = set(c.split()); return any(len(s & w) / max(1, len(s | w)) > 0.6 for w in tw)
    seen, train = set(), []
    for t in S["train"]:
        c = caveman(t, 1)
        if not ok(c, d) or c in tset or c in seen or near(c): continue
        seen.add(c); train.append(c)
    print("caveman: train", len(train), "cave test", len(cave_test), "e.g.", train[:4], flush=True)
    # clip: caveman-ify per real words; keep word -> phones alignment for the kept words
    clip_c = []
    for i, s in enumerate(clip):
        ws, ps = s.split(), clip_ph[i]
        keep = [j for j, w in enumerate(ws) if w in caveman(s, 1).split() or True]
        c = caveman(s, 1).split()
        # re-derive kept indices by replaying the same drop decisions
        r = random.Random(zlib.crc32((str(1) + s).encode())); kj = []
        for j, w in enumerate(ws):
            if w in ART: continue
            if w in AUX and r.random() < 0.95: continue
            if w in PREP and r.random() < 0.8: continue
            if w in CONJ and r.random() < 0.7: continue
            kj.append(j)
        if len(kj) >= 2: clip_c.append((" ".join(w.split("'")[0] if w.endswith(("'s", "'re", "'ll", "'ve")) else w for w in (ws[j] for j in kj)), [ps[j] for j in kj]))
    print("clip caveman", len(clip_c), clip_c[:3], flush=True)
    json.dump({"train": train, "cave_test": [c for c, _, _ in cave_test], "norm100": [n for _, n, _ in cave_test][:0]}, open(CM / "sentences_cm.json", "w"))

    E = {}
    for v in "AC":
        unit = VARIANTS[v][0]
        E[v] = {0.0: 0.0, 0.25: calibrate(train, d, unit, 0.25), 0.5: calibrate(train, d, unit, 0.5)}
        print(v, "e for TER 25/50%:", {k: round(x, 3) for k, x in E[v].items()}, flush=True)
    json.dump({v: {str(k): x for k, x in m.items()} for v, m in E.items()}, open(CM / "noise_e_cm.json", "w"))

    MIX = [0.0, 0.1, 0.25, 0.4, 0.5]; BMIX = [0.0, 0.0, 0.05, 0.15]  # boundary error rates, half clean
    for v in "AC":
        unit = VARIANTS[v][0]
        rng = np.random.default_rng(300 + ord(v))
        e_for = lambda tgt: E[v][0.5] * tgt / 0.5 if tgt not in E[v] else E[v][tgt]
        with open(CM / f"train_{v}.jsonl", "w") as f:
            for t in train:
                wt = word_units(t.split(), d, unit)
                for _ in range(2):
                    lvl = float(rng.choice(MIX)); p = float(rng.choice(BMIX))
                    toks = boundary_noise(wt, unit, e_for(lvl), p, rng)
                    f.write(json.dumps({"input": make_prompt(toks, unit, True), "output": t}) + "\n")
        evs = [("cave300", i, c, None) for i, (c, _, _) in enumerate(cave_test)] + [("clip36", i, c, ph) for i, (c, ph) in enumerate(clip_c)]
        norm = [(n, None) for _, n, _ in cave_test][:100]
        with open(CM / f"eval_{v}.jsonl", "w") as f:
            for st, i, t, cph in evs:
                wt = word_units(t.split(), d, unit) if cph is None else [w if unit == "phone" else [PHONE_TO_VISEME[p] for p in w] for w in cph]
                for lvl in (0.0, 0.25, 0.5):
                    for p in (0.0, 0.05, 0.15):
                        rr = np.random.default_rng(9000 + i * 17 + int(lvl * 100) * 3 + int(p * 100) + (0 if st == "cave300" else 99999))
                        toks = boundary_noise(wt, unit, E[v][lvl], p, rr)
                        f.write(json.dumps({"id": f"{st}-{i}", "set": st, "level": lvl, "bnd": p, "input": make_prompt(toks, unit, True),
                                            "output": t, "ter": ter(render(wt, True), toks)}) + "\n")
            for i, (t, _) in enumerate(norm):
                wt = word_units(t.split(), d, unit)
                for lvl in (0.0, 0.25, 0.5):
                    rr = np.random.default_rng(5000 + i * 17 + int(lvl * 100))
                    toks = boundary_noise(wt, unit, E[v][lvl], 0.0, rr)
                    f.write(json.dumps({"id": f"norm100-{i}", "set": "norm100", "level": lvl, "bnd": 0.0, "input": make_prompt(toks, unit, True),
                                        "output": t, "ter": ter(render(wt, True), toks)}) + "\n")
    print(open(CM / "train_C.jsonl").readline()[:500])
    print(sum(1 for _ in open(CM / "train_A.jsonl")), "train rows")


if __name__ == "__main__":
    main()
