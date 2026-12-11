"""Build the synthetic train/eval sets for the phoneme/viseme -> sentence experiment.

  data/interim/llm2/sentences.json   {"train": [...], "test300": [...], "clip36": [...]}   (normalised text)
  data/interim/llm2/train_<V>.jsonl  {"input","output"} per variant V in A..D (mix of noise levels)
  data/interim/llm2/eval_<V>.jsonl   {"id","set","level","input","output","ter"} for test300 + clip36 at noise 0/25/50
"""
import json, random, sys
import numpy as np
from common import *


def calibrate(sents, d, unit, target, n=400):
    """find e such that mean rendered-token TER ~= target."""
    rng = np.random.default_rng(0)
    lo, hi = 0.0, 1.0
    for _ in range(14):
        e = (lo + hi) / 2; ts = []
        for s in sents[:n]:
            wt = word_units(s.split(), d, unit)
            ts.append(ter(render(wt, True), render(corrupt(wt, unit, e, rng), True)))
        lo, hi = (e, hi) if np.mean(ts) < target else (lo, e)
    return (lo + hi) / 2


def main():
    d = load_dict()
    rows = [json.loads(l) for l in (DATA / "text_raw.jsonl").read_text().splitlines()]
    seen, sents = set(), []
    for r in rows:
        t = norm_text(r["text"]); w = t.split()
        if t in seen or not (3 <= len(w) <= 16) or not all(x in d for x in w) or len(t) < 12: continue
        seen.add(t); sents.append((t, r["src"]))
    # clip sentences (held out of everything): word->phones from the real MFA alignment (G2P covers OOV technical words)
    from label import normalize
    clip, clip_ph = [], []
    for f in sorted((ROOT / "data/interim/mfa_out").glob("seg*.json")):
        tiers = json.load(open(f))["tiers"]
        wps = []
        for (w0, w1, w) in tiers["words"]["entries"]:
            if not w or w in ("spn", "<unk>"): continue
            ph = [p.rstrip("012") for (p0, p1, p) in tiers["phones"]["entries"] if p0 >= w0 - 1e-3 and p1 <= w1 + 1e-3 and p.rstrip("012") in PHONE_TO_VISEME]
            wps.append((w, ph))
        clip.append(" ".join(w for w, _ in wps)); clip_ph.append([p for _, p in wps])
    print("clip sentences:", len(clip), "example:", clip[0], clip_ph[0][:3])
    clipset = set(clip)
    rnd = random.Random(1); rnd.shuffle(sents)
    sents = [x for x in sents if x[0] not in clipset]
    # test300: 150 cerebras + 150 hf; drop from train any sentence sharing >=60% of test word-set (near dups)
    test = [x for x in sents if x[1] == "cerebras"][:150] + [x for x in sents if x[1] == "hf"][:150]
    testset = {x[0] for x in test}
    tw = [set(t.split()) for t, _ in test]
    def near(t):
        s = set(t.split()); return any(len(s & w) / max(1, len(s | w)) > 0.6 for w in tw)
    train = [x for x in sents if x[0] not in testset and not near(x[0])]
    print(f"train {len(train)} (cerebras {sum(s == 'cerebras' for _, s in train)}) test {len(test)} clip {len(clip)}")
    json.dump({"train": [t for t, _ in train], "test300": [{"text": t, "src": s} for t, s in test], "clip36": clip, "clip36_phones": clip_ph},
              open(DATA / "sentences.json", "w"))

    trs = [t for t, _ in train]
    E = {}
    for v, (unit, bnd) in VARIANTS.items():
        E[v] = {0.0: 0.0, 0.25: calibrate(trs, d, unit, 0.25), 0.5: calibrate(trs, d, unit, 0.5)}
        print(v, "e for TER 25/50%:", round(E[v][0.25], 3), round(E[v][0.5], 3))
    json.dump({v: {str(k): x for k, x in m.items()} for v, m in E.items()}, open(DATA / "noise_e.json", "w"))

    MIX = [0.0, 0.1, 0.25, 0.4, 0.5]  # TER targets for training mix
    for v, (unit, bnd) in VARIANTS.items():
        rng = np.random.default_rng(100 + ord(v))
        ev = {0.0: 0.0}
        # interpolate e for training-mix TER levels (TER ~ linear in e)
        e_for = lambda tgt: E[v][0.5] * tgt / 0.5 if tgt not in E[v] else E[v][tgt]
        with open(DATA / f"train_{v}.jsonl", "w") as f:
            for t in trs:
                wt = word_units(t.split(), d, unit)
                # two views per sentence: clean-ish + noisy; levels drawn uniformly from MIX (x2 views)
                for lvl in rng.choice(MIX, 2):
                    toks = render(corrupt(wt, unit, e_for(lvl), rng), bnd) if lvl else render(wt, bnd)
                    f.write(json.dumps({"input": make_prompt(toks, unit, bnd), "output": t}) + "\n")
        with open(DATA / f"eval_{v}.jsonl", "w") as f:
            evs = [("test300", i, t, None) for i, (t, _) in enumerate(test)] + [("clip36", i, c, clip_ph[i]) for i, c in enumerate(clip)]
            for st, i, t, cph in evs:
                wt = word_units(t.split(), d, unit) if cph is None else [w if unit == "phone" else [PHONE_TO_VISEME[p] for p in w] for w in cph]
                for lvl in (0.0, 0.25, 0.5):
                    rr = np.random.default_rng(hash((st, i, str(lvl))) % 2**32 if False else 7000 + i * 13 + int(lvl * 100) + (0 if st == "test300" else 99999))
                    nz = corrupt(wt, unit, E[v][lvl], rr) if lvl else wt
                    toks = render(nz, bnd)
                    f.write(json.dumps({"id": f"{st}-{i}", "set": st, "level": lvl, "input": make_prompt(toks, unit, bnd),
                                        "output": t, "ter": ter(render(wt, bnd), toks)}) + "\n")
    print(open(DATA / "train_D.jsonl").readline()[:600])


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "training"))
    main()
