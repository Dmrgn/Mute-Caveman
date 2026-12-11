"""Follow-up to real.py: real vs simulated isolated-word accuracy by word length (viseme tokens), lexicon = clip types + distractors up to V, uniform prior.
Also: a 'sim-fair' variant of the real lexicon check where errors are still i.i.d. but the channel is fitted on the word streams (as in real.py)."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import real as R  # noqa: E402
from common import SIM, Lexicon, collapse, pron_dict  # noqa: E402
import json
from wordfreq import top_n_list, word_frequency  # noqa: E402

words = [w for w in json.load(open(SIM / "real_words.json")) if w["true"]]
segs = sorted({w["seg"] for w in words}); fold_of = {s: i * R.NFOLD // len(segs) for i, s in enumerate(segs)}
chans = {f: R.fit_channel([(w["true"], w["pred"]) for w in words if fold_of[w["seg"]] != f]) for f in range(R.NFOLD)}
prons = defaultdict(list)
for w in words:
    if tuple(w["true"]) not in prons[w["word"]]: prons[w["word"]].append(tuple(w["true"]))
types = sorted(prons); dct = pron_dict()
top = [w for w in top_n_list("en", 60000) if w in dct and w.isalpha() and w not in prons]
rng = np.random.default_rng(1)
bins = [(1, 2), (3, 4), (5, 6), (7, 30)]
print("real vs sim isolated top-1 / top-5 by true word length (tokens); uniform prior; n = instances")
for V in (len(types), 1000):
    lx = Lexicon(types + top[:max(0, V - len(types))], None, prons=dict(prons))
    print(f"V={V}")
    for lo, hi in bins:
        sel = [w for w in words if lo <= len(w["true"]) <= hi]
        r1 = r5 = s1 = s5 = 0
        for w in sel:
            ch = chans[fold_of[w["seg"]]]
            t, _ = lx.classify(w["pred"], ch, "none", 5) if w["pred"] else ([], 0)
            r1 += bool(t) and lx.words[t[0]] == w["word"]; r5 += w["word"] in [lx.words[x] for x in t]
            for _ in range(4):
                o = collapse(ch.corrupt(w["true"], rng))
                t, _ = lx.classify(o, ch, "none", 5) if o else ([], 0)
                s1 += (bool(t) and lx.words[t[0]] == w["word"]) / 4; s5 += (w["word"] in [lx.words[x] for x in t]) / 4
        n = len(sel)
        print(f"  {lo}-{hi} tokens n={n:3d}  real top1 {r1 / n:.3f} top5 {r5 / n:.3f}   sim top1 {s1 / n:.3f} top5 {s5 / n:.3f}")
