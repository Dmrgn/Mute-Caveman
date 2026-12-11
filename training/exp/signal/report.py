"""Aggregate all oof_*.npy into markdown tables (accuracy, balanced acc, tongue-5, per-class recall, paired fold diffs)."""
import json, sys
import numpy as np
from cvlib import *

S = {p.stem[4:]: np.load(p) for p in sorted(SIG.glob("oof_*.npy"))}
M = {n: metrics(s) for n, s in S.items() if np.abs(s).sum(1).all() or True}
# skip incomplete CNN runs (a fold with all-zero scores)
M = {n: m for n, m in M.items() if all(np.abs(S[n][BLOCKS[b]]).sum() > 0 for b in range(NB))}
sd = lambda x: np.std(x, ddof=1)
majT = np.bincount(LAB[np.isin(LAB, TONGUE)], minlength=K)[TONGUE].max() / np.isin(LAB, TONGUE).sum()
print(f"majority class share (14-way) {np.bincount(LAB).max()/N:.3f}; tongue-5 subset: {np.isin(LAB, TONGUE).sum()} frames, majority share {majT:.3f}, chance 0.200\n")

print("### Overall (blocked 10-fold OOF; fold sd = sd of the 10 per-fold accuracies; d = paired per-fold difference to the landmark ridge baseline of the same window, mean +- s.e.)\n")
print("| method | k | acc | fold sd | bal. acc | tongue-5 acc | d acc vs lm (+-se) | d bal vs lm |\n|---|---|---|---|---|---|---|---|")
for n, m in M.items():
    k = int(n.rsplit("_k", 1)[1]); base = f"lm_fixed_k{k}"
    if base not in M: continue
    da = np.array(m["fold_acc"]) - np.array(M[base]["fold_acc"])
    print(f"| {n.rsplit('_k',1)[0]} | {k} | {m['acc']:.3f} | {m['fold_sd']:.3f} | {m['bal']:.3f} | {m['tongue5']:.3f} | {da.mean():+.3f} (+-{sd(da)/np.sqrt(NB):.3f}) | {m['bal']-M[base]['bal']:+.3f} |")

sel = [n for n in sys.argv[1:] if n in M]
if sel:
    print("\n### Per-class recall (pooled OOF)\n")
    print("| method | " + " | ".join(VISEMES) + " |\n|" + "---|" * (K + 1))
    for n in sel:
        r = M[n]["recall"]; print(f"| {n} | " + " | ".join(f"{x:.2f}" for x in r) + " |")
    print(f"\nclass frequency (frames): " + ", ".join(f"{v} {int((LAB==k).sum())}" for k, v in enumerate(VISEMES)))
    print("\n### Tongue-class confusion (rows = true, restricted to argmax among TDNL/KGH/SZ/TH/IY scores; row-normalised)\n")
    for n in sel:
        m = np.isin(LAB, TONGUE); y = np.array([TONGUE.index(v) for v in LAB[m]]); p = S[n][m][:, TONGUE].argmax(1)
        C = np.zeros((5, 5)); np.add.at(C, (y, p), 1); C /= C.sum(1, keepdims=True)
        print(f"{n}\n\n| true \\ pred | " + " | ".join(VISEMES[t] for t in TONGUE) + " |\n|---|---|---|---|---|---|")
        for i, t in enumerate(TONGUE): print(f"| {VISEMES[t]} | " + " | ".join(f"{x:.2f}" for x in C[i]) + " |")
        print()
