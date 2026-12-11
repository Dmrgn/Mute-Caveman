"""Does mouth opening help the tongue-only distinctions? Restrict to frames whose true class is TDNL/KGH/SZ/TH/IY,
split by lip aperture (inner-lip distance / face width) into terciles, and score 5-way macro-recall from the OOF scores."""
import sys
import numpy as np
from cvlib import *
from make_probe import lip_geometry

ap = lip_geometry(np.load(ROOT / "data/processed/features.npz")["landmarks"])["lip_aperture"]
m = np.isin(LAB, TONGUE); q = np.quantile(ap[m], [1 / 3, 2 / 3])
strata = {"low": m & (ap <= q[0]), "mid": m & (ap > q[0]) & (ap <= q[1]), "high": m & (ap > q[1])}
print(f"lip-aperture terciles among tongue-class frames: cut points {q.round(3)} (face-width units; median over ALL frames {np.median(ap):.3f}, p95 {np.percentile(ap,95):.3f}, max {ap.max():.3f})")
def macro(S, sel):
    y = np.array([TONGUE.index(v) for v in LAB[sel]]); p = S[sel][:, TONGUE].argmax(1)
    return np.mean([np.mean(p[y == c] == c) for c in range(5) if (y == c).sum() > 0]), np.mean(p == y)
print("\n| method | " + " | ".join(f"{s} open: macro-recall / acc (n)" for s in strata) + " |\n|---|---|---|---|")
for n in sys.argv[1:]:
    S = np.load(SIG / f"oof_{n}.npy")
    print(f"| {n} | " + " | ".join(f"{macro(S, sel)[0]:.2f} / {macro(S, sel)[1]:.2f} ({sel.sum()})" for sel in strata.values()) + " |")
print("\nclass mix per stratum (frames): " + "; ".join(f"{s}: " + ", ".join(f"{VISEMES[t]} {int((sel & (LAB == t)).sum())}" for t in TONGUE) for s, sel in strata.items()))
