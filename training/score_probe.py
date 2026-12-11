"""Score a probe predictions.csv against the held-out labels, next to simple baselines.

    python training/score_probe.py predictions.csv [--test-frac 0.1]

Baselines are trained on the same labeled head: majority class, and a ridge classifier on a causal
window of the last 3 frames (a stand-in for "small model with no training tricks").
"""
import sys
from pathlib import Path

import numpy as np

from make_probe import BLEND, MOUTH, lip_geometry
from visemes import VISEMES

ROOT = Path(__file__).resolve().parent.parent


def edit_distance(a, b):
    d = np.arange(len(b) + 1)
    for x in a:
        prev, d[0] = d[0], d[0] + 1
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def collapse(seq):
    return [s for i, s in enumerate(seq) if i == 0 or s != seq[i - 1]]


def main():
    frac = float(sys.argv[sys.argv.index("--test-frac") + 1]) if "--test-frac" in sys.argv else 0.1
    d = np.load(ROOT / "data/processed/features.npz")
    lab = np.load(ROOT / "data/processed/labels_30fps.npz")["frame_labels"]
    N = len(lab); cut = int(round(N * (1 - frac)))
    truth = lab[cut:]
    print(f"test frames {cut}..{N - 1} ({len(truth)}), majority in test: {VISEMES[np.bincount(truth).argmax()]}")

    tr_maj = np.bincount(lab[:cut]).argmax()
    print(f"majority-class baseline (train majority = {VISEMES[tr_maj]}): {np.mean(truth == tr_maj):.3f}")

    cols = {**lip_geometry(d["landmarks"]), **{n: d["blend"][:, BLEND.index(n)] for n in MOUTH}}
    X = np.stack(list(cols.values()), 1)
    F = np.hstack([X[np.clip(np.arange(N) - j, 0, N - 1)] for j in range(3)])
    F = (F - F[:cut].mean(0)) / (F[:cut].std(0) + 1e-6)
    Xb = lambda A: np.hstack([A, np.ones((len(A), 1))])
    W = np.linalg.solve(Xb(F[:cut]).T @ Xb(F[:cut]) + 30 * np.eye(F.shape[1] + 1), Xb(F[:cut]).T @ np.eye(len(VISEMES))[lab[:cut]])
    ridge = (Xb(F[cut:]) @ W).argmax(1)
    print(f"ridge (causal 3-frame window) baseline:      {np.mean(ridge == truth):.3f}   "
          f"collapsed-sequence edit distance / len: {edit_distance(collapse(list(ridge)), collapse(list(truth))) / len(collapse(list(truth))):.2f}")

    if len(sys.argv) > 1 and sys.argv[1].endswith(".csv"):
        rows = [l.strip().split(",") for l in Path(sys.argv[1]).read_text().splitlines()[1:] if l.strip()]
        pred = {int(f): v for f, v in rows}
        missing = [f for f in range(cut, N) if f not in pred]
        bad = {v for v in pred.values() if v not in VISEMES}
        if missing or bad:
            print(f"INVALID predictions: {len(missing)} missing frames, unknown labels {bad}")
        p = np.array([VISEMES.index(pred.get(f, "sil")) if pred.get(f, "sil") in VISEMES else len(VISEMES) - 1 for f in range(cut, N)])
        print(f"PREDICTIONS ({sys.argv[1]}): frame accuracy {np.mean(p == truth):.3f}   "
              f"collapsed edit distance / len: {edit_distance(collapse(list(p)), collapse(list(truth))) / len(collapse(list(truth))):.2f}")
        print("per-class recall:", {VISEMES[k]: round(float(np.mean(p[truth == k] == k)), 2) for k in range(len(VISEMES)) if (truth == k).any()})


if __name__ == "__main__":
    main()
