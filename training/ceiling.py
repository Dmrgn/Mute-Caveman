"""Stage 0 tests 1+2 (linear model): where is the accuracy ceiling, and how does it scale with data?

Blocked 10-fold cross-validation over the whole clip (each held-out block = 18.7 s, with a 15-frame gap
to the training part), ridge classifier on a causal 3-frame window of 33 mouth features.

  * out-of-fold (OOF) accuracy + confusion matrix
  * greedy class merging: repeatedly merge the two visemes whose merge costs the least accuracy, so the
    order shows which distinctions the lip features really cannot make
  * learning curve: train on 1, 2, 4, 9 blocks (18.7 s ... 168 s) and evaluate on the held-out block

Saves data/processed/oof_ridge.npy (OOF frame predictions) and confusion.npy for llm_tolerance.py.
"""
from pathlib import Path

import numpy as np

from make_probe import BLEND, MOUTH, lip_geometry
from visemes import VISEMES

ROOT = Path(__file__).resolve().parent.parent
GAP, LAM, NB = 15, 30.0, 10


def load_X(k=3):
    d = np.load(ROOT / "data/processed/features.npz")
    cols = {**lip_geometry(d["landmarks"]), **{n: d["blend"][:, BLEND.index(n)] for n in MOUTH}}
    X = np.stack(list(cols.values()), 1)
    N = len(X)
    return np.hstack([X[np.clip(np.arange(N) - j, 0, N - 1)] for j in range(k)])


def fit_predict(F, lab, tr, te):
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
    Xb = lambda A: np.hstack([(A - mu) / sd, np.ones((len(A), 1))])
    Y = np.eye(len(VISEMES))[lab[tr]]
    W = np.linalg.solve(Xb(F[tr]).T @ Xb(F[tr]) + LAM * np.eye(F.shape[1] + 1), Xb(F[tr]).T @ Y)
    return (Xb(F[te]) @ W).argmax(1)


def main():
    lab = np.load(ROOT / "data/processed/labels_30fps.npz")["frame_labels"]
    F, N, K = load_X(), len(lab), len(VISEMES)
    edges = np.linspace(0, N, NB + 1).astype(int)
    blocks = [np.arange(edges[b], edges[b + 1]) for b in range(NB)]

    def train_idx(b, blocks_used):
        keep = []
        for o in blocks_used:
            if o == b: continue
            keep.append(blocks[o][(blocks[o] < edges[b] - GAP) | (blocks[o] >= edges[b + 1] + GAP)])
        return np.concatenate(keep)

    oof = np.zeros(N, np.int64); accs = []
    for b in range(NB):
        oof[blocks[b]] = fit_predict(F, lab, train_idx(b, range(NB)), blocks[b])
        accs.append(np.mean(oof[blocks[b]] == lab[blocks[b]]))
    print(f"OOF frame accuracy (10 blocked folds): {np.mean(oof == lab):.3f}   per-fold min/max {min(accs):.2f}/{max(accs):.2f}   "
          f"majority {np.bincount(lab).max() / N:.3f}")
    np.save(ROOT / "data/processed/oof_ridge.npy", oof)

    C = np.zeros((K, K)); np.add.at(C, (lab, oof), 1)
    np.save(ROOT / "data/processed/confusion.npy", C)
    print("\ntop confusions (true -> predicted, share of the true class's frames):")
    R = C / C.sum(1, keepdims=True)
    for i, j in sorted(((i, j) for i in range(K) for j in range(K) if i != j), key=lambda p: -R[p])[:10]:
        print(f"  {VISEMES[i]:5s} -> {VISEMES[j]:5s} {R[i, j]:.2f}")

    print("\ngreedy merge (accuracy if visually-confusable classes are treated as one):")
    groups = [[k] for k in range(K)]
    def acc_of(gs):
        """balanced accuracy (mean per-class recall) of the partition; plain accuracy would reward one giant class"""
        m = np.array([[C[np.ix_(g, h)].sum() for h in gs] for g in gs])
        return float(np.mean(np.diag(m) / m.sum(1)))
    print(f"  (balanced accuracy = mean per-class recall; chance is 1/classes)")
    print(f"  {len(groups):2d} classes: {acc_of(groups):.3f}  (chance {1 / len(groups):.3f})")
    while len(groups) > 6:
        best = max(((acc_of([g for t, g in enumerate(groups) if t not in (a, b)] + [groups[a] + groups[b]]), a, b)
                    for a in range(len(groups)) for b in range(a + 1, len(groups))))
        _, a, b = best
        groups = [g for t, g in enumerate(groups) if t not in (a, b)] + [groups[a] + groups[b]]
        print(f"  {len(groups):2d} classes: {acc_of(groups):.3f}  (chance {1 / len(groups):.3f})  merged -> " + " | ".join("+".join(VISEMES[k] for k in g) for g in groups if len(g) > 1))

    print("\nlearning curve (ridge; held-out block accuracy averaged over 10 folds x 3 random draws of training blocks):")
    rng = np.random.default_rng(0)
    for nb, seconds in ((1, 18.7), (2, 37), (4, 75), (9, 168)):
        a = []
        for b in range(NB):
            for _ in range(3 if nb < 9 else 1):
                used = rng.choice([o for o in range(NB) if o != b], nb, replace=False)
                a.append(np.mean(fit_predict(F, lab, train_idx(b, used), blocks[b]) == lab[blocks[b]]))
        print(f"  {nb} blocks ({seconds:5.0f}s of training data): {np.mean(a):.3f}  (sd across runs {np.std(a):.3f})")


if __name__ == "__main__":
    main()
