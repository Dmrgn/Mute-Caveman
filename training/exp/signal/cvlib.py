"""Shared protocol: same blocked 10-fold CV (15-frame gap), 14 viseme classes, as training/ceiling.py."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))
from visemes import VISEMES  # noqa: E402
from ceiling import load_X as load_landmarks  # noqa: E402  (33 mouth features, causal window of k frames)

SIG = ROOT / "data/interim/signal"
GAP, NB, K = 15, 10, len(VISEMES)
LAB = np.load(ROOT / "data/processed/labels_30fps.npz")["frame_labels"]
N = len(LAB)
EDGES = np.linspace(0, N, NB + 1).astype(int)
BLOCKS = [np.arange(EDGES[b], EDGES[b + 1]) for b in range(NB)]
TONGUE = [VISEMES.index(v) for v in ("TDNL", "KGH", "SZ", "TH", "IY")]


def train_idx(b):
    """all frames outside block b and outside a GAP-frame margin around it (identical to ceiling.py)"""
    return np.concatenate([BLOCKS[o][(BLOCKS[o] < EDGES[b] - GAP) | (BLOCKS[o] >= EDGES[b + 1] + GAP)] for o in range(NB) if o != b])


def window(X, k):
    """causal window: concat of frames t, t-1, ..., t-k+1 (edge-padded, like ceiling.py)"""
    idx = np.arange(len(X))
    return np.hstack([X[np.clip(idx - j, 0, len(X) - 1)] for j in range(k)])


def pca_fit(A, d):
    mu = A.mean(0); sd = A.std(0) + 1e-6
    U, S, Vt = np.linalg.svd((A - mu) / sd, full_matrices=False)
    return mu, sd, Vt[:d].T


LAMS = (1., 10., 30., 100., 300., 1000., 3000., 10000.)


def ridge_scores(Ftr, ytr, Fte_list, lam_grid, inner_groups=None):
    """ridge (one-hot targets), standardised inputs; if lam_grid has >1 value pick by inner blocked CV
    on the training frames (inner_groups = list of (train_rows, val_rows) index arrays into Ftr)."""
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    xb = lambda A: np.hstack([(A - mu) / sd, np.ones((len(A), 1))])
    def solve(A, Y, lams):
        G = A.T @ A; s, V = np.linalg.eigh(G); B = V.T @ (A.T @ Y)
        return [V @ (B / (s + l)[:, None]) for l in lams]
    Y = np.eye(K)[ytr]
    A = xb(Ftr)
    lam = lam_grid[0]
    if len(lam_grid) > 1:
        sc = np.zeros(len(lam_grid))
        for tr_r, va_r in inner_groups:
            Ws = solve(A[tr_r], Y[tr_r], lam_grid)  # note: standardisation shared, fine for selection
            sc += np.array([np.mean((A[va_r] @ W).argmax(1) == ytr[va_r]) for W in Ws])
        lam = lam_grid[int(sc.argmax())]
    W = solve(A, Y, [lam])[0]
    return [xb(F) @ W for F in Fte_list], lam


def inner_split(tr, parts=4):
    """contiguous groups of the (sorted) training frames, with a GAP margin removed from the training side"""
    pos = np.arange(len(tr)); gs = np.array_split(pos, parts); out = []
    for g in gs:
        lo, hi = tr[g[0]], tr[g[-1]]
        trr = np.array([p for p in pos if not (tr[p] >= lo - GAP and tr[p] <= hi + GAP)])
        out.append((trr, g))
    return out


def metrics(S, name=""):
    """S: (N,K) OOF scores"""
    p = S.argmax(1)
    acc = float(np.mean(p == LAB))
    rec = np.array([np.mean(p[LAB == k] == k) for k in range(K)])
    folds = np.array([np.mean(p[BLOCKS[b]] == LAB[BLOCKS[b]]) for b in range(NB)])
    mtx = np.isin(LAB, TONGUE)
    sub = S[:, TONGUE][mtx].argmax(1); ysub = np.array([TONGUE.index(v) for v in LAB[mtx]])
    t5 = float(np.mean(sub == ysub))
    t5f = np.array([np.mean(S[np.isin(LAB, TONGUE) & (np.arange(N) >= EDGES[b]) & (np.arange(N) < EDGES[b + 1])][:, TONGUE].argmax(1)
                            == np.array([TONGUE.index(v) for v in LAB[np.isin(LAB, TONGUE) & (np.arange(N) >= EDGES[b]) & (np.arange(N) < EDGES[b + 1])]])) for b in range(NB)])
    return dict(acc=acc, bal=float(rec.mean()), recall=rec.tolist(), fold_acc=folds.tolist(), tongue5=t5, tongue5_fold=t5f.tolist(),
                fold_sd=float(folds.std(ddof=1)))
