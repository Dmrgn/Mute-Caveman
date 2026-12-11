"""Ridge probes under the blocked 10-fold CV: landmarks, raw pixels, frozen pretrained embeddings, fusion.
Writes OOF score matrices data/interim/signal/oof_<name>.npy (N x 14)."""
import sys, time
import cv2
import numpy as np
from cvlib import *

PCA_D = 64
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415]


def norm_landmarks():
    """rotation/scale-compensated landmarks (eye-line roll removed, nose-centred, divided by face width): (N,478,3)"""
    lm = np.load(ROOT / "data/processed/features.npz")["landmarks"] * np.array([540, 960, 540])
    fw = np.linalg.norm(lm[:, 454, :2] - lm[:, 234, :2], axis=1)
    e = lm[:, 263, :2] - lm[:, 33, :2]; a = -np.arctan2(e[:, 1], e[:, 0]); c, s = np.cos(a), np.sin(a)
    p = lm - lm[:, 1:2]
    x = p[..., 0] * c[:, None] - p[..., 1] * s[:, None]; y = p[..., 0] * s[:, None] + p[..., 1] * c[:, None]
    return np.stack([x, y, p[..., 2]], -1) / fw[:, None, None]


def pixel_sets():
    g = np.load(SIG / "crops.npz")["gray64"]
    sets = {"raw": np.stack([cv2.resize(x, (24, 24), interpolation=cv2.INTER_AREA).ravel() for x in g]).astype(np.float32)}
    g24 = g.astype(np.float32)
    inner = np.zeros((64, 64), bool); inner[22:44, 16:48] = True   # lips + inside of the mouth (mouth centred at (32,32), ~29 px wide)
    sets["raw_inner"] = np.stack([cv2.resize(x[22:44, 16:48], (24, 16), interpolation=cv2.INTER_AREA).ravel() for x in g24])
    sets["raw_outer"] = np.stack([cv2.resize(np.where(inner, 128, x), (24, 24), interpolation=cv2.INTER_AREA).ravel() for x in g24])
    sets["raw_nose"] = np.stack([cv2.resize(x[0:14], (24, 6), interpolation=cv2.INTER_AREA).ravel() for x in g24])   # nostrils: control, should not carry speech
    sets["raw_chin"] = np.stack([cv2.resize(x[48:64], (24, 6), interpolation=cv2.INTER_AREA).ravel() for x in g24])  # chin / jaw underside
    nl = norm_landmarks()
    sets["lmlips"] = nl[:, LIPS, :2].reshape(N, -1).astype(np.float32)   # 40 lip landmarks (x,y)
    sets["lmall"] = nl.reshape(N, -1).astype(np.float32)                 # all 478 landmarks (x,y,z)
    for n in ("resnet18", "dinov2s"):
        if (SIG / f"emb_{n}.npy").exists(): sets[n] = np.load(SIG / f"emb_{n}.npy")
    return sets


def run(name, k, pix=None, use_lm=True, fixed_lam=None):
    out = SIG / f"oof_{name}.npy"
    S = np.zeros((N, K), np.float32); lams = []
    LM = load_landmarks(k) if use_lm else None
    for b in range(NB):
        tr, te = train_idx(b), BLOCKS[b]
        parts = []
        if use_lm: parts.append(LM)
        if pix is not None:
            mu, sd, P = pca_fit(pix[tr], PCA_D)
            parts.append(window(((pix - mu) / sd) @ P, k))
        F = np.hstack(parts)
        (s,), lam = ridge_scores(F[tr], LAB[tr], [F[te]], (fixed_lam,) if fixed_lam else LAMS, None if fixed_lam else inner_split(tr))
        S[te] = s; lams.append(lam)
    np.save(out, S)
    m = metrics(S)
    print(f"{name:22s} acc {m['acc']:.3f} bal {m['bal']:.3f} t5 {m['tongue5']:.3f} folds {m['fold_sd']:.3f}  lam~{np.median(lams):g}", flush=True)


if __name__ == "__main__":
    sets = {n: X for n, X in pixel_sets().items() if not sys.argv[1:] or n in sys.argv[1:]}
    for k in (1, 3, 5):
        if not sys.argv[1:] or "lm" in sys.argv[1:]:
            run(f"lm_fixed_k{k}", k, fixed_lam=30.0)
            run(f"lm_k{k}", k)
        for n, X in sets.items():
            run(f"{n}_k{k}", k, pix=X, use_lm=False)
            run(f"fuse_{n}_k{k}", k, pix=X, use_lm=True)
