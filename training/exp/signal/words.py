"""Real-data isolated-word test: leave-one-occurrence-out classification of words cut from the reading clip.

Word windows come from the MFA word tier ([start-0.1 s, end+0.1 s]); each is resampled in time to T=8 points
per feature (so the classifier sees the shape of the motion, not the length), then ridge one-hot classifier
(lambda chosen by closed-form inner LOO on the training instances only). Vocab V = the V most frequent words.
"""
import json, collections
import numpy as np
from cvlib import *
from linear import pixel_sets

T = 8
words = []
wh = json.load(open(ROOT / "data/interim/whisper.json"))
for i, s in enumerate(wh):
    off = max(0.0, s["start"] - 0.15)
    for a, b, w in json.load(open(ROOT / f"data/interim/mfa_out/seg{i:03d}.json"))["tiers"]["words"]["entries"]:
        if w: words.append((off + a, off + b, w))
cnt = collections.Counter(w for _, _, w in words)
order = sorted(cnt, key=lambda w: (-cnt[w], w))

def resample(F, a, b):
    t = np.linspace(a - 0.1, b + 0.1, T) * 30
    t = np.clip(t, 0, len(F) - 1); i0 = np.floor(t).astype(int); i1 = np.minimum(i0 + 1, len(F) - 1); f = (t - i0)[:, None]
    return (F[i0] * (1 - f) + F[i1] * f).ravel()

def pca_all(X, d):  # label-free, fitted on all frames of the clip
    mu, sd, P = pca_fit(X, d); return ((X - mu) / sd) @ P

def loo_ridge(X, y, ncls):
    """leave-one-out accuracy; inner lambda selection by closed-form LOO on the n-1 training instances"""
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    n = len(y); Y = np.eye(ncls)[y]; lams = np.array([1, 3, 10, 30, 100, 300, 1000, 3000.0]) * X.shape[1] / 100
    correct = np.zeros(n, bool)
    for i in range(n):
        tr = np.delete(np.arange(n), i); A = X[tr]; Kt = A @ A.T; yt = y[tr]; Yt = Y[tr]
        best, blam = -1, lams[0]
        for l in lams:
            H = Kt @ np.linalg.inv(Kt + l * np.eye(n - 1)); res = (Yt - H @ Yt) / (1 - np.diag(H))[:, None]
            acc = np.mean((Yt - res).argmax(1) == yt)
            if acc > best: best, blam = acc, l
        W = A.T @ np.linalg.solve(Kt + blam * np.eye(n - 1), Yt)
        correct[i] = (X[i] @ W).argmax() == y[i]
    return correct

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / 2 / n) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return c - h, c + h

def main():
    lm = load_landmarks(1)
    pix = pixel_sets()
    feats = {"landmarks": lm}
    for n in ("dinov2s", "resnet18"):
        if n in pix: feats[f"pix_{n}"] = pca_all(pix[n], 16)
    feats["raw_pixels"] = pca_all(pix["raw"], 16)
    feats["both_dino"] = np.hstack([lm, feats["pix_dinov2s"]]) if "pix_dinov2s" in feats else None
    feats = {k: v for k, v in feats.items() if v is not None}
    res = {}
    for V in (5, 10, 20):
        vocab = order[:V]; sel = [(a, b, w) for a, b, w in words if w in vocab]
        y = np.array([vocab.index(w) for _, _, w in sel]); n = len(y); maj = np.bincount(y).max() / n
        loo_maj = np.mean([np.argmax(np.bincount(np.delete(y, i), minlength=V)) == y[i] for i in range(n)])
        print(f"\nV={V}: {n} instances, per-word counts {[cnt[w] for w in vocab]}, majority share {maj:.3f}, LOO-majority acc {loo_maj:.3f}, chance 1/V={1/V:.3f}")
        print(f"  words: {' '.join(vocab)}")
        dur = np.array([[b - a, np.log(b - a + 1e-3)] for a, b, _ in sel])
        r = {"n": n, "vocab": vocab, "majority_LOO": float(loo_maj)}
        for name, X in [("duration only", dur)] + [(k, None) for k in feats]:
            Xw = dur if X is not None else np.stack([resample(feats[name], a, b) for a, b, _ in sel])
            c = loo_ridge(Xw, y, V); lo, hi = wilson(c.sum(), n)
            print(f"  {name:16s} acc {c.mean():.3f}  95% CI [{lo:.3f}, {hi:.3f}]  (n={n})")
            r[name] = dict(acc=float(c.mean()), lo=float(lo), hi=float(hi))
        # permutation null for the landmark+pixel set: shuffle labels, same pipeline
        rng = np.random.default_rng(0); key = "both_dino" if "both_dino" in feats else "landmarks"
        Xb = np.stack([resample(feats[key], a, b) for a, b, _ in sel])
        null = [loo_ridge(Xb, rng.permutation(y), V).mean() for _ in range(20)]
        print(f"  permutation null ({key}, 20 label shuffles): mean {np.mean(null):.3f} max {np.max(null):.3f}")
        r["null_mean"], r["null_max"] = float(np.mean(null)), float(np.max(null))
        res[V] = r
    json.dump(res, open(SIG / "words.json", "w"), indent=1)

if __name__ == "__main__":
    main()
