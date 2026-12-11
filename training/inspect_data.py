"""Stage 0 manual inspection: do the features visibly track the viseme labels?

Writes to data/interim/inspect/:
  traces_*.png    mouth features over ~8 s windows, with the viseme timeline + phones underneath
  contact.png     mouth crops of representative frames per viseme (does the label match the picture?)
and prints per-viseme feature means, an audio/video lag estimate, and a single-frame linear baseline.

Usage: python training/inspect_data.py
"""
import json
import wave
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from extract import frames, H, W
from visemes import SILENCE, VISEMES

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/interim/inspect"
OUT.mkdir(parents=True, exist_ok=True)
FPS = 30

d = np.load(ROOT / "data/processed/features.npz")
lab_npz = np.load(ROOT / "data/processed/labels_30fps.npz")
lab = lab_npz["frame_labels"]
phones = json.loads((ROOT / "data/interim/phones.json").read_text())
LM, BL = d["landmarks"], d["blend"]
N = len(lab)
B = dict(jawOpen=25, mouthClose=27, mouthFunnel=32, mouthPucker=38, smileL=44, smileR=45,
         stretchL=46, stretchR=47, pressL=36, pressR=37, rollLower=40, upperUp=48, lowerDown=34)

# geometric lip features from landmarks, in pixels of the 540x960 frame, scaled by face width
px = LM[:, :, :2] * np.array([W, H])
face_w = np.linalg.norm(px[:, 234] - px[:, 454], axis=1)
aperture = np.linalg.norm(px[:, 13] - px[:, 14], axis=1) / face_w          # inner lip gap
mouth_w = np.linalg.norm(px[:, 61] - px[:, 291], axis=1) / face_w          # corner to corner
feat = {
    "aperture": aperture, "mouth_w": mouth_w,
    "jawOpen": BL[:, B["jawOpen"]], "mouthClose": BL[:, B["mouthClose"]],
    "funnel": BL[:, B["mouthFunnel"]], "pucker": BL[:, B["mouthPucker"]],
    "smile": (BL[:, B["smileL"]] + BL[:, B["smileR"]]) / 2,
    "stretch": (BL[:, B["stretchL"]] + BL[:, B["stretchR"]]) / 2,
    "press": (BL[:, B["pressL"]] + BL[:, B["pressR"]]) / 2,
    "lowerDown": BL[:, B["lowerDown"]],
}

# ---- 1. per-viseme feature means -------------------------------------------------------
print("\nper-viseme mean of each feature (rows: viseme, n frames)")
names = list(feat)
print(f"{'viseme':6s} {'n':>5s} " + " ".join(f"{k:>9s}" for k in names))
for k, v in enumerate(VISEMES):
    m = lab == k
    print(f"{v:6s} {m.sum():5d} " + " ".join(f"{feat[n][m].mean():9.3f}" for n in names))

# ---- 2. audio/video lag: jawOpen vs audio energy ---------------------------------------
with wave.open(str(ROOT / "data/interim/audio.wav")) as w:
    sr = w.getframerate()
    a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
hop = sr // FPS
rms = np.sqrt(np.array([np.mean(a[i * hop:(i + 1) * hop] ** 2) for i in range(N)]))
x, y = (feat["jawOpen"] - feat["jawOpen"].mean()), np.log1p(rms) - np.log1p(rms).mean()
lags = range(-12, 13)
cc = [np.mean(x[max(0, l):N + min(0, l)] * y[max(0, -l):N - max(0, l)]) / (x.std() * y.std()) for l in lags]
best = list(lags)[int(np.argmax(cc))]
print(f"\njawOpen vs audio loudness: best correlation {max(cc):.2f} at lag {best} frames "
      f"({best * 1000 / FPS:+.0f} ms; positive = audio lags mouth)")

# ---- 3. single-frame linear baseline (last 10% held out) -------------------------------
X = np.stack(list(feat.values()) + [BL[:, i] for i in range(BL.shape[1])], 1)
X = (X - X[: int(.9 * N)].mean(0)) / (X[: int(.9 * N)].std(0) + 1e-6)
cut = int(.9 * N)
Xtr, ytr, Xte, yte = X[:cut], lab[:cut], X[cut:], lab[cut:]
Wt = np.zeros((X.shape[1] + 1, len(VISEMES)))
Xb = lambda A: np.hstack([A, np.ones((len(A), 1))])
onehot = np.eye(len(VISEMES))[ytr]
Wt = np.linalg.solve(Xb(Xtr).T @ Xb(Xtr) + 10 * np.eye(Wt.shape[0]), Xb(Xtr).T @ onehot)  # ridge
pred = (Xb(Xte) @ Wt).argmax(1)
maj = np.bincount(ytr).argmax()
print(f"\nsingle-frame ridge classifier, {len(VISEMES)} classes, held-out last 10% ({len(yte)} frames): "
      f"acc {np.mean(pred == yte):.2f}  vs majority-class ({VISEMES[maj]}) {np.mean(yte == maj):.2f}, chance {1 / len(VISEMES):.2f}")
# collapse to 'mouth closed vs open' style sanity: does PBM / sil get closed lips?
print("held-out per-class recall:", {VISEMES[k]: round(float(np.mean(pred[yte == k] == k)), 2)
                                     for k in range(len(VISEMES)) if (yte == k).any()})

# ---- 4. trace plots --------------------------------------------------------------------
COL = plt.cm.tab20(np.linspace(0, 1, len(VISEMES)))
for start in (5.0, 60.0, 130.0):
    i0, i1 = int(start * FPS), int((start + 8) * FPS)
    t = np.arange(i0, i1) / FPS
    fig, ax = plt.subplots(3, 1, figsize=(18, 8), sharex=True, gridspec_kw=dict(height_ratios=[3, 3, 1.6]))
    ax[0].plot(t, feat["jawOpen"][i0:i1], label="jawOpen"); ax[0].plot(t, feat["mouthClose"][i0:i1], label="mouthClose")
    ax[0].plot(t, feat["aperture"][i0:i1] * 4, label="lip aperture x4"); ax[0].legend(loc="upper right", ncol=3)
    ax[1].plot(t, feat["funnel"][i0:i1], label="funnel"); ax[1].plot(t, feat["pucker"][i0:i1], label="pucker")
    ax[1].plot(t, feat["smile"][i0:i1], label="smile"); ax[1].plot(t, feat["press"][i0:i1], label="press")
    ax[1].legend(loc="upper right", ncol=4)
    for p in phones:
        if p["end"] < t[0] or p["start"] > t[-1]: continue
        k = VISEMES.index(p["viseme"])
        ax[2].axvspan(p["start"], p["end"], color=COL[k], alpha=.85)
        ax[2].text((p["start"] + p["end"]) / 2, .5, p["phone"].rstrip("012"), ha="center", va="center", fontsize=8)
    for p in phones:
        for a_ in ax[:2]: a_.axvline(p["start"], color="k", lw=.2, alpha=.3)
    ax[2].set_yticks([]); ax[2].set_xlim(t[0], t[-1]); ax[2].set_xlabel("seconds")
    ax[0].set_title(f"{start:.0f}s window")
    fig.tight_layout(); fig.savefig(OUT / f"traces_{int(start):03d}s.png", dpi=80); plt.close(fig)

# ---- 5. contact sheet: mouth crops per viseme ------------------------------------------
runs = np.flatnonzero(np.insert(np.diff(lab) != 0, 0, True))
ends = np.append(runs[1:], N)
pick = {}
rng = np.random.default_rng(0)
for k, v in enumerate(VISEMES):
    cand = [(s + e) // 2 for s, e in zip(runs, ends) if lab[s] == k and e - s >= (3 if v != SILENCE else 8)]
    pick[k] = sorted(rng.choice(cand, min(8, len(cand)), replace=False)) if cand else []
want = {f for v in pick.values() for f in v}
crops = {}
for i, rgb in enumerate(frames()):
    if i in want:
        p = px[i]
        cx, cy = p[[61, 291, 0, 17], 0].mean(), p[[61, 291, 0, 17], 1].mean()
        s = int(face_w[i] * 0.55)
        x0, y0 = int(max(0, cx - s)), int(max(0, cy - s * .7))
        crops[i] = cv2.resize(rgb[y0:int(cy + s * .7), x0:int(cx + s)], (160, 112))
sheet = np.full((len(VISEMES) * 116, 8 * 164 + 60, 3), 255, np.uint8)
for k, v in enumerate(VISEMES):
    cv2.putText(sheet, v, (2, k * 116 + 60), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
    for j, i in enumerate(pick[k]):
        sheet[k * 116:k * 116 + 112, 60 + j * 164:60 + j * 164 + 160] = crops[i]
cv2.imwrite(str(OUT / "contact.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
print(f"\nwrote plots to {OUT}")
