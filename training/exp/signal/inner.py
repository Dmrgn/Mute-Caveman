"""Hand-made mouth-interior appearance features (teeth / cavity / tongue-ish colour inside the inner-lip polygon).
Writes data/interim/signal/inner.npy (N,7): area frac, mean gray, teeth frac, dark frac, mean R-G, mean saturation, mouth-open flag
and prints per-viseme means (how visible are teeth / tongue in this speaker's articulation?)."""
import cv2, numpy as np
from cvlib import *
from crops import geometry, SIDE, DOWN, W, H

nose, fw, ang, _ = geometry()
L = np.load(ROOT / "data/processed/features.npz")["landmarks"][:, :, :2] * [W, H]
rgb = np.load(SIG / "crops.npz")["rgb96"]
POLY = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
out = np.zeros((N, 7), np.float32)
for i in range(N):
    c, s = np.cos(ang[i]), np.sin(ang[i]); u, v = np.array([c, s]), np.array([-s, c])
    ctr = nose[i] + v * DOWN * fw[i]; d = L[i, POLY] - ctr
    pts = np.stack([d @ u, d @ v], 1) / (SIDE * fw[i]) * 96 + 48
    m = np.zeros((96, 96), np.uint8); cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1); m = m.astype(bool)
    im = rgb[i].astype(np.float32); gray = im.mean(2); skin = np.median(gray[78:94, 30:66])
    if m.sum() < 12: continue
    px = im[m]; g = px.mean(1); sat = px.max(1) - px.min(1)
    out[i] = [m.sum() / (96 * 96) * 100, g.mean() / skin, np.mean((g > 0.85 * skin) & (sat < 45)), np.mean(g < 0.4 * skin),
              (px[:, 0] - px[:, 1]).mean(), sat.mean(), 1]
np.save(SIG / "inner.npy", out)
print("| viseme | mouth-open frames | interior area (%crop) | teeth-like frac | dark-cavity frac | R-G |\n|---|---|---|---|---|---|")
for k, n in enumerate(VISEMES):
    o = out[(LAB == k) & (out[:, 6] > 0)]; tot = (LAB == k).sum()
    print(f"| {n} | {len(o)/tot:.2f} | {o[:,0].mean():.2f} | {o[:,2].mean():.2f} | {o[:,3].mean():.2f} | {o[:,4].mean():.1f} |")
print("frames with visible interior:", int(out[:, 6].sum()), "of", N)
