"""Ranges/variance of the non-viseme MediaPipe outputs in the reading clip (blendshapes, head pose)."""
import json, sys
import numpy as np
from cvlib import *
from make_probe import BLEND

d = np.load(ROOT / "data/processed/features.npz")
B, P = d["blend"], d["pose"]
fps = 30

def eta2(x):  # share of variance explained by viseme class
    tot = x.var()
    return float(sum((LAB == k).sum() * (x[LAB == k].mean() - x.mean()) ** 2 for k in range(K)) / N / tot) if tot > 0 else 0.0

rows = []
for i, n in enumerate(BLEND):
    x = B[:, i]
    rows.append(dict(name=n, p1=np.percentile(x, 1), p50=np.percentile(x, 50), p99=np.percentile(x, 99), mx=x.max(), sd=x.std(),
                     jit=np.diff(x).std() / np.sqrt(2), eta2=eta2(x)))
print("| blendshape | p1 | median | p99 | max | sd | frame-jitter sd | share explained by viseme |\n|---|---|---|---|---|---|---|---|")
for r in sorted(rows, key=lambda r: -r["sd"]):
    print(f"| {r['name']} | {r['p1']:.3f} | {r['p50']:.3f} | {r['p99']:.3f} | {r['mx']:.3f} | {r['sd']:.3f} | {r['jit']:.3f} | {r['eta2']:.2f} |")

# head pose
R = P[:, :3, :3]; T = P[:, :3, 3]
yaw = np.degrees(np.arctan2(-R[:, 2, 0], np.hypot(R[:, 2, 1], R[:, 2, 2])))
pitch = np.degrees(np.arctan2(R[:, 2, 1], R[:, 2, 2])); roll = np.degrees(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
print("\n| head pose | p1 | median | p99 | sd | frame-jitter sd | share explained by viseme |\n|---|---|---|---|---|---|---|")
for n, x in (("pitch deg", pitch), ("yaw deg", yaw), ("roll deg", roll), ("tx (cm)", T[:, 0]), ("ty (cm)", T[:, 1]), ("tz (cm)", T[:, 2])):
    print(f"| {n} | {np.percentile(x,1):.2f} | {np.median(x):.2f} | {np.percentile(x,99):.2f} | {x.std():.3f} | {np.diff(x).std()/np.sqrt(2):.3f} | {eta2(x):.2f} |")

# blinks
bl = (B[:, BLEND.index("eyeBlinkLeft")] + B[:, BLEND.index("eyeBlinkRight")]) / 2
on = bl > 0.5; ev = np.sum(on[1:] & ~on[:-1])
print(f"\nblink events (mean eyeBlink > 0.5, rising edges): {ev} in {N/fps:.0f} s = {ev/(N/fps)*60:.1f}/min; frames above: {on.sum()}")
print("tongueOut in BLEND:", "tongueOut" in BLEND, " n blendshapes:", len(BLEND))
# eyebrow raise events
br = B[:, BLEND.index("browInnerUp")]; print("browInnerUp p50/p99/max", np.percentile(br, [50, 99]).round(3), br.max().round(3))
print("cheekPuff p50/p99/max", np.percentile(B[:, BLEND.index('cheekPuff')], [50, 99]).round(3), B[:, BLEND.index('cheekPuff')].max().round(3))
