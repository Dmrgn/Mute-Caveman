"""Shared helpers: segments + ground truth, WER/CER, ROI frame selection."""
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
VSR = ROOT / "data/interim/vsr"
sys.path.insert(0, str(ROOT / "training"))
import label  # noqa: E402  (normalize() with TEXT_FIXES; importing does not run main)

FPS = 30


def segments():
    segs = json.load(open(ROOT / "data/interim/whisper.json"))
    out = []
    for i, s in enumerate(segs):
        out.append(dict(i=i, start=s["start"], end=s["end"], ref=label.normalize(s["text"]), words=s["words"]))
    return out


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[len(b)]


def norm_hyp(t):
    return " ".join(re.sub(r"[^a-z' ]", " ", t.lower().replace("-", " ")).split())


def wer_counts(ref, hyp):
    r, h = ref.split(), norm_hyp(hyp).split()
    return edit_distance(r, h), len(r)


def cer_counts(ref, hyp):
    h = norm_hyp(hyp)
    return edit_distance(list(ref), list(h)), len(ref)


def seg_frames(s, pad=0.1):
    a = max(0, int(round((s["start"] - pad) * FPS)))
    b = int(round((s["end"] + pad) * FPS))
    return a, b


def select(roi, a, b, step, mirror=False, win=88, flip_v=False):
    """roi (N,160,160) uint8. step = source frames per model frame (1.2 = real time for 30->25 fps).
    Returns float tensor (1,T,88,88) normalised as in Auto-AVSR VideoTransform."""
    idx = np.round(np.arange(a, b, step)).astype(int)
    idx = idx[idx < len(roi)]
    fr = roi[idx]
    c = fr.shape[1] // 2
    h = win // 2
    fr = fr[:, c - h:c + h, c - h:c + h]
    if win != 88:
        fr = np.stack([cv2.resize(f, (88, 88), interpolation=cv2.INTER_AREA) for f in fr])
    if mirror:
        fr = fr[:, :, ::-1]
    if flip_v:
        fr = fr[:, ::-1, :]
    x = (fr.astype(np.float32) / 255.0 - 0.421) / 0.165
    return x[None].copy()
