"""Stage 0: tiny causal sliding-window transformer on the 3-minute clip, last 10% held out.

    python training/train.py [--loss ce|ctc] [--fps 30|10] [--win 16] [--lm] [--steps 3000] [--seed 0]

Every position attends only to the previous `win` frames (banded causal mask + learned relative
position bias), so training on chunks is identical to running a stateless sliding window at inference.
  --loss ce   per-frame cross-entropy against the MFA frame labels (directly comparable with the probes)
  --loss ctc  CTC over the run-collapsed viseme sequence of each chunk (blank = class 0)
  --lm        also feed normalised lip landmarks (rotation/scale-compensated) besides blendshapes
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from make_probe import BLEND, MOUTH, lip_geometry
from score_probe import collapse, edit_distance
from visemes import VISEMES

ROOT = Path(__file__).resolve().parent.parent
arg = lambda k, default, cast=str: cast(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else default
LOSS, FPS, WIN, STEPS, SEED = arg("--loss", "ce"), arg("--fps", 30, int), arg("--win", 16, int), arg("--steps", 3000, int), arg("--seed", 0, int)
USE_LM = "--lm" in sys.argv
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415]
K = len(VISEMES) + 1  # class 0 = blank (CTC) / unused (CE), 1.. = visemes
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(4)


def load_features():
    d = np.load(ROOT / "data/processed/features.npz")
    cols = {**lip_geometry(d["landmarks"]), **{n: d["blend"][:, BLEND.index(n)] for n in MOUTH}}
    X = np.stack(list(cols.values()), 1)
    if USE_LM:
        px = d["landmarks"][:, :, :2] * np.array([540, 960])
        ang = np.arctan2(*(px[:, 263] - px[:, 33])[:, ::-1].T)  # eye-line roll angle
        c, s = np.cos(-ang), np.sin(-ang)
        p = px[:, LIPS] - px[:, LIPS].mean(1, keepdims=True)
        p = np.stack([p[..., 0] * c[:, None] - p[..., 1] * s[:, None], p[..., 0] * s[:, None] + p[..., 1] * c[:, None]], -1)
        p /= np.linalg.norm(px[:, 234] - px[:, 454], axis=1)[:, None, None]
        X = np.hstack([X, p.reshape(len(X), -1)])
    return X.astype(np.float32)


class Block(nn.Module):
    def __init__(self, d, heads, win):
        super().__init__()
        self.h, self.win = heads, win
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.bias = nn.Parameter(torch.zeros(heads, win))  # learned bias per relative offset 0..win-1
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        i = torch.arange(T)[:, None]; j = torch.arange(T)[None]
        off = (i - j).clamp(0, self.win - 1)
        att = q @ k.transpose(-1, -2) / math.sqrt(D // self.h) + self.bias[:, off]
        att = att.masked_fill(((i - j) < 0) | ((i - j) >= self.win), float("-inf"))
        x = x + self.o((att.softmax(-1) @ v).transpose(1, 2).reshape(B, T, D))
        return x + self.ff(self.n2(x))


class Model(nn.Module):
    def __init__(self, n_in, d=128, layers=4, heads=4, win=WIN):
        super().__init__()
        self.inp = nn.Linear(n_in, d)
        self.conv = nn.Conv1d(d, d, 3)  # causal via left padding
        self.blocks = nn.ModuleList(Block(d, heads, win) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, K))

    def forward(self, x):  # (B,T,n_in) -> (B,T,K)
        h = self.inp(x)
        h = h + F.gelu(self.conv(F.pad(h.transpose(1, 2), (2, 0)))).transpose(1, 2)
        for b in self.blocks: h = b(h)
        return self.out(h)


def main():
    X = load_features()
    lab = np.load(ROOT / "data/processed/labels_30fps.npz")["frame_labels"]
    stride = 30 // FPS
    X, lab = X[::stride], lab[::stride]
    N = len(lab); cut = int(round(N * 0.9))
    mu, sd = X[:cut].mean(0), X[:cut].std(0) + 1e-6
    X = torch.tensor((X - mu) / sd); Y = torch.tensor(lab + 1)  # +1: 0 is blank
    model = Model(X.shape[1])
    print(f"loss={LOSS} fps={FPS} win={WIN} lm={USE_LM} inputs={X.shape[1]} params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M "
          f"train frames={cut} test frames={N - cut}")
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS)
    CH, BS = 12 * WIN if LOSS == "ce" else 160, 16
    t0 = time.time()

    def evaluate():
        model.eval()
        with torch.no_grad():
            lo = model(X[None])[0]
        model.train()
        p = lo[cut:, 1:].argmax(1) + 1 if LOSS == "ce" else lo[cut:].argmax(1)
        y = Y[cut:]
        if LOSS == "ce":
            return float((p == y).float().mean()), None
        seq = collapse([int(v) for v in p if v != 0]); ref = collapse([int(v) for v in y])
        return None, edit_distance(seq, ref) / len(ref)

    for step in range(1, STEPS + 1):
        idx = np.random.randint(0, cut - CH, BS)
        xb = torch.stack([X[i:i + CH] for i in idx]); yb = torch.stack([Y[i:i + CH] for i in idx])
        xb = xb + 0.05 * torch.randn_like(xb)  # feature noise
        lo = model(xb)
        if LOSS == "ce":
            loss = F.cross_entropy(lo[:, WIN:, 1:].reshape(-1, K - 1), yb[:, WIN:].reshape(-1) - 1)  # skip warm-up frames
        else:
            tg = [torch.tensor(collapse(y.tolist())) for y in yb]
            loss = F.ctc_loss(lo.log_softmax(-1).transpose(0, 1), torch.cat(tg), (CH,) * BS, [len(t) for t in tg], zero_infinity=True)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 250 == 0 or step == STEPS:
            acc, wer = evaluate()
            print(f"step {step:5d} loss {loss.item():.3f}  " + (f"held-out frame acc {acc:.3f}" if acc is not None else f"held-out viseme edit distance/len {wer:.2f}")
                  + f"  [{time.time() - t0:.0f}s]", flush=True)
    if LOSS == "ce":
        model.eval()
        with torch.no_grad():
            p = model(X[None])[0][cut:, 1:].argmax(1) + 1
        y = Y[cut:]
        print("per-class recall:", {VISEMES[k - 1]: round(float((p[y == k] == k).float().mean()), 2) for k in range(1, K) if (y == k).any()})
    model.eval()
    with torch.no_grad():
        w = torch.randn(1, WIN, X.shape[1]); t = time.time()
        for _ in range(50): model(w)
    print(f"CPU forward of one {WIN}-frame window: {(time.time() - t) / 50 * 1000:.1f} ms (4 threads, PyTorch, this laptop)")


if __name__ == "__main__":
    main()
