"""Small CNN trained end-to-end on 64x64 gray mouth crops (causal window of k frames stacked as channels).

    python cnn.py {pix|fuse|lm} K [--epochs 25] [--folds 0,1,..]

pix  = CNN on crops only; fuse = CNN embedding + landmark/blendshape window features; lm = MLP on landmark
window only (control with the same head/optimiser, isolates the effect of the pixels).
Same blocked 10-fold CV as ceiling.py. Fixed recipe (no early stopping on held-out data).
Writes oof_cnn_<mode>_k<K>.npy
"""
import sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from cvlib import *

torch.set_num_threads(1)
mode, KW = sys.argv[1], int(sys.argv[2])
arg = lambda k, d, c=str: c(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
EPOCHS = arg("--epochs", 12, int); FOLDS = [int(x) for x in arg("--folds", ",".join(map(str, range(NB))), str).split(",")]
SEED = arg("--seed", 0, int)
G = F.interpolate(torch.from_numpy(np.load(SIG / "crops.npz")["gray64"]).float()[:, None] / 255, size=(48, 48), mode="area")[:, 0]  # (N,48,48)
LM = load_landmarks(KW).astype(np.float32)
CROP = 42


class Net(nn.Module):
    def __init__(self, k, n_lm, mode):
        super().__init__()
        self.mode = mode
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.cnn = nn.Sequential(c(k, 16), c(16, 32), c(32, 64), c(64, 64), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 2 * 2, 128), nn.ReLU()) if mode != "lm" else None
        self.lm = nn.Sequential(nn.Linear(n_lm, 128), nn.ReLU()) if mode != "pix" else None
        d = (128 if self.cnn is not None else 0) + (128 if self.lm is not None else 0)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, K))

    def forward(self, x, l):
        h = []
        if self.cnn is not None: h.append(self.cnn(x))
        if self.lm is not None: h.append(self.lm(l))
        return self.head(torch.cat(h, 1))

    def n_params(self): return sum(p.numel() for p in self.parameters())


def batch(idx, train, lm_t):
    """gather causal window (B,k,48,48) -> crop CROP x CROP (random shift + brightness/contrast when train)"""
    ii = torch.from_numpy(idx)
    if mode == "lm":
        l = lm_t[ii]
        return None, (l + 0.05 * torch.randn_like(l) if train else l)
    x = torch.stack([G[(ii - j).clamp(min=0)] for j in range(KW)], 1)
    B = len(idx)
    if train:
        ox, oy = np.random.randint(0, 48 - CROP + 1, (2, B))
        x = torch.stack([x[i, :, oy[i]:oy[i] + CROP, ox[i]:ox[i] + CROP] for i in range(B)])
        a = 1 + 0.25 * (torch.rand(B, 1, 1, 1) - 0.5) * 2; b = 0.08 * (torch.rand(B, 1, 1, 1) - 0.5) * 2
        x = x * a + b
    else:
        o = (48 - CROP) // 2; x = x[:, :, o:o + CROP, o:o + CROP]
    x = (x - 0.5) / 0.25
    l = lm_t[ii]
    if train: l = l + 0.05 * torch.randn_like(l)
    return x, l


def main():
    S = np.zeros((N, K), np.float32)
    path = SIG / f"oof_cnn_{mode}_k{KW}.npy"
    if path.exists() and len(FOLDS) < NB: S = np.load(path)
    for b in FOLDS:
        torch.manual_seed(SEED + b); np.random.seed(SEED + b)
        tr, te = train_idx(b), BLOCKS[b]
        mu, sd = LM[tr].mean(0), LM[tr].std(0) + 1e-6
        lm_t = torch.from_numpy((LM - mu) / sd)
        net = Net(KW, LM.shape[1], mode)
        steps_per = int(np.ceil(len(tr) / 64)); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=EPOCHS * steps_per)
        y = torch.from_numpy(LAB)
        t0 = time.time()
        for ep in range(EPOCHS):
            net.train(); perm = np.random.permutation(tr); tl = 0
            for i in range(0, len(perm), 64):
                idx = perm[i:i + 64]; x, l = batch(idx, True, lm_t)
                loss = F.cross_entropy(net(x, l), y[idx], label_smoothing=0.05)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(idx)
            if ep % 3 == 2: print(f"  ep {ep + 1} loss {tl / len(tr):.3f} {time.time() - t0:.0f}s", flush=True)
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(te), 256):
                x, l = batch(te[i:i + 256], False, lm_t); out.append(net(x, l).numpy())
        S[te] = np.concatenate(out)
        print(f"{mode} k{KW} fold {b}: acc {np.mean(S[te].argmax(1) == LAB[te]):.3f} train-loss {tl / len(tr):.3f} "
              f"params {net.n_params() / 1e3:.0f}k {time.time() - t0:.0f}s", flush=True)
        np.save(path, S)


if __name__ == "__main__":
    main()
