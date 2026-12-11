"""Train the mouth-ROI -> phoneme CTC model and report phone error rate on held-out takes.

    python training/model/train.py --name a1 [--epochs 80] [--val-takes 12 --test-takes 13]

Data : data/processed/vsr/{slices.json, roi_take_NN.npy}  (see training/pipeline/)
Out  : runs/<name>/{best.pt, log.txt, results.json, hyps_<split>.jsonl, confusion.npy}
Splits are whole takes (never random frames or sentences), so neighbouring speech cannot leak across.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from lexicon import BLANK, BOUNDARY, PHONES, TOK, VOCAB, sentence_tokens  # noqa: E402
from model import LipCTC  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FPS, CROP = 30, 88
AUG = True  # set False by --no-aug (overfit sanity checks)
MASK_MAX, MASK_PER_SEC = 0.25, 1.0  # time masking: max mask length (s, 0 = off) and masks per second; --mask-max/--mask-per-sec
SPEED_DEV = 0.1  # speed perturbation range 1 +- SPEED_DEV (--speed-dev)
FLIP = False  # random horizontal flip of the mouth crop (--flip)
AFFINE_DEG = 0.0  # random per-clip rotation +-deg and scale +-5% of the crop (--affine DEG, 0 = off)
STRETCH_X, STRETCH_Y = 0.0, 0.0  # random per-clip anisotropic scale x in 1 +- STRETCH_X, y in 1 +- STRETCH_Y (mouth width / opening gain)


def load_clips(data_dir, slices):
    rows = json.loads((data_dir / slices).read_text())
    rois, clips = {}, []
    for r in rows:
        n = r["take"]
        if n not in rois:
            rois[n] = np.load(data_dir / f"roi_take_{n:02d}.npy", mmap_mode="r") if n != 99 else np.load(data_dir / "roi_legacy.npy", mmap_mode="r")
        f0, f1 = int(r["t0"] * FPS), min(int(math.ceil(r["t1"] * FPS)), len(rois[n]))
        tok = sentence_tokens(r["words"])
        if tok is None or f1 - f0 < len(tok) // 2 + 4:
            continue
        clips.append(dict(take=n, id=r["id"], text=r["text"], x=np.ascontiguousarray(rois[n][f0:f1]), y=tok))
    return clips


def batches(clips, max_frames, shuffle, rng=None):
    order = sorted(range(len(clips)), key=lambda i: len(clips[i]["x"]))
    out, cur, mx = [], [], 0
    for i in order:
        mx2 = max(mx, len(clips[i]["x"]))
        if cur and mx2 * (len(cur) + 1) > max_frames:
            out.append(cur); cur, mx2 = [], len(clips[i]["x"])
        cur.append(i); mx = mx2
    if cur:
        out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out


def time_mask(x, rng):
    """Replace runs of consecutive frames with the clip's mean frame (Ma et al. 2022): ~MASK_PER_SEC masks per second
    of video, each up to MASK_MAX seconds long. Labels stay valid because CTC needs no frame alignment."""
    if MASK_MAX <= 0:
        return x
    mean = x.mean(0, keepdim=True)
    for _ in range(int(len(x) / FPS * MASK_PER_SEC + rng.random())):  # stochastic rounding
        w = rng.randint(0, int(MASK_MAX * FPS)); a = rng.randint(0, max(0, len(x) - w))
        x[a:a + w] = mean
    return x


def affine_jitter(x, rng):
    """One random rotation (+-AFFINE_DEG) and scale (+-5%) applied identically to every frame of the clip."""
    ang, sc = math.radians(rng.uniform(-AFFINE_DEG, AFFINE_DEG)), rng.uniform(0.95, 1.05)
    c, s = math.cos(ang) / sc, math.sin(ang) / sc
    theta = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], device=x.device).expand(len(x), 2, 3)
    grid = F.affine_grid(theta, (len(x), 1, CROP, CROP), align_corners=False)
    return F.grid_sample(x[:, None], grid, padding_mode="border", align_corners=False)[:, 0]


def stretch_jitter(x, rng):
    """Random anisotropic zoom about the crop centre (= the mouth centre), the same for every frame of the clip."""
    sx, sy = 1 + rng.uniform(-STRETCH_X, STRETCH_X), 1 + rng.uniform(-STRETCH_Y, STRETCH_Y)
    return zoom(x[:, None], sx, sy)[:, 0]


def zoom(x, sx, sy):
    """(T,1,H,W) float: content is magnified by sx horizontally and sy vertically about the centre (border-padded)."""
    theta = torch.tensor([[1 / sx, 0.0, 0.0], [0.0, 1 / sy, 0.0]], device=x.device).expand(len(x), 2, 3)
    grid = F.affine_grid(theta, tuple(x.shape), align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


def renorm_clips(clips, stats, mode):
    """Rescale every clip's ROI so its take's median mouth width (iso) or width and opening (aniso) match the training
    reference (per-take factors from take_stats.json, made from landmarks; needs no labels, so a calibration clip
    gives the same factors for a new session). Applied once, before training."""
    for take in sorted({c["take"] for c in clips}):
        st = stats.get(str(take))
        if st is None:
            continue
        sx = st["sx"]; sy = sx if mode == "iso" else min(max(st["sy"], 0.75), 1.4)
        for c in clips:
            if c["take"] == take and (abs(sx - 1) > 1e-3 or abs(sy - 1) > 1e-3):
                on_dev = torch.is_tensor(c["x"])
                x = (c["x"] if on_dev else torch.from_numpy(np.asarray(c["x"]))).float()[:, None]
                y = zoom(x, sx, sy)[:, 0].round().clamp(0, 255).to(torch.uint8)
                c["x"] = y if on_dev else y.numpy()
    return clips


def splice_epoch(clips, frac, rng):
    """Replace `frac` of the clips by concatenated pairs (clip A, clip B -> A then B, labels A | B), keeping the total
    number of frames per epoch the same so batches stay within the frame budget."""
    if frac <= 0:
        return clips
    order = list(range(len(clips))); rng.shuffle(order)
    k = int(len(clips) * frac) // 2
    out = [clips[i] for i in order[2 * k:]]
    for a, b in zip(order[:2 * k:2], order[1:2 * k:2]):
        ca, cb = clips[a], clips[b]
        cat = torch.cat if torch.is_tensor(ca["x"]) else np.concatenate
        out.append(dict(take=ca["take"], id=ca["id"], text=ca["text"] + " " + cb["text"], x=cat([ca["x"], cb["x"]]),
                        y=ca["y"] + [TOK[BOUNDARY]] + cb["y"]))
    return out


def crop_clip(x, train, rng):
    """(T,96,96) uint8 -> (T,CROP,CROP) float in [-0.5,0.5], with speed/flip/shift augmentation when training.
    x is a numpy array (CPU) or a uint8 tensor (already on the device, --gpu-data)."""
    gpu = torch.is_tensor(x)
    if train and AUG:
        s = rng.uniform(1 - SPEED_DEV, 1 + SPEED_DEV)  # speed perturbation by index resampling
        idx = np.clip(np.round(np.arange(0, len(x) - 1 + 1e-6, s)).astype(int), 0, len(x) - 1)
        x = x[torch.from_numpy(idx).to(x.device)] if gpu else x[idx]
        if FLIP and rng.random() < 0.5:
            x = x.flip(2) if gpu else x[:, :, ::-1]
        oy, ox = rng.randint(0, 96 - CROP), rng.randint(0, 96 - CROP)
    else:
        oy = ox = (96 - CROP) // 2
    x = x[:, oy:oy + CROP, ox:ox + CROP]
    return (x.float() if gpu else torch.from_numpy(x.astype(np.float32))) / 255 - 0.5


def make_batch(clips, ids, train, dev, rng):
    xs, ys = [], []
    for i in ids:
        x = crop_clip(clips[i]["x"], train, rng)
        if train and AUG:
            x = (x * rng.uniform(0.7, 1.3) + rng.uniform(-0.1, 0.1))
            if AFFINE_DEG > 0:
                x = affine_jitter(x, rng)
            if STRETCH_X > 0 or STRETCH_Y > 0:
                x = stretch_jitter(x, rng)
            x = time_mask(x, rng)
        xs.append(x); ys.append(torch.tensor(clips[i]["y"]))
    lens = torch.tensor([len(x) for x in xs])
    xb = torch.zeros(len(xs), int(lens.max()), CROP, CROP, device=xs[0].device)
    for k, x in enumerate(xs):
        xb[k, :len(x)] = x
    return xb.to(dev), lens.to(dev), torch.cat(ys).to(dev), torch.tensor([len(y) for y in ys]).to(dev)


def greedy(logits, lens):
    out = []
    for lg, n in zip(logits.argmax(-1).cpu().numpy(), lens.cpu().numpy()):
        seq = lg[:n]
        out.append([int(t) for k, t in enumerate(seq) if t != 0 and (k == 0 or t != seq[k - 1])])
    return out


def align_ops(ref, hyp):
    """Levenshtein alignment -> list of (ref_tok|None, hyp_tok|None); None marks an insertion / deletion."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), np.int32); d[:, 0] = np.arange(n + 1); d[0] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append((ref[i - 1], hyp[j - 1])); i -= 1; j -= 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            ops.append((ref[i - 1], None)); i -= 1
        else:
            ops.append((None, hyp[j - 1])); j -= 1
    return ops[::-1]


@torch.no_grad()
def evaluate(model, clips, dev, max_frames, want_hyps=False):
    model.eval()
    rng = random.Random(0)
    err = tot = err_b = tot_b = 0
    loss_sum, n_loss = 0.0, 0  # n_loss counts target tokens, so the loss is per token like the training loss
    conf = np.zeros((len(VOCAB) + 1, len(VOCAB) + 1), np.int64)  # last row/col = insertion / deletion
    hyps = []
    b_id = TOK[BOUNDARY]
    for ids in batches(clips, 6000, False):
        x, lens, y, ylens = make_batch(clips, ids, False, dev, rng)
        lg = model(x, lens)
        lp = F.log_softmax(lg.float(), -1).transpose(0, 1)
        loss_sum += F.ctc_loss(lp, y, lens, ylens, zero_infinity=True, reduction="sum").item(); n_loss += int(ylens.sum())
        for i, h in zip(ids, greedy(lg, lens)):
            ref = clips[i]["y"]
            rp, hp = [t for t in ref if t != b_id], [t for t in h if t != b_id]
            ops = align_ops(rp, hp)
            err += sum(a != b for a, b in ops); tot += len(rp)
            err_b += sum(a != b for a, b in align_ops(ref, h)); tot_b += len(ref)
            for a, b in ops:
                conf[len(VOCAB) if a is None else a, len(VOCAB) if b is None else b] += 1
            hyps.append(dict(take=clips[i]["take"], id=clips[i]["id"], text=clips[i]["text"],
                             ref=" ".join(VOCAB[t] for t in ref), hyp=" ".join(VOCAB[t] for t in h)))
    model.train()
    return dict(per=err / max(tot, 1), per_with_boundaries=err_b / max(tot_b, 1), loss=loss_sum / max(n_loss, 1), n=len(clips)), conf, hyps


def main():
    global AUG, MASK_MAX, MASK_PER_SEC, SPEED_DEV, FLIP, AFFINE_DEG, STRETCH_X, STRETCH_Y
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/processed/vsr"))
    ap.add_argument("--slices", default="slices.json")
    ap.add_argument("--val-takes", default="")
    ap.add_argument("--test-takes", default="")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max-frames", type=int, default=4000, help="padded frames per batch")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--drop", type=float, default=0.1, help="dropout inside the transformer layers (attention + feed-forward)")
    ap.add_argument("--wd", type=float, default=0.05, help="AdamW weight decay")
    ap.add_argument("--emb-drop", type=float, default=0.0, help="dropout on the frame embeddings going into / out of the encoder")
    ap.add_argument("--cnn-drop", type=float, default=0.0, help="channel dropout (Dropout2d) between the ResNet stages")
    ap.add_argument("--train-takes", default="", help="comma list: train only on these takes (data-scaling curves); val/test unchanged")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--mask-max", type=float, default=MASK_MAX, help="time masking: max mask length in seconds (0 = off)")
    ap.add_argument("--mask-per-sec", type=float, default=MASK_PER_SEC, help="time masking: masks per second of video")
    ap.add_argument("--speed-dev", type=float, default=SPEED_DEV, help="speed perturbation range 1 +- this")
    ap.add_argument("--flip", action="store_true", help="random horizontal flip")
    ap.add_argument("--affine", type=float, default=AFFINE_DEG, help="random rotation +-DEG (and +-5%% scale); 0 = off")
    ap.add_argument("--stretch-x", type=float, default=0.0, help="random horizontal zoom 1 +- this (mouth width gain)")
    ap.add_argument("--stretch-y", type=float, default=0.0, help="random vertical zoom 1 +- this (mouth opening gain)")
    ap.add_argument("--renorm", choices=["none", "iso", "aniso"], default="none",
                    help="per-take ROI rescale to the training mouth size: iso = width only, aniso = width and opening (take_stats.json)")
    ap.add_argument("--gpu-data", action="store_true", help="keep all clips as uint8 tensors on the device and augment there (fast on a slow host CPU)")
    ap.add_argument("--splice", type=float, default=0.0, help="fraction of train clips per epoch replaced by concatenated pairs")
    a = ap.parse_args()
    AUG = not a.no_aug
    MASK_MAX, MASK_PER_SEC, SPEED_DEV, FLIP, AFFINE_DEG = a.mask_max, a.mask_per_sec, a.speed_dev, a.flip, a.affine
    STRETCH_X, STRETCH_Y = a.stretch_x, a.stretch_y
    torch.manual_seed(a.seed); rng = random.Random(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "runs" / a.name; out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def log(*s):
        line = " ".join(str(x) for x in s); print(line, flush=True); logf.write(line + "\n"); logf.flush()

    clips = load_clips(Path(a.data), a.slices)
    takes = sorted({c["take"] for c in clips})
    val_t = {int(x) for x in a.val_takes.split(",") if x} or ({takes[-2]} if len(takes) >= 4 else set())
    test_t = {int(x) for x in a.test_takes.split(",") if x} or ({takes[-1]} if len(takes) >= 4 else set())
    train = [c for c in clips if c["take"] not in val_t | test_t] if not (val_t & test_t) else clips
    if a.train_takes:
        keep = {int(x) for x in a.train_takes.split(",")}
        train = [c for c in train if c["take"] in keep]
    if a.gpu_data:
        for c in clips:
            c["x"] = torch.from_numpy(c["x"]).to(dev)
    if a.renorm != "none":  # after the move to the device, so it runs on the GPU with --gpu-data
        renorm_clips(clips, json.loads((Path(a.data) / "take_stats.json").read_text()), a.renorm)
    val = [c for c in clips if c["take"] in val_t]
    test = [c for c in clips if c["take"] in test_t]
    log(f"device {dev}; clips {len(clips)} ({sum(len(c['x']) for c in clips) / FPS / 3600:.2f} h); train {len(train)}, val {len(val)} (takes {sorted(val_t)}), test {len(test)} (takes {sorted(test_t)})")

    model = LipCTC(len(VOCAB), a.d, a.layers, max(1, a.d // 64), 4 * a.d, a.drop, a.width, a.cnn_drop, a.emb_drop).to(dev)
    log(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per = len(batches(train, a.max_frames, False)); total = a.epochs * steps_per; warm = max(1, min(300, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1, s / total))) * 0.98 + 0.02))
    amp = dev == "cuda"
    best, t0 = 9.0, time.time()
    for ep in range(1, a.epochs + 1):
        tl, nb = 0.0, 0
        train_ep = splice_epoch(train, a.splice, rng) if AUG else train
        for ids in batches(train_ep, a.max_frames, True, rng):
            x, lens, y, ylens = make_batch(train_ep, ids, True, dev, rng)
            with torch.autocast(dev, torch.bfloat16, enabled=amp):
                lg = model(x, lens)
            lp = F.log_softmax(lg.float(), -1).transpose(0, 1)
            loss = F.ctc_loss(lp, y, lens, ylens, zero_infinity=True)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step()
            tl += loss.item(); nb += 1
        msg = f"ep {ep:3d} train loss {tl / nb:.3f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s"
        if val and (ep % a.eval_every == 0 or ep == a.epochs):
            m, _, _ = evaluate(model, val, dev, a.max_frames)
            msg += f" | val loss {m['loss']:.2f} PER {m['per']:.3f}"
            if m["per"] < best:
                best = m["per"]; torch.save(model.state_dict(), out / "best.pt")
        log(msg)
    fin = {}
    if val and test:  # last-epoch metrics (no checkpoint selection on val), used to compare runs
        for split, cl in (("val", val), ("test", test), ("val+test", val + test)):
            fin[split] = evaluate(model, cl, dev, a.max_frames)[0]
        log(f"FINAL {a.name} val+test PER {fin['val+test']['per']:.4f} (val {fin['val']['per']:.4f} test {fin['test']['per']:.4f}; "
            f"with boundaries {fin['val+test']['per_with_boundaries']:.4f})")
    if not val:
        torch.save(model.state_dict(), out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    res = {}
    for split, cl in (("train", train[:200]), ("val", val), ("test", test)):
        if cl:
            m, conf, hyps = evaluate(model, cl, dev, a.max_frames)
            res[split] = m; log(split, m)
            (out / f"hyps_{split}.jsonl").write_text("".join(json.dumps(h) + "\n" for h in hyps))
            np.save(out / f"confusion_{split}.npy", conf)
    (out / "results.json").write_text(json.dumps(dict(args=vars(a), final_last_epoch=fin, **res), indent=1))


if __name__ == "__main__":
    main()
