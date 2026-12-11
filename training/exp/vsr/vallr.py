"""Zero-shot test of the released VALLR checkpoint (Google Drive weights, repo model V1: VideoMAE-base + conv
downsampling + CTC head over 39 ARPAbet phonemes).

The released code samples 16 frames uniformly over a whole *clip* and emits 8 CTC steps, i.e. it is a
word/short-clip model, not the sentence-level LRS3 model of the paper. So we evaluate per Whisper word:
16 frames linspace over [word start - pad, word end + pad], greedy CTC, compare with CMUdict phones.

Usage: python vallr.py NAME [--n 120] [--pad 0.1] [--lrw] [--mirror]
Metric: phone error rate vs CMUdict pronunciation, and vs the same predictions paired with a *shuffled* other
word's pronunciation (permutation baseline: how much of PER comes from real word information).
"""
import argparse
import json
import random
import re
import sys
import time

import numpy as np
import pronouncing
import torch
import torch.nn as nn
from transformers import VideoMAEConfig, VideoMAEModel

sys.path.insert(0, "/home/daniel/Desktop/coding/mute-caveman/data/interim/vsr/VALLR")
from config import get_vocab  # noqa: E402

from common import FPS, ROOT, VSR, edit_distance, segments  # noqa: E402


class VALLR(nn.Module):
    def __init__(self, a=256, n=40):
        super().__init__()
        self.videomae = VideoMAEModel(VideoMAEConfig())
        conv = lambda i, o, k, s, p: [nn.Conv1d(i, o, k, s, p), nn.BatchNorm1d(o), nn.ReLU()]
        self.downsampling = nn.Sequential(*conv(768, a, 5, 2, 2), *conv(a, a, 3, 2, 1), *conv(a, a, 3, 2, 1),
                                          *conv(a, a, 3, 3, 1), nn.AvgPool1d(5, 8))
        self.adapter = nn.Sequential(nn.Linear(a, 768), nn.ReLU())
        self.ctc_head = nn.Linear(768, n)

    def forward(self, x):  # (B,T,C,H,W) raw 0..255
        h = self.videomae(x).last_hidden_state.permute(0, 2, 1)
        return self.ctc_head(self.adapter(self.downsampling(h).permute(0, 2, 1)))


def load():
    m = VALLR()
    sd = torch.load(VSR / "ckpt/vallr.pth", map_location="cpu")
    sd = {k: v for k, v in sd.items() if not k.startswith("wav2vec2.")}
    # The checkpoint stores VideoMAE attention biases as q_bias/v_bias (older transformers); transformers>=5 uses
    # Linear biases instead. Without this remap the biases silently stay at init (key bias is zero in VideoMAE).
    for k in [k for k in sd if k.endswith(".attention.attention.q_bias")]:
        base = k[: -len("q_bias")]
        sd[base + "query.bias"] = sd.pop(k)
        sd[base + "value.bias"] = sd.pop(base + "v_bias")
        sd[base + "key.bias"] = torch.zeros_like(sd[base + "query.bias"])
    print(m.load_state_dict(sd, strict=False))
    return m.eval()


def cmu(word):
    p = pronouncing.phones_for_word(word.lower().strip(".,?!;:\"'"))
    return [re.sub(r"\d", "", x) for x in p[0].split()] if p else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--pad", type=float, default=0.1)
    ap.add_argument("--lrw", action="store_true", help="1.16 s window centred on the word (LRW style)")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    faces = np.load(VSR / "face224.npy", mmap_mode="r")
    vocab = get_vocab()
    rev = {v: k for k, v in vocab.items()}
    words = []
    for s in segments():
        for w in s["words"]:
            ph = cmu(w["w"])
            if ph and w["end"] - w["start"] > 0.12:
                words.append((w["w"], w["start"], w["end"], ph))
    random.Random(0).shuffle(words)
    words = words[:a.n]
    m = load()
    rows = []
    t0 = time.time()
    for w, st, en, ph in words:
        if a.lrw:
            c = (st + en) / 2
            lo, hi = c - 0.58, c + 0.58
        else:
            lo, hi = st - a.pad, en + a.pad
        idx = np.clip(np.round(np.linspace(lo * FPS, hi * FPS, 16)).astype(int), 0, len(faces) - 1)
        clip = np.asarray(faces[idx])  # (16,224,224,3) RGB
        if a.mirror:
            clip = clip[:, :, ::-1]
        x = torch.from_numpy(clip.copy()).permute(0, 3, 1, 2).float()[None]
        with torch.no_grad():
            lg = m(x)[0]
        ids = lg.argmax(-1).tolist()
        out, prev = [], None
        for i in ids:
            if i != prev and i != 0:
                out.append(rev[i])
            prev = i
        rows.append(dict(word=w, ref=ph, hyp=out, raw=[rev[i] for i in ids]))
    per = sum(edit_distance(r["ref"], r["hyp"]) for r in rows) / sum(len(r["ref"]) for r in rows)
    rng = random.Random(1)
    shuf = []
    for _ in range(20):
        refs = [r["ref"] for r in rows]
        rng.shuffle(refs)
        shuf.append(sum(edit_distance(rf, r["hyp"]) for rf, r in zip(refs, rows)) / sum(len(x) for x in refs))
    # also: constant most-frequent-phone baseline
    from collections import Counter
    cnt = Counter(p for r in rows for p in r["ref"])
    const = [cnt.most_common(1)[0][0]]
    per_const = sum(edit_distance(r["ref"], const) for r in rows) / sum(len(r["ref"]) for r in rows)
    print(f"RESULT {a.name} n={len(rows)} PER {per:.3f} shuffled-ref PER {np.mean(shuf):.3f}+-{np.std(shuf):.3f} "
          f"const-baseline {per_const:.3f} avg-hyp-len {np.mean([len(r['hyp']) for r in rows]):.1f} "
          f"avg-ref-len {np.mean([len(r['ref']) for r in rows]):.1f} time {time.time() - t0:.0f}s")
    for r in rows[:15]:
        print(r["word"], "|", " ".join(r["ref"]), "|", " ".join(r["hyp"]))
    (VSR / "runs").mkdir(exist_ok=True)
    json.dump(rows, open(VSR / f"runs/{a.name}.json", "w"))


if __name__ == "__main__":
    main()
