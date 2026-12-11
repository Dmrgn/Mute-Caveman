"""Zero-shot Auto-AVSR (LRS3_V_WER19.1, mpc001) on the 36 sentence segments.

Usage: python autoavsr.py NAME [--step 1.2] [--mirror] [--win 88] [--src tm|plain] [--beam 40]
                          [--nolm] [--segs 0,1,2] [--ctc 0.1] [--lmw 0.3]
Writes data/interim/vsr/runs/NAME.jsonl (one row per segment) and prints pooled WER/CER.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from common import ROOT, VSR, cer_counts, segments, select, seg_frames, wer_counts

AV = VSR / "auto_avsr"
sys.path.insert(0, str(AV))
os.chdir(AV)

_model = {}


def get_model(beam, lm, ctc_weight, lm_weight, device="cpu"):
    from pipelines.model import AVSR
    key = (beam, lm, ctc_weight, lm_weight)
    if key not in _model:
        rnnlm = str(VSR / "lm_en_subword/model.pth") if lm else ""
        rnnlm_conf = str(VSR / "lm_en_subword/model.json") if lm else ""
        _model[key] = AVSR("video", "benchmarks/LRS3/models/LRS3_V_WER19.1/model.pth",
                           "benchmarks/LRS3/models/LRS3_V_WER19.1/model.json", rnnlm, rnnlm_conf,
                           penalty=0.0, ctc_weight=ctc_weight, lm_weight=lm_weight if lm else 0.0,
                           beam_size=beam, device=device)
    return _model[key]


def transcribe(x, beam=40, lm=True, ctc_weight=0.1, lm_weight=0.3):
    m = get_model(beam, lm, ctc_weight, lm_weight)
    return m.infer(torch.from_numpy(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--step", type=float, default=1.2)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--flipv", action="store_true")
    ap.add_argument("--win", type=int, default=88)
    ap.add_argument("--src", default="tm")
    ap.add_argument("--beam", type=int, default=40)
    ap.add_argument("--nolm", action="store_true")
    ap.add_argument("--ctc", type=float, default=0.1)
    ap.add_argument("--lmw", type=float, default=0.3)
    ap.add_argument("--segs", default="")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    roi = np.load(VSR / f"roi_{a.src}.npy", mmap_mode="r")
    segs = segments()
    if a.segs:
        keep = {int(v) for v in a.segs.split(",")}
        segs = [s for s in segs if s["i"] in keep]
    out = VSR / "runs"
    out.mkdir(exist_ok=True)
    rows, ew, nw, ec, nc = [], 0, 0, 0, 0
    t0 = time.time()
    with open(out / f"{a.name}.jsonl", "w") as f:
        for s in segs:
            lo, hi = seg_frames(s)
            x = select(roi, lo, hi, a.step, a.mirror, a.win, a.flipv)
            t1 = time.time()
            hyp = transcribe(x, a.beam, not a.nolm, a.ctc, a.lmw)
            dt = time.time() - t1
            e, n = wer_counts(s["ref"], hyp)
            ce, cn = cer_counts(s["ref"], hyp)
            ew += e; nw += n; ec += ce; nc += cn
            row = dict(seg=s["i"], ref=s["ref"], hyp=hyp, wer_err=e, wer_n=n, cer_err=ce, cer_n=cn,
                       frames=int(x.shape[1]), sec=round(dt, 1))
            f.write(json.dumps(row) + "\n"); f.flush()
            print(f"[{s['i']:2d}] {e}/{n} {dt:4.1f}s | {hyp[:80]}", flush=True)
    print(f"RESULT {a.name} WER {ew / nw:.3f} ({ew}/{nw}) CER {ec / nc:.3f} time {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
