"""Pretrained Auto-AVSR (mpc001, LRS3_V_WER19.1) as a drop-in for the phoneme model: video file -> sentence text + n-best list.

Same mouth ROI as our own model (training/pipeline/roi.py: the 96x96 crop is in Auto-AVSR's mean-face space), centre-cropped to 88x88, resampled
30 -> 25 fps and normalised as Auto-AVSR's VideoTransform does (the same preprocessing training/exp/vsr/autoavsr.py used for the ~35% WER zero-shot).
It emits words directly (subword beam search + the LRS3 RNN-LM), no phonemes and no CTC log-posteriors, so the server skips the LLM/rescoring stages for it.

Env: AUTOAVSR_DIR  the Auto-AVSR checkout (default data/interim/vsr/auto_avsr, git-ignored); its LM is expected in ../lm_en_subword
     AVSR_BEAM     beam size (default 10; the legacy runs used 40, which is several times slower on CPU); AVSR_NBEST candidates kept (default 5)
     AVSR_LM_WEIGHT / AVSR_CTC_WEIGHT  decoding weights (defaults 0.3 / 0.1); AVSR_LM=0 turns the LM off
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pipeline import CROP, MIN_FRAMES, ClipError, ROOT, roi

DIR = Path(os.environ.get("AUTOAVSR_DIR", ROOT / "data/interim/vsr/auto_avsr"))
STEP = roi.FPS / 25  # source frames per model frame: Auto-AVSR was trained at 25 fps, the phone records 30


def normalize(text):
    return " ".join(text.lower().replace("<eos>", "").replace("▁", " ").split())


class AutoAVSR:
    def __init__(self):
        sys.path.insert(0, str(DIR))
        from espnet.asr.asr_utils import parse_hypothesis
        from pipelines.model import AVSR
        self.parse = parse_hypothesis
        lm = os.environ.get("AVSR_LM", "1") != "0"
        lm_dir = DIR.parent / "lm_en_subword"
        ckpt = DIR / "benchmarks/LRS3/models/LRS3_V_WER19.1"
        self.nbest = int(os.environ.get("AVSR_NBEST", 5))
        self.name = "auto-avsr LRS3_V_WER19.1" + ("" if lm else " (no LM)")
        self.model = AVSR("video", str(ckpt / "model.pth"), str(ckpt / "model.json"), str(lm_dir / "model.pth") if lm else "", str(lm_dir / "model.json") if lm else "",
                          penalty=0.0, ctc_weight=float(os.environ.get("AVSR_CTC_WEIGHT", 0.1)), lm_weight=float(os.environ.get("AVSR_LM_WEIGHT", 0.3)) if lm else 0.0,
                          beam_size=int(os.environ.get("AVSR_BEAM", 10)), device="cpu")

    @torch.no_grad()
    def __call__(self, video):
        t0 = time.time()
        try:
            frames, valid = roi.extract(video)
        except Exception as e:  # ffprobe/ffmpeg failure, or MediaPipe never saw a face
            raise ClipError("Could not find a face in that clip." if "no face" in str(e) else "Could not read that video.") from e
        t1 = time.time()
        if len(frames) < MIN_FRAMES:
            raise ClipError("That clip is too short.")
        idx = np.round(np.arange(0, len(frames), STEP)).astype(int)
        idx = idx[idx < len(frames)]  # the last step can round up to len(frames)
        o = (frames.shape[1] - CROP) // 2
        x = (frames[idx][:, o:o + CROP, o:o + CROP].astype(np.float32) / 255.0 - 0.421) / 0.165
        enc = self.model.model.encode(torch.from_numpy(x[None].copy()))  # (1, T, 88, 88), as training/exp/vsr/autoavsr.py fed it
        hyps = self.model.beam_search(enc)[:self.nbest]
        cands = []
        for h in hyps:
            text = normalize(self.parse(h.asdict(), self.model.token_list)[0])
            if text and text not in cands:
                cands.append(text)
        return dict(text=cands[0] if cands else "", candidates=cands, words=cands[0].split() if cands else [], frames=len(frames), seconds=round(len(frames) / roi.FPS, 1),
                    face=round(float(valid.mean()), 3), ms=dict(roi=round((t1 - t0) * 1000), model=round((time.time() - t1) * 1000)))
