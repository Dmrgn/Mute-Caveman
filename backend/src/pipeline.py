"""Video file -> phonemes: mouth ROI (training/pipeline/roi.py) -> LipCTC (training/model/model.py) -> greedy CTC.
Also keeps the CTC log-posteriors so candidate sentences can be scored against the video (`rescore`).

Same preprocessing as training/model/train.py: 96x96 gray ROI, centre-cropped to 88x88, scaled to [-0.5, 0.5].
The architecture is read off the checkpoint's tensor shapes, so any runs/<name>/best.pt loads without its args.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training/pipeline"))
sys.path.insert(0, str(ROOT / "training/model"))
import roi  # noqa: E402
from lexicon import BOUNDARY, VOCAB, sentence_tokens  # noqa: E402
from model import LipCTC  # noqa: E402

CROP, MIN_FRAMES = 88, 15


class ClipError(Exception):
    """The clip is unusable (undecodable, no face, too short). The message is shown to the user."""


def load_model(ckpt):
    sd = torch.load(ckpt, map_location="cpu")
    d = sd["out.weight"].shape[1]
    m = LipCTC(sd["out.weight"].shape[0], d, len({k.split(".")[2] for k in sd if k.startswith("enc.layers.")}),
               max(1, d // 64), sd["enc.layers.0.linear1.weight"].shape[0], 0.0, sd["stem.0.weight"].shape[0])
    m.load_state_dict(sd)
    return m.eval()


def greedy(logits):
    """(T, n_tok) -> token ids with repeats merged and blanks removed."""
    seq = logits.argmax(-1).tolist()
    return [t for k, t in enumerate(seq) if t != 0 and (k == 0 or t != seq[k - 1])]


def to_words(tokens):
    """Token ids -> list of words, each a list of ARPAbet phones (split at the '|' boundary token)."""
    words, cur = [], []
    for t in tokens:
        if VOCAB[t] == BOUNDARY:
            if cur:
                words.append(cur)
            cur = []
        else:
            cur.append(VOCAB[t])
    return words + ([cur] if cur else [])


def rescore(logp, sentences):
    """Score sentences (strings) by the video's CTC likelihood: -> [(sentence, loss per phone)] best first.
    Sentences with a word outside the lexicon, or too long for the clip to align, cannot be scored and are left out."""
    out = []
    for s in sentences:
        tok = sentence_tokens(s.split())
        if not tok:
            continue
        loss = F.ctc_loss(logp[:, None], torch.tensor(tok)[None], torch.tensor([len(logp)]), torch.tensor([len(tok)]), reduction="sum").item() / len(tok)
        if np.isfinite(loss):
            out.append((s, loss))
    return sorted(out, key=lambda x: x[1])


class Lipreader:
    def __init__(self, ckpt):
        self.name = Path(ckpt).parent.name
        self.model = load_model(ckpt)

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
        o = (frames.shape[1] - CROP) // 2
        x = torch.from_numpy(frames[:, o:o + CROP, o:o + CROP].astype(np.float32) / 255 - 0.5)[None]
        logits = self.model(x, torch.tensor([len(frames)]))[0]
        return dict(words=to_words(greedy(logits)), logp=F.log_softmax(logits.float(), -1), frames=len(frames), seconds=round(len(frames) / roi.FPS, 1),
                    face=round(float(valid.mean()), 3), ms=dict(roi=round((t1 - t0) * 1000), model=round((time.time() - t1) * 1000)))
