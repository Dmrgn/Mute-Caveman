"""Build the LLM-probe bundle: labeled head of the clip, unlabeled tail.

    python training/make_probe.py OUT_DIR [--test-frac 0.1] [--transcript]

OUT_DIR gets: task.md, features_train.csv, labels_train.csv, phones_train.csv (with viseme),
features_test.csv (no labels), and with --transcript also test_words.txt (the spoken words of the
held-out part, no timings). The held-out labels are NOT written there; score with score_probe.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

from visemes import GROUPS, VISEMES

ROOT = Path(__file__).resolve().parent.parent
FPS = 30
BLEND = ("_neutral browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft "
         "cheekSquintRight eyeBlinkLeft eyeBlinkRight eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight "
         "eyeLookOutLeft eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight eyeWideLeft "
         "eyeWideRight jawForward jawLeft jawOpen jawRight mouthClose mouthDimpleLeft mouthDimpleRight mouthFrownLeft "
         "mouthFrownRight mouthFunnel mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight "
         "mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthSmileLeft "
         "mouthSmileRight mouthStretchLeft mouthStretchRight mouthUpperUpLeft mouthUpperUpRight noseSneerLeft "
         "noseSneerRight").split()
MOUTH = [n for n in BLEND if n.startswith(("mouth", "jaw", "cheek"))]  # skip eyes/brows/nose: not speech-related


def lip_geometry(lm):
    px = lm[:, :, :2] * np.array([540, 960])
    fw = np.linalg.norm(px[:, 234] - px[:, 454], axis=1)
    d = lambda a, b: np.linalg.norm(px[:, a] - px[:, b], axis=1) / fw
    return {"lip_aperture": d(13, 14), "lip_width": d(61, 291), "outer_aperture": d(0, 17)}


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    frac = float(sys.argv[sys.argv.index("--test-frac") + 1]) if "--test-frac" in sys.argv else 0.1
    d = np.load(ROOT / "data/processed/features.npz")
    lab = np.load(ROOT / "data/processed/labels_30fps.npz")["frame_labels"]
    phones = json.loads((ROOT / "data/interim/phones.json").read_text())
    N = len(lab); cut = int(round(N * (1 - frac)))
    geo = lip_geometry(d["landmarks"])
    cols = {**geo, **{n: d["blend"][:, BLEND.index(n)] for n in MOUTH}}
    header = "frame,t," + ",".join(cols)
    row = lambda i: f"{i},{i / FPS:.3f}," + ",".join(f"{cols[c][i]:.3f}" for c in cols)
    (out / "features_train.csv").write_text(header + "\n" + "\n".join(row(i) for i in range(cut)) + "\n")
    (out / "features_test.csv").write_text(header + "\n" + "\n".join(row(i) for i in range(cut, N)) + "\n")
    (out / "labels_train.csv").write_text("frame,viseme\n" + "\n".join(f"{i},{VISEMES[lab[i]]}" for i in range(cut)) + "\n")
    t_cut = cut / FPS
    (out / "phones_train.csv").write_text("start,end,phone,viseme\n" + "\n".join(
        f"{p['start']:.3f},{p['end']:.3f},{p['phone']},{p['viseme']}" for p in phones if p["end"] <= t_cut) + "\n")
    words = ""
    if "--transcript" in sys.argv:
        ws = []
        # words come from the MFA word tier, shifted by each segment's offset
        wh = json.loads((ROOT / "data/interim/whisper.json").read_text())
        for i, s in enumerate(wh):
            off = max(0.0, s["start"] - 0.15)
            tiers = json.loads((ROOT / f"data/interim/mfa_out/seg{i:03d}.json").read_text())["tiers"]
            ws += [(off + a, w) for a, b, w in tiers["words"]["entries"] if w and off + a >= t_cut]
        words = " ".join(w for _, w in sorted(ws))
        (out / "test_words.txt").write_text(words + "\n")
    table = "\n".join(f"  {v}: {ps}" for v, ps in GROUPS.items())
    (out / "task.md").write_text(f"""# Task

Someone recorded themselves reading a passage aloud (single speaker, slow deliberate articulation). Their
face was tracked with MediaPipe Face Landmarker at {FPS} fps. Each row of features_*.csv is one video frame
(frame index, time in seconds, then lip/jaw features: MediaPipe blendshape scores in 0..1 for the
mouth/jaw/cheek channels, plus lip_aperture/lip_width/outer_aperture = distances normalised by face width).

Ground-truth viseme labels, derived from the audio (Whisper transcript -> Montreal Forced Aligner phones ->
the phoneme->viseme table below), are given for the FIRST part of the clip (frames 0..{cut - 1}, {cut / FPS:.1f} s):
labels_train.csv (one label per frame) and phones_train.csv (phone intervals). Visemes are **acoustic** labels
(what phone was being spoken at that instant), not visual ones; 'sil' means no phone was being spoken, and the
mouth is often NOT closed during it.

Phoneme -> viseme table (ARPAbet):
{table}
  sil: pause / no speech

**Your job:** predict the viseme of every frame in features_test.csv (frames {cut}..{N - 1}, the last
{(N - cut) / FPS:.1f} s of the clip), using the lip/jaw features. Write predictions.csv with header `frame,viseme`
and one row per test frame, using exactly the viseme names above (plus sil).
{"The words that were spoken during the test part are in test_words.txt (words only, no timing)." if words else "You are NOT told what was said in the test part."}

Rules: work only with the files in this directory. Do not search the filesystem for other copies of this data
or of the labels; that would invalidate the experiment. You may use any method you like, including writing and
running Python (numpy is available), and any reasoning about speech, visual speech (lipreading), phonetics and
language. Score is frame accuracy over the test frames; also say how confident you are and briefly describe
what worked.
""")
    print(f"train frames 0..{cut - 1}, test frames {cut}..{N - 1}; words in test: {len(words.split())}")


if __name__ == "__main__":
    main()
