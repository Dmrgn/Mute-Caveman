"""Whisper transcript -> MFA phone alignment -> viseme labels per video frame.

Reads  data/interim/audio.wav, data/interim/whisper.json
Writes data/interim/mfa_corpus/, data/interim/mfa_out/   (MFA input/output)
       data/interim/phones.json                          (absolute-time phone intervals)
       data/processed/labels.npz                         (frame labels + collapsed CTC target)
       data/processed/labels.tsv                         (human-readable viseme timeline)

Usage: python training/label.py [--fps 30]
"""
import json
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

from visemes import SILENCE, VISEMES, phone_to_viseme

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / "data/interim"
PROCESSED = ROOT / "data/processed"
CORPUS = INTERIM / "mfa_corpus"
MFA_OUT = INTERIM / "mfa_out"
FPS = int(sys.argv[sys.argv.index("--fps") + 1]) if "--fps" in sys.argv else 30
PAD = 0.15  # seconds of audio context around each Whisper segment

# Whisper mis-hears the technical vocabulary in this clip; fix before alignment. Numbers are
# read as plain cardinals, which is a guess about how they were spoken (check log-likelihoods).
TEXT_FIXES = {
    r"\bphenomes?\b": lambda m: "phonemes" if m.group().endswith("s") else "phoneme",
    r"\bVisium\b": "viseme", r"\bVisy\b": "viseme", r"\bVIT\b": "vit",
    r"\bLRS2\b": "L R S two", r"\bLRS3\b": "L R S three",
    r"\bCTC\b": "C T C", r"\bLLM\b": "L L M", r"\bS-S\b": "S S",
}
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def spell(n: int) -> str:
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + spell(n % 100))
    return " ".join(ONES[int(d)] for d in str(n))


def normalize(text: str) -> str:
    for pat, rep in TEXT_FIXES.items():
        text = re.sub(pat, rep, text)
    text = re.sub(r"(\d+)\.(\d+)", lambda m: f"{spell(int(m[1]))} point {' '.join(ONES[int(d)] for d in m[2])}", text)
    text = re.sub(r"\d+", lambda m: spell(int(m.group())), text)
    text = text.replace("%", " percent").replace("-", " ").replace("/", " slash ")
    return " ".join(re.sub(r"[^a-z' ]", " ", text.lower()).split())


def prepare_corpus(segments):
    CORPUS.mkdir(parents=True, exist_ok=True)
    for f in CORPUS.glob("*"): f.unlink()
    with wave.open(str(INTERIM / "audio.wav")) as w:
        sr, n = w.getframerate(), w.getnframes()
        audio = np.frombuffer(w.readframes(n), np.int16)
    offsets = {}
    for i, s in enumerate(segments):
        a, b = max(0.0, s["start"] - PAD), min(n / sr, s["end"] + PAD)
        name = f"seg{i:03d}"
        with wave.open(str(CORPUS / f"{name}.wav"), "wb") as o:
            o.setnchannels(1); o.setsampwidth(2); o.setframerate(sr)
            o.writeframes(audio[int(a * sr):int(b * sr)].tobytes())
        (CORPUS / f"{name}.lab").write_text(normalize(s["text"]))
        offsets[name] = a
    return offsets


def run_mfa():
    dic = Path.home() / "Documents/MFA/pretrained_models/dictionary/english_us_arpa.dict"
    g2p = Path.home() / "Documents/MFA/pretrained_models/g2p/english_us_arpa.zip"
    subprocess.run(["conda", "run", "--no-capture-output", "-n", "mfa", "mfa", "align", str(CORPUS), str(dic),
                    "english_us_arpa", str(MFA_OUT), "--g2p_model_path", str(g2p), "--output_format", "json",
                    "--clean", "--single_speaker", "--beam", "100", "--retry_beam", "400"], check=True)


def collect(offsets):
    """MFA json -> absolute-time phone list [{start,end,phone,viseme,seg}] (silence gaps included)."""
    phones = []
    for name, off in offsets.items():
        f = MFA_OUT / f"{name}.json"
        if not f.exists():
            print(f"WARNING: no alignment for {name}"); continue
        tiers = json.loads(f.read_text())["tiers"]
        for a, b, label in tiers["phones"]["entries"]:
            phones.append({"start": off + a, "end": off + b, "phone": label or "sil",
                           "viseme": phone_to_viseme(label) if label else SILENCE, "seg": name})
    phones.sort(key=lambda p: p["start"])
    return phones


def frame_labels(phones, n_frames, fps):
    """Viseme id per frame (frame i covers [i/fps,(i+1)/fps), labelled by its midpoint); gaps = silence.
    Silence shorter than 100 ms is absorbed into the preceding viseme (word gaps, not real pauses)."""
    lab = np.full(n_frames, VISEMES.index(SILENCE), np.int64)
    keep = []
    for p in phones:
        if p["viseme"] == SILENCE and p["end"] - p["start"] < 0.1 and keep:
            keep[-1] = {**keep[-1], "end": p["end"]}
        else:
            keep.append(p)
    for p in keep:
        i0, i1 = int(np.ceil(p["start"] * fps - 0.5)), int(np.ceil(p["end"] * fps - 0.5))
        lab[max(i0, 0):max(min(i1, n_frames), 0)] = VISEMES.index(p["viseme"])
    return lab


def main():
    segments = json.loads((INTERIM / "whisper.json").read_text())
    offsets = prepare_corpus(segments)
    run_mfa()
    phones = collect(offsets)
    (INTERIM / "phones.json").write_text(json.dumps(phones, indent=1))
    n_frames = int(np.floor(max(p["end"] for p in phones) * FPS)) + 1
    feat = PROCESSED / "features.npz"
    if feat.exists():
        n_frames = len(np.load(feat)["t"]) if FPS == 30 else int(len(np.load(feat)["t"]) * FPS / 30)
    lab = frame_labels(phones, n_frames, FPS)
    runs = [(int(k), int(np.sum(lab == k))) for k in range(len(VISEMES))]
    # CTC target: run-collapsed frame labels (adjacent identical visemes are one visual gesture)
    target = lab[np.insert(np.diff(lab) != 0, 0, True)]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez(PROCESSED / f"labels_{FPS}fps.npz", frame_labels=lab, target=target, visemes=np.array(VISEMES), fps=FPS)
    with open(PROCESSED / f"labels_{FPS}fps.tsv", "w") as f:
        f.write("frame\ttime\tviseme\n")
        for i, k in enumerate(lab): f.write(f"{i}\t{i / FPS:.3f}\t{VISEMES[k]}\n")
    print(f"{n_frames} frames @ {FPS}fps, {len(phones)} phone intervals, target length {len(target)}")
    print("frames per viseme:", {VISEMES[k]: c for k, c in runs})
    run_len = np.diff(np.flatnonzero(np.append(np.insert(np.diff(lab) != 0, 0, True), True)))
    print(f"viseme runs: {len(run_len)}, of which 1 frame long: {int((run_len == 1).sum())}")


if __name__ == "__main__":
    main()
