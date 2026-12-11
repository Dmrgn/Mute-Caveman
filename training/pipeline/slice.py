"""Cut each recorded take into per-sentence clips by aligning Whisper word timestamps to the known script.

    python training/pipeline/slice.py [--takes 1,2] [--model medium.en] [--min-match 0.8]

Reads  data/raw/take_NN.{MOV,mov,mp4}   (NN = take number in script.json / prompter)
       training/pipeline/script.json
Writes data/interim/takes/take_NN.wav, take_NN.whisper.json   (cached; delete to redo)
       data/processed/vsr/slices.json   [{take, id, text, words, t0, t1, match, ...}]  (kept sentences only)

Whisper is only used for *timing*; the label is always the script text. A sentence is kept when >= min-match of its
words were found in order and the audio span is not much longer than the script (a false start or a repeated
attempt would put unlabelled speech inside the clip). Clip edges get padding, clipped to the gap with the neighbour.
"""
import argparse
import difflib
import json
import subprocess
from pathlib import Path

from lexicon import normalize

ROOT = Path(__file__).resolve().parents[2]
RAW, TAKES, OUT = ROOT / "data/raw", ROOT / "data/interim/takes", ROOT / "data/processed/vsr"
SCRIPT = Path(__file__).parent / "script.json"
PAD_LEAD, PAD_TAIL = 0.4, 0.4  # lips move before the sound; the tail covers the release of the last word
PROMPT = "viseme, phonemes, C T C, MediaPipe, Cerebras, Coolify, RunPod, LoRA, Whisper, iPhone, Safari."


def find_video(n):
    for ext in ("MOV", "mov", "mp4", "MP4"):
        p = RAW / f"take_{n:02d}.{ext}"
        if p.exists():
            return p


def whisper_words(video, n, model_name):
    cache = TAKES / f"take_{n:02d}.whisper.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from faster_whisper import WhisperModel
    TAKES.mkdir(parents=True, exist_ok=True)
    wav = TAKES / f"take_{n:02d}.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-map", "0:a:0", "-ac", "1", "-ar", "16000", str(wav)], check=True)
    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=6)
    segs, _ = model.transcribe(str(wav), word_timestamps=True, language="en", initial_prompt=PROMPT,
                               condition_on_previous_text=False, vad_filter=False)
    words = [dict(w=w.word.strip(), s=w.start, e=w.end, p=w.probability) for s in segs for w in s.words]
    cache.write_text(json.dumps(words))
    return words


def align(sentences, asr):
    """Monotonic word alignment. Returns per sentence: (t0, t1, match fraction, asr words spanned) or None."""
    sw = [w for s in sentences for w in s["words"]]
    aw, at = [], []  # ASR tokens after the same normalisation; sub-tokens of one Whisper word share its timing
    for w in asr:
        for t in normalize(w["w"]):
            aw.append(t); at.append((w["s"], w["e"]))
    sm = difflib.SequenceMatcher(None, sw, aw, autojunk=False)
    hit = {}  # script index -> asr index
    for a, b, size in sm.get_matching_blocks():
        for j in range(size):
            hit[a + j] = b + j
    res, i = [], 0
    for k, s in enumerate(sentences):
        idx = [i + j for j in range(len(s["words"])) if i + j in hit]
        i += len(s["words"])
        if not idx:
            res.append(None); continue
        first, last = hit[idx[0]], hit[idx[-1]]
        res.append((at[first][0], at[last][1], len(idx) / len(s["words"]), last - first + 1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--takes", default="")
    ap.add_argument("--model", default="medium.en")
    ap.add_argument("--min-match", type=float, default=0.8)
    a = ap.parse_args()
    script = json.loads(SCRIPT.read_text())
    takes = sorted({r["take"] for r in script})
    if a.takes:
        takes = [t for t in takes if t in {int(x) for x in a.takes.split(",")}]
    OUT.mkdir(parents=True, exist_ok=True)
    idx_path = OUT / "slices.json"
    kept = [r for r in (json.loads(idx_path.read_text()) if idx_path.exists() else []) if r["take"] not in takes]
    for n in takes:
        video = find_video(n)
        if video is None:
            print(f"take {n}: no video in data/raw, skipping"); continue
        sents = [r for r in script if r["take"] == n]
        res = align(sents, whisper_words(video, n, a.model))
        rows, why = [], {"no match": 0, "low match": 0, "long span": 0}
        for s, r in zip(sents, res):
            if r is None: why["no match"] += 1; continue
            t0, t1, frac, span = r
            if frac < a.min_match: why["low match"] += 1; continue
            if span > 1.3 * len(s["words"]) + 2: why["long span"] += 1; continue
            rows.append(dict(take=n, id=s["id"], text=s["text"], words=s["words"], t0=t0, t1=t1, match=round(frac, 3)))
        o = [(r["t0"], r["t1"]) for r in rows]  # unpadded times; pad, clipped to the gap with a script-adjacent neighbour
        for k, cur in enumerate(rows):               # (if the neighbour sentence was dropped, its speech is somewhere in the gap)
            near = lambda d: 0 <= k + d < len(rows) and rows[k + d]["id"] == cur["id"] + d
            lo = max(o[k][0] - PAD_LEAD, (o[k - 1][1] + o[k][0]) / 2) if near(-1) else o[k][0] - (0.1 if k else PAD_LEAD)
            hi = min(o[k][1] + PAD_TAIL, (o[k][1] + o[k + 1][0]) / 2) if near(1) else o[k][1] + (0.1 if k < len(rows) - 1 else PAD_TAIL)
            cur["t0"], cur["t1"] = round(max(lo, 0), 3), round(hi, 3)
        kept += rows
        dur = sum(r["t1"] - r["t0"] for r in rows)
        print(f"take {n}: kept {len(rows)}/{len(sents)} sentences, {dur / 60:.1f} min; dropped {why}")
    idx_path.write_text(json.dumps(sorted(kept, key=lambda r: (r["take"], r["id"])), indent=0))
    print(f"total kept: {len(kept)} sentences, {sum(r['t1'] - r['t0'] for r in kept) / 3600:.2f} h -> {idx_path}")


if __name__ == "__main__":
    main()
