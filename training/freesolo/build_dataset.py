"""Build dataset/train.jsonl for the Freesolo test: viseme sequence -> spoken sentence.

Reads the Stage 0 outputs (data/interim/whisper.json, phones.json), splits the Whisper words into
sentences, and pairs each with its clean (ground-truth) viseme run sequence. Silence is dropped.
Run from anywhere: `python training/freesolo/build_dataset.py`.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "dataset" / "train.jsonl"

PROMPT = ("Viseme sequence from a lipreading system (repeats merged, no word boundaries):\n{seq}\n\n"
          "Reconstruct the English sentence that was spoken. Reply with only the sentence, lower case.")


def main():
    segs = json.loads((ROOT / "data/interim/whisper.json").read_text())
    phones = json.loads((ROOT / "data/interim/phones.json").read_text())
    words = [w for s in segs for w in s["words"]]

    sentences, cur = [], []
    for w in words:
        cur.append(w)
        if re.search(r"[.!?]$", w["w"]):
            sentences.append(cur)
            cur = []

    rows = []
    for sent in sentences:
        t0, t1 = sent[0]["start"], sent[-1]["end"]
        seq = []
        for p in phones:
            if p["start"] >= t0 - 0.05 and p["end"] <= t1 + 0.05 and p["viseme"] != "sil":
                if not seq or seq[-1] != p["viseme"]:
                    seq.append(p["viseme"])
        text = re.sub(r"[^a-z' ]", "", " ".join(w["w"] for w in sent).lower())
        if len(seq) >= 4:
            rows.append({"input": PROMPT.format(seq=" ".join(seq)), "output": text})

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
