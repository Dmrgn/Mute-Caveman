"""Audio -> Whisper transcript with segment + word timestamps (faster-whisper, CPU).

Usage: python training/transcribe.py [audio.wav] [out.json]
"""
import json
import sys
from pathlib import Path

from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parent.parent
AUDIO = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/interim/audio.wav"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data/interim/whisper.json"

model = WhisperModel("medium.en", device="cpu", compute_type="int8")
segments, info = model.transcribe(str(AUDIO), word_timestamps=True, language="en",
                                  condition_on_previous_text=False)
out = []
for s in segments:
    out.append({"start": s.start, "end": s.end, "text": s.text.strip(),
                "words": [{"w": w.word.strip(), "start": w.start, "end": w.end} for w in s.words]})
    print(f"[{s.start:6.1f}-{s.end:6.1f}] {s.text.strip()}", flush=True)
OUT.write_text(json.dumps(out, indent=1))
print(f"{len(out)} segments, {info.duration:.1f}s -> {OUT}")
