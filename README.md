# Mute Caveman

Visual ASR (lipreading) proof of concept: browser camera → facial landmarks →
streaming transformer predicting visemes → LLM (Cerebras) reconstructs the sentence.

See [PLAN.md](PLAN.md) for the full design: architecture, data pipeline, and
relationship to the [VALLR paper](https://arxiv.org/html/2503.21408v2) this is loosely
based on.

## Repo layout

- `config.json` — client-safe config: all shared constants (target fps, sliding window
  size, viseme classes, endpointing threshold, endpoint URLs, etc.), used by both the
  webapp and training code
- `.env` — server-side secrets only (currently `CEREBRAS_API_KEY`), never shipped to
  the browser, git-ignored
- `data/raw/` — source video recordings (not processed)
- `data/interim/` — Whisper transcripts, MFA forced-alignment output
- `data/processed/` — per-frame features + CTC training targets
- `training/pipeline/` — transcription → forced alignment → phoneme/viseme mapping → dataset build
- `training/model/` — model definition, training loop, TF.js export
- `webapp/` — browser frontend (camera capture, MediaPipe feature extraction, TF.js inference, CTC decode, endpointing)
- `backend/` — Cerebras LLM sentence-reconstruction service
- `docs/` — reference material (viseme table, etc.)

## Status

Planning complete ([PLAN.md](PLAN.md)). Next up: the in-browser latency-gate
prototype (confirm the model can hit ~10fps before training on real data).
