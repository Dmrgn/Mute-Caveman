# Mute Caveman

Visual ASR (lipreading) proof of concept: phone browser camera → facial landmarks
(on-device) → WebSocket → GPU server with a streaming transformer predicting visemes →
LLM (Cerebras) reconstructs the sentence and it is pushed back to the phone.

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
- `training/model/` — model definition, training loop, checkpoints
- `webapp/` — browser frontend (camera capture, MediaPipe feature extraction, WebSocket client, display)
- `backend/` — WebSocket inference server (model serving, CTC decode, endpointing, Cerebras client)
- `docs/` — reference material (viseme table, etc.)

## Status

Planning complete ([PLAN.md](PLAN.md)). Next up: the streaming-gate prototype (confirm
on-phone extraction, tunnel latency and server inference can sustain ~10fps before
training on real data).
