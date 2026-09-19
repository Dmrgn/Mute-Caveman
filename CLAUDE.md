# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Mute Caveman is a visual ASR (lipreading) proof of concept: phone browser camera → facial
landmarks (on-device) → WebSocket → GPU server running a streaming transformer that
predicts visemes → Cerebras-hosted LLM reconstructs the spoken sentence from the viseme
sequence. Loosely based on the VALLR paper
(video → phonemes (CTC) → sentence via fine-tuned LLM), adapted for a single-speaker
POC. See PLAN.md for the full design rationale, including why visemes are used instead
of phonemes and why blank/silence are kept as distinct CTC tokens.

## Status: planning-only, no implementation yet

`backend/src/`, `webapp/src/`, `training/pipeline/`, `training/model/`, and `docs/` are
all empty scaffolding directories — no code, no package manifests, no build/lint/test
tooling exists yet. `data/raw/IMG_1072.MOV` (~3 min) is the only recorded sample. There
are no commands to run because nothing has been implemented. Once code lands (likely a
TS/JS webapp + backend, and a Python training pipeline), update this file with the
actual build/lint/test/run commands.

Current milestone per PLAN.md: the streaming-gate prototype — confirm on-phone MediaPipe
extraction sustains ≥10fps, the WebSocket-over-tunnel round trip and jitter are
acceptable, and an untrained transformer forward pass on the server keeps up, before
investing in data collection/training. This is a hard go/no-go gate.

## Environments and working rules

- Dev/build machine (this one): Linux, 2 cores, no NVIDIA GPU. Develop against tiny
  models on CPU. Training/serving happens on a separate machine (Ryzen 5 5600 + RTX 4060
  Ti 16GB) cloned from GitHub; git-ignored files (`data/raw/`, `.env`) are copied
  manually.
- Inference device is an iPhone 17 Pro in Safari over an HTTPS tunnel (ngrok or Tailscale
  Serve). iOS needs a secure context for camera access.
- **Agents must not drive a browser (no claude-in-chrome) to test the webapp.** When a
  device/camera check is needed, stop and hand the user a URL plus a checklist of what to
  test and which numbers to report.
- The sample video has two audio streams; select the stereo one with `-map 0:a:0`. It is
  portrait 1080×1920 HEVC at 30fps.
- Cerebras: model `qwen-3.8-27b` (reasoning model). Use `reasoning_effort: "low"`, budget
  `max_tokens` for reasoning + answer, and read the `content` field, not `reasoning`.

## Architecture (end-to-end pipeline)

```
DEVICE (iPhone Safari)
  camera → MediaPipe Face Landmarker (landmarks + blendshapes) → per-frame features
         → WebSocket (seq no. + timestamp per frame)
SERVER (GPU machine)
  → causal sliding-window transformer, PyTorch (last 5–10 frames)
  → CTC output over ~12–14 visemes + blank + silence
  → greedy decode (collapse repeats, drop blanks)
  → endpointing (media time): silence run > ~600ms → flush buffer
  → Cerebras LLM reconstructs sentence from viseme sequence
  → visemes + sentences pushed back to the device over the WebSocket
```

Design decisions worth knowing before touching model/pipeline code:

- **`blank` vs. `silence` are deliberately distinct CTC tokens.** `blank` is CTC
  bookkeeping ("no new label boundary"); `silence` is a real visual state (closed/resting
  mouth). Collapsing them would break endpointing, which relies on detecting sustained
  `silence`.
- **Viseme vocabulary is small on purpose** (~12–14 classes vs. phoneme-level), trading
  granularity for per-class training-example density given a small single-speaker
  dataset. The LLM reconstruction step is relied on to resolve resulting ambiguity.
- **Streaming is a hard requirement**, unlike VALLR's non-streaming 16-frame ViT chunks —
  this project uses a causal sliding window instead, and streaming throughput/lag must be
  validated before training (see Status above).
- **Label pipeline**: Whisper (word-level timestamps) → Montreal Forced Aligner
  (phone-level timestamps, needed because the speaker deliberately articulates slowly
  and phoneme durations vary) → fixed phoneme→viseme lookup table → align spans to
  extracted frames → CTC training targets (ordered sequences per clip, not per-frame
  labels).
- Only feature extraction (MediaPipe Tasks Web) runs on the device; model inference, CTC
  decode, endpointing and the Cerebras call all run server-side. The client stays thin.
- **Train/inference feature parity matters**: training features come from offline Python
  MediaPipe, live features from MediaPipe Web. Camera choice, mirroring, orientation and
  resolution must match between training footage and live capture; PLAN.md Milestone 1
  includes a parity check.

## Repo layout

- `data/raw/` — source video recordings (not processed)
- `data/interim/` — Whisper transcripts, MFA forced-alignment output
- `data/processed/` — per-frame features + CTC training targets
- `training/pipeline/` — transcription → forced alignment → phoneme/viseme mapping → dataset build
- `training/model/` — model definition, training loop, checkpoints
- `webapp/src/` — browser frontend: camera capture, MediaPipe feature extraction, WebSocket client, display
- `backend/src/` — WebSocket inference server: model serving, CTC decode, endpointing, Cerebras client, static webapp hosting
- `docs/` — reference material (e.g. viseme table, status reports); currently empty

## Configuration

Two separate config surfaces, split by trust boundary — keep new constants in the right
one:

- **`config.json`** (repo root, planned) — all client-side-safe constants: target fps,
  sliding window size, viseme class list, blank/silence token ids, endpointing silence
  threshold (default 600ms), MediaPipe model URLs, WebSocket path, feature vector layout,
  etc. Checked into git; shared source of truth for `webapp/`, `backend/` and `training/`
  so inference-time constants (window size, viseme vocab) can't drift from training-time
  ones.
- **`.env`** (repo root) — server-side secrets only, never shipped to the browser.
  Currently just `CEREBRAS_API_KEY`, read by `backend/`. Git-ignored.

## Secrets

`.env` at the repo root holds `CEREBRAS_API_KEY`, consumed by the backend service that
calls the Cerebras LLM. Never move a secret into `config.json` — that file is
client-visible.
