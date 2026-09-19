# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Mute Caveman is a visual ASR (lipreading) proof of concept: browser camera → facial
landmarks → streaming transformer predicting visemes → Cerebras-hosted LLM reconstructs
the spoken sentence from the viseme sequence. Loosely based on the VALLR paper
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

Current milestone per PLAN.md: the in-browser latency-gate prototype — confirm
MediaPipe extraction + an untrained TF.js transformer forward pass can hold ≤100ms/frame
(10fps) before investing in data collection/training. This is a hard go/no-go gate.

## Architecture (end-to-end pipeline)

```
camera → MediaPipe Face Landmarker (landmarks + blendshapes)
       → causal sliding-window transformer, TF.js, in-browser (last 5–10 frames)
       → CTC output over ~12–14 visemes + blank + silence
       → greedy decode (collapse repeats, drop blanks)
       → endpointing: silence run > ~600ms → flush buffer
       → backend: Cerebras LLM reconstructs sentence from viseme sequence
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
  this project uses a causal sliding window instead, and latency must be validated
  before training (see Status above).
- **Label pipeline**: Whisper (word-level timestamps) → Montreal Forced Aligner
  (phone-level timestamps, needed because the speaker deliberately articulates slowly
  and phoneme durations vary) → fixed phoneme→viseme lookup table → align spans to
  extracted frames → CTC training targets (ordered sequences per clip, not per-frame
  labels).
- Both feature extraction (MediaPipe Tasks Web) and inference (TensorFlow.js) run
  client-side in the browser; only sentence reconstruction is server-side (Cerebras).

## Repo layout

- `data/raw/` — source video recordings (not processed)
- `data/interim/` — Whisper transcripts, MFA forced-alignment output
- `data/processed/` — per-frame features + CTC training targets
- `training/pipeline/` — transcription → forced alignment → phoneme/viseme mapping → dataset build
- `training/model/` — model definition, training loop, TF.js export
- `webapp/src/` — browser frontend: camera capture, MediaPipe feature extraction, TF.js inference, CTC decode, endpointing
- `backend/src/` — Cerebras LLM sentence-reconstruction service
- `docs/` — reference material (e.g. viseme table); currently empty

## Configuration

Two separate config surfaces, split by trust boundary — keep new constants in the right
one:

- **`config.json`** (repo root, planned) — all client-side-safe constants: target fps,
  sliding window size, viseme class list, blank/silence token ids, endpointing silence
  threshold (default 600ms), MediaPipe model URLs, backend endpoint URL, etc. Checked
  into git; shared source of truth for both `webapp/` and `training/` so inference-time
  constants (window size, viseme vocab) can't drift from training-time ones.
- **`.env`** (repo root) — server-side secrets only, never shipped to the browser.
  Currently just `CEREBRAS_API_KEY`, read by `backend/`. Git-ignored.

## Secrets

`.env` at the repo root holds `CEREBRAS_API_KEY`, consumed by the backend service that
calls the Cerebras LLM. Never move a secret into `config.json` — that file is
client-visible.
