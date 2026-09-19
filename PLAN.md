# Mute Caveman — Visual ASR (V-ASR) Proof of Concept

## Goal

Stream video from a phone camera, extract facial/lip features **on the device** in the
browser, stream them to a GPU **server** that predicts a sequence of **visemes**
(visually-distinguishable speech units) frame-by-frame with a small streaming
transformer, and periodically hand the accumulated viseme sequence to an LLM (hosted on
Cerebras) to reconstruct the spoken sentence. Results are pushed back to the device.

This is a **single-speaker proof of concept**, not a production/multi-speaker system.
Loosely inspired by [VALLR (arXiv:2503.21408v2)](https://arxiv.org/html/2503.21408v2),
which does video → phonemes (CTC) → sentence (fine-tuned LLM). We deviate from it in a
few deliberate ways — see [Relationship to VALLR](#relationship-to-vallr) below.

Target: **~10 fps** sustained feature streaming end-to-end (on-device extraction →
network → server forward pass), with viseme results appearing on the device with low
enough lag to feel live. The backend LLM call runs asynchronously and is not on the
per-frame path.

## Pipeline overview

```
        DEVICE (iPhone, Safari)                          GPU SERVER (RTX 4060 Ti)
┌────────────────────────────────────┐   WebSocket  ┌───────────────────────────────────────┐
│ camera → MediaPipe Face Landmarker │  (via ngrok  │ causal sliding-window transformer      │
│   (landmarks + blendshapes)        │   or         │   (PyTorch, last 5–10 frames)          │
│   → per-frame feature vector       │   Tailscale) │   → CTC over visemes + blank + silence │
│   (+ frame seq no. & timestamp)    │ ───────────▶ │   → greedy decode → viseme buffer      │
│                                    │   features   │   → endpointing: silence run > ~600ms  │
│ UI: live visemes, sentences        │ ◀─────────── │   → Cerebras LLM: visemes → sentence   │
│                                    │  visemes,    │                                        │
│                                    │  sentences   │                                        │
└────────────────────────────────────┘              └───────────────────────────────────────┘
```

The device is deliberately thin: camera + MediaPipe + WebSocket + display. Only compact
features (a few KB/frame) cross the wire, not video.

## Key design decisions

### 1. Emission mechanism: CTC

The model outputs a distribution over `K` viseme classes + a `blank` token at every
frame. Training only needs the *ordered* viseme sequence for a clip — not frame-exact
boundaries — because the CTC loss marginalizes over all frame-level alignments that
collapse (merge repeats, drop blanks) to the target sequence, via forward-backward
dynamic programming. Decoding is greedy per-frame argmax + collapse, which naturally
gives the "not every frame emits a token" behavior we wanted, without a hand-built
gate.

`blank` (CTC bookkeeping token, "no new label boundary") is kept **distinct** from a
dedicated **`silence`** viseme class (a real visual state — closed/resting mouth).
Collapsing the two would make it impossible to tell "still mid-viseme" from "mouth is
actually closed," which we need for endpointing (below).

### 2. Input features: MediaPipe landmarks + blendshapes

MediaPipe Face Landmarker (runs on-device in the browser via WASM) gives us, per frame,
both:
- 468/478-point 3D face mesh (we'll use the lip-region subset, normalized against a
  face-relative frame to reduce head-pose/scale sensitivity), and
- 52 ARKit-style blendshape coefficients (jawOpen, mouthPucker, mouthFunnel, etc.) —
  compact and pose-robust "for free."

We'll extract and store both during data prep, then benchmark to confirm which one
(or the concatenation) is more informative before committing to a final input
representation. Expectation is that normalized lip-region landmarks carry more signal.

**Train/inference feature parity:** training features are extracted offline from video
(Python MediaPipe), while live features come from MediaPipe Web on the phone. Builds and
video decode paths can differ slightly, so we verify parity by comparing a browser-side
landmark trace of the sample clip against the offline extraction (see Milestone 1).
Camera specifics (front vs. rear, mirroring, portrait orientation, resolution) must
match between training footage and live capture.

### 3. Output vocabulary: small viseme set

Start with a small classic set (~12–14 classes, Disney/Preston-Blair-style grouping)
+ `blank` + `silence`. Fewer classes = more training examples per class from our small,
single-speaker dataset. Can revisit a finer viseme inventory later if this proves too
coarse.

### 4. Streaming / context window

Causal sliding window of the last 5–10 input frames (~0.5–1s at 10fps), appended to
every incoming frame — unlike VALLR's non-streaming 16-frame chunked ViT. VALLR gives us
no validation for real-time operation, so **we gate training on a standalone streaming
benchmark first** (see [Milestones](#milestones)). The server keeps per-connection
window state; frames carry sequence numbers and device timestamps so drops, reordering
and jitter are visible and endpointing runs on media time, not arrival time.

### 5. Endpointing (server-side)

Track the decoded output stream. When the `silence` viseme dominates for a contiguous
run longer than a threshold (default: **~600ms** of media time, tunable), flush
everything accumulated since the last flush as one utterance, call the Cerebras LLM,
push the sentence to the device, and reset the buffer. Short pauses within a sentence
won't trigger a flush; long pauses (end of sentence / speaker stops) will.

### 6. Split of responsibilities and transport

- **Device (browser):** camera capture, MediaPipe Tasks Web feature extraction,
  WebSocket client, display. No model inference on the device.
- **Server (GPU machine):** transformer forward pass (PyTorch, same code path as
  training), CTC decode, endpointing, Cerebras call. One process serves both the static
  webapp and the WebSocket so the page and socket share one HTTPS origin (no CORS).
- **Transport:** WebSocket over an HTTPS tunnel. iOS requires a secure context for
  camera access, so the tunnel (ngrok, or Tailscale Serve) provides the HTTPS. Extra
  round-trip time mostly delays when visemes appear; it does not affect accuracy.
- The client stays thin so on-device inference remains a possible future option.

### 7. Label alignment: Whisper + Montreal Forced Aligner (MFA)

1. Run Whisper on the training video for word-level timestamps + transcript.
2. Run MFA (audio + transcript) for **phone-level** timestamps — more accurate than
   uniformly splitting phonemes within Whisper's word windows, which matters because
   our speaker is deliberately articulating slowly (phoneme durations vary a lot).
3. Map phonemes → visemes via a fixed lookup table (the small ~12–14 class set above).
4. Align phoneme/viseme spans to extracted video frames to build per-clip CTC targets
   (ordered viseme sequences, not per-frame labels).

Note: the sample clip has two audio streams (stereo AAC plus a 4-channel stream); audio
extraction must explicitly select the stereo one (`-map 0:a:0`). The video is portrait
1080×1920 HEVC at 30 fps.

### 8. Configuration: `config.json` vs. `.env`

Two separate configuration surfaces, split by trust boundary:

- **`config.json`** (repo root) — all client-safe constants: target fps, sliding window
  size, viseme class list, CTC blank/silence token ids, endpointing silence threshold
  (default 600ms), MediaPipe model URLs, WebSocket path, feature vector layout, etc.
  Checked into git, loaded by the webapp, the server and training code — one source of
  truth instead of duplicated magic numbers.
- **`.env`** — server-side secrets only, never shipped to the browser. Currently just
  `CEREBRAS_API_KEY`, read by `backend/`. Git-ignored.

Cerebras call notes: model `qwen-3.8-27b` is a reasoning model. Responses carry a
separate `reasoning` field, and reasoning tokens count against `max_tokens`. Use
`reasoning_effort: "low"`, budget `max_tokens` generously, and read `content`, not
`reasoning`.

## Environments and testing

- **Dev/build machine** (this one): Linux, 2 cores, no NVIDIA GPU. Used to build the
  project and push to GitHub. Server code and the model are developed against tiny
  models on CPU.
- **Training/serving machine:** Ryzen 5 5600 + RTX 4060 Ti 16GB. The repo is cloned there
  from GitHub. Git-ignored items (`data/raw/` video, `.env`) are copied manually.
- **Inference device:** iPhone 17 Pro, Safari. Reached over an HTTPS tunnel.
- **Browser/camera testing is manual.** Agents do not drive a browser. At any milestone
  that needs a device check, the agent stops and hands the user a URL plus a checklist of
  what to test and what numbers to report.

## Relationship to VALLR

| | VALLR | This project |
|---|---|---|
| Input | Raw pixels, face-cropped 224×224 | MediaPipe landmarks/blendshapes |
| Encoder | ViT-base, 16-frame chunks (non-streaming) | Small causal transformer, 5–10 frame sliding window (streaming) |
| Output space | 39 phonemes + blank | ~12–14 visemes + blank + silence |
| Stage 1 loss | CTC | CTC (same) |
| Stage 2 | LoRA fine-tuned LLM, phonemes → sentence | Cerebras-hosted LLM, visemes → sentence |
| Training data | LRS2/LRS3, multi-speaker, 28–58 hrs | ~2 hrs single speaker (this POC starts with a 3-min clip) |
| Real-time / latency | Not addressed | Hard requirement — validated before training |

VALLR deliberately keeps phonemes distinct (relying on the LLM to resolve visual
ambiguity like /s/ vs /z/ from sentence context) rather than collapsing to visemes,
citing data efficiency from an already-small, well-established phoneme inventory. We
collapse to visemes instead because our dataset is far smaller and single-speaker —
fewer output classes means more examples per class — and we still lean on the LLM
step to resolve any resulting ambiguity, same as they do.

## Repo structure

```
mute-caveman/
├── PLAN.md                  # this file
├── README.md                # quick start / overview
├── config.json               # shared constants (fps, window size, viseme set, thresholds, feature layout)
├── .env                      # server-side secrets (CEREBRAS_API_KEY), git-ignored
├── data/
│   ├── raw/                 # source video clips (not processed)
│   ├── interim/             # whisper transcripts, MFA alignments
│   └── processed/           # final per-frame features + CTC targets, ready for training
├── training/
│   ├── pipeline/            # transcription → forced alignment → phoneme/viseme mapping → dataset build
│   └── model/                # model definition, training loop, checkpoints
├── webapp/
│   └── src/                 # camera capture, MediaPipe extraction, WebSocket client, display
├── backend/
│   └── src/                 # WebSocket inference server: model serving, CTC decode, endpointing, Cerebras client, static webapp hosting
└── docs/                    # supporting reference docs (viseme table, status reports, etc.)
```

`data/raw/IMG_1072.MOV` is our first sample clip (~3 min) for prototyping the pipeline
before the full ~2-hour recording session.

## Milestones

1. **Streaming-gate prototype** (no training data needed), three measurements:
   - **On-device:** MediaPipe Face Landmarker in iPhone Safari sustains ≥10 fps
     (≤100ms/frame) over several minutes (thermal throttling), comparing GPU and CPU
     delegates.
   - **Transport:** WebSocket over the tunnel — round-trip time, jitter and delivered
     fps from the phone. Initial proposal: p95 feature→viseme lag ≤ ~300ms; the
     orchestrator confirms the threshold at the gate.
   - **Server:** untrained transformer forward pass on dummy features keeps up with
     10 fps (smoke test on CPU here; real number on the RTX 4060 Ti).
   - **Parity check:** browser-side landmark trace of the sample clip vs. offline
     Python MediaPipe extraction.

   Hard go/no-go before investing in training. Device measurements are taken manually
   by the user from an agent-provided checklist.
2. **Data pipeline** on the 3-minute sample clip: Whisper transcription → MFA forced
   alignment → phoneme→viseme mapping → per-frame feature extraction → CTC training
   examples. Validate the pipeline end-to-end on this small clip before running it
   against the full ~2-hour recording.
3. **Model training** on the full dataset once recorded (on the RTX 4060 Ti machine).
4. **Client and server integration**: WebSocket protocol, streaming inference loop, CTC
   decode, server-side endpointing, live display on the device.
5. **LLM reconstruction**: Cerebras endpoint + prompt design (viseme legend, handling of
   ambiguous/likely-misclassified visemes).
6. **End-to-end demo** from the phone.

## Known limitations (accepted for this POC)

- Single speaker, ~2 hours of data — will not generalize to other speakers, lighting,
  camera angles, or head poses.
- Small viseme vocabulary trades granularity for data efficiency; may cap achievable
  accuracy compared to phoneme-level prediction.
- No production robustness (occlusion, multiple faces, poor lighting) is in scope.
- The demo depends on the GPU machine being on and reachable through the tunnel; there is
  no offline mode.
