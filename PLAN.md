# Mute Caveman — Visual ASR (V-ASR) Proof of Concept

## Goal

Stream video from a webcam, extract facial/lip features in the browser, predict a
sequence of **visemes** (visually-distinguishable speech units) frame-by-frame with a
small streaming transformer, and periodically hand the accumulated viseme sequence to
an LLM (hosted on Cerebras) to reconstruct the spoken sentence.

This is a **single-speaker proof of concept**, not a production/multi-speaker system.
Loosely inspired by [VALLR (arXiv:2503.21408v2)](https://arxiv.org/html/2503.21408v2),
which does video → phonemes (CTC) → sentence (fine-tuned LLM). We deviate from it in a
few deliberate ways — see [Relationship to VALLR](#relationship-to-vallr) below.

Target: **~10 fps** end-to-end in-browser inference (feature extraction + model
forward pass), independent of the backend LLM call which can run asynchronously.

## Pipeline overview

```
                              BROWSER                                    BACKEND
┌─────────────────────────────────────────────────────────┐   ┌──────────────────────┐
│  camera → MediaPipe Face Landmarker → per-frame features  │   │                      │
│           (landmarks + blendshapes)                       │   │                      │
│                        │                                   │   │                      │
│                        ▼                                   │   │                      │
│   streaming transformer (TF.js), causal sliding window     │   │                      │
│   of last 5–10 frames of input tokens                      │   │                      │
│                        │                                   │   │                      │
│                        ▼                                   │   │                      │
│   CTC output distribution over visemes + blank + silence   │   │                      │
│                        │                                   │   │                      │
│                        ▼                                   │   │                      │
│   greedy decode (collapse repeats, drop blanks) → running  │   │                      │
│   viseme buffer                                            │   │                      │
│                        │                                   │   │                      │
│                        ▼                                   │   │                      │
│   endpointing: silence run > threshold → flush buffer  ────┼──▶│  Cerebras LLM:       │
│                                                              │   │  viseme seq →        │
│                                                              │◀──│  reconstructed text  │
└─────────────────────────────────────────────────────────┘   └──────────────────────┘
```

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

MediaPipe Face Landmarker (runs in-browser via WASM) gives us, per frame, both:
- 468/478-point 3D face mesh (we'll use the lip-region subset, normalized against a
  face-relative frame to reduce head-pose/scale sensitivity), and
- 52 ARKit-style blendshape coefficients (jawOpen, mouthPucker, mouthFunnel, etc.) —
  compact and pose-robust "for free."

We'll extract and store both during data prep, then benchmark to confirm which one
(or the concatenation) is more informative before committing to a final input
representation. Expectation is that normalized lip-region landmarks carry more signal.

### 3. Output vocabulary: small viseme set

Start with a small classic set (~12–14 classes, Disney/Preston-Blair-style grouping)
+ `blank` + `silence`. Fewer classes = more training examples per class from our small,
single-speaker dataset. Can revisit a finer viseme inventory later if this proves too
coarse.

### 4. Streaming / context window

Causal sliding window of the last 5–10 input frames (~0.5–1s at 10fps), appended to
every incoming frame — unlike VALLR's non-streaming 16-frame chunked ViT. This is the
part of the design VALLR gives us no validation for (it never discusses latency or
real-time inference), so **we gate training on a standalone latency benchmark first**
(see [Milestones](#milestones)).

### 5. Endpointing (browser → backend handoff)

Track the decoded output stream. When the `silence` viseme dominates for a contiguous
run longer than a threshold (default: **~600ms**, tunable), flush everything
accumulated since the last flush to the backend as one utterance, call the Cerebras
LLM, and reset the buffer. Short pauses within a sentence won't trigger a flush;
long pauses (end of sentence / speaker stops) will.

### 6. In-browser inference runtime: TensorFlow.js

Both feature extraction (MediaPipe Tasks Web) and the transformer forward pass
(TensorFlow.js) run client-side. Model needs to be exported to a TF.js-compatible
format after training.

### 7. Label alignment: Whisper + Montreal Forced Aligner (MFA)

1. Run Whisper on the training video for word-level timestamps + transcript.
2. Run MFA (audio + transcript) for **phone-level** timestamps — more accurate than
   uniformly splitting phonemes within Whisper's word windows, which matters because
   our speaker is deliberately articulating slowly (phoneme durations vary a lot).
3. Map phonemes → visemes via a fixed lookup table (the small ~12–14 class set above).
4. Align phoneme/viseme spans to extracted video frames to build per-clip CTC targets
   (ordered viseme sequences, not per-frame labels).

### 8. Configuration: `config.json` vs. `.env`

Two separate configuration surfaces, split by trust boundary:

- **`config.json`** (repo root) — all client-side-safe constants: target fps, sliding
  window size, viseme class list, CTC blank/silence token ids, endpointing silence
  threshold (default 600ms), MediaPipe model URLs, backend endpoint URL, etc. Checked
  into git, loaded by both the webapp (bundled/fetched at build or runtime) and any
  training code that needs to stay in sync with inference-time constants (e.g. window
  size, viseme vocabulary) — one source of truth instead of duplicated magic numbers.
- **`.env`** — server-side secrets only, never shipped to the browser. Currently just
  `CEREBRAS_API_KEY`, read by `backend/`. Git-ignored.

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
├── config.json               # client-safe constants (fps, window size, viseme set, thresholds, endpoint URLs)
├── .env                      # server-side secrets (CEREBRAS_API_KEY), git-ignored
├── data/
│   ├── raw/                 # source video clips (not processed)
│   ├── interim/             # whisper transcripts, MFA alignments
│   └── processed/           # final per-frame features + CTC targets, ready for training
├── training/
│   ├── pipeline/            # transcription → forced alignment → phoneme/viseme mapping → dataset build
│   └── model/                # model definition, training loop, TF.js export
├── webapp/
│   └── src/                 # camera capture, MediaPipe extraction, TF.js inference, CTC decode, endpointing
├── backend/
│   └── src/                 # Cerebras LLM reconstruction service
└── docs/                    # supporting reference docs (viseme table, etc.)
```

`data/raw/IMG_1072.MOV` is our first sample clip (~3 min) for prototyping the pipeline
before the full ~2-hour recording session.

## Milestones

1. **Latency-gate prototype** (no training data needed): MediaPipe extraction +
   untrained TF.js transformer forward pass, running in-browser, confirmed to hold
   ≤100ms/frame (10fps) on target hardware. This is a hard go/no-go gate before
   investing in training.
2. **Data pipeline** on the 3-minute sample clip: Whisper transcription → MFA forced
   alignment → phoneme→viseme mapping → per-frame feature extraction → CTC training
   examples. Validate the pipeline end-to-end on this small clip before running it
   against the full ~2-hour recording.
3. **Model training** on the full dataset once recorded.
4. **Frontend integration**: streaming inference loop, CTC decode, endpointing.
5. **Backend**: Cerebras LLM reconstruction endpoint + prompt design (viseme legend,
   handling of ambiguous/likely-misclassified visemes).
6. **End-to-end demo**.

## Known limitations (accepted for this POC)

- Single speaker, ~2 hours of data — will not generalize to other speakers, lighting,
  camera angles, or head poses.
- Small viseme vocabulary trades granularity for data efficiency; may cap achievable
  accuracy compared to phoneme-level prediction.
- No production robustness (occlusion, multiple faces, poor lighting) is in scope.
