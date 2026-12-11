# Overnight brief — reframing the problem (2026-09-19, ~8 h autonomous)

Shared context for every agent working on this. Read it, then read `docs/stage0-findings.md`.

## Where we are

Stage 0 (see `docs/stage0-findings.md`) built a working offline pipeline on one 3-minute clip
(`data/raw/IMG_1072.MOV`, one speaker, voiced slow reading, 30 fps, 5602 frames):
MediaPipe blendshapes/landmarks → Whisper → MFA phones → 13 visemes + `sil` per frame.

Two failures:

1. **The viseme model is weak.** A causal 3-frame ridge model gets ~0.41–0.46 frame accuracy
   (chance 0.07, majority 0.21); a non-causal ensemble ~0.52. Tongue-only distinctions
   (T/D/N/L vs K/G vs S/Z) are invisible in landmarks. Still climbing with data (+3 pts per doubling).
2. **The LLM cannot reconstruct sentences from viseme strings**, even from *perfect* visemes
   (WER ≈ 1.0, zero-shot, reasoning does not help). New insight: the model output has **no word
   boundaries**, which turns reconstruction into a combinatorial segmentation + lexicon search.

## The reframing being explored

The real goal is *typing on a computer without touching it, noiselessly*. Open-vocabulary lipreading
from landmarks is the wrong target. Levers that change the problem instead of polishing the model:

- **Restricted vocabulary**, chosen to be visually separable (a code-design problem, not a language problem).
- **Explicit word boundaries** the user controls (e.g. close lips / hold a pause between words), so decoding
  is isolated-word classification + a language prior rather than open segmentation.
- **Prompted recording**: if the user is shown the word to say, labels are free — no Whisper/MFA.
- **Deterministic lexicon decoding** (beam/Viterbi over pronunciations + n-gram prior); LLM only as an
  optional rescorer of a short candidate list.
- **Extra signals**: mouth pixels (teeth/tongue when the mouth is opened wide), volitional non-speech
  gestures (tongue out, cheek puff, jaw shift, nod), context/app-aware language priors.
- **Data protocol changes**: the sample clip can be re-recorded under new constraints.

**User steer (mid-run): VALLR reports a good WER — mimic it more closely.** Our deviations from VALLR
(arXiv:2503.21408) are exactly where the failures are: (1) pixels + pretrained ViT vs our landmarks;
(2) phoneme targets (39) vs our 13 visemes; (3) a **LoRA fine-tuned** LLM for phonemes→sentence vs our
zero-shot prompting; (4) 28–58 h multi-speaker data vs 3 min. Two agents test the closer-to-VALLR path:
pretrained open-source lipreading models zero-shot on our clip, and the fine-tuned LLM stage. The
restricted-vocab/boundary agents remain as the fallback if faithful VALLR is out of reach for a POC.

Goal: a **simple, elegant** system. Prefer the smallest thing that reaches usable accuracy.

## Rules (all agents)

- Repo root: `/home/daniel/Desktop/coding/mute-caveman`. Python env: `.venv` (uv-managed; `mfa` conda env
  exists for forced alignment). Install what you need with `uv pip install` into `.venv`.
- **Do not git commit or push.** Do not touch existing files in `training/*.py`, `PLAN.md`, `CLAUDE.md`,
  `README.md`. Put new code in `training/exp/<your-name>/` and write results to `docs/exp-<your-name>.md`.
  `data/` is git-ignored; scratch data goes in `data/interim/<your-name>/`.
- **Do not drive a browser.** Never print or log secrets. `.env` (repo root) has `CEREBRAS_API_KEY`,
  `FREESOLO_API_KEY`, `BASETEN_API_KEY`. RunPod is *not* configured (no key). Do not start paid GPU jobs
  unless your brief says so.
- Machine: 8 cores, ~7 GB RAM total (shared with other agents), no GPU. Cap yourself: ≤3 worker processes,
  `OMP_NUM_THREADS=2`, watch memory. Run long jobs in the background with logs and check on them.
- Cerebras: model `qwen-3.8-27b`, reasoning model; `reasoning_effort: "low"`, big `max_tokens`, read `content`.
  ≤3 concurrent requests with backoff (8 workers earlier caused HTTP 429).
- Be honest: report negative results plainly, include sample sizes and noise bands, do not tune on the
  held-out set, and say clearly what a number does and does not show. 3 minutes of one speaker is tiny.
- Finish with a report ≤350 words: headline numbers, what they mean for the reframing, file paths, and what
  you would do next. The report is relayed to the user; the detail lives in `docs/exp-<your-name>.md`.
