# LLM stage: phonemes (+ screen context) → sentence — measurements, design and the first Freesolo run

Written 2026-09-19. Companion to `docs/stage1-experiments.md` (the video → phoneme model). The earlier text-only experiment (`docs/exp-llm2.md`) never scored its fine-tuned adapters
and only simulated 0-50% token error rates on telegraphic targets; the real channel is beyond that range (§2), so this stage was re-planned from real measurements.

## 0. Summary

- The current few-shot Cerebras reconstruction is fine on clean phonemes (WER 0.16) and useless on the **real** CTC output (WER 0.94-0.98, 0/88 exact). The language model is not the bottleneck; the noisy channel is.
- A bag of on-screen words in a zero-shot prompt barely helps (WER 0.97 → 0.91 even when 100% of the answer's content words are visible). Natural preceding/following text helps somewhat more (0.94 → 0.87 → 0.84).
  Context therefore has to be *learned*: this is what the first Freesolo run trains.
- The video holds much more information than the greedy phoneme string (true sentence #1 by CTC likelihood among 588 unrelated sentences for 88/88 clips) but cannot separate lip-identical alternatives (17% top-1 vs one-word
  homophene swaps). Proposed division of labour: **an LLM with screen context proposes candidate sentences, the video's CTC likelihood rescores them.** Zero-shot proposals are not good enough (the truth is in 0 of 12 samples).
- The phone-as-camera + screenshot idea is viable: `qwen-3.8-27b` on Cerebras accepts images (tested). Recommended design: feed context to the fine-tuned model as **text**; obtain it from OS accessibility APIs (exact cursor and
  surrounding text) with a VLM screenshot → text step only as a fallback for apps that do not expose text.
- First fine-tune: Qwen3.5-4B LoRA on 26,000 rows with five context types and noise calibrated to the real CTC channel, in a fresh Freesolo project/environment (`thundr/lipctx/lipctx-recon-v1`).
  Result (§7): on simulated noise it learns to use context well (WER 0.83 without context → 0.64 with before+after text), but on **real** hypotheses the gain over zero-shot is small
  (0.92 vs 0.94 without context, 0.79 vs 0.84 with before+after). Rescoring its sampled candidates against the video is what helps most: 0.92 → 0.84 (no context) and 0.79 → 0.70 (before+after).

## 1. Measurements that shaped the design (`training/analysis/11_`-`15_`, all on the 88 held-out clips of takes 12/13)

Real hypotheses from the `a1` model unless stated. WER is per-sentence mean; 95% CIs from bootstrapping sentences.

| test | result |
|---|---|
| few-shot Cerebras, **clean** phonemes of the same sentences | WER 0.159 (CI 0.12-0.20), 40/88 exact |
| same, **real CTC hypotheses** | WER 0.972 (CI 0.92-1.03), 0/88 exact |
| + words visible on screen: distractors only / 50% / 100% of the answer's content words (+30 random distractor words) | 0.945 / 0.888 / 0.912 |
| sample 12 candidates (temp 1.0), pick the best by CTC likelihood of the video | 0.925 (greedy 0.972); truth in the candidate set 0/88; best candidate in the set (oracle) 0.807 |
| CTC-likelihood rank of the true sentence among 88 held-out + 100 / 500 / 2000 unseen corpus sentences | top-1 100% / 100% / 98% |
| against 80 hard negatives: 1 / 2 / 3 words swapped for a lip-identical word | top-1 17% / 31% / 55% (chance 1.2%) |
| against 80 negatives: 1 / 2 words swapped for a random same-length word | top-1 42% / 85% |

Reading: the video pins the sentence down to a *class of look-alike sentences*; within a class only language (and context) can decide. The proposer must produce candidates from that class — a zero-shot LLM given the 1-best noisy
string does not.

## 2. The real channel (what the LLM will be fed)

From held-out CTC output (takes 12+13 pooled, 4 models × 88 clips): PER ≈ 0.57, of which 23% of phones deleted, 32% substituted, 2% inserted; word-boundary recall 0.70, precision 0.83; error runs of ~2.4 phones; hypotheses have
~0.79× the true number of phones. (Details and per-phone tables: `docs/stage1-experiments.md` §2.) This is ≈ 55-60% token error including deletions, above the 25-50% range the earlier simulation covered.

## 3. Architecture decision

```
phone (camera only)  ─video→  server: ROI → CTC model ─(posteriors, greedy phonemes)─┐
computer: focused-field text + cursor (accessibility API)  ─┐                          ├→ LLM proposes N sentences ─→ rescore each with the video's CTC likelihood ─→ text typed on the computer
          screenshot → VLM → text (fallback)  ─────────────┴─→ context as text ──────┘                (+ LM score)
```

- **Context enters the fine-tuned model as text.** The VLM (or accessibility layer) only converts pixels to text and can run in parallel with capture, so it adds no latency. Fine-tuning the reconstruction model needs (context, noisy phonemes,
  sentence) triples, which can be built from text alone; only the OCR/extraction step needs real screenshots.
- **Accessibility APIs first.** The desktop client that types for the user has to exist anyway; it can read the focused field's text and caret position exactly. A VLM is unreliable for caret position and OCR of small text. Fallback only.
- **Privacy:** screenshots sent to Cerebras leave the machine; anything sensitive on screen goes with them.
- **Capability check:** `qwen-3.8-27b` on Cerebras accepted an `image_url` part (a red test image, answered "Red"). Cerebras lists only `gpt-oss-120b` and `qwen-3.8-27b`. VLM extraction quality itself is untested.
- **Rescoring** uses the CTC model to score any candidate exactly (CTC loss of its phoneme sequence with word boundaries); a fuller version is CTC prefix beam search with an LM. Both need the posteriors, not just the greedy string — the server
  already has them.
- Consequence for data collection: record hour 2 with the prompt on the computer screen and the phone only as a camera (matches the final setup and, ideally, pairs real lip video with real on-screen context).

## 4. Channel model (`training/llm/noise.py`)

A generative model of the CTC channel, fitted on take 12's real hypotheses only so take 13 is a genuine check. **Caveat:** the loader globbed overlapping patterns and counted the `a1` model's hypotheses twice (220 = 5 × 44 hypotheses instead of 4 × 44), so `a1` had weight 2/5 instead of 1/4 in the fit and in the "real" comparison statistics below; fixed in `noise.py` afterwards, the effect should be small, and the first Freesolo run used the double-counted fit.

- per-phone deletion and substitution rates, shrunk towards the viseme-group rate (κ=15), because the raw per-phone matrix does not transfer between takes;
- substitutions: empirical p→q counts plus a smoothing prior (a=3) that is half "uniform inside the viseme group" and half the empirical "filler" distribution (`ʌ ɪ ɝ`-like fallbacks);
- insertions (rate boosted ×4), dropped boundaries (keep-probability 0.69), spurious boundaries (rate boosted ×8; the alignment under-counts both, boosts tuned to match precision / insertion fraction);
- separate scales for deletion (gd = 1.17) and substitution (gs = 0.88) so both fractions match; per-sentence severity and burst parameters were searched (σ ∈ {0, 0.3, 0.6}, β ∈ {0, 0.8, 1.6}) and the fit chose none (σ = β = 0);
  variation between sentences therefore comes from the severity mixture in `build_data.py`.

| statistic | take 12 real (fit) | take 12 simulated | take 13 real (held out) | take 13 simulated |
|---|---|---|---|---|
| PER | 0.606 | 0.597 | 0.538 | 0.611 |
| per-sentence PER sd | 0.095 | 0.075 | 0.102 | 0.076 |
| PER q10 / q90 | 0.479 / 0.716 | 0.500 / 0.689 | 0.404 / 0.667 | 0.514 / 0.704 |
| deleted / substituted / inserted | 0.258 / 0.333 / 0.015 | 0.249 / 0.339 / 0.009 | 0.208 / 0.309 / 0.022 | 0.258 / 0.347 / 0.007 |
| boundary recall / precision | 0.687 / 0.835 | 0.665 / 0.880 | 0.704 / 0.816 | 0.657 / 0.883 |
| mean error-run length | 2.49 | 2.30 | 2.23 | 2.37 |

Limits: the model reproduces the marginal rates well but is narrower per sentence than reality, under-produces insertions, and (by construction, one fit) does not know that take 13 is easier — the channel is take- and condition-dependent
(PER 0.53 with `--renorm iso`, and it will keep changing as the CTC model improves), so training mixes severities rather than trusting one calibration.

## 5. Training data (`training/llm/gen_passages.py`, `build_data.py`)

- **Passages:** Cerebras wrote 2,765 coherent 6-9 sentence texts across 16 genres (work emails, chat threads, meeting notes, blog paragraphs, support messages, reviews, news, project updates, journal entries, letters, …); 2,655 for training, 110 held out
  for the synthetic eval. Plus 13,879 isolated everyday/encyclopedic sentences (`data/interim/llm2/sentences.json`) used for the no-context rows.
- **Targets** must be fully covered by the lexicon (CMUdict + `EXTRA`), 3-22 words; the 88 held-out clip sentences are excluded (0 leak, also checked as substrings). **No G2P**, so names/jargon outside CMUdict never appear as targets — a real gap, since
  proper nouns are where screen context helps most.
- **Rows (26,000):** none 6,973 (half from the isolated pool) · preceding text 1-3 sentences 8,508 · before + after the cursor 3,995 · unrelated document's text 2,607 · bag of 10-24 visible content words from the rest of the passage 3,917.
- **Noise:** severity per row: 80% uniform 0.75-1.1 (matched), 20% uniform 0.3-0.75 (easier, for future CTC models). Realised statistics vs real held-out (takes 12+13, all saved runs):

| | PER | sd | q10 / q90 | deleted / substituted | boundary recall / precision |
|---|---|---|---|---|---|
| real | 0.572 | 0.104 | 0.432 / 0.698 | 0.234 / 0.321 | 0.695 / 0.826 |
| train, matched 80% | 0.562 | 0.096 | 0.436 / 0.684 | 0.241 / 0.312 | 0.666 / 0.870 |
| train, easier 20% | 0.334 | 0.105 | 0.200 / 0.474 | 0.146 / 0.175 | 0.687 / 0.858 |

- **Prompt** (one format for training, evaluation and the future server; `build_input` in `build_data.py`):
  ```
  [screen]
  before the cursor: <1-3 sentences>
  after the cursor: <1-2 sentences>
  other words visible: w1, w2, ...
  [lips]
  phonemes (ARPAbet, | separates words; some are wrong or missing):
  SH IY | ER S AH ER AY B AO | DH | ...
  [sentence]
  ```
  (`[screen]` and its lines appear only when there is context.) Target: the sentence lower-cased without punctuation. Case and punctuation are not produced yet; the context keeps its natural casing.

## 6. Freesolo run (fresh project, fresh environment)

Isolation rules (after environment contamination through undocumented organisation behaviour in earlier work): a new project (`lipctx`, uuid `4cfc4044-4de9-4002-aa03-bf616d1d309e`) with a new environment built by `flash env setup` in an empty
folder (`training/llm/env_lipctx_v1/`), my own `environment.py` (reward = 1 − WER, self-contained), published under a new name `thundr/lipctx/lipctx-recon-v1`. Nothing from `training/exp/llm2/freesolo/` or the `viseme` project is reused.
The pushed folder contains only `environment.py`, `dataset/train.jsonl`, the scaffold configs and the scaffold's `TRAINING.md`; all eval data lives in `data/interim/llm3/`. `flash env test .` passed (3/3 episodes) using a separate venv that has both
`freesolo-flash` and `freesolo` (the uv tool install lacks the SDK).

- Config `configs/sft.toml`: Qwen/Qwen3.5-4B, SFT, 1 epoch, 26,000 examples, LoRA rank 32 / alpha 64, `max_context_tokens = 512` (longest row ~253 tokens, nothing truncated).
- Estimated cost $0.57 (813 steps, 3.07 M compute tokens, 333 k supervised). Run `flash-1789858051-2b825940`, RTX 5090 at $0.54/hr on vast.
- Reproduce: `python training/llm/gen_passages.py && python training/llm/noise.py && python training/llm/build_data.py`, then from `training/llm/env_lipctx_v1/`: `flash env test .`, `flash env push --project <uuid> --name <NEW name> .`, set `[environment] id`, `flash train configs/sft.toml --cost`, `--background`.
  Use a **new** name/project for every experiment.

## 7. Evaluation and results

Protocol (`training/llm/eval.py <run_id>`; deploys the adapter, greedy, then optional sampled candidates): (a) 800 held-out rows on simulated noise, (b) the 85 real held-out clips (3 of 88 never got usable contexts) with **real** CTC hypotheses
from the `base_s0` model, each under five context conditions with contexts written by Cerebras (2 sentences before + 1 after the target, in the same subject; `irrelevant` = another clip's context; `bank` = words from the context), 425 rows.
Caveat: LLM-written contexts are a proxy for real screens; they relate to the sentence more tightly than an arbitrary document would.

Zero-shot baseline, same inputs with an instruction prefix (Cerebras qwen-3.8-27b, WER, n = 85 clips per condition; simulated: 250-row sample):

| context | real hypotheses | simulated noise |
|---|---|---|
| none | 0.938 (0.909-0.976) | 0.984 |
| preceding 2 sentences | 0.873 (0.826-0.916) | 0.954 |
| before + after | 0.840 (0.794-0.880) | 0.986 |
| irrelevant document | 0.974 (0.938-1.022) | 1.020 |
| bank of visible words | 0.883 (0.855-0.910) | 0.990 |

Fine-tuned adapter `flash-1789858051-2b825940` (deployed, greedy, then undeployed; 85 real clips per condition; simulated = 800 held-out-passage rows), WER with 95% CI:

| context | real hypotheses: zero-shot → fine-tuned | simulated noise: zero-shot (250-row sample) → fine-tuned (n) |
|---|---|---|
| none | 0.938 → **0.920** (0.868-0.971) | 0.984 → **0.832** (184) |
| preceding 2 sentences | 0.873 → **0.870** (0.811-0.925) | 0.954 → **0.677** (300) |
| before + after | 0.840 → **0.788** (0.728-0.852) | 0.986 → **0.635** (113) |
| irrelevant document | 0.974 → **0.923** (0.870-0.976) | 1.020 → **0.884** (91) |
| bank of visible words | 0.883 → **0.862** (0.800-0.923) | 0.990 → **0.791** (112) |

By take (real): take 13 is easier (before + after 0.745, none 0.892) than take 12 (0.828, 0.946), matching their PER.

Propose-then-rescore (`training/llm/rescore.py`): 8 samples at temperature 0.8 plus the greedy output per clip, each scored by the CTC likelihood of the video (`runs/a1/best.pt` posteriors; the hypotheses fed to the LLM came from
a different model, `base_s0`), best kept:

| context | greedy | best by CTC score | CTC + sample-frequency prior | oracle (best candidate in the set) | exact truth in the set |
|---|---|---|---|---|---|
| none | 0.920 | **0.835** | 0.835 | 0.752 | 0% |
| preceding 2 sentences | 0.870 | **0.784** | 0.776 | 0.682 | 1% |
| before + after | 0.788 | **0.696** | 0.698 | 0.644 | 2% |

(Same rescoring on the zero-shot model's 12 samples, `training/analysis/15_`: 0.972 → 0.925.)

Reading against the success criteria:
- **Beats zero-shot on every condition?** Yes in direction, but on real hypotheses the differences are small and the confidence intervals overlap (largest: before + after 0.840 → 0.788; irrelevant 0.974 → 0.923). Most of what the model learned on the
  simulator does **not** transfer: none 0.832 simulated vs 0.920 real, before + after 0.635 vs 0.788. **The simulated channel is easier to exploit than the real one** — a sim-to-real gap.
- **Larger context effect than zero-shot?** On real: none → before + after is −0.13 (zero-shot −0.10). On simulated: −0.20. Preceding-only text gives almost nothing on real (0.920 → 0.870, zero-shot 0.938 → 0.873).
- **Irrelevant no worse than none?** Real: equal (0.923 vs 0.920). Simulated: worse by 0.05 (0.884 vs 0.832). The model is partly distracted by unrelated screen text.
- **Rescoring works and is additive with context:** a consistent ≈ −0.09 from the video's CTC likelihood on top of any context (none 0.920 → 0.835, before + after 0.788 → 0.696); total from the zero-shot baseline 0.938 → 0.696.
- **The proposer is still the bottleneck:** the exact truth is in the 9 distinct candidates for only 0-2% of clips; even the oracle-best candidate has WER 0.64-0.75.

Why the sim-to-real gap (hypotheses, not tested): the simulator corrupts phones independently given per-phone rates, so a model can lean on the statistics of that process (which the real channel does not follow: real errors collapse whole words, depend on
the speaker's articulation on that take, and drift between takes); the eval sentences are script sentences whose style differs from the LLM-written training passages; n = 85. A direct diagnostic that separates the first two: apply the simulator to
the *same 85 eval sentences with the same contexts* and compare with the real-hypothesis rows.

Caveats: contexts are LLM-written for these sentences (a proxy); the CTC scoring model was chosen on val (take 12), so take-12 rescoring numbers are slightly optimistic; 85 clips, one speaker, one train/val/test split; the run needed a provider retry
(first vast instance terminated, retried on a RunPod 4090 at $0.69/hr; estimated run cost $0.5747, the serving deployment cost was not itemised).

## 8. Known gaps and next steps

- Close the sim-to-real gap first: run the diagnostic above; then recalibrate / replace the simulator with real hypotheses (more held-out takes, `--renorm iso` model), add word-level error structure (whole-word collapse, take-dependent severity), and consider training on real held-out hypotheses too.
- The proposer must reach the truth: sample many more candidates, condition on the CTC n-best or the viseme-class string, or move to CTC prefix beam search with LM fusion so the video steers generation rather than only reranking it.
- Out-of-lexicon words (names, jargon) are not covered; add a G2P fallback and include names from the context as targets.
- Outputs are lower-case without punctuation; a typing product needs case and punctuation (train the target with them, keep WER on the normalised text).
- Channel changes with the CTC model (`--renorm iso` gives PER 0.53; hour 2 will shift it again): recalibrate `noise.py` on the new model's held-out hypotheses and retrain; consider sampling directly from real hypotheses once there are more held-out clips.
- Use CTC posteriors, not greedy strings: candidate rescoring first, then CTC prefix beam search with LM fusion.
- Evaluate the screenshot/VLM extraction (OCR quality, caret, latency) and the accessibility-API path on real applications; nothing of that is tested yet.
- Real contexts: hour 2 should pair real lip video with real on-screen text.
