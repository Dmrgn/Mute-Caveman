# Stage 1 (video → phonemes) on the hour-1 data — experiments of 2026-09-19

First real training on the recorded data (13 takes, 551 sentences, 46 min of speech), and everything learned from it: how good the model is, how its errors
are structured, why the two held-out takes differ from the training takes, which augmentations / regularisers / normalisations help, and how much more data
would help. Companion doc for the LLM stage: `docs/llm-stage.md`. Raw run outputs are in `runs/` (git-ignored) and in the private HF dataset repo under
`results/{a1,aug3,r2}/`; the analysis scripts are `training/analysis/*.py` (numbered in the order they were used).

## 0. Summary

| Finding | Number |
|---|---|
| Baseline CTC model (6 M params, 80 epochs), final-epoch PER on takes 12+13 | **0.574 ± 0.005** (3 seeds) |
| Same without any augmentation | 0.718 (memorises: train loss 0.002) |
| Best change: per-take mouth-size normalisation `--renorm iso` | **0.528** (2 seeds, −0.046) |
| Horizontal flip | 0.602 (+0.027, worse in all 3 seeds) |
| Splice / affine / speed ±0.2 / dropout / embedding- and CNN-dropout | within ±0.015 of baseline (not distinguishable from noise) |
| Data scaling (2 / 4 / 6 / 8 / 11 training takes, constant steps) | 0.753 / 0.671 / 0.649 / 0.616 / 0.574 — still ≈ −0.07 per doubling |
| Errors | ~23% of phones deleted, ~32% substituted (largely inside look-alike groups), ~2% inserted; word-boundary recall 0.70 / precision 0.82 |
| Held-out takes 12/13 vs training takes 1-11 | mouth ~10% narrower, ~25% less open; head pitch +2.8…3.7 σ; take 12 also brighter |
| What the greedy output hides | the true sentence ranks #1 by CTC likelihood among 588 unrelated sentences for all 88 clips |

More data is the biggest lever; per-take normalisation is the best cheap change; regularisation tricks beyond the existing augmentation do nothing.

## 1. Protocol (read this before comparing numbers)

- Data: `data/processed/vsr/` (ROI arrays 96×96 gray at 30 fps, `slices.json` with 551 sentences). Whole-take splits: **val = take 12, test = take 13**, train = takes 1-11
  (463 clips). Because these are the last two takes of the session they are also the most drifted (§3); "held-out" here is a pessimistic, late-session test.
- Model / trainer: `training/model/model.py` (Conv3d stem → small ResNet → 6-layer transformer → CTC over blank + 39 phones + `|`), `training/model/train.py`
  (AdamW lr 5e-4 wd 0.05, bf16, 80 epochs, cosine schedule, crop 88, speed ±10%, brightness/contrast jitter, time masking).
- Metric: **final-epoch PER on val+test pooled (88 clips)**, greedy CTC decoding, aligned with Levenshtein, boundaries excluded (the `per_with_boundaries` variant is also logged).
  The first run (`a1`) picked the best-val checkpoint (val 0.598, test 0.541, train 0.164); all comparisons below use the last epoch instead so no checkpoint is chosen on val.
- Noise: seed-to-seed sd ≈ 0.005-0.014 (baseline seeds 0.568 / 0.576 / 0.578); treat differences below ~0.015 as noise. Val and test differ by ~0.07 from the split alone.
  One val/test pair, 88 clips: every conclusion here is about *this* speaker and *this* split.
- Compute: one RunPod RTX 4090, ~3.3 min per run with `--gpu-data` (§8).

## 2. What the errors look like (`a1`, held-out clips)

Per-sentence examples (truth / prediction), IPA, `│` = word boundary:

```
May this new chapter bring you much joy.      m eɪ │ ð ɪ s │ n u │ tʃ æ p t ɝ │ b ɹ ɪ ŋ │ j u │ m ʌ tʃ │ dʒ ɔɪ
                                              ɪ m ɪ │ ð ʌ │ u │ tʃ æ p │ t ɝ │ b ɹ i ɪ │ j u │ m ʌ │ dʒ ɔɪ          (PER 0.30)
Do you keep a journal for daily thoughts?     d u │ j u │ k i p │ ʌ │ dʒ ɝ n ʌ l │ f ɔ ɹ │ d eɪ l i │ θ ɔ t s
                                              d u u i │ b ʌ │ dʒ ɝ │ k ɝ │ v ɝ │ s ɛ n t │ t i │ θ ɑ s                (PER 0.65)
```

| | correct | substituted | deleted | inserted |
|---|---|---|---|---|
| train (in-sample, 200 clips) | 85% | 6% | 8% | 1% |
| take 12 | 42% | 32% | 26% | 2% |
| take 13 | 51% | 30% | 19% | 4% |

- **Boundaries** (aligned on the full token sequence): held-out recall 0.70 / precision 0.81 (F1 0.75) vs train 0.94 / 0.95. The model under-segments: it predicts ~10% fewer words than
  there are, so a boundary it emits is usually right. Only 5/44 (val) and 8/44 (test) sentences get the right number of words.
- **Deletions concentrate on tongue-tip / back consonants**: `d` deleted 47% of the time, `n` 35%, `ŋ` 33%, `h` 33%, `t` 30%; `ɡ` is correct only 5%. Vowels drift towards `ʌ ɪ ɝ`.
- **Group level errors are consistent**, phone-level ones are not:
  - 31% of substitutions stay inside a viseme group (p/b/m, f/v, θ/ð, ʃ/tʃ/dʒ, …) against ~10% if random. Clean pairs: p→b (64% of p's substitutions), v→f (71%), f→v (50%), m→b/p (71%),
    tʃ→ʃ (50%), ð→θ (38%) — voicing distinctions that are invisible on the lips.
  - Across takes 12 and 13 the substitution distributions have cosine 0.58, same top wrong answer for 6/21 phones. A perfectly consistent channel of this sample size would give 0.70
    (95% range 0.63-0.75) and 39%, so there is some real drift, but the data cannot resolve individual phone pairs.
  - A lookup denoiser (map each predicted phone to its most likely true phone, fitted on one take) does **not** help on the other: 60.2%→58.8% and 55.3%→55.2% correct.
  - The train-set confusion matrix is useless as a noise model (85% correct vs 42-51% held-out).
- **The CTC posteriors hold far more than the greedy output** (`13_`, `14_`): scoring candidate sentences by the CTC likelihood of the video, the true sentence is top-1 for 88/88 clips among
  588 candidates (98% among 2,088). Against hard negatives (80 per clip) it is top-1 for only **17%** when one word is swapped for a lip-identical word (mean rank 7.8), 31% for two swaps,
  55% for three, 42% for one random same-length word, 85% for two. So the video narrows the sentence to a set of look-alikes; picking within it needs a language model / context.

## 3. Why the held-out takes differ (`01`-`05`)

Container metadata is identical for all 13 takes: HEVC 10-bit **HLG (HDR was on)**, 1080×1920, 29.99 fps, 9.2 Mbps, face found in 100% of frames. (`roi.py` tone-maps HLG; the live browser feed
will be SDR, so training pixels and deployment pixels differ in look.) The difference is in the content:

| take | eye dist px | pitch proxy | mouth open (mean) | mouth width/eye dist | face lum | ROI bright | ROI contrast | lip motion | phones/s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 216 | 0.22 | 0.113 | 0.560 | 140 | 145 | 46.5 | 4.29 | 7.14 |
| 2 | 223 | 0.26 | 0.105 | 0.542 | 175 | 180 | 45.8 | 3.69 | 7.26 |
| 3 | 244 | 0.30 | 0.096 | 0.536 | 145 | 154 | 43.1 | 3.64 | 7.65 |
| 4 | 218 | 0.29 | 0.101 | 0.536 | 142 | 150 | 43.5 | 3.84 | 7.64 |
| 5 | 208 | 0.33 | 0.096 | 0.527 | 131 | 134 | 29.1 | 2.67 | 7.57 |
| 6 | 265 | 0.23 | 0.094 | 0.536 | 141 | 143 | 27.5 | 3.67 | 8.08 |
| 7 | 258 | 0.27 | 0.094 | 0.527 | 140 | 143 | 27.6 | 3.44 | 7.95 |
| 8 | 247 | 0.27 | 0.091 | 0.536 | 137 | 139 | 26.0 | 3.19 | 7.36 |
| 9 | 205 | 0.23 | 0.090 | 0.530 | 127 | 131 | 24.8 | 3.19 | 7.74 |
| 10 | 183 | 0.27 | 0.095 | 0.535 | 134 | 142 | 46.8 | 3.37 | 7.43 |
| 11 | 209 | 0.28 | 0.089 | 0.531 | 139 | 150 | 46.9 | 3.58 | 7.86 |
| **12 (val)** | 218 | **0.38** | **0.069** | **0.490** | **165** | **178** | 38.4 | **2.44** | 7.51 |
| **13 (test)** | 208 | **0.36** | **0.077** | **0.500** | 139 | 153 | 44.7 | 2.83 | 7.87 |

z-scores of takes 12 / 13 against takes 1-11: pitch +3.7 / +2.8, mouth width −5.0 / −4.0, mouth opening −4.0 / −2.8, lip motion −2.6 / −1.6, face luminance +1.9 / −0.2, head movement 0.0 / −2.7.
In standardised feature space takes 12 and 13 are the two takes furthest from the rest (mean distance 7.6 and 6.6 vs 4.5-6.5 for the others).
Mouth opening declines over the session (0.113 → 0.089 over takes 1-11) with a step at the end. Frame montages: take 1 head tilted up, lit from above; take 2 close, bright, expressive; takes 5/9 head down;
takes 12/13 upright and frontal, take 12 with a blanket in frame.

Do the differences explain the errors? Only partly (`05_`, 88 held-out clips, Spearman, per-sentence PER): within take 12, PER tracks head pitch (ρ = +0.62), face size (+0.52) and ROI sharpness (+0.59);
within take 13 nothing is significant (all |ρ| < 0.25). Roughly 50 uncorrelated-looking correlations were computed, so only the take-12 pitch effect is beyond chance. Confound: session order —
"held-out is hard" and "the end of the session drifted" cannot be separated with this data (the fix is leave-one-early-take-out runs, not yet done).

## 4. Normalisation (`08`-`10`, `train.py --renorm`)

`roi.py` fits a 4-DoF similarity (rotation + uniform scale) from eyes / nose base / mouth centre to the Auto-AVSR mean face, then crops 96×96 around the mouth. Hypothesis: pitch foreshortening leaves the
mouth at a different scale. Test: map the landmarks of every speech frame into the aligned 256-px frame (the ROI is a 96-px crop of it at the same scale) and measure the mouth there:

| alignment | mouth width takes 1-11 | take 12 | take 13 | mouth opening (P95) takes 1-11 | 12 | 13 |
|---|---|---|---|---|---|---|
| similarity (current) | 45.1 ± 1.1 px | 39.9 (−4.6 σ) | 41.4 (−3.3 σ) | 17.3 ± 1.5 | 12.9 (−2.9 σ) | 13.9 (−2.3 σ) |
| rotation + x/y scale | 40.2 ± 0.7 | 36.6 (−5.0 σ) | 37.4 (−3.8 σ) | 18.2 ± 1.6 | 13.4 | 14.6 |
| full affine | 40.3 ± 0.8 | 36.6 (−4.7 σ) | 37.4 (−3.7 σ) | 18.2 ± 1.6 | 13.4 | 14.6 |

Anisotropic alignment does not remove the shift, and a pitch effect would compress the mouth vertically, not narrow it: **the shift is articulation (less lip spreading, smaller opening), not viewpoint.**
It is discrete, not a slow drift: takes 3-11 sit at 43.9-45.9 px (~1.4% spread), takes 12/13 ~10% lower. Per-clip width has a 2-5% spread (usable per clip); per-clip opening 14-19% (too noisy: needs per-take / per-session).

Fix (`10_norm_stats.py` → `data/processed/vsr/take_stats.json`, applied once at load by `--renorm`): rescale each take's ROI about the mouth centre so its median width (`iso`) or width and opening (`aniso`, sy clipped to 0.75-1.4)
match the mean of takes 1-11. Factors: takes 3-11 within ±3% (sx), take 12 sx 1.13 / sy 1.34, take 13 sx 1.09 / sy 1.24. It needs no labels, so at deployment a calibration clip gives the same factors.

| variant | val+test PER (per seed) | mean | vs base 0.574 |
|---|---|---|---|
| `--renorm iso` | 0.531, 0.524 | **0.528** | **−0.046** |
| `--renorm aniso` | 0.562, 0.552 | 0.557 | −0.017 |
| `--stretch-x 0.1 --stretch-y 0.25` (random anisotropic zoom) | 0.558, 0.559 | 0.559 | −0.015 |

Interpretation: making the mouth the same size helps a lot; equalising the opening as well (up to 1.34× vertical) distorts more than it helps. Caveat: the factors for takes 12/13 use the takes' own landmarks (unsupervised, but
the test take is normalised with its own statistics, as a calibration clip would allow) and the reference is the training-take mean.

## 5. Augmentation and regularisation sweep (`aug3`, `r2`; final-epoch val+test PER)

| variant | per seed | mean | vs base |
|---|---|---|---|
| no augmentation (`--no-aug`) | 0.715, 0.727, 0.712 | 0.718 | **+0.144** |
| **base** (speed ±10%, crop, brightness/contrast, time mask) | 0.568, 0.576, 0.578 | 0.574 | — |
| `--flip` | 0.596, 0.605, 0.604 | 0.602 | **+0.027** |
| `--speed-dev 0.2` | 0.577, 0.593 | 0.585 | +0.011 |
| `--affine 5` (±5° rotation, ±5% scale) | 0.569, 0.556 | 0.562 | −0.012 |
| `--splice 0.5` (half the clips replaced by concatenated pairs, labels joined with `|`) | 0.563, 0.572, 0.544 | 0.560 | −0.014 (sd 0.014) |
| flip + splice + speed 0.2 | 0.575, 0.577 | 0.576 | +0.002 |
| `--drop 0.3` (transformer dropout, base 0.1) | 0.572, 0.582 | 0.577 | +0.003 |
| `--emb-drop 0.2` | 0.586, 0.579 | 0.582 | +0.008 |
| `--cnn-drop 0.1` | 0.581, 0.585 | 0.583 | +0.009 |

The existing augmentation is essential (14 points). Flip hurts consistently (asymmetric mouth, directional lighting). Splice and affine are candidates (~−0.013) but within 1-2 seed-sd; a "splice + affine, no flip" run was not made.
Dropout in any of the three places gives nothing: the model is limited by data / input variation, not by weight-space co-adaptation. (`speed_s2`, `affine_s2`, `combo_s2` never ran: the 1 h cap ended the sweep.)

## 6. Learning curve (`r2`, `--train-takes`, epochs scaled to keep gradient steps constant, val/test = takes 12/13 always)

| training takes | 2 | 4 | 6 | 8 | 11 |
|---|---|---|---|---|---|
| PER (subsets a / b) | 0.754 / 0.753 | 0.635 / 0.707 | 0.658 / 0.641 | 0.611 / 0.621 | 0.574 (3 seeds) |
| mean | 0.753 | 0.671 | 0.649 | 0.616 | 0.574 |

Least-squares slope ≈ −0.073 PER per doubling of data, and 8 → 11 takes still gives −0.042 for ×1.4 (−0.09 per doubling): no flattening. Extrapolating (with all the caution that applies) doubling the data would reach ≈ 0.50.
Sizes 2-8 use two different subsets spread across the session (not chronological), so the curve is not just "later takes are better".

## 7. Decisions and what they imply

- Record hour 2 (more data is the biggest lever) **in the final setup**: prompt on the computer screen, phone only a camera, a fixed framing marker, shorter sessions; hold out one early and one late take. The setup change will
  itself shift head pose again. HDR can't be turned off on-device any more (iOS removed the toggle); all 13 hour-1 takes were HLG too, and `roi.py` already tone-maps it.
- Train with `--renorm iso` (and compute the per-take / per-session factor from a calibration clip at deployment). Drop `--flip`. Re-test splice + affine.
- Regularisation beyond the current augmentation is not worth more runs at this data size.
- Still to do: leave-one-early-take-out runs (separate "late takes are hard" from "held-out is hard"); check whether `--renorm iso` also removes the pitch-related error in take 12; pretrained-lipreader fine-tune (step 6 of the plan).

## 8. Infrastructure lessons (also in CLAUDE.md)

- Host CPUs differ by 2-3× (the same run took 3.3 / 8.7 s per epoch on two 4090 pods) because batching/augmentation ran on the CPU; `--gpu-data` keeps all clips as uint8 tensors on the GPU and augments there
  (numerically identical to the CPU path on a smoke test, ~2 s/epoch, GPU ~83% busy). Run one job per pod.
- Three concurrent CPU-bound runs stalled completely on one host (cause not diagnosed: no shell in the pod); a run that never prints FINAL is killed by its per-run timeout.
- A container that exits is restarted by the platform and silently re-runs the whole job; `run.sh` now idles after `RESULTS UPLOADED` and the agent deletes the pod (self-delete gets 403).
- Community-cloud hosts with broken CUDA (`torch.cuda.is_available()` False) were hit twice; the boot script now refuses to continue without CUDA.
- `model.py`: dropout options live inside `Block` so old checkpoints still load (an earlier version of the change shifted parameter names and broke `runs/a1/best.pt`; fixed and verified).

## 9. Reproduce

```
python training/pod/push.py --repo <user>/<repo>                         # code + data to the private HF dataset
# pod: env RUNS="base_s0|--gpu-data --seed 0;renorm_iso_s0|--gpu-data --renorm iso --seed 0;..." PAR=1 NAME=<label> MAX_HOURS=1.2, see training/pod/run.sh
python training/analysis/10_norm_stats.py <work>                          # needs 02_, 08_, 09_ first; writes data/processed/vsr/take_stats.json
```
Order of the analysis scripts: 01 metadata → 02 clip features → 03 pose landmarks → 04 take differences → 05 clip/error correlation → 06-07 error consistency → 08 landmarks → 09 alignment → 10 normalisation factors →
11-15 LLM-stage measurements (see `docs/llm-stage.md`). Each script's docstring says what it needs.
