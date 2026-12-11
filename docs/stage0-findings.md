# Stage 0 findings — signal test on the 3-minute clip

Clip: `data/raw/IMG_1072.MOV`, 186.7 s, one speaker reading a passage slowly. All numbers below come from
`training/*.py` run on this laptop; plots are in `data/interim/inspect/` (git-ignored).

## Pipeline (works end to end)

| Step | Script | Result |
|---|---|---|
| Features | `extract.py` | 5602/5602 frames (30 fps, 540×960) have a face; blendshapes + 478 landmarks + pose per frame; ~2 min on CPU |
| Transcript | `transcribe.py` | Whisper `medium.en`, 36 segments; mis-hears the technical words ("phenome", "Visium"), fixed by `TEXT_FIXES` in `label.py` |
| Alignment | `label.py` | MFA `english_us_arpa` (conda env `mfa`, G2P for OOV words), 1684 phone intervals, no `spn` (unknown) phones |
| Labels | `label.py`, `visemes.py` | 13 visemes + `sil`; 1660 run-collapsed viseme tokens (8.9 per second) |

## Manual inspection: is there signal?

Yes, at the per-frame level.

- **Alignment is sound.** Mouth crops sampled per viseme (`contact.png`) match the label: PBM closed lips, AA/EH
  wide open, WOO/OW pursed, IY spread. Shifting the labels by ±66 ms costs ~15 points of accuracy, so audio and
  video are in sync to within one or two frames.
- **Class means make physical sense** (aperture/jawOpen: AA 0.15 ≫ PBM 0.015; pucker: WOO/OW/R 0.5–0.6 vs ≤0.29
  elsewhere; funnel highest for SHCH).
- **Traces show syllable-rate jaw/lip cycles** lining up with phone boundaries, and a visual lead: lips pucker up
  to ~200 ms *before* a /w/ that follows a pause.
- **Single-frame ridge classifier** (33 mouth blendshape/geometry features, last 10% held out): 0.41–0.46 frame
  accuracy vs 0.21 for always predicting `sil` (chance 0.07). A 3-frame causal window adds ~3 points in a linear
  model. Strongest classes: PBM 0.81 recall, `sil` 0.76, SZ 0.56; TH, KGH, WOO, OW got 0.
- Tongue-only distinctions (T/D/N/L vs K/G vs S/Z) are invisible by construction; expect the ceiling to sit well
  below 100% no matter the model, and the LLM to carry the rest.

## Things this changed in the plan

1. **10 fps is too slow for this speaker.** 1660 viseme tokens in 186.7 s: at 30 fps nothing is lost, at 15 fps
   12% of tokens fall between frames, at 10 fps **26%** (429 of 1660) never occupy a sampled frame, and CTC would
   need 0.66 tokens per frame. Plan for **≥20–30 fps** features (Stage 1 measures whether the phone can) and/or a
   coarser target; 10 fps was a throughput assumption, not a modelling one.
2. **`silence` is not a visual state for this speaker.** Acoustic pauses have the mouth mid-open (aperture 0.053,
   jawOpen 0.067, similar to speech) and often show anticipatory shaping for the next word. Endpointing on a
   "closed-mouth" viseme will not work; it must come from the model's `sil` output, which is only 0.76-recall
   even for a linear model. There are 87 silent runs, 21 of them ≥0.6 s and 6 ≥1 s, so endpointing *can* be tested.
3. Viseme labels are acoustic (audio-aligned), while the mouth moves earlier; a causal window handles this
   because the gesture is already in the past when the sound occurs.

## Results of the three follow-up tests

Whole-clip numbers use blocked 10-fold CV (`ceiling.py`); the last-10% block scores higher than average
(per-fold range 0.36–0.51), so single-split figures below are optimistic by a few points.

### 1. Learning curve (ridge, causal 3-frame window)

| training data | held-out frame accuracy |
|---|---|
| 19 s | 0.326 |
| 37 s | 0.356 |
| 75 s | 0.387 |
| 168 s | 0.414 |

About +3 points per doubling and still climbing, so the linear model is data-limited, not at a ceiling. This
does *not* show what a transformer does at 2 hours (not run yet). Extrapolating log-linearly to ~2 h gives
roughly 0.55–0.6, but that is a guess.

### 2. Ceiling / confusions

- Balanced accuracy (mean per-class recall) is 0.30 at 14 classes (chance 0.07).
- Confusions are the expected ones: AA→sil 0.46 (open mouths during pauses), KGH→TDNL 0.39, TH→sil/SZ, IY→TDNL.
- Greedy merging by balanced accuracy groups WOO+OW+R (rounded), AA+EH (open), and TDNL+KGH+TH+IY (neutral
  mouth/tongue-only). Even at 7 classes balanced accuracy is only 0.56.

### LLM probes (90/10 split, last 10% = 560 frames, largest model with Python tools, restricted to its own directory)

| | frame acc | sequence edit distance / len |
|---|---|---|
| majority class | 0.21 | – |
| ridge, causal 3-frame window | 0.46 | 0.66 |
| blind agent (non-causal conv ensemble, sees future frames) | 0.52 (own CV 0.48) | 0.53 |
| agent told the spoken words (forced alignment) | 0.73 | 0.09 |

The blind agent, with much more effort and a non-causal model, beats the linear baseline by ~5 points: no sign of
a hidden ceiling far above ~50% for frame accuracy against acoustic labels. The words agent's low edit distance
is by construction (the phone sequence was given); what it shows is that the lips *time* phones well (±1 frame
for ~74% of boundaries) when the sequence is known.

### 3. LLM reconstruction tolerance (`llm_tolerance.py`, Cerebras `qwen-3.8-27b`)

Ground-truth viseme sequences corrupted at increasing error rates using the measured confusion matrix, plus the
real ridge out-of-fold output; 36 clip segments and 30 everyday sentences, with and without a topic hint.

- **Zero-shot prompting fails even at 0% viseme error.** With `reasoning_effort: "none"` mean WER is ≈1.0 in every
  condition; no sentence reaches WER ≤ 0.25. Outputs are fluent and unrelated to the visemes ("the little red hen
  and the big yellow dog" for "please turn off the lights in the kitchen"). Error-rate levels are indistinguishable
  from noise because the floor is already chance.
- **Reasoning does not rescue it.** At `low` effort the model spends the whole budget on token-by-token
  phoneme bookkeeping: 6000 and 20000 tokens produced no answer on a test sentence; a partial 32000-token run
  (53 of 176 calls recorded before the run ended, 18 more lost to HTTP 429 with 8 workers) had 32 empty results
  and the few answers were wrong (WER ≥ 0.86).
- **Implication:** the plan's "Cerebras prompt design" step understates the problem. Recovering words from a
  14-class viseme stream with no word boundaries is a combinatorial search that a prompted LLM does not do. VALLR
  fine-tunes its LLM for exactly this. Options: (a) LLM proposes candidates, a deterministic lexicon check scores
  them by viseme edit distance (analysis-by-synthesis); (b) lexicon + language-model decoder, LLM only rescoring;
  (c) fine-tune on synthetic pairs generated from any text with the pronunciation dictionary; (d) constrain the
  domain (closed phrase set) so nearest-phrase matching works.
