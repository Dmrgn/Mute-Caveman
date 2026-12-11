# exp-llm2: does a fine-tuned LLM fix phoneme/viseme -> sentence reconstruction?

(Agent `llm2`. Code in `training/exp/llm2/`, scratch data in `data/interim/llm2/`. RESULTS SECTION IN PROGRESS.)

## 1. VALLR stage 2, as published (arXiv 2503.21408v2, sections 3.5, 3.6, 4.1, 5.1)

- **Role:** stage 2 is trained independently of the vision model, on text only. It maps the *phoneme sequence decoded from the
  CTC head (beam search)* to a sentence, `S = LLM(Ph)`. Stage 1 (video -> 38 phonemes + blank, ViT + CTC) is trained separately.
- **Input format / data:** WikiText sentences converted to phoneme lists with the CMU dictionary, "then masked and paired with the
  original sentences". The paper does not say what "masked" means concretely (no explicit noise-injection scheme, no confusion-matrix
  corruption, no statement about word boundaries in the phoneme string). Data size is described only as "WikiText"; the sample-size
  study (Fig. 6) adds a BookCorpus replica of the same size and reports WER improving to 17.5% with more LLM data.
- **Base LLM / adaptation:** LoRA (low-rank A,B injected into every linear layer, eq. 7) on Llama 3.2-1B and 3B, GPT-2 small as the
  no-finetune baseline; cross-entropy on the sentence tokens (eq. 8). Rank, alpha, learning rate and epochs are not reported in the paper.
- **Results (LRS3, WER):** GPT-2 small 33.9 (table) / 23.9 (text, inconsistent), Llama 3.2-1B 22.8, Llama 3.2-3B 18.7; end-to-end
  ViT+LLM without the phoneme bottleneck 25.6. So the LLM size matters (3B better than 1B) and the phoneme bottleneck matters.
- **What is NOT there:** no experiment isolating how stage-2 WER degrades with phoneme error rate, no viseme input, no ablation on
  word boundaries. Those are exactly the questions this experiment answers. Note VALLR's stage 1 sees 28-30 h of pixels and is
  reported to be highly accurate on phonemes (their Fig. 5), so their stage 2 operates at a low phoneme error rate.


## 2. Scope change (mid-experiment): caveman speech, word boundaries always present

The user plans to speak slowly, with long pauses between words, in telegraphic "caveman" speech (content words only, no articles or
auxiliaries). Word boundaries are therefore detectable from silence, so the no-boundary variants (B, D) are dropped (B and D were trained
but never evaluated; their adapters are unused). Only the boundary variants are trained: **A = phonemes + `/`, C = visemes + `/`**.

- **Targets.** `training/exp/llm2/cm_build.py` rewrites the existing sentence pool deterministically: articles always dropped, auxiliaries/copulas
  dropped 95%, most prepositions/determiners/pronoun-like function words 80%, conjunctions/fillers 70%, `'s/'re/'ll/'ve` clipped; 2-9 words kept.
  Example: "we know there is a stigma associated with dementia" -> "we know stigma associated dementia". 12,839 unique
  caveman training sentences (x2 noisy views = 25,678 rows, 1 epoch), 200 held-out caveman test sentences, 35 caveman-ified sentences from the
  real clip (`clip36`; a sentence needs >=2 kept words), plus 100 held-out normal-English sentences (`norm100`) as a comparison set.
  Rule-based, so it is grammatically cruder than real caveman speech; the model can lean on the drop pattern.
- **Token noise (TER).** Same substitution/deletion/insertion model as before (confusion-matrix-based, calibrated to mean 25% and 50% token
  error rate on caveman text: e = 0.17/0.35 for phonemes, 0.18/0.37 for visemes). Training mixes TER {0, 10, 25, 40, 50}%.
- **Boundary errors (new).** After token noise, each true boundary is dropped with probability p, and spurious boundaries are inserted inside
  words so their expected count is p x (number of boundaries). p in {0, 5, 15}%; training mixes p {0, 0, 5, 15}%. Eval crosses all
  3 TER x 3 boundary levels on `cave300` and `clip36`; `norm100` only at boundary error 0.
- **Training:** LoRA (rank 32, alpha 64) SFT of Qwen3.5-4B on Freesolo, ~$0.4 per run (envs `thundr/viseme/llm2-cm-a`, `llm2-cm-c`).
  Evaluation deploys the adapter and samples greedily (`eval_cm.py`), scored by `score_cm.py` (bootstrap 95% CI over sentences).
- **Zero-shot baseline A** (unchanged, as instructed): Cerebras qwen-3.8-27b on normal English with boundaries, WER 0.64 / 0.95 / 1.09
  at 0 / 25 / 50% TER (n=80, `data/interim/llm2/wer_table.md`). It was not rerun on caveman targets, so the fine-tuned caveman numbers below are
  NOT a like-for-like comparison against it (different target distribution).
- **Housekeeping:** the first attempt's runs A and C (normal English targets, boundaries) had failed during the 9 GB checkpoint upload
  after the machine was suspended / the API key expired (state `failed`, no adapter); they were resubmitted as a normal-English control
  (`NORM_A`, `NORM_C`) so caveman vs normal targets can be compared at the same architecture.
