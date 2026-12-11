# Mute Caveman — plan

## Goal

Type without touching the computer or making a sound: a phone films the user's mouth while they silently mouth words, and
the text appears. Single speaker (the author), slow deliberate articulation, open-ish vocabulary. A proof of concept: it must
work for one person, not generalise.

## Approach: VALLR, simplified ([arXiv:2503.21408](https://arxiv.org/abs/2503.21408))

```
clip (phone, portrait, 30 fps)
  → mouth ROI: MediaPipe landmarks → align to mean face → 96×96 gray            (training/pipeline/roi.py)
  → CTC model over 39 ARPAbet phones + word boundary "|"  (~6M params, scratch)   (training/model/)
  → LLM fine-tuned with LoRA: noisy phonemes → sentence                            (Freesolo)
```

What we keep from VALLR: pixels in, phonemes as the bottleneck, a fine-tuned LLM (not prompting) to resolve the ambiguity.
What we drop or change, and why:

- **Non-streaming.** Record a clip, upload, get text. Removes on-device inference, ONNX, endpointing, feature-parity checks.
- **Landmarks → pixels.** On the 3-min clip a ridge on 24×24 gray mouth crops scored 0.555 frame accuracy vs 0.42–0.46 for
  landmarks; frozen ImageNet/DINO embeddings were worse (0.49–0.51). Landmarks are still used, but only to place the crop.
- **Phonemes, not visemes.** A fine-tuned LLM handles the ambiguity; phoneme targets come free from a dictionary.
- **Labels from the script.** The user reads a known script, so CTC targets are CMUdict phones of the script text; Whisper only
  supplies timing. No forced aligner. Word boundaries `|` are kept as a CTC token (the LLM benefits from them).
- **Zero-shot LLM reconstruction does not work** (WER ≈ 1.0 even from perfect visemes), hence the fine-tuned LLM.
- **Data:** ~2 h of one speaker instead of VALLR's ~30 h of many. Mitigation: start from a strong pretrained lipreader as a
  comparison (Auto-AVSR LRS3 checkpoint scored ~35% WER zero-shot on our 3-min clip with its own LM decoding).

## Data plan

1. **Hour 1**: prompter script (`training/pipeline/script.py`): ~580 sentences, ~6k words, 13 takes, general English (65%) +
   project terminology (35%), chosen for phone-bigram coverage. Recorded as `data/raw/take_NN.MOV`.
2. Train on hour 1 with whole-take val/test; inspect PER, phone confusions, which words/phones are readable.
3. **Decide a restricted vocabulary** only if the real confusions justify it (simulation: separable-word selection is far
   better than frequency-based; real-channel accuracy was ~2.5× worse than the sim's, so the sim is optimistic). Restriction
   would be applied as a lexicon-constrained decode / script for hour 2, not a closed command set.
4. **Hour 2**: recorded from the restricted vocabulary (+ general text as needed). Retrain on both hours.

## Stage 1 model (A) and comparison (B)

- **A**: Conv3d stem → small ResNet per frame → 6-layer transformer (d=256) → CTC. From scratch. Aug: random crop 88 of 96,
  brightness/contrast, speed 0.9–1.1×, time masks. AdamW + warmup/cosine. Metric: phone error rate (greedy CTC, boundaries
  excluded) plus a boundary-inclusive variant; per-take hypotheses and confusion matrices saved for the LLM stage.
- **B** (only if A is weak): fine-tune a pretrained lipreader on the same clips.
- Compute: RunPod single GPU (4090/A40 class, well under $1/h). Job flow in `training/pod/`.

## LLM stage

LoRA SFT on Freesolo (small Qwen, ~$0.4/run): input = phoneme string with `|`, output = sentence. Training text from general
and telegraphic/project sentences via CMUdict; noise sampled from stage-1's measured confusion matrix (substitution/deletion/
insertion, boundary errors); finally fine-tune/evaluate on stage-1's real held-out outputs. Earlier groundwork:
`training/exp/llm2/`, `docs/exp-llm2.md`.

## Demo (last)

Phone page records a clip and POSTs it; a server runs ROI → model → LLM and returns the sentence. Hosting on Coolify (CPU VPS)
if the model is fast enough on CPU, otherwise a GPU box. Agents do not drive a browser; the user tests on the phone.

## Risks

- 1–2 h of one speaker may not train a from-scratch lipreader well; B is the fallback.
- Lighting/pose/session drift: all recording is one session, so test performance will be optimistic vs. another day.
- Homophenes (tongue-only distinctions) cap phoneme accuracy; the LLM and a restricted vocabulary carry the rest.
- Phone HDR video can't be turned off (removed on recent iOS); live browser video is SDR, so there's a train/deploy look
  mismatch regardless — `roi.py` tone-maps recorded HDR/HLG footage to reduce it.
