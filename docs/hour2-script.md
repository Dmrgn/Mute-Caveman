# Hour-2 recording script (2026-09-22)

`training/pipeline/script2.py` appends **takes 14-35** (609 sentences, 6,018 words, ~50-59 min of speech) to `script.json`; hour-1 rows are unchanged.
The selection is steered by what the hour-1 model (`runs/a1`, held-out takes 12+13) gets wrong, measured by `training/analysis/17_error_targets.py`.

## What the model gets wrong

| finding | number |
|---|---|
| Worst phones (held-out accuracy) | ɡ 0.05, ŋ 0.10, d 0.10, ʊ 0.12, t 0.26, n 0.27, k 0.29, z 0.32, ɪ 0.33 — tongue phones the lips barely show |
| Best phones | p 0.80, w 0.76, f 0.69, m 0.66, aɪ 0.66 |
| Consonants by position | word-initial 0.52, medial 0.41, **word-final 0.32** (deleted 27%) |
| Consonant clusters vs singletons | 0.40 vs 0.43 (clusters deleted more: 27% vs 21%) |
| Does a phone's training count predict its accuracy? | **no**: Spearman +0.07 (p = 0.67). `d` had 707 training examples and is at 0.10 |
| Words: phone accuracy vs times seen in training | unseen 0.42, 1-2× 0.46, 3-9× 0.44, 10+× 0.49 (Spearman +0.09) |
| Speaking rate / sentence length | no effect (terciles 0.59 / 0.55 / 0.57 PER) |

So the errors come from what is invisible, not from what is rare. Recording more `d` or `ɡ` will not by itself teach the model to see them; the
data-volume effect (−0.07 PER per doubling, `docs/stage1-experiments.md` §6) and the late-session articulation drift (§3-4) are bigger levers.
The weighting below is therefore a **tilt**, not the main bet.

## How hour 2 is chosen

- **~60% typed-text passages**: runs of 4-6 consecutive sentences from `data/interim/llm3/passages.jsonl` (emails, chats, notes, reviews, bug
  reports, ...), kept in order. This is the text the system is meant to type, and each sentence has real on-screen neighbours, so hour-2 held-out
  takes give real (lip hypothesis, context) pairs for the LLM stage, which is its biggest open problem (sim-to-real gap, `docs/llm-stage.md` §8).
- **~40% general sentences** from the Cerebras half of the llm2 pool (the web half is news/academic text with extraction damage). No project-jargon sentences.
- Greedy selection maximises error-weighted, not-yet-covered phone bigrams: weight = 1 − held-out accuracy per phone, word-final consonants ×1.5.
  Resulting phone share hour 1 → hour 2: t 6.0→6.7%, n 5.3→6.0, d 3.9→4.4, k 3.4→3.9, ɪ 4.9→6.0; p/w/m/f/aɪ/oʊ down 0.3-0.5 points each. Natural text
  limits how far the mix can move.
- Excluded: every hour-1 sentence and every `eval_synth.jsonl` target sentence.
- **Takes of ≤30 sentences (~3 min)** instead of 45, and a passage never straddles a take border.

## Recording protocol (what the data says matters more than the script)

- Final setup: prompter on the laptop screen, phone only a camera, same framing marker every take. HDR can no longer be turned off on-device
  (iOS 26 removed the toggle); `roi.py` already tone-maps HLG/HDR automatically, same as it did for all of hour 1, so this needs no workaround.
- The prompter (`prompter.html`, opens at take 14) gives every take a random background colour (equal OKLCH lightness, so the screen light on the face
  keeps the same brightness) and stops at the end of each take: space shows STOP, Enter starts the next take.
- Keep the articulation of the early takes: takes 12/13 had mouths ~10% narrower and ~25% less open, which cost more than any augmentation gained.
  Short breaks between takes.
- Hold out one early and one late take: suggested `--val-takes 15 --test-takes 34` (take 35 is a short 16-sentence tail).
- `--renorm iso` needs `take_stats.json` recomputed for the new takes (`training/analysis/02`, `08`, `09`, then `10_norm_stats.py`).
