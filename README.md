# Mute Caveman

Single-speaker lipreading proof of concept: type without touching the computer or making a sound. A phone films the mouth;
a server turns the clip into phonemes (small CTC model on mouth-ROI pixels) and then into a sentence (LoRA-fine-tuned LLM).
A simplified recreation of [VALLR](https://arxiv.org/abs/2503.21408).

See [PLAN.md](PLAN.md) for the design and [CLAUDE.md](CLAUDE.md) for commands, conventions and environments.
Stage 0 findings (landmarks vs pixels, LLM tolerance) are in [docs/stage0-findings.md](docs/stage0-findings.md).

## Layout

- `training/pipeline/` — script + prompter, Whisper slicing, mouth-ROI extraction, CMUdict lexicon
- `training/model/` — CTC model and trainer · `training/pod/` — RunPod / Hugging Face scripts
- `training/exp/`, `training/*.py` — earlier experiments (legacy) · `docs/` — findings and reports
- `data/` (raw videos, interim, processed) and `runs/` — git-ignored · `.env` — secrets, git-ignored
- `backend/`, `webapp/` — empty until the demo stage

## Recording hour 1

Open `training/pipeline/prompter.html` on the laptop (space = next sentence, `,`/`.` = previous/next take; each take has its own background colour and ends on a STOP screen, Enter starts the next one). Hour 2 is takes 14-35 (`docs/hour2-script.md`). Film each take
with the phone camera app as `data/raw/take_NN.MOV`: portrait, 30 fps, same phone/position all session (HDR can't be turned off on
recent iPhones; `roi.py` tone-maps it automatically),
read slowly and clearly with a short pause between sentences, and if you flub one, pause and re-read it from its start.
