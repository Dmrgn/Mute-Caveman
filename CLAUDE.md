# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Mute Caveman is a single-speaker visual ASR (lipreading) proof of concept whose goal is **typing without touching the
computer or making a sound** (open-ish vocabulary, not a closed command set). It recreates
[VALLR](https://arxiv.org/abs/2503.21408) (video → phonemes with CTC → fine-tuned LLM → sentence), simplified for one
speaker who articulates slowly:

```
phone = camera only (portrait, 30 fps, HDR unavoidable on-device): records a clip, POSTs it to the LAPTOP
LAPTOP server: request arrives = recording ended -> screenshot of the laptop screen -> Cerebras qwen3.8-27b (vision) -> context text (before/after cursor, visible words)   } parallel
               video -> mouth ROI (MediaPipe landmarks -> mean-face alignment -> 96x96 gray) -> small transformer CTC model -> phonemes + word boundaries "|" + log-posteriors   }
               -> fine-tuned LLM (Freesolo adapter) proposes 1 greedy + 8 sampled sentences from phonemes + context -> rescored by the video's CTC likelihood -> sentence (shown on /desk)
```

Deliberately **not** streaming, **not** in-browser, **no** visemes, **no** MediaPipe/ONNX on the phone. (An earlier
design did all of that; Stage 0 showed landmark features are weak, see `docs/stage0-findings.md`.) Raw mouth pixels beat
landmarks by ~10–14 points frame accuracy on the 3-minute clip, and a pretrained pixel lipreader (Auto-AVSR) got ~35% WER
zero-shot on it.

## Status / plan

Built: script + prompter → Whisper slicing → mouth ROI → CTC trainer → RunPod/HF scripts. **Hour 1 is recorded and trained on** (13 takes, 551
sentences, 46 min speech; val = take 12, test = take 13). State of play (2026-09-19, numbers are final-epoch PER on takes 12+13, greedy CTC):

- Baseline ~**0.57** PER (0.60 take 12, 0.54 take 13): ~23% phones deleted, ~32% substituted (mostly inside look-alike groups p/b/m, f/v, ...), boundary recall
  0.70. Without the existing augmentation 0.72. Horizontal flip **hurts** (+0.03); splice / affine / speed / dropout variants: no effect beyond noise (~±0.01).
- **Per-take mouth-size normalisation (`--renorm iso`) gives 0.528** (−0.046, 2 seeds): takes 12/13 have mouths ~10% narrower / ~25% less open than takes 1-11 in
  the aligned ROI (articulation drift late in the session, not a geometry problem: rotation+x/y-scale and full-affine alignment do not remove it).
- Learning curve (constant steps, train takes 2/4/6/8/11): PER 0.753 / 0.671 / 0.649 / 0.616 / 0.574, still ~−0.07 per doubling: **more data is the biggest lever**.
- The CTC posteriors hold far more than the greedy output: the true sentence ranks #1 by CTC likelihood among 588 unrelated sentences for all 88 held-out clips,
  but only 17% top-1 against one-word lip-identical alternatives. So the design is *propose candidates with an LLM (+screen context), rescore against the video*.
- LLM stage: few-shot Cerebras gives WER 0.16 on clean phonemes but ~0.94-0.98 on the real CTC output; context in the prompt helps little zero-shot. First
  fine-tune (Qwen3.5-4B, varying context, noise calibrated to the real channel; `training/llm/`, see Freesolo below): big gains on simulated noise (WER 0.83 → 0.64 with context) but only
  small ones on real hypotheses (0.92 none, 0.79 before+after; zero-shot 0.94 / 0.84) = a sim-to-real gap. **Rescoring sampled candidates by the video's CTC likelihood gives a consistent −0.09**
  (0.79 → 0.70 with context). Details, tables and next steps: `docs/llm-stage.md` §7-8.

Full write-ups: `docs/stage1-experiments.md` (CTC model: errors, take differences, normalisation, sweeps, learning curve) and `docs/llm-stage.md` (LLM stage, channel model,
Freesolo run); analysis scripts in `training/analysis/`.

Hour-2 script is ready (takes 14-35, `docs/hour2-script.md`; prompter colours each take and stops at take ends).

Order of work from here: (1) hour 2 recorded in the final setup (prompt on the computer screen, phone only a camera, fixed framing marker, shorter sessions, hold out an early
and a late take); (2) train with `--renorm iso`; (3) LLM proposals + CTC rescoring, evaluated on real held-out hypotheses; (4) desktop client that reads the focused field
(OS accessibility APIs; VLM screenshot only as a fallback) and types; (5) fallback for stage 1: fine-tune a pretrained lipreader (Auto-AVSR / VALLR VideoMAE).

## Commands (run from repo root with `.venv/bin/python`; `data/` and `runs/` are git-ignored)

```
python training/pipeline/script.py                 # regenerate training/pipeline/{script.json,prompter.html} (uses Cerebras, cached) -- hour 1 only, overwrites hour 2
python training/pipeline/script2.py                # hour 2: append takes 14-35 to script.json (error-weighted, typed-text passages; docs/hour2-script.md)
python training/pipeline/slice.py [--takes 1,2]    # Whisper timing -> data/processed/vsr/slices.json  (needs data/raw/take_NN.MOV)
python training/pipeline/roi.py 1 2 3              # take numbers -> data/processed/vsr/roi_take_NN.npy  (~real time per video)
python training/model/train.py --name a1           # CTC training; whole-take val/test; writes runs/<name>/
python training/pod/push.py --repo <hf-user>/<repo> # upload code+data to a private HF dataset for a RunPod pod (needs HF_TOKEN)
# train.py flags worth knowing: --gpu-data (augment on the GPU; required on RunPod, host CPUs vary 2.6x), --renorm iso|aniso (uses data/processed/vsr/take_stats.json),
#   --flip --splice F --speed-dev X --affine DEG --stretch-x/-y --drop --emb-drop --cnn-drop --wd --train-takes 1,2,3; it logs a FINAL line (last-epoch PER on val+test)
# sweep mode on a pod: env RUNS="name|--flags;name2|--flags" PAR=1 NAME=<label> (training/pod/run.sh runs them one after another, uploads results/<NAME>/)
python training/llm/gen_passages.py && python training/llm/noise.py && python training/llm/build_data.py   # LLM-stage data (Cerebras passages, calibrated channel, env dataset)
MODEL_CKPT=runs/a1/best.pt ACCESS_TOKEN=... python -m uvicorn --app-dir backend/src server:app --port 8000   # laptop server: phone page (/), laptop page (/desk), POST /api/transcribe
flash models deploy flash-1789858051-2b825940 --wait   # the LLM adapter must be deployed for the server to use it (billed while up); `flash models undeploy <id>` after. Not deployed = few-shot Cerebras fallback
python backend/src/context.py [shot.png]           # try the screenshot -> context step (no arg = grabs THIS machine's screen and sends it to Cerebras)
python backend/src/llm.py "some sentence" ...      # try the Cerebras phoneme->sentence stage without any video
```

Legacy Stage-0 scripts (`training/{extract,label,ceiling,...}.py`) and `training/exp/*` (experiments by earlier agents,
their notes in `docs/`) are kept for reference; the new pipeline does not depend on them.

## Data conventions (matter for correctness)

- **Labels come from the script text**, not from Whisper: `lexicon.py` maps words → ARPAbet (CMUdict + `EXTRA`), CTC
  vocab = blank + 39 phones + `|` word boundary. Every script word must be in the lexicon (no G2P). Whisper is used only to
  find sentence start/end times; sentences with poor word match or false starts are dropped, not repaired.
- **All takes (hour 1 and hour 2) are HEVC 10-bit HLG (HDR)**, tone-mapped by `roi.py` (`is_hdr()` detects `arib-std-b67`/`smpte2084` via
  ffprobe and runs `zscale`+`tonemap=hable`). iOS 26 removed the manual HDR-off toggle on iPhone 17 Pro, so this can't be avoided on-device;
  the pipeline already handles it and needs no changes. The live browser feed at inference time is still SDR, so expect a train/deploy look
  mismatch regardless.
- Recordings: `data/raw/take_NN.MOV` = take NN of `script.json` (the prompter shows the file name). Same phone, portrait, 30 fps.
  Whole-take train/val/test splits only. The sample clip `data/raw/IMG_1072.MOV` (~3 min, HLG) is legacy/smoke-test data (`take` id 99).
- ROI = MediaPipe landmarks → similarity warp to the Auto-AVSR mean face → 96×96 gray around the mouth; training random-
  crops 88×88. Video frame i is at time i/30 s. Audio: use `-map 0:a:0` (the files have two audio streams).

## Environments and working rules

- Dev machine (this one): Linux, 8 cores, ~7 GB RAM, **no GPU**. Use tiny configs for smoke tests only
  (`--d 128 --layers 2 --width 16`); real training goes on RunPod.
- **RunPod** (MCP tools): state the hourly price before creating anything billable; only stop/delete pods this
  conversation created. The MCP cannot move files or run commands, so a pod pulls code+data from a private Hugging Face
  dataset repo, trains, uploads `runs/<name>` back (`training/pod/run.sh`, needs `HF_TOKEN`).
  Set a `MAX_HOURS` timeout. Prefer a single community/secure 4090- or A40-class GPU.
  Pod gotchas (from the first smoke run): the pod's injected `RUNPOD_API_KEY` gets **403 on self-delete**, so the agent must
  watch for `RESULTS UPLOADED` and `delete-pod` itself. Image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, start it with
  `args: bash -c 'eval "$BOOT"'` and a `BOOT` env that fetches `code.tar.gz` and runs `training/pod/run.sh`. Some community
  hosts have a broken CUDA (`torch.cuda.is_available()` False, silently trains on CPU), so check for `device cuda` in the log.
  Push a new `code.tar.gz` (`training/pod/push.py`) after any code change. The 3-min legacy clip needs
  `--slices slices_legacy.json --val-takes 99 --test-takes 99`.
  More pod lessons: one job per pod (GPU already ~85% busy; running 3 at once on a slow-CPU host made every run stall); `run.sh` now idles after upload because a container that
  exits is restarted and silently re-runs the whole job, so **delete the pod as soon as `RESULTS UPLOADED` appears**; `get-pod` prints the pod env including `HF_TOKEN`, so
  avoid it (use `stream-pod-logs`); a host can be slower than another by 2-3x, check the epoch time of the first run.
- **Freesolo** (`flash` CLI, `FREESOLO_API_KEY`) for the LLM LoRA stage; ~$0.6 per 26k-row 4B run. **Every new experiment gets its own fresh project + environment made with
  `flash env setup --project <new uuid>` in an empty folder, published under a new name** (current: project `lipctx`, env `thundr/lipctx/lipctx-recon-v1` in
  `training/llm/env_lipctx_v1/`). Never reuse the old `viseme` project or `training/exp/llm2/freesolo/*` (env contamination through undocumented org behaviour). The env folder is
  pushed as a whole, so it holds **only** `environment.py` + `dataset/train.jsonl` + configs; eval sets live in `data/interim/llm3/`. Run `flash env test .` with a venv that has both
  `freesolo-flash` and `freesolo` (the uv tool install lacks the SDK), check `flash train ... --cost` first, then `--background`; score with `training/llm/eval.py`.
- **Agents must not drive a browser (no claude-in-chrome) to test anything.** When a device/camera check is needed, stop and
  hand the user a URL plus a checklist of what to test and which numbers to report.
- **Runtime setup: the server runs on the laptop, the phone is only a camera** (iPhone 17 Pro, Safari, camera needs HTTPS: `ngrok http 8000` and open that URL on the phone; open `http://localhost:8000/desk` on the laptop,
  small or beside the app being typed into, because the screenshot is of the whole screen). The screenshot is taken by the server the moment the upload request starts (`backend/src/screen.py`, maim/grim/screencapture, override with
  `SCREENSHOT_CMD`), read by Cerebras (`context.py`, ~1 s, parallel with ROI extraction) and never stored. **It leaves the machine**: `SCREEN_CONTEXT=0` disables it. The phone only gets a status back, the transcript and screen text
  go to `/desk` (`/api/state`). All `/api` routes need the header `X-Access-Token` (`ACCESS_TOKEN`, random and printed at start if unset; both pages ask once). The prompt format is shared with training: `training/llm/prompt.py`.
  Rescoring (`pipeline.rescore`) is the −0.09 WER step of `docs/llm-stage.md` §7. Multi-monitor: the grab is all screens; use `SCREENSHOT_CMD` to pick one. Not built yet: typing into the focused field (plan step 4).
- The `Dockerfile` is a headless variant (CPU VPS on Coolify, no screen so no context); not the intended setup any more. The server reuses `training/pipeline/roi.py` (`extract()`) and `training/model/model.py`; the checkpoint is not in git (mount it at
  `/models/best.pt` or set `MODEL_CKPT`). Env: `CEREBRAS_API_KEY`, `ACCESS_TOKEN` (page asks once). Safari needs HTTPS for the camera
  (localhost is exempt), so test on the phone through a tunnel (`ngrok http 8000`) or the deployed URL.
- Cerebras (`qwen-3.8-27b`, reasoning model): `reasoning_effort: "low"`, budget `max_tokens` for reasoning + answer, read
  `content` not `reasoning`, ≤3 concurrent requests. Only used here to generate script text (zero-shot reconstruction
  from phonemes/visemes does not work, see `docs/stage0-findings.md`).

## Secrets

`.env` at the repo root (git-ignored): `CEREBRAS_API_KEY`, `FREESOLO_API_KEY`, `BASETEN_API_KEY`, and `HF_TOKEN` (needed for
`training/pod/`). Never print them, never put them in a tracked file or in a pod's stdout.

## Repo layout

- `data/raw/` recordings · `data/interim/` scratch (Whisper, script cache) · `data/processed/vsr/` slices + ROI arrays
- `training/pipeline/` lexicon, script/prompter, slicing, ROI extraction · `training/model/` model + trainer
- `training/pod/` RunPod/HF scripts · `training/llm/` LLM stage: `gen_passages.py`, `noise.py` (calibrated CTC channel), `build_data.py`, `eval.py`, `env_lipctx_v1/` (Freesolo env) · `training/exp/`, `training/*.py` earlier experiments (legacy)
- `docs/` findings and experiment reports · `runs/` training outputs · `backend/src/` FastAPI server (`server.py`, `pipeline.py` ROI→model→greedy CTC, `llm.py` Cerebras few-shot) · `webapp/src/` static phone page (no build) · `Dockerfile` (repo root, for Coolify)
