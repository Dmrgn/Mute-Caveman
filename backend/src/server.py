"""Laptop server. The phone is only a camera; everything else happens here.

    phone page (/)  --POST raw video-->  /api/transcribe
        the moment the request arrives (recording just ended): screenshot of THIS machine -> Cerebras VLM -> context text   } in parallel
        the video: mouth ROI -> phoneme CTC model -> greedy phonemes + log-posteriors                                       }
        phonemes + context -> LLM proposes candidates (the Freesolo adapter, else Cerebras few-shot; OpenRouter only with PROPOSER=openrouter) -> rescored by the video's CTC likelihood -> sentence
    laptop page (/desk) polls /api/state and shows the sentences, the extracted context and the candidates.
    The phone only gets a status back (no transcript, no screen text).

    .venv/bin/python -m uvicorn --app-dir backend/src server:app --port 8000
    ngrok http 8000        # Safari needs HTTPS for the camera: open the ngrok URL on the phone, http://localhost:8000/desk on the laptop

Env: LIPREADER=autoavsr  use the pretrained Auto-AVSR (backend/src/autoavsr.py) instead of our phoneme model: it reads words directly, so the LLM and
                       CTC rescoring are skipped and its n-best list is what /desk shows (screen context is still captured and shown, but not used yet)
     MODEL_CKPT       phoneme model checkpoint from training/model/train.py (default runs/a1/best.pt)
     CEREBRAS_API_KEY  or a line in .env at the repo root: screen context + fallback LLM (no key: no context)
     PROPOSER=openrouter  use OpenRouter as the first proposer (needs OPENROUTER_API_KEY, or in .env; OPENROUTER_MODEL, default openai/gpt-5.6-sol). It receives the phonemes and the screen text
                       (before/after the cursor), so that text leaves the machine for OpenRouter/OpenAI as well; SCREEN_CONTEXT=0 sends phonemes only.
     FREESOLO_API_KEY  or in .env: the fine-tuned LLM. FREESOLO_RUN is its run id (default: the first adapter, see docs/llm-stage.md),
                       PROPOSALS the number of sampled candidates besides the greedy one (default 8, 0 = greedy only)
     SCREEN_CONTEXT=0  never take screenshots (they are sent to Cerebras); SCREENSHOT_CMD overrides the capture command (see screen.py)
     ACCESS_TOKEN      required on every /api call as header X-Access-Token (the pages ask once). Unset: a random one is printed at start.
     MAX_UPLOAD_MB     default 40
"""
import collections
import hmac
import os
import secrets
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import screen
from context import extract
from lexicon import normalize
from llm import Cerebras, Freesolo, OpenRouter, api_key, env_key
from pipeline import ClipError, Lipreader, ROOT, rescore

AUTOAVSR = os.environ.get("LIPREADER", "").lower() == "autoavsr"

WEBAPP = ROOT / "webapp/src"
CKPT = Path(os.environ.get("MODEL_CKPT", ROOT / "runs/a1/best.pt"))
RUN = os.environ.get("FREESOLO_RUN", "flash-1789858051-2b825940")
TOKEN = os.environ.get("ACCESS_TOKEN") or secrets.token_urlsafe(9)
MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", 40)) * 1024 * 1024
SCREEN_CONTEXT = os.environ.get("SCREEN_CONTEXT", "1") != "0"
lock = threading.Lock()  # one clip at a time: single-user tool
ctx_pool = ThreadPoolExecutor(2)
S = {}
HISTORY = collections.deque(maxlen=30)  # one dict per clip, newest last; the laptop page renders these
version = 0  # bumped on every change so /desk can poll cheaply


def touch(entry=None, **kw):
    global version
    if entry is not None:
        entry.update(kw)
    version += 1


@asynccontextmanager
async def lifespan(_):
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", os.cpu_count() or 1)))
    if AUTOAVSR:
        from autoavsr import AutoAVSR
        S["reader"] = AutoAVSR()
    else:
        S["reader"] = Lipreader(CKPT) if CKPT.exists() else None
    S["cerebras"] = Cerebras(key) if (key := api_key()) else None
    S["openrouter"] = OpenRouter(key, os.environ.get("OPENROUTER_MODEL", "openai/gpt-5.6-sol"), int(os.environ.get("PROPOSALS", 8))) if os.environ.get("PROPOSER", "").lower() == "openrouter" and (key := env_key("OPENROUTER_API_KEY")) else None
    S["freesolo"] = None
    if fkey := env_key("FREESOLO_API_KEY"):
        os.environ["FREESOLO_API_KEY"] = fkey
        try:
            S["freesolo"] = Freesolo(RUN, samples=int(os.environ.get("PROPOSALS", 8)))
        except ImportError:
            print("freesolo: package missing (pip install freesolo-flash)", flush=True)
    dep = S["freesolo"].deployed() if S["freesolo"] else "no FREESOLO_API_KEY"
    print(f"{'lipreader: ' + S['reader'].name + ' (words directly; no phonemes, LLM or rescoring)' if AUTOAVSR else 'phoneme model: ' + (str(CKPT) if S['reader'] else 'MISSING ' + str(CKPT))}\n"
          f"llm: {'unused (auto-avsr)' if AUTOAVSR else 'openrouter ' + S['openrouter'].model + ' (fallbacks: ' + ('freesolo, ' if dep is True else '') + 'cerebras few-shot)' if S['openrouter'] else 'freesolo ' + RUN if dep is True else 'NOT READY (' + dep + '); falling back to ' + ('cerebras few-shot' if S['cerebras'] else 'phonemes only')}\n"
          f"screen context: {'off (SCREEN_CONTEXT=0)' if not SCREEN_CONTEXT else 'on, ' + ('vision model = cerebras' if S['cerebras'] else 'NO CEREBRAS_API_KEY: disabled')}\n"
          f"access token: {TOKEN}{'' if os.environ.get('ACCESS_TOKEN') else '  (random; set ACCESS_TOKEN to keep one)'}", flush=True)
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)


def check(token):
    if not hmac.compare_digest(token.encode(), TOKEN.encode()):
        raise HTTPException(401, "Wrong or missing access token.")


@app.get("/api/health")
def health():
    return dict(model=S["reader"].name if S["reader"] else None, llm=any(S[k] is not None for k in ("openrouter", "freesolo", "cerebras")),
                context=SCREEN_CONTEXT and S["cerebras"] is not None)


@app.get("/api/state")
def state(v: int = -1, x_access_token: str = Header("")):
    check(x_access_token)
    if v == version:
        return dict(v=version)
    return dict(v=version, items=list(HISTORY))


@app.post("/api/transcribe")
async def transcribe(request: Request, x_access_token: str = Header("")):
    """Body: the raw video (mp4/webm). Answers with a status only; the transcript goes to /api/state."""
    check(x_access_token)
    if not S["reader"]:
        raise HTTPException(503, f"No model loaded (expected {CKPT.name} at {CKPT.parent}).")
    entry = dict(id=(HISTORY[-1]["id"] + 1) if HISTORY else 1, at=time.time(), status="uploading")
    HISTORY.append(entry)
    touch()
    ctx = ctx_pool.submit(screen_context)  # the recording has just ended: look at the screen now, while the video is still uploading
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path, size = Path(tmp) / "clip", 0
            with open(path, "wb") as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise HTTPException(413, "That clip is too large.")
                    f.write(chunk)
            if not size:
                raise HTTPException(400, "Empty upload.")
            res = await run_in_threadpool(run, path, ctx, entry)
    except ClipError as e:
        touch(entry, status="error", error=str(e))
        raise HTTPException(422, str(e))
    except HTTPException as e:
        touch(entry, status="error", error=e.detail)
        raise
    except Exception as e:  # dropped connection, ffmpeg crash, ...: the laptop page should not show a clip stuck in "reading"
        touch(entry, status="error", error=f"{type(e).__name__}: {e}"[:200])
        raise
    return dict(id=entry["id"], seconds=res["seconds"], face=res["face"], words=len(res["words"]), sentence=bool(res["sentence"]),
                error=None if res["sentence"] else res.get("llm_error"))


def screen_context():
    """Screenshot + vision model -> dict(before, after, words, ms) or dict(error/skipped). Never raises."""
    if not SCREEN_CONTEXT:
        return dict(skipped="screen context is off")
    if not S["cerebras"]:
        return dict(skipped="no CEREBRAS_API_KEY")
    t = time.time()
    try:
        jpeg, (w, h) = screen.grab()
        return dict(extract(jpeg, S["cerebras"].key), screen=f"{w}x{h}", grab_ms=round((time.time() - t) * 1000))
    except (screen.ScreenError, RuntimeError) as e:
        return dict(error=str(e))


def run(path, ctx_future, entry):
    with lock:
        touch(entry, status="reading")
        res = S["reader"](path)
        if AUTOAVSR:  # words come straight from the video: no phonemes, LLM or CTC rescoring; the n-best list is the candidate list
            res["phonemes"], res["context"], res["llm"] = "", ctx_future.result(), S["reader"].name
            res["candidates"] = [dict(text=s) for s in res.pop("candidates")]
            res["sentence"] = res.pop("text")
            res["ms"].update(llm=0, rescore=0)
            touch(entry, status="done", at_done=time.time(), **res)
            print(f"[{entry['id']}] {res['seconds']}s  {res['sentence'] or '(nothing)'}   ({res['ms']['model']} ms)", flush=True)
            return res
        logp, words = res.pop("logp"), res["words"]
        res["phonemes"] = " | ".join(" ".join(w) for w in words)
        touch(entry, status="writing", phonemes=res["phonemes"])
        ctx = res["context"] = ctx_future.result()
        t, cands = time.time(), []
        proposers = [("openrouter " + S["openrouter"].model, S["openrouter"])] if S["openrouter"] else []
        proposers += [("freesolo", S["freesolo"])] if S["freesolo"] else []
        proposers += [("cerebras few-shot (no context)", lambda w, c: [" ".join(normalize(S["cerebras"](w)))])] if S["cerebras"] else []
        for name, propose in proposers if words else []:  # first one that answers wins; a failure is shown on /desk and the next takes over
            try:
                cands, res["llm"] = propose(words, ctx), name
                res.pop("llm_error", None)
                break
            except RuntimeError as e:
                res["llm_error"] = f"{res.get('llm_error', '')} {e}".strip()
        res["ms"]["llm"], t = round((time.time() - t) * 1000), time.time()
        ranked = rescore(logp, cands) if len(cands) > 1 else []
        res["candidates"] = [dict(text=s, loss=round(loss, 3)) for s, loss in ranked] + [dict(text=s) for s in cands if s not in dict(ranked)]
        res["sentence"] = res["candidates"][0]["text"] if res["candidates"] else ""
        res["ms"]["rescore"] = round((time.time() - t) * 1000)
        touch(entry, status="done", at_done=time.time(), **res)
    print(f"[{entry['id']}] {res['seconds']}s  {res['sentence'] or '(nothing)'}   <- {res['phonemes']}", flush=True)
    return res


@app.get("/desk")
def desk():
    return FileResponse(WEBAPP / "desk.html")


app.mount("/", StaticFiles(directory=WEBAPP, html=True), name="webapp")
