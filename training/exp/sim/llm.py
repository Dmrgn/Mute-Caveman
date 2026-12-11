"""Tiny Cerebras client (qwen-3.8-27b, reasoning_effort low) with a jsonl cache and <=3 concurrent requests."""
import hashlib
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
URL, MODEL = "https://api.cerebras.ai/v1/chat/completions", "qwen-3.8-27b"
CACHE_DIR = ROOT / "data/interim/sim"
_lock = threading.Lock()
_sem = threading.Semaphore(3)


def _key():
    return next(l.split("=", 1)[1].strip() for l in (ROOT / ".env").read_text().splitlines() if l.startswith("CEREBRAS_API_KEY"))


def ask(prompt, effort="low", max_tokens=12000, cache="llm_cache.jsonl", tag=""):
    h = hashlib.sha1(f"{tag}|{effort}|{max_tokens}|{prompt}".encode()).hexdigest()
    path = CACHE_DIR / cache
    with _lock:
        if path.exists():
            for l in path.read_text().splitlines():
                r = json.loads(l)
                if r["h"] == h:
                    return r["out"]
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}], "reasoning_effort": effort,
                       "max_tokens": max_tokens}).encode()
    err, out = "", None
    for attempt in range(7):
        with _sem:
            try:
                req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {_key()}", "Content-Type": "application/json",
                                                         "User-Agent": "mute-caveman-sim"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    out = (json.load(r)["choices"][0]["message"].get("content") or "").strip()
                break
            except Exception as ex:
                err = str(ex)
        time.sleep(3 + 4 * attempt)
    if out is None:
        return f"<<error: {err}>>"
    with _lock, open(path, "a") as f:
        f.write(json.dumps({"h": h, "out": out}) + "\n")
    return out


def pmap(fn, items, workers=3):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))
