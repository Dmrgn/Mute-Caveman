"""Zero-shot Cerebras qwen-3.8-27b on the SAME eval inputs (first 100 test300 sentences + 36 clip, 3 noise levels, 4 variants).
Cached in data/interim/llm2/zs_<V>.jsonl. Reasoning effort none (stage0 showed low effort just burns tokens)."""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from common import *

URL, MODEL = "https://api.cerebras.ai/v1/chat/completions", "qwen-3.8-27b"
KEY = next(l.split("=", 1)[1].strip() for l in (ROOT / ".env").read_text().splitlines() if l.startswith("CEREBRAS_API_KEY"))
NTEST = 100


def prompt(r, v):
    unit, bnd = VARIANTS[v]
    legend = ""
    if unit == "vis":
        legend = "Viseme classes (ARPAbet phonemes in each):\n" + "\n".join(f"  {k} = {p}" for k, p in GROUPS.items()) + "\n\n"
    what = "phonemes (ARPAbet, no stress marks)" if unit == "phone" else "visemes (groups of speech sounds that look alike on the lips)"
    b = "Words are separated by '/'." if bnd else "There are no word boundaries."
    return (f"A lipreading system produced this sequence of {what}. Repeated adjacent symbols were merged. {b} The sequence contains "
            f"errors (substituted, missing and spurious symbols).\n\n{legend}Sequence:\n{r['input'].split(chr(10))[1]}\n\n"
            f"Reconstruct the English sentence that was most likely spoken. Reply with only the sentence, lower case, no explanation.")


def ask(text):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": text}], "reasoning_effort": "none", "max_tokens": 300}).encode()
    for a in range(6):
        try:
            req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json", "User-Agent": "mute-caveman-llm2"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return (json.load(r)["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:
            err = str(e); time.sleep(3 + 4 * a)
    return f"<<error {err}>>"


def main():
    for v in "ABCD":
        rows = [json.loads(l) for l in (DATA / f"eval_{v}.jsonl").read_text().splitlines()]
        rows = [r for r in rows if r["set"] == "clip36" or int(r["id"].split("-")[1]) < NTEST]
        path = DATA / f"zs_{v}.jsonl"
        done = {(json.loads(l)["id"], json.loads(l)["level"]) for l in path.read_text().splitlines()} if path.exists() else set()
        rows = [r for r in rows if (r["id"], r["level"]) not in done]
        def one(r):
            o = dict(r, pred=ask(prompt(r, v)))
            with open(path, "a") as f: f.write(json.dumps(o) + "\n")
        with ThreadPoolExecutor(3) as ex: list(ex.map(one, rows))
        print(v, "done", len(rows), flush=True)

main()
