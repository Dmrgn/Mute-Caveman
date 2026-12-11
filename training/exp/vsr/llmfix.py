"""Feed Auto-AVSR's noisy transcript through Cerebras qwen-3.8-27b ("fix this noisy lipread transcript").

Usage: python llmfix.py RUN_NAME [--context]   (reads runs/RUN_NAME.jsonl, writes runs/RUN_NAME.llm.jsonl)
--context passes the neighbouring segment hypotheses as extra context (still noisy VSR output only).
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from common import ROOT, VSR, cer_counts, wer_counts

URL, MODEL = "https://api.cerebras.ai/v1/chat/completions", "qwen-3.8-27b"
KEY = next(l.split("=", 1)[1].strip() for l in (ROOT / ".env").read_text().splitlines() if l.startswith("CEREBRAS_API_KEY"))

PROMPT = ("The following is a noisy transcript produced by an automatic lip-reading system (video only, no audio). "
          "It contains wrong, missing and hallucinated words. Fix it to the most plausible sentence that was actually "
          "spoken, keeping it close to the given words. The speaker is discussing a speech-recognition research paper "
          "(topics may include phonemes, visemes, CTC, LLMs, transformers, landmarks, streaming). "
          "Reply with only the corrected sentence, lower case, no punctuation.\n\n{ctx}Transcript: {hyp}")


def ask(text):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": text}], "reasoning_effort": "low",
                       "max_tokens": 6000}).encode()
    err = ""
    for attempt in range(6):
        try:
            req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
                                                     "User-Agent": "mute-caveman-vsr"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return (json.load(r)["choices"][0]["message"].get("content") or "").strip()
        except Exception as ex:
            err = str(ex)
            time.sleep(2 + 3 * attempt)
    return f"<<error: {err}>>"


def main():
    name = sys.argv[1]
    ctx = "--context" in sys.argv
    rows = [json.loads(l) for l in open(VSR / f"runs/{name}.jsonl")]

    def fix(i):
        c = ""
        if ctx:
            prev = rows[i - 1]["hyp"] if i > 0 else "(start)"
            nxt = rows[i + 1]["hyp"] if i + 1 < len(rows) else "(end)"
            c = f"Previous segment (also noisy): {prev}\nNext segment (also noisy): {nxt}\n"
        return ask(PROMPT.format(ctx=c, hyp=rows[i]["hyp"].lower()))

    with ThreadPoolExecutor(3) as ex:
        fixed = list(ex.map(fix, range(len(rows))))
    ew0 = ew1 = nw = ec0 = ec1 = nc = 0
    out = []
    for r, f in zip(rows, fixed):
        e0, n = wer_counts(r["ref"], r["hyp"]); e1, _ = wer_counts(r["ref"], f)
        c0, cn = cer_counts(r["ref"], r["hyp"]); c1, _ = cer_counts(r["ref"], f)
        ew0 += e0; ew1 += e1; nw += n; ec0 += c0; ec1 += c1; nc += cn
        out.append(dict(r, fixed=f, fix_wer_err=e1))
    with open(VSR / f"runs/{name}{'.ctx' if ctx else ''}.llm.jsonl", "w") as fo:
        for o in out:
            fo.write(json.dumps(o) + "\n")
    print(f"RESULT {name} ctx={ctx}: WER raw {ew0 / nw:.3f} -> LLM {ew1 / nw:.3f} | CER raw {ec0 / nc:.3f} -> LLM {ec1 / nc:.3f}")
    errs = sum(o["fixed"].startswith("<<error") for o in out)
    print("errors:", errs)


if __name__ == "__main__":
    main()
