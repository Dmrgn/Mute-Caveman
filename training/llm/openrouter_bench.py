"""Zero-shot reconstruction benchmark over OpenRouter models, on the REAL held-out CTC hypotheses (takes 12+13) of data/interim/llm3/eval_real.jsonl.

    python training/llm/openrouter_bench.py --models a/b,c/d [--clips 40] [--ctx none,leftright] [--tag smoke]
    python training/llm/openrouter_bench.py --report [--tag smoke]

Same inputs and metric (WER on the last SENTENCE: line) as eval.py, but a chattier person-style prompt, so numbers are comparable in kind, not to the decimal, with docs/llm-stage.md.
Refusals (content_filter) count as WER 1.0 and are reported in the `ref` column.
Reasoning is switched off where the model allows it (latency matters when typing), otherwise the lowest effort is used.
Results are cached per (model, clip, ctx) in data/interim/llm3/or_bench_<tag>.jsonl, so reruns only pay for what is missing. Needs OPENROUTER_API_KEY in .env.
"""
import argparse, json, os, random, sys, threading, time, urllib.error, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from eval import wer, words  # noqa: E402  (eval.py also loads .env into os.environ)
from prompt import OR_INSTR as INSTR, OR_SUFFIX as SUFFIX, parse_sentence as parse  # noqa: E402

D = Path(__file__).resolve().parents[2] / "data/interim/llm3"
lock = threading.Lock()


def call(model, prompt, max_tokens=1000, temperature=0):
    """One chat call. Returns dict(text, cost, out_tokens, secs) or dict(error=...). Tries reasoning off, then lowest effort."""
    last = ""
    for reasoning in ({"enabled": False}, {"effort": "low"}, None):
        body = {"model": model, "messages": [{"role": "user", "content": INSTR + prompt.replace("\n[sentence]", "") + SUFFIX}], "temperature": temperature, "max_tokens": max_tokens if reasoning != {"effort": "low"} else 3000}
        if reasoning: body["reasoning"] = reasoning
        for attempt in range(3):
            t0 = time.time()
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(),
                                         {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"], "Content-Type": "application/json"})
            try:
                r = json.load(urllib.request.urlopen(req, timeout=120))
                if "error" in r: raise RuntimeError(json.dumps(r["error"])[:300])
                u = r.get("usage") or {}
                ch = r["choices"][0]; raw = (ch["message"].get("content") or "").strip(); text = parse(raw)
                if ch.get("finish_reason") == "content_filter": return dict(text="", refused=True, cost=u.get("cost") or 0.0, out_tokens=0, secs=time.time() - t0, reasoning="refused")
                if not text and reasoning != {"effort": "low"} and ch.get("finish_reason") == "length": last = "empty (length)"; break
                return dict(text=text, raw=raw[-300:], cost=u.get("cost") or 0.0, out_tokens=u.get("completion_tokens") or 0, secs=time.time() - t0, reasoning=json.dumps(reasoning))
            except urllib.error.HTTPError as e:
                last = f"{e.code} {e.read().decode()[:300]}"
                if e.code in (429, 500, 502, 503, 504): time.sleep(2 + 4 * attempt); continue
                break  # 400/402/404: try the next reasoning setting
            except Exception as e:
                last = str(e)[:300]; time.sleep(2 + 3 * attempt)
    return dict(error=last)


def load_items(clips, ctxs):
    real = [json.loads(l) for l in open(D / "eval_real.jsonl")]
    ids = sorted({r["id"] for r in real})
    keep = set(random.Random(0).sample(ids, min(clips, len(ids))))
    return [r for r in real if r["id"] in keep and r["ctx"] in ctxs]


def report(path):
    rows = [json.loads(l) for l in open(path)]
    by = defaultdict(list)
    for r in rows: by[r["model"]].append(r)
    out = []
    for m, rr in by.items():
        ok = [r for r in rr if "text" in r]
        if not ok: out.append((9, m, 0, len(rr), {}, 0, 0, 0, 0)); continue
        per = {}
        for c in sorted({r["ctx"] for r in ok}):
            per[c] = np.mean([wer(words(r["ref"]), words(r["text"])) for r in ok if r["ctx"] == c])
        out.append((np.mean(list(per.values())), m, len(ok), len(rr), per, np.mean([r["secs"] for r in ok]), sum(r["cost"] for r in ok) / len(ok) * 1000, np.mean([r["out_tokens"] for r in ok]), sum(bool(r.get("refused")) for r in ok)))
    out.sort(key=lambda x: x[0])
    ctxs = sorted({c for o in out for c in o[4]})
    print(f"{'model':46} {'mean':>5} " + " ".join(f"{c:>9}" for c in ctxs) + f" {'ok/n':>7} {'sec':>5} {'$/1k':>6} {'outtok':>6} {'ref':>3}")
    for mean, m, ok, n, per, secs, cost, tok, ref in out:
        print(f"{m:46} {mean:5.3f} " + " ".join(f"{per.get(c, float('nan')):9.3f}" for c in ctxs) + f" {ok:3d}/{n:<3d} {secs:5.1f} {cost:6.2f} {tok:6.0f} {ref:3d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=""); ap.add_argument("--clips", type=int, default=40)
    ap.add_argument("--ctx", default="none,leftright"); ap.add_argument("--tag", default="smoke"); ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    path = D / f"or_bench_{a.tag}.jsonl"
    if a.report: return report(path)
    items = load_items(a.clips, a.ctx.split(","))
    done = {(r["model"], r["id"], r["ctx"]) for r in map(json.loads, open(path))} if path.exists() else set()
    ok_models = {r["model"] for r in map(json.loads, open(path)) if "text" in r} if path.exists() else set()
    jobs = [(m, it) for m in a.models.split(",") if m for it in items if (m, it["id"], it["ctx"]) not in done]
    random.Random(1).shuffle(jobs)  # spread load across providers instead of hammering one model's rate limit
    print(f"{len(items)} prompts/model, {len(jobs)} calls to make", flush=True)

    def run(j):
        m, it = j
        r = dict(model=m, id=it["id"], ctx=it["ctx"], ref=it["ref"], **call(m, it["input"]))
        with lock, open(path, "a") as f: f.write(json.dumps(r) + "\n")
        return r
    with ThreadPoolExecutor(a.workers) as ex: res = list(ex.map(run, jobs))
    errs = defaultdict(list)
    for r in res:
        if "error" in r: errs[r["model"]].append(r["error"])
    for m, e in errs.items(): print(f"ERRORS {m}: {len(e)} e.g. {e[0][:200]}")
    report(path)


if __name__ == "__main__":
    main()
