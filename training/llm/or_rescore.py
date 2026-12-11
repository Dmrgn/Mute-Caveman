"""Propose-then-rescore with an OpenRouter model as the proposer (same protocol as eval.py --samples + rescore.py for the Freesolo adapter).

    python training/llm/or_rescore.py openai/gpt-5.6-sol [--samples 8] [--temp 0.8] [--clips 40] [--ctx none,leftright] [--bench-tag gpt56]
    then: python training/llm/rescore.py or_<model with / -> _>

Greedy outputs come from the cached openrouter_bench run (--bench-tag); the sampled candidates are cached in data/interim/llm3/or_samples_<name>.jsonl.
Writes out_<name>.jsonl / cand_<name>.jsonl in the format rescore.py reads.
"""
import argparse, json, random, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from openrouter_bench import D, call, load_items  # noqa: E402  (loads .env via eval.py)

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--samples", type=int, default=8); ap.add_argument("--temp", type=float, default=0.8)
ap.add_argument("--clips", type=int, default=40); ap.add_argument("--ctx", default="none,leftright"); ap.add_argument("--bench-tag", default="gpt56")
ap.add_argument("--workers", type=int, default=12)
a = ap.parse_args()
name = "or_" + a.model.replace("/", "_")
items = load_items(a.clips, a.ctx.split(","))
greedy = {(r["id"], r["ctx"]): r["text"] for r in map(json.loads, open(D / f"or_bench_{a.bench_tag}.jsonl")) if r["model"] == a.model and "text" in r}
cache_path = D / f"or_samples_{name}.jsonl"
cache = [json.loads(l) for l in open(cache_path)] if cache_path.exists() else []
have = {(r["id"], r["ctx"], r["k"]) for r in cache if "text" in r}
jobs = [(it, k) for it in items for k in range(a.samples) if (it["id"], it["ctx"], k) not in have]
print(f"{len(items)} prompts, {len(jobs)} sample calls to make", flush=True)
lock = threading.Lock()


def run(j):
    it, k = j
    r = dict(id=it["id"], ctx=it["ctx"], k=k, **call(a.model, it["input"], temperature=a.temp))
    with lock, open(cache_path, "a") as f: f.write(json.dumps(r) + "\n")
    return r


with ThreadPoolExecutor(a.workers) as ex: new = list(ex.map(run, jobs))
cache += new
print(f"errors: {sum('error' in r for r in new)}, cost of this run: ${sum(r.get('cost', 0) for r in new):.3f}")
by = {}
for r in cache:
    if "text" in r and r["text"]: by.setdefault((r["id"], r["ctx"]), {})[r["k"]] = r["text"]
out, cands = [], []
for i, it in enumerate(items):
    g = greedy.get((it["id"], it["ctx"]))
    if g is None: continue
    out.append(dict(id=it["id"], take=it["take"], ctx=it["ctx"], ref=it["ref"], text=it["ref"], pred=g))
    cands.append(dict(idx=i, id=it["id"], ctx=it["ctx"], ref=it["ref"], input=it["input"], cands=[v for _, v in sorted(by.get((it["id"], it["ctx"]), {}).items())]))
(D / f"out_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
(D / f"cand_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in cands))
print(f"wrote out/cand_{name}.jsonl ({len(out)} rows)")
