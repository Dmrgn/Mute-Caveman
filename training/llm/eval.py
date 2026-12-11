"""Score a Freesolo SFT adapter (or the zero-shot Cerebras baseline) on the held-out sets. Run with the venv that has `flash` installed.

    python training/llm/eval.py <run_id> [--samples 8] [--undeploy]      # deploy the adapter, greedy decode both sets, optionally sample candidates
    python training/llm/eval.py baseline                                  # zero-shot Cerebras qwen-3.8-27b on the same inputs

Inputs (never part of the pushed environment): data/interim/llm3/eval_synth.jsonl (simulated noise), eval_real.jsonl (real CTC hypotheses of takes 12/13 x 5 context conditions)
Outputs: data/interim/llm3/out_<name>.jsonl, cand_<name>.jsonl (sampled candidates), and a WER table on stdout.
"""
import json, os, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/interim/llm3"
for l in (ROOT / ".env").read_text().splitlines():
    k, s, v = l.partition("=")
    if s and not k.startswith("#"): os.environ.setdefault(k.strip(), v.strip())
INSTR = ("A lip-reading system watched a silent speaker and produced ARPAbet phonemes; many phonemes are wrong or missing and word boundaries (|) are unreliable. "
         "Work out the sentence the speaker most likely said, using any text on screen as context. Reply with only the sentence in lower case with no punctuation.\n\n")


def words(t): return re.sub(r"[^a-z' ]", " ", t.lower()).split()


def wer(ref, hyp):
    n, m = len(ref), len(hyp); d = list(range(m + 1))
    for i in range(1, n + 1):
        p = d[:]; d[0] = i
        for j in range(1, m + 1): d[j] = min(p[j] + 1, d[j - 1] + 1, p[j - 1] + (ref[i - 1] != hyp[j - 1]))
    return d[m] / max(n, 1)


def cerebras(prompt, temperature=0.0):
    body = json.dumps({"model": "qwen-3.8-27b", "messages": [{"role": "user", "content": INSTR + prompt}], "reasoning_effort": "none", "max_tokens": 80, "temperature": temperature}).encode()
    for a in range(5):
        try:
            req = urllib.request.Request("https://api.cerebras.ai/v1/chat/completions", body, {"Authorization": f"Bearer {os.environ['CEREBRAS_API_KEY']}", "Content-Type": "application/json", "User-Agent": "mute-caveman-llm3"})
            return (json.load(urllib.request.urlopen(req, timeout=60))["choices"][0]["message"].get("content") or "").strip()
        except Exception: time.sleep(2 + 3 * a)
    return ""


def report(rows, title):
    print(f"\n{title}")
    print(f"{'context':12} {'n':>4} {'WER':>7} {'95% CI':>14} {'exact':>7}")
    rng = np.random.default_rng(0)
    for ctx in ["none", "left", "leftright", "irrelevant", "bank"]:
        rr = [r for r in rows if r["ctx"] == ctx]
        if not rr: continue
        w = np.array([wer(words(r["ref"]), words(r["pred"])) for r in rr]); b = [w[rng.integers(0, len(w), len(w))].mean() for _ in range(1000)]
        ex = np.mean([words(r["ref"]) == words(r["pred"]) for r in rr])
        print(f"{ctx:12} {len(rr):4d} {w.mean():7.3f} {np.percentile(b, 2.5):6.3f}-{np.percentile(b, 97.5):5.3f} {ex:7.0%}")


def main():
    which = sys.argv[1]
    synth = [json.loads(l) for l in open(D / "eval_synth.jsonl")]
    for r in synth: r["ref"] = r["output"]; r["ctx"] = r["metadata"]["ctx"]
    real = [json.loads(l) for l in open(D / "eval_real.jsonl")]
    if which == "baseline":
        sy = random.Random(0).sample(synth, 250)
        with ThreadPoolExecutor(3) as ex:
            for r, o in zip(sy, ex.map(lambda r: cerebras(r["input"]), sy)): r["pred"] = o
            for r, o in zip(real, ex.map(lambda r: cerebras(r["input"]), real)): r["pred"] = o
        name = "baseline"
    else:
        from flash.client.http import client_from_config
        c = client_from_config(); run_id = which; name = run_id
        try:
            dep = c.deploy(run_id); print("deploy:", {k: dep.get(k) for k in ("state", "error")}, flush=True)
        except Exception as e:  # an earlier attempt already queued / deployed it: just wait for it
            print("deploy skipped:", str(e)[:120], flush=True)
        t0 = time.time()
        while time.time() - t0 < 1800:
            st = str((c.deployment_for(run_id) or {}).get("state"))
            if st in ("ready", "deployed"): break
            if st in ("failed", "revocation_failed"): sys.exit("deploy failed")
            time.sleep(15)

        def ask(inp, temp=0.0):
            for a in range(5):
                try:
                    return (c.chat(run_id, [{"role": "user", "content": inp}], temperature=temp, max_tokens=64)["choices"][0]["message"].get("content") or "").strip()
                except Exception: time.sleep(3 + 3 * a)
            return ""
        sy = synth
        with ThreadPoolExecutor(6) as ex:
            for r, o in zip(sy, ex.map(lambda r: ask(r["input"]), sy)): r["pred"] = o
            for r, o in zip(real, ex.map(lambda r: ask(r["input"]), real)): r["pred"] = o
            n = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--samples=")), 0)
            if n:
                jobs = [(i, k) for i, r in enumerate(real) if r["ctx"] in ("none", "left", "leftright") for k in range(n)]
                outs = list(ex.map(lambda j: ask(real[j[0]]["input"], 0.8), jobs))
                cand = {}
                for (i, k), o in zip(jobs, outs): cand.setdefault(i, []).append(o)
                (D / f"cand_{name}.jsonl").write_text("".join(json.dumps(dict(idx=i, id=real[i]["id"], ctx=real[i]["ctx"], ref=real[i]["ref"], input=real[i]["input"], cands=v)) + "\n" for i, v in cand.items()))
        if "--undeploy" in sys.argv: print(c.undeploy(run_id))
    (D / f"out_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sy + real))
    report(sy, f"SIMULATED noise, held-out passages ({name})"); report(real, f"REAL CTC hypotheses, takes 12+13, LLM-written contexts ({name})")
    for t in (12, 13): report([r for r in real if r["take"] == t], f"  real, take {t} only")


if __name__ == "__main__":
    main()
