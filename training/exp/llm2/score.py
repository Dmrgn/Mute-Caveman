"""WER table (variant x noise x set) with bootstrap 95% CIs over sentences, for fine-tuned outputs (out_<V>.jsonl) and zero-shot Cerebras (zs_<V>.jsonl)."""
import json, sys
import numpy as np
from common import *


def load(path):
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def ci(w, rng, B=2000):
    w = np.asarray(w)
    b = [w[rng.integers(0, len(w), len(w))].mean() for _ in range(B)]
    return w.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    rng = np.random.default_rng(0)
    md = ["| variant | model | set | n | 0% TER | ~25% TER | ~50% TER |", "|---|---|---|---|---|---|---|"]
    summary = {}
    for v in "ABCD":
        for kind, pre in (("fine-tuned 4B", "out"), ("zero-shot 27B", "zs")):
            rows = [r for r in load(DATA / f"{pre}_{v}.jsonl") if not r["pred"].startswith("<<error")]
            for st, lab in (("test300", "held-out 300"), ("clip36", "clip 36")):
                cells, n = [], None
                for lv in (0.0, 0.25, 0.5):
                    rr = [r for r in rows if r["set"] == st and r["level"] == lv]
                    if pre == "zs" and st == "test300": rr = [r for r in rr if int(r["id"].split("-")[1]) < 100]
                    if not rr: cells.append("-"); continue
                    n = len(rr)
                    w = [wer(r["output"], r["pred"]) for r in rr]
                    m, lo, hi = ci(w, rng)
                    ex = float(np.mean([x == 0 for x in w]))
                    summary[(v, pre, st, lv)] = (m, lo, hi, ex, n, float(np.mean([r["ter"] for r in rr])))
                    cells.append(f"{m:.2f} [{lo:.2f},{hi:.2f}] ({ex:.0%} exact)")
                if n: md.append(f"| {v} | {kind} | {lab} | {n} | " + " | ".join(cells) + " |")
    print("\n".join(md))
    open(DATA / "wer_table.md", "w").write("\n".join(md))
    return summary


if __name__ == "__main__":
    main()
