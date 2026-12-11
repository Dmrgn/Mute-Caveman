"""WER tables for the caveman fine-tuned runs (cm/out_<V>.jsonl): set x boundary-error rate x TER level, bootstrap 95% CI over sentences."""
import json
import numpy as np
from common import *

CM = DATA / "cm"


def ci(w, rng, B=2000):
    w = np.asarray(w); b = [w[rng.integers(0, len(w), len(w))].mean() for _ in range(B)]
    return w.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    rng = np.random.default_rng(0); md = []
    for v, name in (("A", "phonemes (A)"), ("C", "visemes (C)")):
        p = CM / f"out_{v}.jsonl"
        if not p.exists(): continue
        rows = [json.loads(l) for l in p.read_text().splitlines()]
        rows = [r for r in rows if not r["pred"].startswith("<<error")]
        md += [f"\n**{name}, fine-tuned Qwen3.5-4B, caveman targets** (cell: WER [95% CI], exact-match %, n sentences)\n",
               "| set | boundary err | 0% TER | ~25% TER | ~50% TER |", "|---|---|---|---|---|"]
        for st in ("cave300", "clip36", "norm100"):
            for b in (0.0, 0.05, 0.15):
                cells = []
                for lv in (0.0, 0.25, 0.5):
                    rr = [r for r in rows if r["set"] == st and r["level"] == lv and r["bnd"] == b]
                    if not rr: cells.append("-"); continue
                    w = [wer(r["output"], r["pred"]) for r in rr]; m, lo, hi = ci(w, rng)
                    cells.append(f"{m:.2f} [{lo:.2f},{hi:.2f}] {np.mean([x == 0 for x in w]):.0%} n={len(rr)} (TER {np.mean([r['ter'] for r in rr]):.2f})")
                if any(c != "-" for c in cells): md.append(f"| {st} | {b:.0%} | " + " | ".join(cells) + " |")
    print("\n".join(md)); (CM / "wer_table_cm.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
