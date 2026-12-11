"""Rescore sampled LLM candidates with the video's CTC likelihood (stage 2 of propose-then-rescore).

    python training/llm/rescore.py <run_id>      # reads data/interim/llm3/{out,cand}_<run_id>.jsonl written by eval.py --samples=N

Per context condition: WER of the greedy output, of the best candidate by CTC score, of the best candidate by CTC + sample-frequency prior,
the oracle (best candidate in the set) and how often the exact truth is among the candidates. Uses runs/a1/best.pt for the posteriors.
"""
import collections, json, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training/model")); sys.path.insert(0, str(ROOT / "training/pipeline"))
import train as T  # noqa: E402
from model import LipCTC  # noqa: E402
from lexicon import VOCAB, normalize, sentence_tokens  # noqa: E402

D = ROOT / "data/interim/llm3"
run = sys.argv[1]
torch.set_num_threads(6)
out = [json.loads(l) for l in open(D / f"out_{run}.jsonl")]
greedy = {(r["id"], r["ctx"]): r["pred"] for r in out if "take" in r and "text" in r and r.get("ref")}
cands = [json.loads(l) for l in open(D / f"cand_{run}.jsonl")]
real = [json.loads(l) for kind in ("val", "test") for l in open(D / f"real_hyps/base_s0_{kind}.jsonl")]  # eval_real 'id' indexes this list
clips = {(c["take"], c["id"]): c for c in T.load_clips(ROOT / "data/processed/vsr", "slices.json") if c["take"] in (12, 13)}
m = LipCTC(len(VOCAB), 256, 6, 4, 1024, 0.1, 32); m.load_state_dict(torch.load(ROOT / "runs/a1/best.pt", map_location="cpu")); m.eval()
lp = {}
with torch.no_grad():
    for k, c in clips.items():
        x = torch.from_numpy(c["x"][:, 4:92, 4:92].astype(np.float32)) / 255 - 0.5
        lp[k] = F.log_softmax(m(x[None], torch.tensor([len(x)])).float(), -1)[0]


def words(t): return [w for w in normalize(t)]


def wer(ref, hyp):
    n, mm = len(ref), len(hyp); d = list(range(mm + 1))
    for i in range(1, n + 1):
        p = d[:]; d[0] = i
        for j in range(1, mm + 1): d[j] = min(p[j] + 1, d[j - 1] + 1, p[j - 1] + (ref[i - 1] != hyp[j - 1]))
    return d[mm] / max(n, 1)


def score(l, tok): return F.ctc_loss(l[:, None], torch.tensor(tok)[None], torch.tensor([len(l)]), torch.tensor([len(tok)]), reduction="sum", zero_infinity=True).item() / len(tok)


res = collections.defaultdict(lambda: collections.defaultdict(list))
for c in cands:
    r = real[c["id"]]; key = (r["take"], r["id"]); ctx = c["ctx"]; ref = words(c["ref"])
    g = greedy.get((c["id"], ctx), "")
    cs = collections.Counter(" ".join(words(x)) for x in c["cands"] + [g] if words(x))
    sc = {}
    for s in cs:
        t = sentence_tokens(s.split())
        if t: sc[s] = score(lp[key], t)
    if not sc: continue
    best = min(sc, key=sc.get); best2 = min(sc, key=lambda s: sc[s] - 0.3 * np.log(cs[s]))
    res[ctx]["greedy"].append(wer(ref, words(g))); res[ctx]["CTC rescored"].append(wer(ref, best.split()))
    res[ctx]["CTC + frequency prior"].append(wer(ref, best2.split())); res[ctx]["oracle"].append(min(wer(ref, s.split()) for s in cs))
    res[ctx]["truth in candidates"].append(float(any(s.split() == ref for s in cs))); res[ctx]["distinct candidates"].append(len(cs))
print(f"{'context':11} {'n':>3} {'greedy':>7} {'CTC-rescored':>13} {'CTC+freq':>9} {'oracle':>7} {'truth in set':>13} {'distinct':>9}")
for ctx in ("none", "left", "leftright"):
    v = res[ctx]
    print(f"{ctx:11} {len(v['greedy']):3d} {np.mean(v['greedy']):7.3f} {np.mean(v['CTC rescored']):13.3f} {np.mean(v['CTC + frequency prior']):9.3f} {np.mean(v['oracle']):7.3f} {np.mean(v['truth in candidates']):13.0%} {np.mean(v['distinct candidates']):9.1f}")
