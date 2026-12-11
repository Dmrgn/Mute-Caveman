"""Hour-2 recording script: appends takes 14.. to script.json (hour-1 rows untouched) and rebuilds prompter.html.

    python training/pipeline/script2.py [--words 6000] [--passages 0.6] [--take-size 30] [--seed 1]

Needs data/interim/error_targets.json (training/analysis/17_error_targets.py), data/interim/llm3/passages.jsonl, the llm2 pool.

What changed from hour 1, and why (docs/hour2-script.md has the numbers):
- ~60% of the words are runs of 4-6 consecutive sentences from the typing-genre passages (emails, chats, notes, ...), kept in order.
  That is the text the system will actually type, and every sentence gets real neighbouring sentences, so held-out hour-2 takes
  give real (video hypothesis, on-screen context) pairs for the LLM stage. No project-jargon sentences this time.
- Selection is weighted by the model's held-out errors: each phone counts with weight 1 - accuracy (d, g, ng, t, n, k, z, ih
  high; p, w, f, m low) and word-final consonants count 1.5x (accuracy 0.32 vs 0.52 word-initial). Diminishing returns on
  phone bigrams already chosen keep the coverage broad.
- General sentences come from the Cerebras half of the pool only (the web half is news/academic text).
- Shorter takes (30 sentences, ~3 min) against late-session drift; whole passages never straddle a take border.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from lexicon import PHONES, normalize, word_phones
from script import OUT, POOL, ROOT, clean, html

VOWELS = {p for p in PHONES if p[0] in "AEIOU"}
PASSAGES = ROOT / "data/interim/llm3/passages.jsonl"
EVAL = ROOT / "data/interim/llm3/eval_synth.jsonl"
TARGETS = ROOT / "data/interim/error_targets.json"


def weighted(words, w):
    """(phone bigram, weight) for a word list; the weight is the mean error weight of the two phones."""
    seq = []
    for word in words:
        ph = word_phones(word)
        seq += [(p, w[p] * (1.5 if k == len(ph) - 1 and p not in VOWELS else 1)) for k, p in enumerate(ph)]
    return [((a, b), (wa + wb) / 2) for (a, wa), (b, wb) in zip(seq, seq[1:])]


def greedy(units, n_words, seen, w, seed):
    """units = lists of (text, words). Pick units maximising error-weighted, not-yet-covered bigrams per word."""
    rng = random.Random(seed)
    bg = [[b for _, ws in u for b in weighted(ws, w)] for u in units]
    size = [sum(len(ws) for _, ws in u) for u in units]
    left, chosen, total = set(range(len(units))), [], 0
    while total < n_words and left:
        sample = rng.sample(sorted(left), min(400, len(left)))
        best = max(sample, key=lambda i: sum(x / (1 + seen[b]) for b, x in bg[i]) / size[i])
        seen.update(b for b, _ in bg[best]); chosen.append(units[best]); total += size[best]; left.discard(best)
    return chosen


def passage_runs(used):
    """Longest run of consecutive recordable sentences per passage (4-6 kept)."""
    runs = []
    for l in PASSAGES.open():
        cur, best = [], []
        for s in json.loads(l)["sents"]:
            c = clean(s)
            if c and c[1] not in used:
                cur.append(c)
                best = max(best, cur, key=len)
            else:
                cur = []
        if len(best) >= 4:
            runs.append(best[:6])
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=6000)
    ap.add_argument("--passages", type=float, default=0.6)
    ap.add_argument("--take-size", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    hour1 = [r for r in json.loads((OUT / "script.json").read_text()) if r["take"] <= 13]
    w = json.loads(TARGETS.read_text())["phone_weight"]
    used = {tuple(r["words"]) for r in hour1} | {tuple(normalize(json.loads(l)["output"])) for l in EVAL.open()}

    runs = passage_runs(used)
    in_runs = {c[1] for r in runs for c in r}
    # general sentences: only the Cerebras half of the pool (plain spoken English; the web half is news/academic text with extraction damage)
    pool = [json.loads(l) for l in POOL.open()]
    general = sorted({c for x in pool if x["src"] == "cerebras" and " ," not in x["text"] and (c := clean(x["text"])) and 8 <= len(c[1]) <= 14})
    general = [[c] for c in general if c[1] not in used and c[1] not in in_runs]
    print(f"pools: {len(runs)} passage runs, {len(general)} general sentences")

    seen = Counter()
    units = ([("passage", u) for u in greedy(runs, int(a.words * a.passages), seen, w, a.seed)] +
             [("general", u) for u in greedy(general, int(a.words * (1 - a.passages)), seen, w, a.seed)])
    random.Random(a.seed).shuffle(units)

    # pack whole units into takes of at most take-size sentences
    takes, cur = [], []
    for src, u in units:
        if cur and len(cur) + len(u) > a.take_size:
            takes.append(cur); cur = []
        cur += [(src, t, ws) for t, ws in u]
    takes.append(cur)
    nid = max(r["id"] for r in hour1) + 1
    rows = hour1[:]
    for k, tk in enumerate(takes):
        for src, t, ws in tk:
            rows.append({"take": 14 + k, "id": nid, "src": src, "text": t, "words": list(ws)}); nid += 1
    (OUT / "script.json").write_text(json.dumps(rows, indent=0))
    html(rows, start=14)

    new = rows[len(hour1):]
    nw = sum(len(r["words"]) for r in new)
    print(f"hour 2: {len(new)} sentences, {nw} words, takes 14-{13 + len(takes)} "
          f"({Counter(r['src'] for r in new)}); est. {nw / 2.0 / 60:.0f}-{nw / 1.7 / 60:.0f} min of speech")
    ph = lambda rs: Counter(p for r in rs for x in r["words"] for p in word_phones(x))
    h1, h2 = ph(hour1), ph(new)
    n1, n2 = sum(h1.values()), sum(h2.values())
    print("phone share hour1 -> hour2 (sorted by error weight):")
    print("  " + "  ".join(f"{p} {100 * h1[p] / n1:.1f}->{100 * h2[p] / n2:.1f}" for p in sorted(PHONES, key=lambda p: -w[p])))


if __name__ == "__main__":
    main()
