"""Build the context-conditioned reconstruction data.

    python training/llm/build_data.py [--n 26000]

Writes
  training/llm/env_lipctx_v1/dataset/train.jsonl        training rows (ONLY file that goes into the pushed environment)
  data/interim/llm3/eval_synth.jsonl                     held-out passages, simulated noise           (never pushed)
  data/interim/llm3/eval_real.jsonl                      the 88 real held-out clips: real CTC hypotheses x 5 context conditions (never pushed)

Row = {"input", "output", "metadata"}; input is the exact prompt the model sees (see build_input), output the normalised sentence.
Context types: none / left (1-3 sentences before the cursor) / left+right / irrelevant (another document) / bank (words visible on screen).
"""
import argparse, collections, json, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training/pipeline")); sys.path.insert(0, str(ROOT / "training/llm"))
from lexicon import normalize, word_phones  # noqa: E402
from noise import Channel, stats, load_real, words_of  # noqa: E402
from prompt import build_input, fmt_phones  # noqa: E402

D = ROOT / "data/interim/llm3"
ENV = ROOT / "training/llm/env_lipctx_v1"
STOP = set("a an the of to in is it and i you he she we they for on at be am are was were my your our his her its this that with as by from or but not so if do does did have has had will would can could should there here what who how when where why which then than too very just about into out up down over".split())


def phonemize(text):
    w = normalize(text)
    if not (3 <= len(w) <= 22): return None
    ph = [word_phones(x) for x in w]
    return None if any(p is None for p in ph) else ph


def sev_sample(rng):
    return rng.uniform(0.75, 1.1) if rng.random() < 0.8 else rng.uniform(0.3, 0.75)  # 80% matched to the measured channel, 20% easier (future, better CTC models)


def bank_words(sents, rng, exclude=()):
    ws = list(dict.fromkeys(w for s in sents for w in normalize(s) if w not in STOP and len(w) > 2 and w not in exclude))
    rng.shuffle(ws); return ws[:rng.randint(10, 24)]


def make_row(target, ph, ch, rng, ctx, passage=None, idx=None, others=None, src="passage"):
    left = right = bank = None
    if ctx in ("left", "leftright") and passage is not None and idx >= 1:
        k = rng.choices([1, 2, 3], [0.35, 0.4, 0.25])[0]; left = " ".join(passage[max(0, idx - k):idx])
    if ctx == "leftright" and passage is not None and idx <= len(passage) - 2:
        right = " ".join(passage[idx + 1: idx + 1 + rng.choice([1, 1, 2])])
    if ctx == "irrelevant" and others is not None:
        o = rng.choice(others); j = rng.randrange(len(o)); k = rng.choices([1, 2, 3], [0.35, 0.4, 0.25])[0]; left = " ".join(o[max(0, j - k + 1): j + 1])
    if ctx == "bank" and passage is not None:
        bank = bank_words([s for i, s in enumerate(passage) if i != idx], rng)
    if not (left or right or bank): ctx = "none"
    sev = sev_sample(rng)
    for _ in range(5):
        hyp = ch.sample(ph, rng, sev)
        if hyp: break
    else: return None
    return dict(input=build_input(hyp, left, right, bank), output=" ".join(normalize(target)), metadata=dict(ctx=ctx, sev=round(sev, 2), src=src))


def ask(prompt, key):
    body = json.dumps({"model": "qwen-3.8-27b", "messages": [{"role": "user", "content": prompt}], "reasoning_effort": "none", "max_tokens": 400, "temperature": 0.8}).encode()
    for a in range(5):
        try:
            req = urllib.request.Request("https://api.cerebras.ai/v1/chat/completions", body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "mute-caveman-llm3"})
            return json.load(urllib.request.urlopen(req, timeout=60))["choices"][0]["message"].get("content") or ""
        except Exception: time.sleep(2 + 3 * a)
    return ""


def eval_contexts(sents, key, rng):
    """For each real held-out sentence, have the LLM write 2 sentences that could precede it and 1 that could follow in a natural text."""
    genres = ["an email to a colleague", "a chat message thread", "meeting notes", "a blog post", "a support message", "a project update", "a journal entry", "a letter to a friend"]
    def one(s):
        g = rng.choice(genres)
        out = ask(f'This sentence is part of {g}: "{s}"\nWrite two plain sentences that could come right before it and one sentence that could come right after it in the same text, '
                  'keeping the same subject, people and terms. Output exactly three lines: the first sentence before, the second sentence before, the sentence after. No numbering, no quotes.', key)
        ls = [l.strip() for l in out.splitlines() if l.strip()]
        return ls[:3] if len(ls) >= 3 else None
    def one_retry(s):
        for _ in range(4):
            r = one(s)
            if r: return r
        return None
    with ThreadPoolExecutor(3) as ex: return list(ex.map(one_retry, sents))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=26000); a = ap.parse_args()
    rng = random.Random(0)
    ch = Channel(json.load(open(D / "channel.json")))
    held = {" ".join(normalize(r["text"])) for r in json.load(open(ROOT / "data/processed/vsr/slices.json")) if r["take"] in (12, 13)}
    passages = [json.loads(l) for l in open(D / "passages.jsonl")]
    rng.shuffle(passages); nval = max(60, len(passages) // 25)
    val_p, train_p = passages[:nval], passages[nval:]
    pool = [s for s in json.load(open(ROOT / "data/interim/llm2/sentences.json"))["train"] if " ".join(normalize(s)) not in held]
    print(f"passages: {len(train_p)} train / {len(val_p)} val; single-sentence pool {len(pool)}; held-out sentences excluded: {len(held)}")

    def build(pass_list, n, seed, pool_sents):
        r = random.Random(seed); rows = []; others = [p["sents"] for p in pass_list]
        types = ["none", "left", "leftright", "irrelevant", "bank"]; probs = [0.22, 0.38, 0.15, 0.10, 0.15]
        tries = 0
        while len(rows) < n and tries < n * 10:
            tries += 1; ctx = r.choices(types, probs)[0]
            if ctx == "none" and pool_sents and r.random() < 0.5:
                t = r.choice(pool_sents); ph = phonemize(t)
                row = make_row(t, ph, ch, r, "none", src="pool") if ph else None
            else:
                p = r.choice(pass_list)["sents"]; i = r.randrange(len(p)); ph = phonemize(p[i])
                row = make_row(p[i], ph, ch, r, ctx, passage=p, idx=i, others=others) if ph else None
            if row and " ".join(normalize(row["output"])) not in held: rows.append(row)
        return rows

    train = build(train_p, a.n, 1, pool)
    (ENV / "dataset").mkdir(parents=True, exist_ok=True)
    (ENV / "dataset/train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
    synth = build(val_p, 800, 2, [])
    (D / "eval_synth.jsonl").write_text("".join(json.dumps(r) + "\n" for r in synth))
    c = collections.Counter(r["metadata"]["ctx"] for r in train); print("train rows", len(train), dict(c))
    L = [len(r["input"]) + len(r["output"]) for r in train]; print("chars per row: mean %.0f p99 %.0f max %d" % (sum(L) / len(L), sorted(L)[int(.99 * len(L))], max(L)))

    # real held-out clips (takes 12, 13): REAL CTC hypotheses from the base_s0 model, five context conditions with LLM-written contexts
    key = next(l.split("=", 1)[1].strip() for l in (ROOT / ".env").read_text().splitlines() if l.startswith("CEREBRAS_API_KEY"))
    real = [json.loads(l) for kind in ("val", "test") for l in open(D / f"real_hyps/base_s0_{kind}.jsonl")]
    ctxs = eval_contexts([r["text"] for r in real], key, rng)
    rows = []
    for i, (r, c3) in enumerate(zip(real, ctxs)):
        hw = words_of(r["hyp"]); ref = " ".join(normalize(r["text"]))
        if c3 is None: continue
        j = (i + 37) % len(real)  # an unrelated document's context for the 'irrelevant' condition
        other = ctxs[j] or c3
        conds = dict(none=build_input(hw), left=build_input(hw, left=" ".join(c3[:2])), leftright=build_input(hw, left=" ".join(c3[:2]), right=c3[2]),
                     irrelevant=build_input(hw, left=" ".join(other[:2])), bank=build_input(hw, bank=bank_words(c3, rng)))
        for k, inp in conds.items(): rows.append(dict(id=i, take=r["take"], ctx=k, input=inp, ref=ref, text=r["text"]))
    (D / "eval_real.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows)); print("real eval rows", len(rows))
    print("example train row:\n" + json.dumps(train[0], indent=1)[:900]); print("example real eval (leftright):\n" + [r for r in rows if r["ctx"] == "leftright"][0]["input"])


if __name__ == "__main__":
    main()
