"""Generate coherent multi-sentence passages (the 'screen text' the speaker is typing into) with Cerebras.

    python training/llm/gen_passages.py            # -> data/interim/llm3/passages.jsonl  {"genre","sents":[...]}

Each passage is 6-9 plain sentences; build_data.py cuts a target sentence out of it and uses the neighbours as context.
"""
import json, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/interim/llm3/passages.jsonl"
URL, MODEL = "https://api.cerebras.ai/v1/chat/completions", "qwen-3.8-27b"
KEY = next(l.split("=", 1)[1].strip() for l in (ROOT / ".env").read_text().splitlines() if l.startswith("CEREBRAS_API_KEY"))
GENRES = ["a work email someone is writing to a colleague", "a friendly chat message thread written as one paragraph", "meeting notes written as sentences",
          "a paragraph from a blog post or essay", "a customer support message or reply", "a product or restaurant review",
          "a short news story", "project status update for a software team", "a code review comment or bug report written in plain words",
          "a paragraph of a school or work report", "a personal journal entry", "instructions or a recipe written as sentences",
          "a message to a landlord, doctor, teacher or neighbor", "a short story paragraph", "a study note or lecture summary",
          "a letter or email to a friend about plans"]
TOPICS = open(ROOT / "training/exp/llm2/gen_text.py").read().split('TOPICS = """')[1].split('"""')[0].split("|")


def ask(prompt):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}], "reasoning_effort": "none",
                       "max_tokens": 4000, "temperature": 1.0}).encode()
    for a in range(6):
        try:
            req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json", "User-Agent": "mute-caveman-llm3"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["choices"][0]["message"].get("content") or ""
        except Exception:
            time.sleep(3 + 4 * a)
    return ""


def job(a):
    genre, topic, seed = a
    txt = ask(f"Write 8 different texts, each one is {genre}. Loosely related to the theme: {topic} (vary the details, names and tone a lot). "
              f"Each text has 6 to 9 sentences of 5 to 16 words, forming one coherent paragraph where later sentences refer back to earlier ones "
              f"(same people, things and terms recur). Use plain everyday English, common first names only, no digits, no abbreviations, no lists, no markdown, no quotation marks. "
              f"Separate the texts with a line containing only ====. Output nothing else. (variation seed {seed})")
    out = []
    for p in txt.split("===="):
        sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", " ".join(p.split())) if s.strip()]
        sents = [s for s in sents if 3 <= len(s.split()) <= 24]
        if len(sents) >= 5:
            out.append({"genre": genre, "sents": sents})
    return out


def main():
    rng = random.Random(0)
    jobs = [(g, rng.choice(TOPICS), i) for g in GENRES for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 28)]
    print(len(jobs), "calls", flush=True)
    n = 0
    with ThreadPoolExecutor(3) as ex, open(OUT, "w") as f:
        for i, rows in enumerate(ex.map(job, jobs)):
            for r in rows: f.write(json.dumps(r) + "\n"); n += 1
            if i % 25 == 0: print(i, n, flush=True); f.flush()
    print("passages", n)


if __name__ == "__main__":
    main()
