"""Collect sentence text for the synthetic phoneme/viseme -> sentence set.

Sources: (1) Cerebras-generated everyday sentences / short messages / voice commands (many topics),
(2) short sentences from the HF dataset agentlans/high-quality-english-sentences (general web/encyclopedic English).
Output: data/interim/llm2/text_raw.jsonl  {"src":..., "text":...}
"""
import json, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/interim/llm2/text_raw.jsonl"
URL, MODEL = "https://api.cerebras.ai/v1/chat/completions", "qwen-3.8-27b"
KEY = next(l.split("=", 1)[1].strip() for l in (ROOT / ".env").read_text().splitlines() if l.startswith("CEREBRAS_API_KEY"))

TOPICS = """cooking and food|shopping and prices|weather and seasons|travel and directions|family and friends|work and meetings|school and homework|health and doctors|sports and games|music and movies|home repairs and chores|pets and animals|cars and traffic|money and banking|computers and phones|technology news|science and nature|history|gardening|holidays and birthdays|restaurants and ordering|hotels and airports|hobbies and crafts|emotions and opinions|politics and society|business and startups|text messages to a friend|voice commands to a smart home|commands to a computer (open, close, search, type, save)|emails and scheduling|asking questions about facts|weekend plans|complaints and apologies|thanking and congratulating|jokes and small talk|books and writing|fitness and exercise|art and museums|the ocean and mountains|kids and parenting|clothes and fashion|programming and software|medicine and biology|space and astronomy|law and government|cities and neighborhoods|farm and rural life|the news headline of the day|storytelling|philosophy and ideas""".split("|")
STYLES = ["short (3-7 words)", "medium (6-12 words)", "medium (8-14 words)"]


def ask(prompt):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}], "reasoning_effort": "none",
                       "max_tokens": 3000, "temperature": 1.0}).encode()
    for a in range(6):
        try:
            req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json", "User-Agent": "mute-caveman-llm2"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["choices"][0]["message"].get("content") or ""
        except Exception as e:
            time.sleep(3 + 4 * a)
    return ""


def job(args):
    topic, style, seed = args
    txt = ask(f"Write 50 diverse, natural, standalone English sentences on the theme: {topic}. Length: {style}. "
              f"Vary the sentence type (statements, questions, requests, commands), vocabulary and subjects; avoid repeating openings. "
              f"Use plain words and no digits or abbreviations. One sentence per line, no numbering, no extra text. (variation seed {seed})")
    return [{"src": "cerebras", "text": l.strip()} for l in txt.splitlines() if l.strip()]


def main():
    rows = []
    jobs = [(t, s, i) for i, t in enumerate(TOPICS) for s in STYLES]
    print(len(jobs), "cerebras jobs", flush=True)
    with ThreadPoolExecutor(3) as ex:
        for n, r in enumerate(ex.map(job, jobs)):
            rows += r
            if n % 20 == 0: print(n, len(rows), flush=True)
    from datasets import load_dataset
    d = load_dataset("agentlans/high-quality-english-sentences", split="train", streaming=True)
    k = 0
    for r in d:
        w = r["text"].split()
        if 4 <= len(w) <= 14: rows.append({"src": "hf", "text": r["text"]}); k += 1
        if k >= 12000: break
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("wrote", len(rows), OUT)


if __name__ == "__main__":
    main()
