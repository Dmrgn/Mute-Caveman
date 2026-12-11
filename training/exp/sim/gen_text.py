"""Generate the natural 'typing' corpus with Cerebras: short messages, commands, queries, notes.

Output data/interim/sim/corpus.txt (one lowercase sentence per line, letters/apostrophes only), shuffled deterministically.
Categories x sub-topics are crossed so the corpus is not one voice.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from llm import ROOT, ask, pmap

CATS = {
    "text messages to a friend or family member": ["making plans", "running late", "food and dinner", "work and school", "weekend and travel", "checking in", "sports and movies", "help and favors"],
    "quick messages to a coworker or boss": ["meetings and calendar", "deadlines and tasks", "files and documents", "lunch and breaks", "bugs and support", "approvals and questions"],
    "spoken-style commands to a computer or phone assistant": ["open apps and files", "reminders and alarms", "music and video", "calls and contacts", "settings and volume", "notes and lists"],
    "smart home and car commands": ["lights and temperature", "doors and locks", "tv and speakers", "kitchen", "navigation and traffic"],
    "web search queries or questions typed into a search box": ["weather and news", "how to do things", "shopping and prices", "places nearby", "health and cooking", "tech help"],
    "short to-do list or note items people jot down": ["errands", "work", "home", "study", "shopping list"],
    "short chat replies and reactions": ["agreeing and disagreeing", "thanks and apologies", "questions back", "jokes and emotions"],
}


STYLE = sys.argv[sys.argv.index("--style") + 1] if "--style" in sys.argv else "natural"


def prompt(cat, topic, n, seed):
    if STYLE == "caveman":
        return (f"Write {n} different short 'caveman speak' messages of the kind people would type as: {cat} (topic: {topic}). Caveman speak keeps "
                f"ONLY content words: nouns, main verbs, adjectives, adverbs, numbers, yes/no/please/thanks, and the pronouns me/you/we. No articles "
                f"(a, an, the), no auxiliary or linking verbs (is, are, am, be, do, have, will, can, ...), no prepositions or conjunctions. "
                f"Examples: 'me go store', 'you send file boss', 'lights off kitchen', 'dinner tonight yes', 'meeting late sorry'. 1 to 5 words each, "
                f"varied vocabulary (variation seed {seed}). Output one message per line, all lowercase, no punctuation, no numbering, nothing else.")
    return (f"Write {n} different, realistic, short English sentences of the kind people type as: {cat} (topic: {topic}). "
            f"Use ordinary vocabulary, 2 to 10 words each, a mix of statements, questions and imperatives; vary the wording, "
            f"do not repeat sentence openings too often (variation seed {seed}). Output one sentence per line, all lowercase, "
            f"no punctuation, no numbering, no emojis, no digits, nothing else.")


def clean(line):
    s = re.sub(r"[^a-z' ]+", " ", line.lower()).strip()
    s = re.sub(r"\s+", " ", s)
    return s if (1 if STYLE == "caveman" else 2) <= len(s.split()) <= 12 else None


def main():
    jobs = [(c, t, seed) for c, ts in CATS.items() for t in ts for seed in (1, 2, 3)]
    outs = pmap(lambda j: ask(prompt(j[0], j[1], 50, j[2]), cache=f"corpus_llm_{STYLE}.jsonl" if STYLE != "natural" else "corpus_llm.jsonl", max_tokens=8000), jobs)
    seen, sents = set(), []
    for o in outs:
        for l in o.splitlines():
            s = clean(l)
            if s and s not in seen:
                seen.add(s); sents.append(s)
    import random
    random.Random(0).shuffle(sents)
    (ROOT / f"data/interim/sim/corpus{'_' + STYLE if STYLE != 'natural' else ''}.txt").write_text("\n".join(sents) + "\n")
    print(len(jobs), "calls,", len(sents), "unique sentences;", len({w for s in sents for w in s.split()}), "distinct words")
    print("\n".join(sents[:12]))


if __name__ == "__main__":
    main()
