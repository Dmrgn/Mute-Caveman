"""Stage 0 test 3: how much viseme error can the Cerebras reconstruction step tolerate?

For each sentence we build its ground-truth viseme sequence (no pauses, adjacent repeats merged), corrupt it,
ask the LLM to reconstruct the sentence, and score word error rate (WER).

Sentence sets
  clip    the 36 Whisper segments of the sample clip (technical passage), phones from MFA
  daily   30 everyday sentences written for this test, phones from the MFA dictionary
Error conditions
  e=0..0.5  synthetic: each token is substituted with prob e (drawn from the *measured* confusion matrix),
            deleted with prob e/3, and followed by a spurious token with prob e/3
  real      clip only: actual out-of-fold predictions of the ridge model (median-smoothed, sil removed)
Hint: none, or one line about the topic.

    python training/llm_tolerance.py [--limit N] [--workers 6] [--effort none|low] [--max-tokens N]

Results are cached per reasoning effort in data/interim/llm_tolerance_<effort>.jsonl (re-running only fills gaps).
"""
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from label import normalize
from score_probe import edit_distance
from visemes import GROUPS, PHONE_TO_VISEME, SILENCE, VISEMES

ROOT = Path(__file__).resolve().parent.parent
DICT = Path.home() / "Documents/MFA/pretrained_models/dictionary/english_us_arpa.dict"
URL, MODEL = "https://api.cerebras.ai/v1/chat/completions", "qwen-3.8-27b"
arg = lambda k, d, c=str: c(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
LIMIT, WORKERS = arg("--limit", 0, int), arg("--workers", 6, int)
EFFORT, MAXTOK = arg("--effort", "none"), arg("--max-tokens", 0, int)
SHOTS = arg("--shots", 0, int)
CACHE = ROOT / f"data/interim/llm_tolerance_{EFFORT}{f'_shots{SHOTS}' if SHOTS else ''}.jsonl"
LEVELS = [0.0, 0.1, 0.2, 0.3, 0.5]
HINTS = {"clip": "The speaker is reading aloud a technical passage about a lipreading research paper (phonemes, visemes, CTC, "
                 "transformers, MediaPipe landmarks, an LLM that reconstructs sentences).",
         "daily": "The sentence is a short, ordinary everyday English sentence."}

DAILY = """please turn off the lights in the kitchen|what time does the meeting start tomorrow|i would like a cup of coffee with milk|can you help me find my keys|the weather is really nice today|we should leave before it gets dark|my brother lives in a small town near the lake|could you send me the report by friday|i forgot to buy bread at the store|the train to the city leaves at noon|she said she would call me back later|turn left at the next street and then keep going|do you want to watch a movie tonight|i am going to take the dog for a walk|the children are playing in the garden|please close the window because it is cold|how much does this jacket cost|he plays the guitar every evening after dinner|i need to charge my phone before we go|let us meet at the library after class|the soup is too hot to eat right now|remember to lock the door when you leave|they are planning a trip to the mountains next summer|could you please speak a little more slowly|there is a big package waiting for you|my favorite color is green|i think it is going to rain this afternoon|thank you very much for your help|the bakery on the corner sells fresh bread|we watched the sunset from the top of the hill""".split("|")


SHOT_SENTENCES = """he is reading a book in the living room|our teacher gave us a lot of homework today|where did you put the blue umbrella|the bus was late again this morning|i want to learn how to cook dinner|she painted the fence white last weekend|would you like some more tea|the museum opens at nine on saturday|my phone fell on the floor and broke|they walked along the river for an hour|please put the plates on the table|it was a long and quiet night""".split("|")


def collapse(seq):
    return [s for i, s in enumerate(seq) if i == 0 or s != seq[i - 1]]


def load_dict():
    best = {}
    for line in DICT.read_text().splitlines():
        f = line.split("\t")
        if len(f) >= 3 and (f[0] not in best or float(f[1]) > best[f[0]][0]):
            best[f[0]] = (float(f[1]), f[-1].split())
    return {w: p for w, (_, p) in best.items()}


def viseme_seq(phones):
    return collapse([v for v in (PHONE_TO_VISEME.get(p.rstrip("012").upper(), SILENCE) for p in phones) if v != SILENCE])


def build_sets():
    """-> {set: [(id, reference_text, true_viseme_seq, real_model_seq_or_None)]}"""
    phones = json.loads((ROOT / "data/interim/phones.json").read_text())
    oof = np.load(ROOT / "data/processed/oof_ridge.npy")
    clip = []
    for f in sorted((ROOT / "data/interim/mfa_corpus").glob("seg*.lab")):
        name = f.stem
        ph = [p for p in phones if p["seg"] == name]
        if not ph: continue
        seq = viseme_seq([p["phone"] for p in ph])
        i0, i1 = int(ph[0]["start"] * 30), int(ph[-1]["end"] * 30)
        fr = oof[i0:i1]  # mode filter over 5 frames, drop sil, collapse
        sm = np.array([np.bincount(fr[max(0, i - 2):i + 3], minlength=len(VISEMES)).argmax() for i in range(len(fr))])
        real = collapse([VISEMES[k] for k in sm if VISEMES[k] != SILENCE])
        clip.append((name, f.read_text().strip(), seq, real))
    d = load_dict()
    daily = []
    for i, s in enumerate(DAILY):
        w = s.split()
        if all(x in d for x in w):
            daily.append((f"d{i:02d}", s, viseme_seq([p for x in w for p in d[x]]), None))
    return {"clip": clip[:LIMIT] if LIMIT else clip, "daily": daily[:LIMIT] if LIMIT else daily}


def corrupt(seq, e, rng, R, marg):
    names = [v for v in VISEMES if v != SILENCE]
    out = []
    for v in seq:
        r = rng.random()
        if r < e:  # substitute from the measured confusion distribution
            p = R[VISEMES.index(v)].copy(); p[VISEMES.index(v)] = 0; p[VISEMES.index(SILENCE)] = 0
            p = p + 0.02 * (p > -1); p[VISEMES.index(v)] = 0; p[VISEMES.index(SILENCE)] = 0
            out.append(VISEMES[rng.choice(len(VISEMES), p=p / p.sum())])
        elif r < e + e / 3:
            pass  # deletion
        else:
            out.append(v)
        if rng.random() < e / 3:
            out.append(names[rng.choice(len(names), p=marg)])
    return collapse(out)


_SHOT_CACHE = []


def shots_text():
    if not SHOTS: return ""
    if not _SHOT_CACHE:
        d = load_dict()
        for sent in SHOT_SENTENCES[:SHOTS]:
            _SHOT_CACHE.append(f"Viseme sequence: {' '.join(viseme_seq([p for w in sent.split() for p in d[w]]))}\nSentence: {sent}\n")
    return "Worked examples (correct sequences, other sentences):\n\n" + "\n".join(_SHOT_CACHE) + "\nNow the real, noisy one.\n\n"


def prompt(seq, hint):
    legend = "\n".join(f"  {v} = {ps}" for v, ps in GROUPS.items())
    return (f"A lipreading system watched a speaker's lips and classified the mouth shape frame by frame into viseme classes "
            f"(groups of speech sounds that look alike on the lips). Repeated classes were merged and there are no word or pause "
            f"boundaries. The output contains mistakes: some classes are wrong (usually swapped for a look-alike), some are missing, "
            f"and some are spurious.\n\nViseme classes (ARPAbet phonemes in each):\n{legend}\n\n"
            + shots_text()
            + (f"Context: {hint}\n\n" if hint else "")
            + f"Viseme sequence:\n{' '.join(seq)}\n\nReconstruct the English sentence that was most likely spoken. "
              f"Reply with only the sentence, lower case, no explanation.")


def ask(text):
    key = next(l.split("=", 1)[1].strip() for l in (ROOT / ".env").read_text().splitlines() if l.startswith("CEREBRAS_API_KEY"))
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": text}], "reasoning_effort": EFFORT,
                       "max_tokens": MAXTOK or (300 if EFFORT == "none" else 12000)}).encode()
    for attempt in range(6):
        try:
            req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                                     "User-Agent": "mute-caveman-stage0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return (json.load(r)["choices"][0]["message"].get("content") or "").strip()
        except Exception as ex:  # rate limits etc.
            err = str(ex)
            time.sleep(2 + 3 * attempt)
    return f"<<error: {err}>>"


def wer(ref, hyp):
    r, h = ref.split(), normalize(hyp).split()
    return edit_distance(r, h) / max(1, len(r))


def main():
    sets = build_sets()
    R = np.load(ROOT / "data/processed/confusion.npy"); R = R / R.sum(1, keepdims=True)
    C = np.load(ROOT / "data/processed/confusion.npy").sum(1); names_idx = [i for i, v in enumerate(VISEMES) if v != SILENCE]
    marg = C[names_idx] / C[names_idx].sum()
    cache = {}
    if CACHE.exists():
        for l in CACHE.read_text().splitlines():
            r = json.loads(l); cache[(r["set"], r["id"], r["level"], r["hint"])] = r
    jobs = []
    for sname, items in sets.items():
        for (sid, ref, seq, real) in items:
            for hint in (0, 1):
                for lv in LEVELS + (["real"] if real is not None else []):
                    if (sname, sid, str(lv), hint) in cache: continue
                    rng = np.random.default_rng(abs(hash((sid, str(lv)))) % 2**32 if False else int(re.sub(r"\D", "", sid) or 0) * 97 + int(1000 * (lv if lv != "real" else 9)))
                    s = real if lv == "real" else corrupt(seq, lv, rng, R, marg)
                    jobs.append((sname, sid, ref, seq, s, lv, hint))
    print(f"{len(jobs)} LLM calls to make ({len(cache)} cached)", flush=True)

    def run(j):
        sname, sid, ref, seq, s, lv, hint = j
        out = ask(prompt(s, HINTS[sname] if hint else ""))
        rec = {"set": sname, "id": sid, "level": str(lv), "hint": hint, "ref": ref, "seq_len": len(seq), "input": " ".join(s),
               "edit_rate": edit_distance(s, seq) / max(1, len(seq)), "out": out, "wer": wer(ref, out)}
        with open(CACHE, "a") as f: f.write(json.dumps(rec) + "\n")
        return rec
    with ThreadPoolExecutor(WORKERS) as ex:
        for n, rec in enumerate(ex.map(run, jobs)):
            if n % 25 == 0: print(f"  {n}/{len(jobs)}", flush=True)
    rows = [json.loads(l) for l in CACHE.read_text().splitlines()]
    print(f"\n{'set':6s} {'hint':>4s} {'level':>6s} {'n':>3s} {'viseme edit rate':>17s} {'mean WER':>9s} {'WER<=0.25':>10s} {'WER==0':>7s}")
    for sname in sets:
        for hint in (0, 1):
            for lv in [str(x) for x in LEVELS] + ["real"]:
                rr = [r for r in rows if r["set"] == sname and r["hint"] == hint and r["level"] == lv]
                if rr:
                    w = np.array([r["wer"] for r in rr])
                    print(f"{sname:6s} {hint:4d} {lv:>6s} {len(rr):3d} {np.mean([r['edit_rate'] for r in rr]):17.2f} {w.mean():9.2f} "
                          f"{np.mean(w <= 0.25):10.2f} {np.mean(w == 0):7.2f}")
    print("\nexamples (no hint):")
    for sname, lv in (("daily", "0.0"), ("daily", "0.2"), ("clip", "real")):
        for r in [r for r in rows if r["set"] == sname and r["hint"] == 0 and r["level"] == lv][:3]:
            print(f"[{sname} {lv} wer {r['wer']:.2f}]\n  ref: {r['ref']}\n  out: {r['out']}")


if __name__ == "__main__":
    main()
