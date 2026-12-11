"""Build the recording script: general English + project-terminology sentences, split into takes.

    python training/pipeline/script.py [--words 6000] [--project 0.35] [--take-size 45] [--seed 0]

Inputs : data/interim/llm2/text_raw.jsonl (general sentence pool), Cerebras (project sentences, cached)
Outputs: training/pipeline/script.json   [{"take": 1, "id": 0, "text": "...", "words": [...]}, ...]
         training/pipeline/prompter.html  (open on the laptop while you record; space/arrow keys advance)

Every word is in CMUdict (or lexicon.EXTRA), so labels are just text -> phones. Sentences are chosen greedily
for phone-bigram coverage, then shuffled and cut into takes of ~take-size sentences (about 4-5 minutes each).
"""
import argparse
import json
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path

from lexicon import normalize, oov, word_phones

ROOT = Path(__file__).resolve().parents[2]
POOL = ROOT / "data/interim/llm2/text_raw.jsonl"
CACHE = ROOT / "data/interim/script/project_raw.json"
OUT = Path(__file__).parent
URL, MODEL = "https://api.cerebras.ai/v1/chat/completions", "qwen-3.8-27b"

PROJECT_TOPICS = [
    "how the whole system works end to end: the phone camera, cropping the mouth, a neural network predicting phonemes, and a language model turning them into a sentence",
    "training the model: recording a long video, slicing it with Whisper, phoneme targets from a dictionary, CTC loss, held out takes, renting a GPU on RunPod, fine tuning with LoRA",
    "the science of lipreading: visemes versus phonemes, ambiguous lip shapes, the tongue and jaw, silent speech, why some sounds look identical",
    "the demo and deployment: an iPhone in Safari, camera permission, a server on Coolify, latency, frames per second, typing on a computer without touching it or making a sound",
    "evaluating the results: phoneme error rate, word error rate, a confusion matrix, held out sentences, a restricted vocabulary, which words are easy to read",
    "opinions, plans and next steps for the project, including what could go wrong, what to record next, and how to make it simpler",
]
TERMS = ("viseme, phoneme, CTC, transformer, landmark, MediaPipe, Cerebras, Coolify, RunPod, LoRA, Whisper, latency, "
         "frame, camera, mouth, lips, jaw, tongue, model, training data, speaker, vocabulary, sentence, error rate")


def key():
    return next(l.split("=", 1)[1].strip() for l in (ROOT / ".env").read_text().splitlines() if l.startswith("CEREBRAS_API_KEY"))


def ask(topic, n=40):
    prompt = (f"Write {n} different sentences that a person might say out loud while explaining a hobby project, about: {topic}.\n"
              f"Feel free to use these terms often: {TERMS}.\n"
              "Rules: each sentence is 8 to 16 words, plain spoken English, first person or neutral. No digits, no symbols, no hyphens, "
              "no parentheses. Write acronyms as separate capital letters (C T C, L L M, G P U). Vary the wording and the opening words.\n"
              "Output only a JSON array of strings.")
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 16000,
                       "reasoning_effort": "low", "temperature": 0.9}).encode()
    req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {key()}", "Content-Type": "application/json",
                                             "User-Agent": "mute-caveman"})
    ch = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]
    txt = ch["message"].get("content") or ""
    m = re.search(r"\[.*\]", txt, re.S)
    if not m:
        raise RuntimeError(f"no answer (finish_reason={ch.get('finish_reason')}, {len(txt)} chars)")
    return json.loads(m.group())


def project_pool():
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        out = []
        for t in PROJECT_TOPICS:
            for _ in range(3):  # 3 draws per topic
                for attempt in range(3):
                    try:
                        out += ask(t); break
                    except Exception as e:  # reasoning can eat the budget; just redraw
                        print("retry:", e)
        CACHE.write_text(json.dumps(out))
    return json.loads(CACHE.read_text())


def clean(text):
    """Display text + word list, or None if it is not readable aloud unambiguously."""
    text = " ".join(text.split())
    if not re.fullmatch(r"[A-Za-z][A-Za-z ,'.?!]*", text):
        return None
    toks = re.findall(r"[A-Za-z']+", text)
    if not 6 <= len(toks) <= 16:
        return None
    # only "I" and single spelled letters may be upper case (no names / acronyms of unknown pronunciation)
    if any(w != w.lower() and w not in ("I", "I'm", "I'll", "I've", "I'd") and len(w) > 1 and i > 0 for i, w in enumerate(toks)):
        return None
    words = normalize(text)
    return (text, tuple(words)) if not oov(words) else None


def phone_bigrams(words):
    seq = [p for w in words for p in word_phones(w)]
    return list(zip(seq, seq[1:]))


def greedy(cands, n_words, seen, seed):
    """Pick sentences maximising newly covered phone bigrams (weight 1/(1+count)) until n_words is reached."""
    rng = random.Random(seed)
    chosen, total = [], 0
    bg = {i: phone_bigrams(w) for i, (_, w) in enumerate(cands)}
    left = set(bg)
    while total < n_words and left:
        sample = rng.sample(sorted(left), min(400, len(left)))
        best = max(sample, key=lambda i: sum(1 / (1 + seen[b]) for b in bg[i]) / len(bg[i]))
        seen.update(bg[best]); chosen.append(cands[best]); total += len(cands[best][1]); left.discard(best)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=6000)
    ap.add_argument("--project", type=float, default=0.35)
    ap.add_argument("--take-size", type=int, default=45)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    proj = {c for t in project_pool() if (c := clean(t))}
    proj = sorted(proj)
    general = {c for l in POOL.open() if (c := clean(json.loads(l)["text"]))}
    general = sorted(c for c in general if 8 <= len(c[1]) <= 14 and c not in set(proj))
    print(f"pools: project {len(proj)}, general {len(general)}")
    seen = Counter()
    chosen = ([("project", *c) for c in greedy(proj, int(a.words * a.project), seen, a.seed)] +
              [("general", *c) for c in greedy(general, int(a.words * (1 - a.project)), seen, a.seed)])
    random.Random(a.seed).shuffle(chosen)

    n_takes = max(1, round(len(chosen) / a.take_size))
    rows = [{"take": i * n_takes // len(chosen) + 1, "id": i, "src": s, "text": t, "words": list(w)} for i, (s, t, w) in enumerate(chosen)]
    (OUT / "script.json").write_text(json.dumps(rows, indent=0))
    ph = Counter(p for r in rows for w in r["words"] for p in word_phones(w))
    nw = sum(len(r["words"]) for r in rows)
    print(f"{len(rows)} sentences, {nw} words, {n_takes} takes; est. {nw / 2.0 / 60:.0f}-{nw / 1.7 / 60:.0f} min of speech")
    print(f"phones seen {len(ph)}/39; rarest: {ph.most_common()[:-6:-1]}; bigrams covered {len(seen)}")
    html(rows)


def html(rows, start=1):
    """Prompter page. Each take gets its own random background colour (equal lightness, so the screen light on the face
    stays the same brightness; only the hue changes), and the last sentence of a take is followed by a STOP screen:
    space cannot run into the next take, Enter (or '.') starts it."""
    data = json.dumps([{"take": r["take"], "text": r["text"]} for r in rows])
    (OUT / "prompter.html").write_text("""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Prompter</title><style>
body{font:22px/1.4 system-ui;background:#111;color:#ddd;margin:0;padding:24px;min-height:100vh;box-sizing:border-box;transition:background .3s}
#w{max-width:900px}.cur{font-size:44px;color:#fff;margin:24px 0}.dim{color:#bbb;opacity:.6}.bar{color:#fff;opacity:.85}small{color:#ccc;opacity:.7}
.stop{font-size:56px;color:#fff;margin:40px 0 8px;font-weight:700}.next{font-size:26px;color:#fff}
</style><div id=w><div class=bar id=bar></div><div id=v></div>
<small>space / right = next &nbsp; left = back &nbsp; ,/. = previous/next take &nbsp; enter = start the next take after STOP &nbsp; read slowly, clearly, pause between sentences; if you flub one, pause and re-read it from its start</small></div>
<script>
const S=%s,LAST=S[S.length-1].take;let take=+(location.hash.slice(1))||%d,i=S.findIndex(s=>s.take==take),end=false;
// one random hue per take, neighbouring takes at least 90 degrees apart; fixed OKLCH lightness/chroma = same brightness
const HUE={};let h=Math.random()*360;for(let t=1;t<=LAST+1;t++){HUE[t]=h;h=(h+90+Math.random()*180)%%360}
const bg=t=>`oklch(0.34 0.09 ${HUE[t].toFixed(0)})`;
function draw(){const T=S.filter(s=>s.take==take),k=i-S.indexOf(T[0]),f=`take_${String(take).padStart(2,'0')}.MOV`;
document.body.style.background=bg(take);
document.getElementById('bar').textContent=`take ${take} / ${LAST}  -  sentence ${k+1} / ${T.length}  (record as ${f})`;
document.getElementById('v').innerHTML=end?`<div class=stop>STOP: end of take ${take}</div><div class=next>stop recording ${f} now.`+
(take<LAST?` Then press Enter for take ${take+1} (new colour).`:' That was the last take.')+`</div><div class=dim style="margin-top:24px">left = back to the last sentence</div>`:
T.slice(Math.max(0,k-1),k+4).map((s,j)=>`<div class="${S.indexOf(s)==i?'cur':'dim'}">${s.text}</div>`).join('');location.hash=take}
function go(d){if(end){if(d<0){end=false;draw()}return}
if(d>0&&(i==S.length-1||S[i+1].take!=take)){end=true;draw();return}
i=Math.min(S.length-1,Math.max(0,i+d));if(S[i].take!=take){i-=d;return}draw()}
function tk(d){end=false;take=Math.min(LAST,Math.max(1,take+d));i=S.findIndex(s=>s.take==take);draw()}
onkeydown=e=>{if(e.key==' '||e.key=='ArrowRight'){go(1);e.preventDefault()}else if(e.key=='ArrowLeft')go(-1);
else if(e.key=='Enter'){if(end)tk(1)}else if(e.key==',')tk(-1);else if(e.key=='.')tk(1)};
draw()</script>""" % (data, start))


if __name__ == "__main__":
    main()
