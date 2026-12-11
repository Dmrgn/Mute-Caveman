"""Phonemes (+ screen context) -> sentence candidates.

OpenRouter: openai/gpt-5.6-sol zero-shot (docs/llm-stage.md §9), the best proposer so far: greedy + N samples, given phonemes + screen context.
Freesolo: the LoRA-tuned Qwen3.5-4B adapter (training/llm/, docs/llm-stage.md). Proposes one greedy and N sampled sentences, given the
phonemes and the on-screen context; the server then rescores them against the video (pipeline.rescore). It must be deployed first:
`flash models deploy <run id>` (billed by Freesolo while deployed; `flash models undeploy <run id>` to stop).
Cerebras: qwen-3.8-27b few-shot prompted, no context. Fallback when the adapter is not deployed. Weak: zero-shot reconstruction scored
WER ~0.64 even with clean phonemes (docs/exp-llm2.md). The few-shot examples are built from the lexicon and corrupted with lip-confusable
swaps, so the model sees the kind of noise the CTC head makes. Also the shared Cerebras chat call (`cerebras_chat`, used by context.py).

    python backend/src/llm.py "please turn off the lights" "we record one long video"    # try the few-shot prompt without video
"""
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training/pipeline"))
sys.path.insert(0, str(ROOT / "training/llm"))
from lexicon import normalize, word_phones  # noqa: E402
from prompt import build_input, or_prompt, parse_sentence  # noqa: E402

URL, MODEL = "https://api.cerebras.ai/v1/chat/completions", "qwen-3.8-27b"
SHOTS = ["please turn off the lights in the kitchen", "the model reads my lips and predicts phonemes",
         "i will record another take after lunch", "what time does the meeting start tomorrow"]
# phones that look the same (or nearly) on the lips: what the vision model tends to confuse
CONFUSABLE = [("P", "B", "M"), ("T", "D", "N"), ("K", "G"), ("F", "V"), ("S", "Z"), ("CH", "JH", "SH"), ("IH", "IY"), ("AA", "AO"), ("UW", "UH")]


def corrupt(words, rng, p=0.2):
    """Swap ~p of the phones for a lip-confusable one and drop ~p/2, so the example phonemes are realistically noisy."""
    out = []
    for w in words:
        ph = []
        for x in w:
            r = rng.random()
            if r < p / 2 and len(w) > 2:
                continue
            group = next((g for g in CONFUSABLE if x in g), None)
            ph.append(rng.choice(group) if group and r < p + p / 2 else x)
        out.append(ph)
    return out


def sentence_words(text):
    return [word_phones(w) for w in normalize(text)]


def fmt(words):
    return " | ".join(" ".join(w) for w in words)


def build_prompt(words):
    rng = random.Random(0)
    shots = "\n\n".join(f"Phonemes: {fmt(corrupt(sentence_words(s), rng))}\nSentence: {s}" for s in SHOTS)
    return ("A lipreading system watched a silent speaker and produced ARPAbet phonemes, with words separated by '|'. "
            "It confuses sounds that look alike on the lips (P/B/M, T/D/N, K/G, F/V, S/Z, CH/JH/SH), and sometimes drops or adds a phone. "
            "Work out the English sentence the speaker most likely said: one English word per '|' group, usually the same number of words. "
            "Reply with only the sentence, lower case, no punctuation, no explanation.\n\n"
            f"{shots}\n\nPhonemes: {fmt(words)}\nSentence:")


def cerebras_chat(key, content, max_tokens, effort="none", model=None, temperature=0):
    """One user message (a string, or a list of text/image_url parts) -> reply text. Raises RuntimeError if the API keeps failing."""
    body = json.dumps({"model": model or MODEL, "messages": [{"role": "user", "content": content}], "reasoning_effort": effort,
                       "max_tokens": max_tokens, "temperature": temperature}).encode()
    err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "mute-caveman"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return (json.load(r)["choices"][0]["message"].get("content") or "").strip()
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}"
            if e.code not in (429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError) as e:
            err = str(e)
        time.sleep(1 + 2 * attempt)
    raise RuntimeError(f"Cerebras request failed ({err})")


class Cerebras:
    def __init__(self, key, model=MODEL, effort="none"):
        self.key, self.model, self.effort = key, model, effort

    def __call__(self, words):
        """List of words (each a list of phones) -> sentence."""
        if not any(words):
            return ""
        text = cerebras_chat(self.key, build_prompt(words), 300, self.effort, self.model)
        return (text.splitlines() or [""])[0].removeprefix("Sentence:").strip()


class OpenRouter:
    """A zero-shot chat model behind OpenRouter: 1 greedy + `samples` sampled sentences per clip (prompt: training/llm/prompt.py `or_prompt`)."""

    def __init__(self, key, model="openai/gpt-5.6-sol", samples=8, temperature=0.8):
        self.key, self.model, self.samples, self.temperature = key, model, samples, temperature

    def _ask(self, prompt, temperature):
        err = None
        for attempt in range(3):
            for reasoning, max_tokens in (({"enabled": False}, 1000), ({"effort": "low"}, 3000)):  # latency matters when typing: reasoning off where the model allows it
                body = json.dumps({"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature,
                                   "max_tokens": max_tokens, "reasoning": reasoning}).encode()
                req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", body,
                                             {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        d = json.load(r)
                    if "error" in d:
                        raise RuntimeError(json.dumps(d["error"])[:120])
                    return parse_sentence(d["choices"][0]["message"].get("content"))
                except urllib.error.HTTPError as e:
                    err = f"HTTP {e.code}"
                    if e.code in (429, 500, 502, 503, 504):
                        break  # transient: retry after a pause
                    if e.code != 400:  # 400 = reasoning setting not accepted: try the next one; 401/402/403/404: no point
                        raise RuntimeError(f"OpenRouter request failed ({err})") from e
                except (urllib.error.URLError, TimeoutError, RuntimeError) as e:
                    err = str(e)[:120]
                    break
            time.sleep(1 + 2 * attempt)
        raise RuntimeError(f"OpenRouter request failed ({err})")

    def __call__(self, words, ctx=None):
        """Phone words + context dict(before, after, words) -> distinct candidate sentences, the greedy one first. Raises RuntimeError if even that fails."""
        ctx = ctx or {}
        prompt = or_prompt(words, ctx.get("before") or None, ctx.get("after") or None)  # no word bank: not what was measured
        with ThreadPoolExecutor(self.samples + 1) as ex:
            futs = [ex.submit(self._ask, prompt, 0.0)] + [ex.submit(self._ask, prompt, self.temperature) for _ in range(self.samples)]
            out = [futs[0].result()]
            for f in futs[1:]:
                try:
                    out.append(f.result())
                except RuntimeError:
                    pass
        cands = list(dict.fromkeys(t for x in out if (t := " ".join(normalize(x)))))
        if not cands:
            raise RuntimeError("OpenRouter returned no sentence")
        return cands


class Freesolo:
    """The fine-tuned adapter behind Freesolo's serving endpoint (same prompt as training, training/llm/prompt.py)."""

    def __init__(self, run_id, samples=8, temperature=0.8):
        from flash.client.http import client_from_config  # pip install freesolo-flash
        self.run_id, self.samples, self.temperature = run_id, samples, temperature
        self.client = client_from_config()

    def deployed(self):
        """True if the adapter is live; a string (the reason) if not."""
        try:
            d = self.client.deployment_for(self.run_id, timeout=15)
        except Exception as e:
            return f"could not query Freesolo ({str(e)[:100]})"
        st = str((d or {}).get("state"))
        return True if st in ("ready", "deployed") else f"adapter {self.run_id} is not deployed (state {st}); run `flash models deploy {self.run_id} --wait`"

    def _ask(self, prompt, temperature):
        try:
            r = self.client.chat(self.run_id, [{"role": "user", "content": prompt}], temperature=temperature, max_tokens=64, timeout=30)
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:
            raise RuntimeError(f"Freesolo request failed ({str(e)[:120]})") from e

    def __call__(self, words, ctx=None):
        """Phone words + context dict(before, after, words) -> distinct candidate sentences, the greedy one first. Raises RuntimeError if even that fails."""
        ctx = ctx or {}
        prompt = build_input(words, ctx.get("before") or None, ctx.get("after") or None, ctx.get("words") or None)
        with ThreadPoolExecutor(self.samples + 1) as ex:
            futs = [ex.submit(self._ask, prompt, 0.0)] + [ex.submit(self._ask, prompt, self.temperature) for _ in range(self.samples)]
            out = [futs[0].result()]  # greedy must work; a failed sample is only a smaller candidate set
            for f in futs[1:]:
                try:
                    out.append(f.result())
                except RuntimeError:
                    pass
        return list(dict.fromkeys(t for x in out if (t := " ".join(normalize(x)))))


def env_key(name):
    """os.environ[name], else the line `name=...` of .env at the repo root."""
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT / ".env"
    if env.exists():
        return next((l.split("=", 1)[1].strip() for l in env.read_text().splitlines() if l.startswith(name + "=")), None)


def api_key():
    return env_key("CEREBRAS_API_KEY")


if __name__ == "__main__":
    llm, rng = Cerebras(api_key()), random.Random(1)
    for s in sys.argv[1:]:
        clean = sentence_words(s)
        for name, w in (("clean", clean), ("noisy", corrupt(clean, rng))):
            print(f"{name:5} {fmt(w)}\n      -> {llm(w)}")
