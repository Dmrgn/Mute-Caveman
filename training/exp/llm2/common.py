"""Shared helpers: pronunciation lookup, input variants, noise model, WER."""
import json, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))
from visemes import GROUPS, PHONE_TO_VISEME, SILENCE, VISEMES  # noqa: E402

DICT = Path.home() / "Documents/MFA/pretrained_models/dictionary/english_us_arpa.dict"
DATA = ROOT / "data/interim/llm2"
NAMES = [v for v in VISEMES if v != SILENCE]  # 13 visemes without sil
PHONES = sorted(PHONE_TO_VISEME)               # 39 ARPAbet phones
GROUP_OF = {p: v for p, v in PHONE_TO_VISEME.items()}

VARIANTS = {  # name -> (unit, boundaries)
    "A": ("phone", True), "B": ("phone", False), "C": ("vis", True), "D": ("vis", False),
}
SEP = "/"  # word-boundary token


def load_dict():
    best = {}
    for line in DICT.read_text().splitlines():
        f = line.split("\t")
        if len(f) >= 3 and (f[0] not in best or float(f[1]) > best[f[0]][0]):
            best[f[0]] = (float(f[1]), [p.rstrip("012") for p in f[-1].split()])
    return {w: p for w, (_, p) in best.items()}


def norm_text(t):
    t = t.lower().replace("\u2019", "'").replace("-", " ")
    return " ".join(re.sub(r"[^a-z' ]", " ", t).split())


def collapse(seq):
    return [s for i, s in enumerate(seq) if i == 0 or s != seq[i - 1]]


def word_units(words, d, unit):
    """list of per-word token lists (phones or visemes, sil dropped)."""
    out = []
    for w in words:
        ph = d[w]
        out.append(ph if unit == "phone" else [PHONE_TO_VISEME[p] for p in ph])
    return out


def render(word_toks, boundaries):
    """per-word token lists -> token list. With boundaries: SEP between words; repeats collapse only inside a word.
    Without: repeats collapse across the whole stream (what CTC greedy decoding would give)."""
    if boundaries:
        toks = []
        for i, w in enumerate(word_toks):
            if i: toks.append(SEP)
            toks += collapse(w)
        return toks
    return collapse([t for w in word_toks for t in w])


# ---- noise ----
_R = np.load(ROOT / "data/processed/confusion.npy").astype(float)
_R = _R / _R.sum(1, keepdims=True)
_C = np.load(ROOT / "data/processed/confusion.npy").sum(1)
_MARG = _C[:13] / _C[:13].sum()
_SIL = VISEMES.index(SILENCE)
_MEMBERS = {v: ps.split() for v, ps in GROUPS.items()}


def _sub_vis(v, rng):
    i = VISEMES.index(v)
    p = _R[i].copy(); p[i] = 0; p[_SIL] = 0; p = p + 0.02 * (np.arange(14) != i) * (np.arange(14) != _SIL)
    p[i] = 0; p[_SIL] = 0
    return VISEMES[rng.choice(14, p=p / p.sum())]


def _sub_phone(ph, rng):
    """Half the time a look-alike inside the same viseme class (invisible to the camera), otherwise lift the measured
    viseme confusion: sample a wrong viseme, then a random phone of that class."""
    same = [q for q in _MEMBERS[PHONE_TO_VISEME[ph]] if q != ph]
    if same and rng.random() < 0.5:
        return same[rng.integers(len(same))]
    v = _sub_vis(PHONE_TO_VISEME[ph], rng)
    m = _MEMBERS[v]
    return m[rng.integers(len(m))]


def corrupt(word_toks, unit, e, rng):
    """Per token: substitute w.p. e (measured-confusion based), delete w.p. e/4, insert a spurious token after w.p. e/4.
    Word boundaries are kept exactly (the user is assumed to control them). Returns per-word token lists."""
    out = []
    for w in word_toks:
        nw = []
        for t in w:
            r = rng.random()
            if r < e: nw.append(_sub_vis(t, rng) if unit == "vis" else _sub_phone(t, rng))
            elif r < e * 1.25: pass
            else: nw.append(t)
            if rng.random() < e / 4:
                nw.append(NAMES[rng.choice(13, p=_MARG)] if unit == "vis" else PHONES[rng.integers(len(PHONES))])
        out.append(nw)
    return out


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(ref, hyp):
    r, h = ref.split(), norm_text(hyp).split()
    return edit_distance(r, h) / max(1, len(r))


def ter(clean_toks, noisy_toks):
    """Token error rate of the rendered stream (ignoring SEP)."""
    a = [t for t in clean_toks if t != SEP]; b = [t for t in noisy_toks if t != SEP]
    return edit_distance(a, b) / max(1, len(a))


LEGEND = {
    "phone": "Phonemes (ARPAbet). {b}",
    "vis": "Visemes (mouth-shape classes: PBM FV TH TDNL SZ SHCH KGH R WOO OW AA EH IY). {b}",
}


def make_prompt(toks, unit, boundaries):
    kind = "Phoneme" if unit == "phone" else "Viseme"
    b = "Words are separated by /." if boundaries else "No word boundaries."
    return f"{kind} sequence ({b}) from a noisy lipreading system:\n{' '.join(toks)}\n\nSentence:"
