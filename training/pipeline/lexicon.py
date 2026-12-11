"""Text -> ARPAbet phoneme targets (CMUdict + a few hand-written entries). No G2P: unknown words are an error.

CTC vocabulary: 0 = blank, 1..39 = ARPAbet phones (stress stripped), 40 = '|' word boundary.
"""
import re

import pronouncing

PHONES = ("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UW UH V W Y Z ZH").split()
BLANK, BOUNDARY = "<blank>", "|"
VOCAB = [BLANK] + PHONES + [BOUNDARY]
TOK = {t: i for i, t in enumerate(VOCAB)}

# Words that appear in the project script but not in CMUdict.
EXTRA = {
    "viseme": "V IH Z IY M", "visemes": "V IH Z IY M Z",
    "mediapipe": "M IY D IY AH P AY P", "coolify": "K UW L AH F AY",
    "cerebras": "S EH R AH B R AH S", "lipreading": "L IH P R IY D IH NG",
    "endpointing": "EH N D P OY N T IH NG", "tokenizer": "T OW K AH N AY Z ER",
    "runpod": "R AH N P AA D", "freesolo": "F R IY S OW L OW", "vallr": "V AE L ER",
    "onnx": "AA N IY EH K S", "ctc": "S IY T IY S IY", "llm": "EH L EH L EH M",
}

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def spell(n: int) -> str:
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + spell(n % 100))
    return " ".join(ONES[int(d)] for d in str(n))


def normalize(text: str) -> list[str]:
    """Display/ASR text -> lowercase word list (digits spelled out, punctuation dropped)."""
    text = re.sub(r"(\d+)\.(\d+)", lambda m: f"{spell(int(m[1]))} point {' '.join(ONES[int(d)] for d in m[2])}", text)
    text = re.sub(r"\d+", lambda m: spell(int(m.group())), text)
    text = text.replace("%", " percent").replace("-", " ")
    return re.sub(r"[^a-z' ]", " ", text.lower()).split()


def word_phones(word: str) -> list[str] | None:
    if word in EXTRA:
        return EXTRA[word].split()
    p = pronouncing.phones_for_word(word)
    return re.sub(r"\d", "", p[0]).split() if p else None


def sentence_tokens(words: list[str], boundary: bool = True) -> list[int] | None:
    """Word list -> CTC target ids (None if any word is out of lexicon)."""
    out = []
    for i, w in enumerate(words):
        ph = word_phones(w)
        if ph is None:
            return None
        if boundary and i:
            out.append(TOK[BOUNDARY])
        out += [TOK[p] for p in ph]
    return out


def oov(words) -> list[str]:
    return sorted({w for w in words if word_phones(w) is None})
