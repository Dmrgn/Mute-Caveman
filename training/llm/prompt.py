"""The one prompt format the reconstruction model is trained, evaluated and served with (imported by build_data.py and backend/src/llm.py).
Changing it invalidates every adapter trained on the old format."""


def fmt_phones(words):
    return " | ".join(" ".join(w) for w in words)


def build_input(hyp_words, left=None, right=None, bank=None):
    parts = []
    if left or right or bank:
        parts.append("[screen]")
        if left: parts.append(f"before the cursor: {left}")
        if right: parts.append(f"after the cursor: {right}")
        if bank: parts.append("other words visible: " + ", ".join(bank))
    parts += ["[lips]", "phonemes (ARPAbet, | separates words; some are wrong or missing):", fmt_phones(hyp_words), "[sentence]"]
    return "\n".join(parts)


# Zero-shot prompt for chat models (OpenRouter, docs/llm-stage.md §9): wraps build_input(); a person-style wording because a terse system-style
# instruction made Claude Opus 5 refuse harmless inputs as "cyber content".
OR_INSTR = ("Here is a loose sequence of phonemes I wrote down after trying to read someone's lips. It may contain viseme confusion errors, extra sounds, missing sounds etc. "
            "The | markings are where I think word boundaries are, although some of them may be wrong and there may be more than what I wrote. Can you reconstruct the original sentence? "
            "Don't focus too much on getting the phonemes to work exactly with your guess, just try to understand the meaning of the sentence.\n\n")
OR_SUFFIX = "\n\nYou may think for a few lines at most. Then finish with one last line of the form `SENTENCE: <your best guess, lower case, no punctuation>`."


def or_prompt(hyp_words, left=None, right=None):
    return OR_INSTR + build_input(hyp_words, left, right).replace("\n[sentence]", "") + OR_SUFFIX


def parse_sentence(text):
    """The text after the last `SENTENCE:` line of a chat reply, else ''."""
    for l in reversed((text or "").splitlines()):
        i = l.upper().find("SENTENCE:")
        if i >= 0:
            return l[i + 9:].strip(" `*\"'")
    return ""
