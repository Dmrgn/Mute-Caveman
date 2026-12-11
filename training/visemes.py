"""ARPAbet phoneme -> viseme lookup (13 visual classes + silence).

Groups follow what is visible on the lips/jaw, not what is audible. Diphthongs are mapped by
their onset. `blank` is a CTC-only token and is not part of this table.
"""

GROUPS = {
    "PBM":  "P B M",
    "FV":   "F V",
    "TH":   "TH DH",
    "TDNL": "T D N L",
    "SZ":   "S Z",
    "SHCH": "SH ZH CH JH",
    "KGH":  "K G NG HH",
    "R":    "R ER",
    "WOO":  "UW UH W",
    "OW":   "OW AO OY",
    "AA":   "AA AE AW AY",
    "EH":   "EH AH EY",
    "IY":   "IY IH Y",
}
SILENCE = "sil"
VISEMES = list(GROUPS) + [SILENCE]  # index in this list is the class id (blank added by the model)
PHONE_TO_VISEME = {p: v for v, ps in GROUPS.items() for p in ps.split()}


def phone_to_viseme(phone: str) -> str:
    """MFA phone label (ARPAbet, optional stress digit) -> viseme name. Pauses/OOV -> silence."""
    p = phone.rstrip("012").upper()
    return PHONE_TO_VISEME.get(p, SILENCE)
