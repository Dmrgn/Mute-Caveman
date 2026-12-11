"""Shared pieces: viseme strings from CMUdict/MFA, the C decoding kernels, the channel model, the lexicon decoder.

Viseme tokens are indices 0..12 (the 13 non-silence classes of training/visemes.py); silence never enters strings.
"""
import ctypes
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))
from visemes import PHONE_TO_VISEME, SILENCE, VISEMES  # noqa: E402

VIS = [v for v in VISEMES if v != SILENCE]  # 13 classes
NV = len(VIS)
VID = {v: i for i, v in enumerate(VIS)}
SIM = ROOT / "data/interim/sim"
DICT = Path.home() / "Documents/MFA/pretrained_models/dictionary/english_us_arpa.dict"


def collapse(seq):
    return [s for i, s in enumerate(seq) if i == 0 or s != seq[i - 1]]


def phones_to_tokens(phones):
    out = []
    for p in phones:
        v = PHONE_TO_VISEME.get(p.rstrip("012").upper(), SILENCE)
        if v != SILENCE:
            out.append(VID[v])
    return collapse(out)


_DICT = None


def pron_dict():
    """word -> list of viseme-token tuples (best pronunciation + variants with prob >= 0.3 x best)."""
    global _DICT
    if _DICT is None:
        raw = {}
        for line in DICT.read_text().splitlines():
            f = line.split("\t")
            if len(f) >= 3:
                raw.setdefault(f[0], []).append((float(f[1]), f[-1].split()))
        _DICT = {}
        for w, vs in raw.items():
            vs.sort(key=lambda x: -x[0])
            seen, out = set(), []
            for p, ph in vs:
                if p < 0.3 * vs[0][0]: continue
                t = tuple(phones_to_tokens(ph))
                if t and t not in seen:
                    seen.add(t); out.append(t)
            if out: _DICT[w] = out
    return _DICT


# ---------------------------------------------------------------------------------------------------------- kernels
_SO = SIM / "kern.so"
if not _SO.exists() or _SO.stat().st_mtime < (Path(__file__).parent / "kern.c").stat().st_mtime:
    subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(_SO), str(Path(__file__).parent / "kern.c")])
_lib = ctypes.CDLL(str(_SO))
_P = np.ctypeslib.ndpointer
_lib.span_costs.argtypes = [_P(np.int32), ctypes.c_int, _P(np.int32), _P(np.int32), _P(np.int32), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            _P(np.float32), _P(np.float32), _P(np.float32), _P(np.float32)]
# beam() takes raw pointers (see Lexicon.decode); no argtypes declared for it



def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


# ---------------------------------------------------------------------------------------------------------- channel
class Channel:
    """Token-level noisy channel after greedy decode: per true token a -> observed b (sub), deleted, plus insertions.

    P[a, b] (13 x 13) with P[a, a] = correct; pdel[a]; pins = expected spurious tokens after a true token; q = distribution of spurious tokens.
    """

    def __init__(self, P, pdel, pins, q):
        self.P, self.pdel, self.pins, self.q = P, pdel, float(pins), q

    @classmethod
    def load(cls):
        d = np.load(SIM / "channel.npz")
        return cls(d["P"], d["pdel"], d["pins"], d["q"])

    def scaled(self, s):
        """Multiply every error probability by s (s=1 nominal, 0.5 'twice as good', 0.25 ...)."""
        off = self.P.copy(); np.fill_diagonal(off, 0)
        off, pdel = off * s, self.pdel * s
        P = off.copy()
        P[np.arange(NV), np.arange(NV)] = 1 - off.sum(1) - pdel
        return Channel(P, pdel, self.pins * s, self.q)

    def error_rate(self):
        """Expected token errors (sub+del+ins) per true token, weighted by the class prior in words (uniform here)."""
        return float(np.mean(1 - np.diag(self.P)) + self.pins)

    def costs(self):
        """NLL tables for the weighted edit distance: sub[a,b] (diag = match), del[a], ins[b]. Includes the no-insertion factor."""
        noins = -np.log(1 - min(self.pins, 0.9))
        sub = -np.log(np.maximum(self.P, 1e-4)) + noins
        dele = -np.log(np.maximum(self.pdel, 1e-4)) + noins
        ins = -np.log(np.maximum(self.pins * self.q, 1e-5))
        return sub.astype(np.float32), dele.astype(np.float32), ins.astype(np.float32)

    def corrupt(self, toks, rng):
        out = []
        for a in toks:
            r = rng.random()
            pd = self.pdel[a]
            if r < pd:
                pass
            else:
                pr = self.P[a]
                out.append(int(rng.choice(NV, p=pr / pr.sum())) if r < pd + (1 - pr[a] - pd) else a)
            while rng.random() < self.pins / (1 + self.pins):  # geometric number of spurious tokens
                out.append(int(rng.choice(NV, p=self.q)))
        return out


# ---------------------------------------------------------------------------------------------------------- lexicon
class Lexicon:
    """Entries = pronunciation variants of words. words[i] is the spelling of word id i."""

    def __init__(self, words, unigram=None, prons=None):
        pd = {**pron_dict(), **(prons or {})}
        self.words = [w for w in words if w in pd]
        self.wid = {w: i for i, w in enumerate(self.words)}
        toks, off, ln, e2w = [], [], [], []
        for i, w in enumerate(self.words):
            for t in pd[w]:
                off.append(len(toks)); ln.append(len(t)); toks.extend(t); e2w.append(i)
        self.ent, self.off, self.len, self.e2w = (np.array(x, np.int32) for x in (toks, off, ln, e2w))
        self.E, self.V = len(ln), len(self.words)
        self.maxlen = int(self.len.max())
        p = np.ones(self.V) if unigram is None else np.array([unigram.get(w, 0) for w in self.words], float) + 1e-9
        self.uni = (-np.log(p / p.sum())).astype(np.float32)
        self.bigram = None  # dense NLL (V+1, V) or None

    def set_bigram(self, sentences, lam=0.7, k=0.0):
        """Interpolated bigram: P(w|v) = lam * c(v,w)/c(v) + (1-lam) P_uni(w). sentences = lists of words (train side only)."""
        V = self.V
        C = np.zeros((V + 1, V), np.float32)
        for s in sentences:
            prev = V
            for w in s:
                if w in self.wid:
                    C[prev, self.wid[w]] += 1; prev = self.wid[w]
                else:
                    prev = V
        tot = C.sum(1, keepdims=True)
        uni = np.exp(-self.uni)
        P = np.where(tot > 0, lam * C / np.maximum(tot, 1) + (1 - lam) * uni[None], uni[None])
        self.bigram = (-np.log(P)).astype(np.float32)

    def spans(self, stream, chan, K=None):
        L = len(stream)
        K = K or min(self.maxlen + 4, 30)
        sub, dele, ins = chan.costs()
        span = np.empty(L * self.E * (K + 1), np.float32)
        _lib.span_costs(np.ascontiguousarray(stream, np.int32), L, self.ent, self.off, self.len, self.E, K, NV, sub, dele, ins, span)
        return span.reshape(L, self.E, K + 1), K

    def classify(self, stream, chan, prior="uni", topk=1):
        """Isolated word: argmin_w cost(stream | w) + prior. Returns word ids (best first), per-word best score."""
        if len(stream) == 0:
            return [], np.array([])
        span, K = self.spans(stream, chan)
        L = len(stream)
        c = span[0, :, L] if L <= K else np.full(self.E, 1e30, np.float32)
        wc = np.full(self.V, 1e30, np.float32)
        np.minimum.at(wc, self.e2w, c)
        if prior == "uni": wc = wc + self.uni
        order = np.argsort(wc)[:topk]
        return list(order), wc

    def decode(self, stream, chan, marks=None, pd=0.5, pf=0.5, lm="uni", lmw=1.0, wip=0.0, B=24, nbest=1, pre=None):
        """Beam segmentation of the whole stream. marks[p] (p=1..L-1) = 1 if a boundary marker sits between tokens p-1,p.
        pd = P(marker | true boundary), pf = P(marker | word-internal gap). lm: 'none' | 'uni' | 'bi'."""
        L = len(stream)
        if L == 0:
            return [[]]
        span, K = pre if pre is not None else self.spans(stream, chan)
        bc = np.zeros(L + 1, np.float32)
        if marks is not None:
            for p in range(1, L):
                bc[p] = np.log(pf / pd) if marks[p] else np.log((1 - pf) / (1 - pd))
        uni = np.zeros(self.V, np.float32) if lm == "none" else self.uni
        lmm = self.bigram if lm == "bi" else None
        hs, he = np.zeros((L + 1) * B, np.float32), np.zeros((L + 1) * B, np.int32)
        hpj, hpb, hn = np.zeros((L + 1) * B, np.int32), np.zeros((L + 1) * B, np.int32), np.zeros(L + 1, np.int32)
        _lib.beam(L, self.E, self.V, K, B, _ptr(np.ascontiguousarray(span)), _ptr(self.e2w), _ptr(lmm) if lmm is not None else None, _ptr(uni),
                  ctypes.c_float(lmw), ctypes.c_float(wip), _ptr(bc), _ptr(hs), _ptr(he), _ptr(hpj), _ptr(hpb), _ptr(hn))
        idx = np.argsort(hs[L * B:L * B + hn[L]])
        outs, seen = [], set()
        for h in idx:
            path, i, b = [], L, int(h)
            while i > 0:
                e = he[i * B + b]
                path.append(int(self.e2w[e]))
                j, pb = int(hpj[i * B + b]), int(hpb[i * B + b])
                i, b = j, pb
            path = tuple(reversed(path))
            if path not in seen:
                seen.add(path); outs.append(list(path))
            if len(outs) >= nbest: break
        return outs


def edit_ops(ref, hyp):
    """Word-level Levenshtein -> (hits, subs, dels, ins)."""
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0] = np.arange(n + 1); D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), D[i - 1, j] + 1, D[i, j - 1] + 1)
    i, j, h, s, d, ins = n, m, 0, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] == hyp[j - 1]: h += 1
            else: s += 1
            i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            d += 1; i -= 1
        else:
            ins += 1; j -= 1
    return h, s, d, ins
