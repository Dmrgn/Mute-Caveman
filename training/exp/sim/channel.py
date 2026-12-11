"""Step 1: derive the token-level channel from the real out-of-fold ridge output.

Deployment-style decode of frame predictions: mode filter (width w) -> drop `sil` -> collapse repeats -> drop runs shorter than m frames.
The (w, m) is picked by the lowest token error on the whole clip (this only fixes the decoder, not a model; nothing here is held-out,
and the channel is estimated on the same 36 sentences it is later 'validated' on - see docs/exp-sim.md).

Writes data/interim/sim/channel.npz, real_words.json (per-word true/pred token strings) and real_sents.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import NV, ROOT, SIM, VIS, VID, collapse, phones_to_tokens  # noqa: E402
from visemes import SILENCE, VISEMES  # noqa: E402

FPS, PAD = 30, 0.15
SIL = VISEMES.index(SILENCE)


def mode_filter(x, w):
    if w <= 1: return x.copy()
    h = w // 2
    return np.array([np.bincount(x[max(0, i - h):i + h + 1], minlength=len(VISEMES)).argmax() for i in range(len(x))])


def frames_to_tokens(fr, minrun):
    """fr: filtered frame labels (14 classes). -> viseme tokens 0..12, sil dropped, runs < minrun frames dropped, collapsed."""
    runs, i = [], 0
    while i < len(fr):
        j = i
        while j < len(fr) and fr[j] == fr[i]: j += 1
        runs.append((fr[i], j - i)); i = j
    return collapse([int(v) for v, n in runs if v != SIL and n >= minrun])


def align(t, p):
    """Levenshtein alignment -> list of (true_or_None, pred_or_None)."""
    n, m = len(t), len(p)
    D = np.zeros((n + 1, m + 1), int); D[:, 0] = np.arange(n + 1); D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j - 1] + (t[i - 1] != p[j - 1]), D[i - 1, j] + 1, D[i, j - 1] + 1)
    i, j, ops = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (t[i - 1] != p[j - 1]):
            ops.append((t[i - 1], p[j - 1])); i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            ops.append((t[i - 1], None)); i -= 1
        else:
            ops.append((None, p[j - 1])); j -= 1
    return ops[::-1]


def main():
    oof = np.load(ROOT / "data/processed/oof_ridge.npy")
    lab = np.load(ROOT / "data/processed/labels_30fps.npz")["frame_labels"]
    print(f"OOF frame accuracy {np.mean(oof == lab):.3f}  ({len(oof)} frames)")
    phones = json.loads((ROOT / "data/interim/phones.json").read_text())
    whisper = json.loads((ROOT / "data/interim/whisper.json").read_text())
    segs = {}
    for i, s in enumerate(whisper):
        name = f"seg{i:03d}"
        ph = [p for p in phones if p["seg"] == name]
        if ph:
            segs[name] = (ph, max(0.0, s["start"] - PAD))
    # sentence-level true tokens and frame ranges
    sent = {}
    for name, (ph, off) in segs.items():
        sent[name] = dict(true=phones_to_tokens([p["phone"] for p in ph]), i0=int(ph[0]["start"] * FPS), i1=int(ph[-1]["end"] * FPS))

    print("\ndecode grid: token error rate (S+D+I)/true tokens over 36 sentences")
    best = None
    for w in (1, 3, 5, 7, 9, 11, 15):
        row = []
        for m in (1, 2, 3, 4):
            fr = mode_filter(oof, w)
            e = n = 0
            for s in sent.values():
                p = frames_to_tokens(fr[s["i0"]:s["i1"]], m)
                ops = align(s["true"], p)
                e += sum(1 for a, b in ops if a != b); n += len(s["true"])
            row.append(e / n)
            if best is None or e / n < best[0]: best = (e / n, w, m)
        print(f"  w={w:2d}: " + "  ".join(f"m={m}:{r:.3f}" for m, r in zip((1, 2, 3, 4), row)))
    _, W, M = best
    print(f"chosen w={W} m={M}  token error {best[0]:.3f}")

    fr = mode_filter(oof, W)
    C = np.zeros((NV, NV)); dele = np.zeros(NV); n_true = np.zeros(NV); ins_c = np.zeros(NV)
    tot_true = 0; hit = sub = de = ins = 0
    for s in sent.values():
        p = frames_to_tokens(fr[s["i0"]:s["i1"]], M)
        s["pred"] = p
        for a, b in align(s["true"], p):
            if a is None: ins_c[b] += 1; ins += 1
            elif b is None: dele[a] += 1; n_true[a] += 1; de += 1
            else:
                C[a, b] += 1; n_true[a] += 1
                if a == b: hit += 1
                else: sub += 1
    T = n_true.sum()
    print(f"\ntoken-level over {int(T)} true tokens ({len(sent)} sentences): correct {hit/T:.3f}  sub {sub/T:.3f}  del {de/T:.3f}  ins {ins/T:.3f}  -> error {(sub+de+ins)/T:.3f}")
    # smoothed rates: shrink each row toward the pooled row (pseudo-count 5) so rare classes do not get zero probabilities
    pool = C.sum(0) / C.sum(); pdl = dele.sum() / T
    k = 5.0
    Pfull = np.zeros((NV, NV + 1))
    for a in range(NV):
        cnt = np.append(C[a], dele[a])
        prior = np.append(pool * (1 - pdl), pdl)
        Pfull[a] = (cnt + k * prior) / (cnt.sum() + k)
    P, pdel = Pfull[:, :NV], Pfull[:, NV]
    pins = ins / T; q = (ins_c + 1) / (ins_c + 1).sum()
    np.savez(SIM / "channel.npz", P=P, pdel=pdel, pins=pins, q=q, W=W, M=M)
    print("\nper-class (true count, correct, deleted, top confusion):")
    for a in range(NV):
        b = np.argsort(-np.where(np.arange(NV) == a, 0, P[a]))[0]
        print(f"  {VIS[a]:5s} n={int(n_true[a]):4d} correct {P[a, a]:.2f} del {pdel[a]:.2f}  -> {VIS[b]} {P[a, b]:.2f}")
    print(f"insertion rate per true token {pins:.3f}; inserted-class mode {VIS[int(q.argmax())]}")

    # ---- real word-level pairs (true word intervals from MFA words tier)
    words = []
    for name, (ph, off) in segs.items():
        d = json.loads((ROOT / f"data/interim/mfa_out/{name}.json").read_text())["tiers"]
        pts = [(a + off, b + off, l) for a, b, l in d["phones"]["entries"]]
        for a, b, wd in d["words"]["entries"]:
            a, b = a + off, b + off
            pl = [l for x, y, l in pts if x >= a - 1e-3 and y <= b + 1e-3 and l]
            true = phones_to_tokens(pl)
            i0, i1 = int(round(a * FPS)), int(round(b * FPS))
            pred = frames_to_tokens(fr[i0:i1], M)
            words.append(dict(seg=name, word=wd, true=true, pred=pred, t0=a, t1=b))
    json.dump(words, open(SIM / "real_words.json", "w"))
    json.dump({k: dict(true=v["true"], pred=v["pred"]) for k, v in sent.items()}, open(SIM / "real_sents.json", "w"))
    e = sum(len([1 for a, b in align(w["true"], w["pred"]) if a != b]) for w in words); n = sum(len(w["true"]) for w in words)
    print(f"\nreal words: {len(words)} tokens-in-words token error {e/n:.3f}; exact-match words {np.mean([w['true']==w['pred'] for w in words]):.3f}")
    for s in (1.0, 0.5, 0.25):
        from common import Channel
        print(f"  scenario x{s}: expected token error {Channel(P, pdel, pins, q).scaled(s).error_rate():.3f}")


if __name__ == "__main__":
    main()
