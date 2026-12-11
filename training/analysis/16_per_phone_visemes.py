"""Per-phone error chart + data-driven viseme grouping from the held-out confusion matrices (runs/a1, takes 12+13).

Run from the repo root: .venv/bin/python training/analysis/16_per_phone_visemes.py
Writes docs/figures/per_phone_per.png and docs/figures/viseme_curve.png, prints the tables.
Per-phone error = (substituted + deleted) / reference count; insertions have no reference phone so are not attributed.
"""
import sys, numpy as np
sys.path.insert(0, 'training/pipeline')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
from lexicon import VOCAB

IPA = dict(AA='ɑ',AE='æ',AH='ʌ',AO='ɔ',AW='aʊ',AY='aɪ',B='b',CH='tʃ',D='d',DH='ð',EH='ɛ',ER='ɝ',EY='eɪ',F='f',G='ɡ',HH='h',IH='ɪ',IY='i',JH='dʒ',K='k',L='l',M='m',N='n',NG='ŋ',OW='oʊ',OY='ɔɪ',P='p',R='ɹ',S='s',SH='ʃ',T='t',TH='θ',UH='ʊ',UW='u',V='v',W='w',Y='j',Z='z',ZH='ʒ')
name = lambda i: IPA[VOCAB[i]]
DEL = 41
C = {s: np.load(f'runs/a1/confusion_{s}.npy').astype(float) for s in ('val', 'test')}
H = C['val'] + C['test']
MIN_N = 25
ph = [i for i in range(1, 40) if H[i].sum() >= MIN_N]
rare = [name(i) for i in range(1, 40) if H[i].sum() < MIN_N]

# ---- per-phone table
rows = []
for i in ph:
    n = H[i].sum(); ok = H[i, i] / n; dl = H[i, DEL] / n
    rows.append((i, int(n), 1 - ok, ok, dl, 1 - ok - dl))
rows.sort(key=lambda r: r[2])
print(f"{'phone':5}{'n':>5}{'PER':>7}{'correct':>9}{'deleted':>9}{'subst':>7}")
for i, n, per, ok, dl, sb in rows:
    print(f"{name(i):5}{n:5d}{per:7.2f}{ok:9.2f}{dl:9.2f}{sb:7.2f}")
print("excluded (n<%d):" % MIN_N, ' '.join(rare))

# ---- chart 1: stacked substituted + deleted, sorted by PER
BG, INK, MUTED = '#fcfcfb', '#0b0b0b', '#52514e'
SUB, DELC = '#2a78d6', '#eb6834'
fig, ax = plt.subplots(figsize=(8, 9), facecolor=BG); ax.set_facecolor(BG)
y = np.arange(len(rows))[::-1]
for yy, (i, n, per, ok, dl, sb) in zip(y, rows):
    ax.barh(yy, sb, color=SUB, height=0.62, edgecolor=BG, linewidth=1)
    ax.barh(yy, dl, left=sb, color=DELC, height=0.62, edgecolor=BG, linewidth=1)
    ax.text(per + 0.01, yy, f"{per:.2f}  (n={n})", va='center', fontsize=8, color=MUTED)
ax.set_yticks(y); ax.set_yticklabels([name(r[0]) for r in rows], fontsize=12, color=INK)
ax.set_xlim(0, 1.08); ax.axvline(0.57, color=MUTED, lw=0.8, ls=':'); ax.text(0.57, len(rows) - 0.3, 'overall 0.57', fontsize=8, color=MUTED, ha='center')
ax.set_xlabel('share of reference phones', color=MUTED)
ax.set_title('Per-phone error rate, held-out takes 12+13 (greedy CTC, baseline a1)', loc='left', color=INK, fontsize=11)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SUB), plt.Rectangle((0, 0), 1, 1, color=DELC)], labels=['substituted', 'deleted'], frameon=False, loc='upper right', bbox_to_anchor=(1.0, 0.93))
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.tick_params(length=0, colors=MUTED); ax.grid(axis='x', color='#e5e4df', lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig('docs/figures/per_phone_per.png', dpi=150, facecolor=BG)

# ---- viseme grouping: cluster by mutual confusability (substitutions only, deletions ignored)
idx = {p: k for k, p in enumerate(ph)}
n_ = np.array([H[i].sum() for i in ph])
M = H[np.ix_(ph, ph)]
conf = (M + M.T) / (n_[:, None] + n_[None, :])          # 0.5 = indistinguishable pair
D = 1 - 2 * conf; np.fill_diagonal(D, 0)
Z = linkage(squareform(np.clip(D, 0, None), checks=False), 'average')

def group_acc(labels):
    """fraction of held-out phones that are right at the group level (correct, or substituted within the group), deletions count as wrong."""
    tot = ok = 0
    for a, i in enumerate(ph):
        for b, j in enumerate(ph):
            if labels[a] == labels[b]: ok += M[a, b]
        tot += H[i].sum()
    return ok / tot
ks = list(range(2, len(ph) + 1))
acc = [group_acc(fcluster(Z, k, 'maxclust')) for k in ks]
# chance for k groups: random assignment of the same group sizes would put a substitution in-group with prob ~ sum(s^2)
print(f"\nphone-level accuracy (k={len(ph)}): {acc[-1]:.2f}  (deletions {sum(H[i,DEL] for i in ph)/sum(H[i].sum() for i in ph):.2f} are wrong at every k)")
print("k  group-level accuracy")
for k, a in zip(ks, acc):
    if k in (4, 6, 8, 10, 12, 14, 16, 18, 20, 24): print(f"{k:2d}  {a:.2f}")
for k in (8, 10, 12, 14):
    lab = fcluster(Z, k, 'maxclust')
    print(f"\nk={k} groups:")
    for g in sorted(set(lab)):
        print('   ', ' '.join(name(ph[a]) for a in range(len(ph)) if lab[a] == g))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), facecolor=BG, gridspec_kw=dict(width_ratios=[1, 1.15]))
for a in (a1, a2): a.set_facecolor(BG)
a1.plot(ks, acc, color=SUB, lw=2); a1.set_xlabel('number of groups k', color=MUTED); a1.set_ylabel('group-level accuracy', color=MUTED)
a1.set_title('Accuracy if we only need the group right', loc='left', color=INK, fontsize=11); a1.grid(color='#e5e4df', lw=0.6)
a1.set_ylim(0, 1)
for s in ('top', 'right'): a1.spines[s].set_visible(False)
dendrogram(Z, labels=[name(i) for i in ph], ax=a2, color_threshold=0, above_threshold_color=MUTED, leaf_font_size=12)
a2.set_title('Confusability tree (1 = never confused)', loc='left', color=INK, fontsize=11)
for s in ('top', 'right', 'left'): a2.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig('docs/figures/viseme_curve.png', dpi=150, facecolor=BG)
