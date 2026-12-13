"""ULB: t-SNE of the frauds, showing which ones each seed's test set got.

Embeds all 492 frauds plus 20,000 random legit rows (fixed sample, seed 0) and
the 24 legit "decoys" (OOF XGBoost score > 0.3), on all 30 standardized
features. A fraud is "hard" when both neutral scorers from 12_ulb_oof_multi.py
(OOF LR and OOF XGBoost) rank it below the 100th-highest legit of all 284,807
rows. One panel per seed: the test set's frauds coloured hard / easy, the
rest of the frauds faint.

Reads cache/ulb_oof_{lr,xgb}.npy and cache/ulb_test_idx_<s>.npy; writes
cache/ulb_tsne_{sel,emb}.npy and figures/ulb_tsne_test_draw.png.
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.metrics import average_precision_score as ap

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
C = HERE / "cache"
SEEDS = [3, 2, 6, 4, 7, 2024]

df = pd.read_csv(REPO / "data/creditcard/creditcard.csv")
y = df["Class"].to_numpy()
X = StandardScaler().fit_transform(df.drop(columns=["Class"]).to_numpy(np.float64))
ox, ol = np.load(C / "ulb_oof_xgb.npy"), np.load(C / "ulb_oof_lr.npy")
q = lambda s: np.sort(s[y == 0])[::-1][99]
hard = (y == 1) & (ox < q(ox)) & (ol < q(ol))
decoy = (y == 0) & (ox > 0.3)
assert hard.sum() == 72 and decoy.sum() == 24, (hard.sum(), decoy.sum())

if (C / "ulb_tsne_emb.npy").is_file():
    sel, E = np.load(C / "ulb_tsne_sel.npy"), np.load(C / "ulb_tsne_emb.npy")
else:
    rng = np.random.default_rng(0)
    legit = np.setdiff1d(np.where(y == 0)[0], np.where(decoy)[0])
    sel = np.concatenate([np.where(y == 1)[0], np.where(decoy)[0], rng.choice(legit, 20000, replace=False)])
    E = TSNE(2, perplexity=40, init="pca", random_state=0, n_jobs=8).fit_transform(X[sel])
    np.save(C / "ulb_tsne_sel.npy", sel); np.save(C / "ulb_tsne_emb.npy", E)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BG, INK, MUTED, GREY, FAINT, BLUE, ORANGE = "#fcfcfb", "#0b0b0b", "#52514e", "#dcdad3", "#b9cde6", "#2a78d6", "#eb6834"
ys, hs, ds = y[sel], hard[sel], decoy[sel]
fig, ax = plt.subplots(2, 4, figsize=(19, 9.6), facecolor=BG)
ax = ax.flat

def base(a):
    a.scatter(*E[ys == 0].T, s=1.2, c=GREY, lw=0, rasterized=True)
    a.set_xticks([]); a.set_yticks([]); a.set_facecolor(BG)
    for sp in a.spines.values(): sp.set_color(GREY)

a = ax[0]; base(a)
a.scatter(*E[(ys == 1) & ~hs].T, s=9, c=BLUE, lw=0)
a.scatter(*E[hs].T, s=26, c=ORANGE, ec="white", lw=0.6)
a.scatter(*E[ds].T, s=26, marker="x", c=INK, lw=1)
a.set_title("All 492 frauds: 72 hard (orange), 420 easy (blue)\n× = 24 legit that look like fraud", loc="left", fontsize=10.5, color=INK)

for a, s in zip(ax[1:], SEEDS):
    base(a)
    te = np.zeros(len(y), bool); te[np.load(C / f"ulb_test_idx_{s}.npy")] = True
    ts = te[sel]
    a.scatter(*E[(ys == 1) & ~ts].T, s=6, c=FAINT, lw=0)
    a.scatter(*E[(ys == 1) & ts & ~hs].T, s=14, c=BLUE, lw=0)
    a.scatter(*E[hs & ts].T, s=40, c=ORANGE, ec=INK, lw=0.6)
    a.scatter(*E[ds & ts].T, s=34, marker="x", c=INK, lw=1.2)
    it = np.where(te)[0]
    a.set_title(f"Seed {s}: {int((hard & te).sum())} hard frauds in test (expected 10.8), "
                f"{int((decoy & te).sum())} ×\nneutral XGBoost AUPRC on this test set {ap(y[it], ox[it]):.3f}",
                loc="left", fontsize=10.5, color=INK)
ax[7].axis("off")
ax[7].legend(handles=[
    Line2D([], [], ls="", marker="o", ms=8, mfc=ORANGE, mec=INK, label="hard fraud in this test set"),
    Line2D([], [], ls="", marker="o", ms=6, color=BLUE, label="easy fraud in this test set"),
    Line2D([], [], ls="", marker="o", ms=5, color=FAINT, label="fraud in train / validation"),
    Line2D([], [], ls="", marker="x", ms=8, color=INK, mew=1.2, label="legit that looks like fraud (in test)"),
    Line2D([], [], ls="", marker="o", ms=4, color=GREY, label="legit (20,000 sample)")],
    loc="center left", frameon=False, fontsize=11)
ax[7].text(0, 0.12, "Hard = both neutral scorers (OOF LR, OOF XGBoost)\nrank it below the 100th-highest legit of all\n284,807 rows. Each test set holds 74 frauds,\nso one fraud = 1.35% of recall.",
           transform=ax[7].transAxes, fontsize=10, color=MUTED, va="bottom")
fig.suptitle("ULB: which frauds each seed's test set got (t-SNE of all 30 features; easiest seeds top row, hardest bottom)",
             x=0.01, ha="left", fontsize=13.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = HERE / "figures" / "ulb_tsne_test_draw.png"
fig.savefig(out, dpi=120, facecolor=BG)
print("wrote", out)
