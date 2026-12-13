"""PaySim: t-SNE of the frauds, showing which ones each seed's test set got.

Embeds all 8,213 frauds plus 20,000 random legit rows (fixed sample, seed 0).
Features as preprocessing/paysim.py builds them; for the picture only, the
heavy-tailed money columns are passed through sign(x)·log1p(|x|) before
standardizing (the thesis models see plain standardized values).
A fraud is "linear-hard" when the OOF LR scorer (19_paysim_oof.py) ranks it
below the 5,000th-highest legit of all 6.35M legit rows, and "tree-hard" when
the OOF XGBoost scorer ranks it below the 500th-highest legit.
One panel per seed (three easiest and three hardest test draws for LR).

Reads cache/paysim_oof_{lr,xgb}.npy and cache/paysim_test_idx_<s>.npy; writes
cache/paysim_tsne_{sel,emb}.npy and figures/paysim_tsne_test_draw.png.
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.metrics import average_precision_score as ap

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from preprocessing.paysim import PaySimPreprocessor as PP

C = HERE / "cache"
df = pd.read_csv(REPO / "data/paysim/paysim.csv")
df = PP._one_hot_encode_type(PP._add_balance_error_features(PP._drop_identifier_columns(df)))
x_df, y = PP._split_features_and_target(df); del df
ol, ox = np.load(C / "paysim_oof_lr.npy"), np.load(C / "paysim_oof_xgb.npy")
q = lambda s, k: np.sort(s[y == 0])[::-1][k - 1]
lrh = (y == 1) & (ol < q(ol, 5000)); trh = (y == 1) & (ox < q(ox, 500))
assert lrh.sum() == 3029 and trh.sum() == 185, (lrh.sum(), trh.sum())

if (C / "paysim_tsne_emb.npy").is_file():
    sel, E = np.load(C / "paysim_tsne_sel.npy"), np.load(C / "paysim_tsne_emb.npy")
else:
    rng = np.random.default_rng(0)
    sel = np.concatenate([np.where(y == 1)[0], rng.choice(np.where(y == 0)[0], 20000, replace=False)])
    Xs = x_df.iloc[sel].copy()
    for c in ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "errorBalanceOrig", "errorBalanceDest"]:
        Xs[c] = np.sign(Xs[c]) * np.log1p(np.abs(Xs[c]))
    E = TSNE(2, perplexity=40, init="pca", random_state=0, n_jobs=8).fit_transform(StandardScaler().fit_transform(Xs.to_numpy(np.float64)))
    np.save(C / "paysim_tsne_sel.npy", sel); np.save(C / "paysim_tsne_emb.npy", E)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BG, INK, MUTED, GREY, BLUE, ORANGE = "#fcfcfb", "#0b0b0b", "#52514e", "#dcdad3", "#2a78d6", "#eb6834"
ys, ls, ts = y[sel], lrh[sel], trh[sel]
SEEDS = [7, 6, 4, 2, 5, 42]  # easiest three, hardest three for the OOF LR scorer
fig, ax = plt.subplots(2, 4, figsize=(19, 9.6), facecolor=BG); ax = ax.flat

def base(a):
    a.scatter(*E[ys == 0].T, s=1.2, c=GREY, lw=0, rasterized=True)
    a.set_xticks([]); a.set_yticks([]); a.set_facecolor(BG)
    for sp in a.spines.values(): sp.set_color(GREY)

a = ax[0]; base(a)
a.scatter(*E[(ys == 1) & ~ls].T, s=3, c=BLUE, lw=0, rasterized=True)
a.scatter(*E[ls].T, s=3, c=ORANGE, lw=0, rasterized=True)
a.scatter(*E[ts].T, s=22, facecolors="none", edgecolors=INK, lw=0.7)
a.set_title(f"All 8,213 frauds: {lrh.sum():,} linear-hard,\n{(y==1).sum()-lrh.sum():,} easy; ringed = {trh.sum()} tree-hard",
            loc="left", fontsize=10.5, color=INK)
for a, s in zip(ax[1:], SEEDS):
    base(a)
    te = np.zeros(len(y), bool); te[np.load(C / f"paysim_test_idx_{s}.npy")] = True
    tt = te[sel]
    a.scatter(*E[(ys == 1) & tt & ~ls].T, s=4, c=BLUE, lw=0, rasterized=True)
    a.scatter(*E[ls & tt].T, s=5, c=ORANGE, lw=0, rasterized=True)
    a.scatter(*E[ts & tt].T, s=26, facecolors="none", edgecolors=INK, lw=0.8)
    it = np.where(te)[0]
    a.set_title(f"Seed {s}: {int((lrh & te).sum())} linear-hard frauds in test (expected 454)\n"
                f"neutral LR AUPRC {ap(y[it], ol[it]):.4f}, tree-hard {int((trh & te).sum())} (expected 28)",
                loc="left", fontsize=10.5, color=INK)
ax[7].axis("off")
ax[7].legend(handles=[
    Line2D([], [], ls="", marker="o", ms=6, color=ORANGE, label="linear-hard fraud in this test set"),
    Line2D([], [], ls="", marker="o", ms=6, color=BLUE, label="linear-easy fraud in this test set"),
    Line2D([], [], ls="", marker="o", ms=8, mfc="none", mec=INK, label="also hard for trees"),
    Line2D([], [], ls="", marker="o", ms=4, color=GREY, label="legit (20,000 sample)")],
    loc="center left", frameon=False, fontsize=11)
ax[7].text(0, 0.1, "Linear-hard = the OOF LR scorer ranks it below the\n5,000th-highest legit; tree-hard = OOF XGBoost below\n"
           "the 500th. Each test set holds 1,232 frauds.\nt-SNE on standardized features, money columns log-scaled\n(for the picture only).",
           transform=ax[7].transAxes, fontsize=10, color=MUTED, va="bottom")
fig.suptitle("PaySim: which frauds each seed's test set got (top row: easiest test draws for linear models, then hardest)",
             x=0.01, ha="left", fontsize=13.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = HERE / "figures" / "paysim_tsne_test_draw.png"
fig.savefig(out, dpi=120, facecolor=BG); print("wrote", out)
