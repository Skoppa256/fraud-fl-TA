"""ULB Centralized without SMOTE: each model's test AUPRC against how hard the seed's test draw is.

x = AUPRC of the neutral out-of-fold XGBoost scorer on the seed's test rows
(12_ulb_oof_multi.py); y = the logged test AUPRC (results/seeds/_bundle/
metrics_long.csv, read only). One panel per model, one for the mean of the
five models that track the draw, and one for hard frauds in test vs that mean.
Writes figures/ulb_testdraw_vs_models.png.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
C = HERE / "cache"
R = pd.read_csv(C / "ulb_oof_multi_by_seed.csv", index_col=0)
y = pd.read_csv(HERE.parents[1] / "data/creditcard/creditcard.csv", usecols=["Class"]).Class.to_numpy()
ox, ol = np.load(C / "ulb_oof_xgb.npy"), np.load(C / "ulb_oof_lr.npy")
q = lambda s: np.sort(s[y == 0])[::-1][99]
hard = (y == 1) & (ox < q(ox)) & (ol < q(ol))
assert hard.sum() == 72
R["hard_in_test"] = [int(hard[np.load(C / f"ulb_test_idx_{s}.npy")].sum()) for s in R.index]
MODELS = [("xgb", "XGBoost"), ("lr", "LR"), ("ffd", "FFD"), ("svm", "SVM"), ("gbm", "GBM"), ("bert_fraud", "FT-Transformer")]
R["mean5"] = R[[m for m, _ in MODELS if m != "bert_fraud"]].mean(1)

BG, INK, MUTED, GRID, BLUE, ORANGE, NAVY = "#fcfcfb", "#0b0b0b", "#52514e", "#ecebe6", "#8fb3e3", "#eb6834", "#1f5fb8"
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#d6d4cc", "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
col = lambda s: ORANGE if s in (7, 2024) else NAVY if s in (3, 6) else BLUE

def panel(a, x, yv, title, xlabel):
    rho, p = spearmanr(x, yv)
    for s in R.index:
        a.scatter(x[s], yv[s], s=58, c=col(s), edgecolors=BG, linewidths=1.8, zorder=3)
        a.annotate(str(s), (x[s], yv[s]), xytext=(5, 3), textcoords="offset points", fontsize=8.5,
                   color=INK if s in (3, 6, 7, 2024) else MUTED)
    a.set_title(f"{title}\nSpearman ρ = {rho:.2f} ({'p < 0.001' if p < 0.001 else f'p = {p:.3f}'})", loc="left", fontsize=10.5)
    a.set_xlabel(xlabel, fontsize=8.5); a.grid(color=GRID, lw=0.8); a.set_facecolor(BG)
    for k in ("top", "right"): a.spines[k].set_visible(False)

fig, ax = plt.subplots(2, 4, figsize=(18, 9), facecolor=BG)
XL = "neutral XGBoost AUPRC on this seed's test set (← harder   easier →)"
for a, (m, lab) in zip(ax.flat, MODELS):
    panel(a, R.oof_xgb, R[m], lab, XL); a.set_ylabel("model test AUPRC")
panel(ax.flat[6], R.oof_xgb, R.mean5, "Mean of the 5 models above (without FT-Transformer)", XL)
panel(ax.flat[7], R.hard_in_test, R.mean5, "Hard frauds in test vs the 5-model mean",
      "hard frauds among the 74 test frauds (expected 10.8)")
ax.flat[6].set_ylabel("mean test AUPRC"); ax.flat[7].set_ylabel("mean test AUPRC")
fig.suptitle("ULB Centralized tanpa SMOTE: hard test draw → low score for every model except FT-Transformer   "
             "(orange = seeds 7, 2024; dark blue = seeds 3, 6)", x=0.01, ha="left", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = HERE / "figures" / "ulb_testdraw_vs_models.png"
fig.savefig(out, dpi=120, facecolor=BG)
print("wrote", out)
print(R[["oof_xgb", "hard_in_test", "mean5"]].round(4))
