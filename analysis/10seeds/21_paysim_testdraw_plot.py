"""PaySim Centralized without SMOTE: each model's test AUPRC against how hard the seed's test draw is.

Linear-type models (LR, SVM, FFD, FT-Transformer) are plotted against the OOF
LR scorer, tree models (GBM, XGB) against the OOF XGBoost scorer
(19_paysim_oof.py): what is hard for one family is not hard for the other.
The last two panels: linear-hard frauds in test vs LR, and FT-Transformer's
test AUPRC vs its epoch-20 validation AUPRC (parsed from run.log).
Reads cache/paysim_oof_by_seed.csv, cache/paysim_oof_lr.npy, cache/paysim_test_idx_<s>.npy
and the run logs (read only). Writes figures/paysim_testdraw_vs_models.png.
"""
from pathlib import Path
import re
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
C = HERE / "cache"
R = pd.read_csv(C / "paysim_oof_by_seed.csv", index_col=0)
y = pd.read_csv(REPO / "data/paysim/paysim.csv", usecols=["isFraud"]).isFraud.to_numpy()
ol = np.load(C / "paysim_oof_lr.npy")
lrh = (y == 1) & (ol < np.sort(ol[y == 0])[::-1][4999])
assert lrh.sum() == 3029
R["lr_hard"] = [int(lrh[np.load(C / f"paysim_test_idx_{s}.npy")].sum()) for s in R.index]
R["ft_ep20_val"] = [float(re.findall(r"\[epoch\s+20/20\].*?val_auprc=([0-9.]+)",
                    (REPO / f"results/seeds/seed{s}/sweep/paysim_no-smote_centralized_bert_fraud_ana_s{s}/run.log").read_text())[-1])
                    for s in R.index]

BG, INK, MUTED, GRID, BLUE, ORANGE, NAVY = "#fcfcfb", "#0b0b0b", "#52514e", "#ecebe6", "#8fb3e3", "#eb6834", "#1f5fb8"
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#d6d4cc", "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
col = lambda s: ORANGE if s in (42, 2) else NAVY if s in (123,) else BLUE
fmtp = lambda p: "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

def panel(a, x, yv, title, xlabel, ylabel="model test AUPRC", corr="spearman"):
    r, p = (spearmanr(x, yv) if corr == "spearman" else pearsonr(x, yv))
    for s in R.index:
        a.scatter(x[s], yv[s], s=58, c=col(s), edgecolors=BG, linewidths=1.8, zorder=3)
        a.annotate(str(s), (x[s], yv[s]), xytext=(5, 3), textcoords="offset points", fontsize=8.5,
                   color=INK if s in (42, 2, 123) else MUTED)
    a.set_title(f"{title}\n{'Spearman ρ' if corr == 'spearman' else 'Pearson r'} = {r:.2f} ({fmtp(p)})", loc="left", fontsize=10.5)
    a.set_xlabel(xlabel, fontsize=8.5); a.set_ylabel(ylabel); a.grid(color=GRID, lw=0.8); a.set_facecolor(BG)
    for k in ("top", "right"): a.spines[k].set_visible(False)

XL = "neutral LR AUPRC on this seed's test set (← harder   easier →)"
XX = "neutral XGBoost AUPRC on this seed's test set (← harder   easier →)"
fig, ax = plt.subplots(2, 4, figsize=(18, 9), facecolor=BG); ax = ax.flat
panel(ax[0], R.oof_lr, R.lr, "LR", XL)
panel(ax[1], R.oof_lr, R.svm, "SVM", XL)
panel(ax[2], R.oof_lr, R.ffd, "FFD", XL)
panel(ax[3], R.oof_lr, R.bert_fraud, "FT-Transformer (vs the LR scorer)", XL)
panel(ax[4], R.oof_xgb, R.gbm, "GBM (vs the XGBoost scorer)", XX)
panel(ax[5], R.oof_xgb, R.xgb, "XGB (vs the XGBoost scorer)", XX)
panel(ax[6], R.lr_hard, R.lr, "Linear-hard frauds in test vs LR", "linear-hard frauds among the 1,232 test frauds (expected 454)")
panel(ax[7], R.ft_ep20_val, R.bert_fraud, "FT-Transformer: test vs its epoch-20 validation",
      "FT validation AUPRC at epoch 20 (the epoch that is reported)", corr="pearson")
fig.suptitle("PaySim Centralized tanpa SMOTE: the test draw sets LR/SVM/FFD; trees have their own (tiny) test-draw effect; "
             "FT follows its last epoch   (orange = seeds 42, 2; dark blue = 123)", x=0.01, ha="left", fontsize=12.5)
fig.tight_layout(rect=(0, 0, 1, 0.95))
out = HERE / "figures" / "paysim_testdraw_vs_models.png"
fig.savefig(out, dpi=120, facecolor=BG); print("wrote", out)
