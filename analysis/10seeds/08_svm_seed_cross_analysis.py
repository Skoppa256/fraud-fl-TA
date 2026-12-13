"""Analyse 07's 10 x 10 crossing: how much of FedAvg-SVM's seed-to-seed spread is data vs SGD order.

Reads analysis/10seeds/cache/svm_seed_cross/data<d>.csv (all 10 must exist),
prints a two-way ANOVA without replication (rows = data seed, columns = SGD
seed) for two outcomes, and writes figures/svm_seed_cross.png:

  level    mean test AUPRC over rounds 11-20
  final    test AUPRC at round 20 (what the sweep reports)
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
D = HERE / "cache" / "svm_seed_cross"
SEEDS = [1, 2, 3, 4, 5, 6, 7, 42, 123, 2024]

missing = [s for s in SEEDS if not (D / f"data{s}.csv").is_file()]
if missing:
    sys.exit(f"missing crossing results for data seeds {missing} in {D}")
R = pd.concat(pd.read_csv(D / f"data{s}.csv") for s in SEEDS)
if len(R) != 10 * 10 * 20:
    sys.exit(f"expected 2000 rows, found {len(R)}")


def anova(M):
    """Two-way ANOVA without replication on a rows x cols matrix."""
    g = M.values.mean()
    r, c = M.shape
    ss_row = c * ((M.mean(1) - g) ** 2).sum()
    ss_col = r * ((M.mean(0) - g) ** 2).sum()
    ss_tot = ((M.values - g) ** 2).sum()
    ss_res = ss_tot - ss_row - ss_col
    df_row, df_col, df_res = r - 1, c - 1, (r - 1) * (c - 1)
    ms_res = ss_res / df_res
    out = {}
    for name, ss, df in (("data seed", ss_row, df_row), ("SGD seed", ss_col, df_col)):
        F = (ss / df) / ms_res
        out[name] = dict(share_of_variance=ss / ss_tot, F=F, p=stats.f.sf(F, df, df_res))
    out["residual (interaction)"] = dict(share_of_variance=ss_res / ss_tot, F=np.nan, p=np.nan)
    return pd.DataFrame(out).T


lvl = R[R["round"] > 10].groupby(["data_seed", "sgd_seed"]).test_auprc.mean().unstack()
fin = R[R["round"] == 20].set_index(["data_seed", "sgd_seed"]).test_auprc.unstack()
pd.set_option("display.width", 220)
for name, M in (("level (mean test AUPRC, rounds 11-20)", lvl), ("final (round-20 test AUPRC)", fin)):
    print(f"\n=== {name} ===")
    print(M.round(4))
    print(anova(M).round(4))
    print("data-seed means:", M.mean(1).round(4).to_dict())
    print("SGD-seed means :", M.mean(0).round(4).to_dict())

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BG, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
fig, ax = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG)
vmin, vmax = min(lvl.values.min(), fin.values.min()), max(lvl.values.max(), fin.values.max())
for a, (title, M) in zip(ax, (("Mean test AUPRC, rounds 11-20", lvl), ("Round-20 test AUPRC (reported)", fin))):
    im = a.imshow(M.values, cmap="Blues", vmin=vmin, vmax=vmax)
    a.set_xticks(range(10), [str(s) for s in M.columns]); a.set_yticks(range(10), [str(s) for s in M.index])
    a.set_xlabel("SGD seed (client sample order)", color=MUTED); a.set_ylabel("data seed (split + partition)", color=MUTED)
    a.set_title(title, loc="left", fontsize=11, color=INK)
    for i in range(10):
        a.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, fill=False, ec="#eb6834", lw=1.5))
        for j in range(10):
            v = M.values[i, j]
            a.text(j, i, f"{v:.3f}"[1:], ha="center", va="center", fontsize=7,
                   color="white" if v > (vmin + vmax) / 2 else INK)
fig.colorbar(im, ax=ax, shrink=0.8, label="test AUPRC")
fig.suptitle("FedAvg-SVM, BAF IID: data seed x SGD seed (orange = the logged runs)", x=0.02, ha="left", fontsize=12)
fig.savefig(HERE / "figures" / "svm_seed_cross.png", dpi=130, facecolor=BG, bbox_inches="tight")
print("wrote", HERE / "figures" / "svm_seed_cross.png")
