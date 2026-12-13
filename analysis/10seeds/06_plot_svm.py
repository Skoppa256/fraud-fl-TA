"""Figure for the FedAvg-SVM checks (04, 05): reads analysis/10seeds/cache, writes figures/svm_rounds.png."""
from pathlib import Path
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; C = HERE / "cache"
r = pd.read_csv(C / "svm_step_check_rounds.csv"); w = pd.read_csv(C / "svm_weight_check_seed2.csv")
BG, INK, MUTED, GRID, BLUE, ORANGE, AQUA = "#fcfcfb", "#0b0b0b", "#52514e", "#ecebe6", "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#d6d4cc", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=BG)
a = ax[0]
for s, g in r[r.variant == "as_run"].groupby("seed"):
    hi = s in (2, 7); g = g.sort_values("round")
    a.plot(g["round"], g.test_auprc, lw=2 if hi else 1, color=(ORANGE if s == 2 else BLUE) if hi else "#c9c7bf", zorder=3 if hi else 1)
    a.scatter(20, g.test_auprc.iloc[-1], s=40 if hi else 14, color=(ORANGE if s == 2 else BLUE) if hi else "#b0aea6", edgecolors=BG, linewidths=1.5, zorder=4)
    if hi: a.annotate(f"seed {s}", (20, g.test_auprc.iloc[-1]), xytext=(6, -3), textcoords="offset points", fontsize=9, color=INK)
a.set_title("Test AUPRC each round, 10 seeds (as run; dot = reported round 20)", loc="left", fontsize=10.5)
b = ax[1]
g = r[(r.seed == 2)].pivot(index="round", columns="variant", values="test_auprc")
b.plot(g.index, g.as_run, color=ORANGE, lw=2, label="as run (step size restarts each round)")
b.plot(g.index, g.carry_t, color=BLUE, lw=2, label="step counter carried across rounds")
b.plot(w["round"], w.tail_avg_test, color=AQUA, lw=2, label="as run, weights averaged over rounds 1..r")
b.axhline(0.1433, color=MUTED, lw=1, ls="--"); b.text(1, 0.1415, "centralized SVM (LinearSVC), seed 2: 0.143", fontsize=8.5, color=MUTED, va="top")
b.set_title("Seed 2: neither variant reaches centralized SVM", loc="left", fontsize=10.5)
b.legend(frameon=False, fontsize=8.5, loc="lower right")
for x in ax:
    x.set_facecolor(BG); x.grid(color=GRID, lw=0.8); x.set_xlabel("round"); x.set_ylabel("test AUPRC")
    [x.spines[k].set_visible(False) for k in ("top", "right")]
fig.tight_layout(); fig.savefig(HERE / "figures" / "svm_rounds.png", dpi=130, facecolor=BG)
