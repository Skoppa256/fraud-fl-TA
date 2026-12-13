"""ULB, BAF or PaySim Non-IID (Dirichlet alpha 0.5): each seed's client partition as stacked bars.

    python analysis/10seeds/18_ulb_noniid_partition_plot.py              # ULB
    python analysis/10seeds/18_ulb_noniid_partition_plot.py --dataset baf
    python analysis/10seeds/18_ulb_noniid_partition_plot.py --dataset paysim

For each seed, two 100% bars with the same client colours: the clients' share
of training rows (what FedAvg weights by) and their share of training frauds.
The right margin gives the fraud weight (sum over clients of fraud share x row
share; 0.20 under IID) and each seed's rank (1 = best of 10) on Non-IID tanpa
SMOTE: FT-Transformer and FedXGBllr for ULB; LR, FFD and FT-Transformer for BAF.
For BAF it also names the client SMOTE amplifies most (synthetic frauds per
real fraud, from partitions.csv) with its share of rows, and the SMOTE ranks.
For PaySim it names the client FFD weights most in the final round
(results/seeds/_bundle/client_weights.csv) with its fraud count.
Seeds are ordered by test-draw difficulty (ULB: OOF XGBoost scorer,
cache/ulb_oof_multi_by_seed.csv; BAF: OOF HGB scorer, cache/oof_by_seed.csv;
PaySim: OOF LR scorer, cache/paysim_oof_by_seed.csv).

Reads results/seeds/_bundle/partitions.csv and metrics_long.csv (read only).
With --smote a third bar per seed shows each client's share of the frauds
after per-client SMOTE (real + synthetic, from partitions.csv; clients below the
6-fraud floor get none), and the margin gives the SMOTE ranks, the most
amplified client and the client FFD weights most under SMOTE.
Writes figures/<dataset>_noniid_partition[_smote].png.
"""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
B = HERE.parents[1] / "results/seeds/_bundle"
ap = argparse.ArgumentParser(); ap.add_argument("--dataset", choices=["ulb", "baf", "paysim"], default="ulb")
ap.add_argument("--smote", action="store_true"); A = ap.parse_args()
DS, SM = A.dataset, A.smote
DSN = {"ulb": "creditcard", "baf": "baf", "paysim": "paysim"}[DS]
O = {"ulb": lambda: pd.read_csv(HERE / "cache/ulb_oof_multi_by_seed.csv", index_col=0).oof_xgb,
     "baf": lambda: pd.read_csv(HERE / "cache/oof_by_seed.csv", index_col=0).oof_auprc_test,
     "paysim": lambda: pd.read_csv(HERE / "cache/paysim_oof_by_seed.csv", index_col=0).oof_lr}[DS]()
SEEDS = list(O.sort_values().index)  # hardest test draw at the top
P = pd.read_csv(B / "partitions.csv"); P = P[(P.dataset == DSN) & (P.condition == "noniid")].copy()
P["fr_share"] = P.n_minority / P.groupby("seed").n_minority.transform("sum")
P["syn"] = P.smote_synthetic.fillna(0)
P["fr_after"] = P.n_minority + P.syn
P["after_share"] = P.fr_after / P.groupby("seed").fr_after.transform("sum")
M = pd.read_csv(B / "metrics_long.csv")
M = M[(M.dataset == DSN) & (M.condition == "noniid")]
rk = M[M.smote == "none"].pivot_table(index="seed", columns="model", values="test_auprc").rank(ascending=False).astype(int)
rks = M[M.smote == "smote"].pivot_table(index="seed", columns="model", values="test_auprc").rank(ascending=False).astype(int)
SHOW = {"ulb": [("lr", "LR"), ("ffd", "FFD"), ("bert_fraud", "FT"), ("fedxgbllr", "FedXGBllr")],
        "baf": [("lr", "LR"), ("ffd", "FFD"), ("bert_fraud", "FT")],
        "paysim": [("lr", "LR"), ("svm", "SVM"), ("ffd", "FFD"), ("bert_fraud", "FT"), ("gbm", "GBM")]}[DS]
NAME = {"ulb": "ULB", "baf": "BAF", "paysim": "PaySim"}[DS]
if DS == "paysim" or SM:
    CW = pd.read_csv(B / "client_weights.csv")
    CW = CW[(CW.dataset == DSN) & (CW.condition == "noniid") & (CW.smote == ("smote" if SM else "none")) & (CW.model == "ffd")]
    CW = CW[CW["round"] == CW.groupby("seed")["round"].transform("max")]

BG, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
COL = ["#2a78d6", "#eb6834", "#2e9e6a", "#8a5cd1", "#c9a227"]
BARS = [("rows", "data_share"), ("real frauds", "fr_share")] + ([("frauds after SMOTE", "after_share")] if SM else [])
STEP = len(BARS) + 1
fig, ax = plt.subplots(figsize=(14 if (DS == "ulb" and not SM) else 15.5, (9.5 if DS == "ulb" else 10.5) * (1.3 if SM else 1)), facecolor=BG); ax.set_facecolor(BG)
yt, yl = [], []
for i, s in enumerate(SEEDS):
    g = P[P.seed == s].sort_values("client_id")
    fw = (g.fr_share * g.data_share).sum()
    for j, (lab, col) in enumerate(BARS):
        y = i * STEP + j
        left = 0.0
        for _, r in g.iterrows():
            w = r[col]
            ax.barh(y, w, left=left, height=0.86, color=COL[int(r.client_id)], edgecolor=BG, linewidth=1.5)
            txt = (f"{100*w:.0f}%" if j == 0 else f"{int(r.n_minority):,}" if j == 1
                   else f"{int(r.n_minority):,}+{int(r.syn):,}" if r.syn > 0 else f"{int(r.n_minority):,}")
            if w >= max(0.06, 0.0115 * len(txt)):  # only when the label fits inside its segment
                ax.text(left + w / 2, y, txt, ha="center", va="center", fontsize=8, color="white")
            left += w
        yt.append(y); yl.append(f"seed {s} · {lab}")
    lines = [f"fraud weight {fw:.2f}", "rank tanpa SMOTE: " + ", ".join(f"{lab} {rk.loc[s, m]}" for m, lab in SHOW)]
    if SM:
        a = g.loc[g.amp.idxmax()]
        lines += ["rank SMOTE: " + ", ".join(f"{lab} {rks.loc[s, m]}" for m, lab in SHOW),
                  f"most amplified: c{int(a.client_id)}, {int(a.n_minority):,} real + {int(a.syn):,} synth"
                  f" (amp {a.amp:,.0f}) on {100*a.data_share:.0f}% of rows"]
        sk = g[g.smote_branch == "skipped_sparse"]
        if len(sk):
            lines.append("no SMOTE (< 6 frauds): " + ", ".join(f"c{int(r.client_id)} ({int(r.n_minority)} fr, {100*r.data_share:.0f}% rows)"
                                                              for _, r in sk.iterrows()))
        if True:  # client FFD weights most under SMOTE
            cw = CW[CW.seed == s].set_index("client_id"); k = int(cw.weight.idxmax())
            lines.append(f"FFD's top client (SMOTE): c{k}, weight {cw.weight[k]:.2f} (local AUPRC {cw.local_auprc[k]:.2f})")
    elif DS == "baf":
        a = g.loc[g.amp.idxmax()]
        lines += [f"most amplified: c{int(a.client_id)}, {int(a.n_minority)} real + {int(a.smote_synthetic):,} synth"
                  f" (amp {a.amp:.0f}) on {100*a.data_share:.0f}% of rows",
                  "rank SMOTE: " + ", ".join(f"{lab} {rks.loc[s, m]}" for m, lab in SHOW)]
    if DS == "paysim" and not SM:
        cw = CW[CW.seed == s].set_index("client_id")
        k = int(cw.weight.idxmax())
        lines.append(f"FFD's top client: c{k}, {int(g.set_index('client_id').n_minority[k]):,} frauds, "
                     f"weight {cw.weight[k]:.2f} (local AUPRC {cw.local_auprc[k]:.2f})")
    hi = {"ulb": (1, 2, 5) if SM else (1, 7, 2024), "baf": (2, 3, 7, 42), "paysim": (2, 6, 7, 42)}[DS]
    ax.text(1.02, i * STEP + (len(BARS) - 1) / 2, "\n".join(lines),
            va="center", fontsize=9 if (DS == "ulb" and not SM) else 8.3, color=INK if s in hi else MUTED, transform=ax.get_yaxis_transform())
ax.set_yticks(yt, yl, fontsize=8.5); ax.invert_yaxis()
ax.set_xlim(0, 1); ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
for k in ("top", "right", "left"): ax.spines[k].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(handles=[Patch(color=c, label=f"client {k}") for k, c in enumerate(COL)], ncol=5, loc="lower left",
          bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9.5)
fig.suptitle(f"{NAME} Non-IID partitions{' with SMOTE' if SM else ''}: share of training rows vs share of training frauds per client\n"
             "(row bars: % of rows; fraud bars: fraud count" + ("; after-SMOTE bars: real+synthetic" if SM else "") + ". Seeds ordered hardest test draw at top. "
             "Fraud weight 0.20 = IID; lower = frauds on small clients)", x=0.01, ha="left", fontsize=11.5)
fig.tight_layout(rect=(0, 0, 0.86 if (DS == "ulb" and not SM) else 0.72, 0.95))
out = HERE / "figures" / f"{DS}_noniid_partition{'_smote' if SM else ''}.png"
fig.savefig(out, dpi=125, facecolor=BG); print("wrote", out)
