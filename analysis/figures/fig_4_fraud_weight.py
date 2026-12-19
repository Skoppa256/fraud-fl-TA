#!/usr/bin/env python3
"""Fraud weight partisi Non-IID dan peringkat AUPRC Non-IID tanpa SMOTE per seed
(BAB 4 §4.2.1, <fig-4-fraud-weight>). Replaces Tabel <tab-4-fraud-weight>.

    python analysis/figures/fig_4_fraud_weight.py

Writes buku/resources/fig-4-fraud-weight.png. One panel per federated model, in
the order of <fig-4-stabilitas>. A dot is one (dataset, seed): x is the fraud
weight of its Non-IID partition (@eq-3-fraud-weight: sum over clients of row
share x fraud share; 0,20 under IID), y is the model's rank of Non-IID tanpa
SMOTE test AUPRC among the ten seeds of that dataset (1 = best, 10 = worst).
The band left of 0,10 marks the low-fraud-weight partitions.

Fraud weight is recomputed from C.TEN_SEED_PARTITIONS (training rows per client
before SMOTE); AUPRC from C.TEN_SEED_METRICS (status ok).

Checks before drawing: ten seeds and five clients per dataset, the low seeds
and their values §4.2.1 quotes, FFD in the bottom three on every one of them,
PaySim's three lowest fraud weights = FFD's three lowest AUPRC, LR first and
second on PaySim seeds 6 and 7.
"""

from __future__ import annotations

import _common as C

OUT = "fig-4-fraud-weight.png"
ORDER = ["bert_fraud", "gbm", "fedxgbllr", "ffd", "lr", "svm"]  # as <fig-4-stabilitas>
DATASETS = ["paysim", "creditcard", "baf"]
COLORS = {"paysim": "#2a78d6", "creditcard": "#e8702a", "baf": "#2e9e6a"}
LOW = 0.10
STATED_LOW = {("paysim", 42): "0.045", ("baf", 2): "0.054", ("paysim", 6): "0.075",
              ("paysim", 7): "0.085", ("baf", 3): "0.086"}  # fraud weight < 0,10


def main() -> None:
    C.apply_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    p = C.read_csv(C.TEN_SEED_PARTITIONS, ["seed", "dataset", "condition", "client_id",
                                           "n_minority", "data_share"])
    p = p[(p.condition == "noniid") & p.dataset.isin(DATASETS)].copy()
    if not (p.groupby(["dataset", "seed"]).size() == 5).all() or p.groupby("dataset").seed.nunique().ne(10).any():
        C.fail(f"{C.TEN_SEED_PARTITIONS}: expected 5 clients x 10 seeds per dataset (noniid)")
    p["fr"] = p.n_minority / p.groupby(["dataset", "seed"]).n_minority.transform("sum")
    fw = (p.fr * p.data_share).groupby([p.dataset, p.seed]).sum()

    m = C.read_csv(C.TEN_SEED_METRICS, ["seed", "dataset", "model", "condition", "smote",
                                        "status", "test_auprc"])
    m = m[(m.status == "ok") & (m.condition == "noniid") & (m.smote == "none") & m.model.isin(ORDER)]
    auprc = m.pivot_table(index=["dataset", "seed"], columns="model", values="test_auprc")[ORDER]
    if auprc.isna().any().any() or len(auprc) != 30:
        C.fail(f"{C.TEN_SEED_METRICS}: Non-IID tanpa SMOTE is not complete (6 models x 30)")
    rank = auprc.groupby(level=0).rank(ascending=False, method="min")

    # --- checks against the prose ---
    low = {k: C.half_up(v, 3) for k, v in fw.items() if v < LOW}
    if low != STATED_LOW:
        C.fail(f"fraud weight < 0,10: {low}, but §4.2.1 states {STATED_LOW}")
    for key in STATED_LOW:
        if rank.loc[key, "ffd"] < 8:
            C.fail(f"FFD rank {rank.loc[key, 'ffd']} on {key}; §4.2.1 says bottom three")
    ps = fw.loc["paysim"]
    if set(ps.nsmallest(3).index) != set(auprc.loc["paysim", "ffd"].nsmallest(3).index):
        C.fail("PaySim: three lowest fraud weights are not FFD's three lowest AUPRC")
    if {rank.loc[("paysim", 6), "lr"], rank.loc[("paysim", 7), "lr"]} != {1, 2}:
        C.fail("PaySim seeds 6 and 7: LR is not first and second")

    fig, axes = plt.subplots(2, 3, figsize=(C.TEXT_WIDTH_IN, 4.4), sharex=True, sharey=True)
    xmax = float(fw.max()) + 0.03
    for ax, k in zip(axes.flat, ORDER):
        ax.axvspan(0, LOW, color="#ededeb", zorder=0)
        ax.axvline(0.20, color=C.INK2, lw=0.6, ls=":", zorder=1)
        for ds in DATASETS:
            ax.scatter(fw.loc[ds], rank.loc[ds, k], s=16, color=COLORS[ds], zorder=3,
                       edgecolors="white", lw=0.4)
        ax.set_title(C.label(C.MODEL_LABEL, k, "model"), fontsize=9)
        ax.set_xlim(0, xmax)
        ax.set_ylim(10.7, 0.3)  # rank 1 on top
        ax.set_yticks([1, 5, 10])
        ax.xaxis.set_major_formatter(C.idn_formatter(1))
        ax.grid(color=C.RULE, lw=0.4)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel("Fraud weight")
    for ax in axes[:, 0]:
        ax.set_ylabel("Peringkat AUPRC\n(1 = terbaik)")

    handles = [Line2D([], [], ls="", marker="o", ms=5, color=COLORS[d],
                      label=C.label(C.DATASET_LABEL, d, "dataset")) for d in DATASETS]
    handles += [Patch(color="#ededeb", label="Fraud weight < 0,10"),
                Line2D([], [], color=C.INK2, lw=0.6, ls=":", label="Fraud weight IID (0,20)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=5, frameon=False, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    C.save(fig, OUT)


if __name__ == "__main__":
    main()
