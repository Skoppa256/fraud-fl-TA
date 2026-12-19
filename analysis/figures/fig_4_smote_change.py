#!/usr/bin/env python3
"""Perubahan AUPRC akibat SMOTE per seed (BAB 4 §4.1.2, <fig-4-smote-change>).

    python analysis/figures/fig_4_smote_change.py

Writes buku/resources/fig-4-smote-change.png. A dot plot in the layout of
<fig-4-stabilitas>: one column per federated model, in the same order (mean
rank, best on the left); one dot per (seed, paired block), i.e. 10 seeds x the
5 federated blocks run both tanpa SMOTE and with SMOTE (PaySim and ULB IID and
Non-IID, BAF Non-IID; BAF IID has no SMOTE run) = 50 dots, coloured by
dataset. A dot is 100 x (AUPRC with SMOTE / AUPRC tanpa SMOTE - 1) for the same
seed, dataset, partition and model. Source: C.TEN_SEED_METRICS, status ok.

Checks before drawing: 50 pairs per model, and the numbers §4.1.2 quotes
(worst change per model, the drops below -20% and their blocks and seeds, the
FFD and FT-Transformer medians).
"""

from __future__ import annotations

import numpy as np

import _common as C

OUT = "fig-4-smote-change.png"
ORDER = ["bert_fraud", "gbm", "fedxgbllr", "ffd", "lr", "svm"]  # as <fig-4-stabilitas>
DATASETS = ["paysim", "creditcard", "baf"]
COLORS = {"paysim": "#2a78d6", "creditcard": "#e8702a", "baf": "#2e9e6a"}
OFFSET = {"paysim": -0.22, "creditcard": 0.0, "baf": 0.22}
WORST = {"ffd": "-70.9", "bert_fraud": "-70.7", "lr": "-30.5", "fedxgbllr": "-19.8",
         "svm": "-11.9", "gbm": "-0.8"}           # as §4.1.2 states
MEDIAN = {"ffd": "2.2", "bert_fraud": "3.5"}
BIG_DROPS = {("ffd", 2), ("ffd", 3), ("ffd", 42), ("bert_fraud", 2), ("bert_fraud", 3),
             ("bert_fraud", 42), ("lr", 42)}       # below -20%, all BAF Non-IID


def main() -> None:
    C.apply_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    m = C.read_csv(C.TEN_SEED_METRICS, ["seed", "dataset", "model", "condition", "smote",
                                        "status", "test_auprc"])
    m = m[(m.status == "ok") & (m.condition != "centralized") & m.model.isin(ORDER)]
    P = m.pivot_table(index=["dataset", "condition", "model", "seed"], columns="smote",
                      values="test_auprc").dropna().reset_index()
    P["chg"] = 100 * (P["smote"] / P["none"] - 1)
    for k in ORDER:
        g = P[P.model == k]
        if len(g) != 50:
            C.fail(f"{k}: {len(g)} seed pairs with and without SMOTE in {C.TEN_SEED_METRICS}, "
                   f"expected 50")
        if C.half_up(g.chg.min(), 1) != WORST[k]:
            C.fail(f"{k}: worst change {g.chg.min():.2f}% but §4.1.2 states {WORST[k]}%")
        if k in MEDIAN and C.half_up(g.chg.median(), 1) != MEDIAN[k]:
            C.fail(f"{k}: median change {g.chg.median():.2f}% but §4.1.2 states {MEDIAN[k]}%")
    big = P[P.chg < -20]
    if set(zip(big.model, big.seed)) != BIG_DROPS or set(zip(big.dataset, big.condition)) != {("baf", "noniid")}:
        C.fail(f"drops below -20% differ from §4.1.2:\n{big}")

    rng = np.random.default_rng(C.SEED)  # fixed jitter: rebuilds are byte-identical
    fig, ax = plt.subplots(figsize=(C.TEXT_WIDTH_IN * 0.9, 3.3))
    ax.axhline(0, color=C.INK2, lw=0.8, zorder=1)
    for i, k in enumerate(ORDER):
        g = P[P.model == k]
        for _, r in g.iterrows():
            ax.scatter(i + OFFSET[r.dataset] + rng.uniform(-0.06, 0.06), r.chg, s=14,
                       color=COLORS[r.dataset], edgecolors="white", lw=0.4, zorder=3)

    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([C.label(C.MODEL_LABEL, k, "model") for k in ORDER])
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    ax.set_xlabel("Model")
    ax.set_ylabel("Perubahan AUPRC\nakibat SMOTE (%)")
    ax.yaxis.set_major_formatter(C.idn_formatter(0))
    ax.grid(axis="y", color=C.RULE, lw=0.4)
    ax.set_axisbelow(True)

    handles = [Line2D([], [], ls="", marker="o", ms=5.5, color=COLORS[d],
                      label=C.label(C.DATASET_LABEL, d, "dataset")) for d in DATASETS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=3, frameon=False, handletextpad=0.4, columnspacing=1.4)
    fig.tight_layout()
    C.save(fig, OUT)


if __name__ == "__main__":
    main()
