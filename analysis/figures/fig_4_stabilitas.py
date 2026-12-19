#!/usr/bin/env python3
"""Persentase AUPRC terhadap model terbaik pada setiap blok federated (BAB 4
§4.1.2, <fig-4-stabilitas>).

    python analysis/figures/fig_4_stabilitas.py

Writes buku/resources/fig-4-stabilitas.png. A dot plot: one column per
federated model, ordered by mean rank (Tabel <tab-4-mean-rank>, best on the
left); in each column one dot per federated block (11: dataset x IID/Non-IID x
SMOTE arm; BAF IID has no SMOTE arm), coloured by dataset and grouped side by
side per dataset; a black bar marks the model's mean over the 11 blocks.

A dot is the model's seed-mean AUPRC in that block as a percentage of the best
seed-mean AUPRC among the six federated models in the block, recomputed from
v2 ranking/block_scores.csv. Checks before drawing: the mean ranks equal
ranking/rank_summary.csv (scope B), and each model's worst block equals the
value §4.1.2 states.
"""

from __future__ import annotations

import numpy as np

import _common as C

OUT = "fig-4-stabilitas.png"
RANKING = C.TEN_SEED_BUNDLE.parents[1] / "ranking"
MODELS = ["lr", "svm", "gbm", "ffd", "bert_fraud", "fedxgbllr"]
DATASETS = ["paysim", "creditcard", "baf"]
COLORS = {"paysim": "#2a78d6", "creditcard": "#e8702a", "baf": "#2e9e6a"}
OFFSET = {"paysim": -0.22, "creditcard": 0.0, "baf": 0.22}
WORST = {"lr": 63.8, "svm": 58.7, "gbm": 80.6, "ffd": 76.2, "bert_fraud": 77.8,
         "fedxgbllr": 90.3}  # worst-block %, as §4.1.2 states
N_BLOCKS = 11


def main() -> None:
    C.apply_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    bs = C.read_csv(RANKING / "block_scores.csv", ["block", "entry", "seed_mean"])
    bs = bs[~bs["block"].str.contains("/centralized/") & bs["entry"].isin(MODELS)]
    S = bs.pivot_table(index="block", columns="entry", values="seed_mean")[MODELS]
    if len(S) != N_BLOCKS or S.isna().any().any():
        C.fail(f"expected {N_BLOCKS} complete federated blocks in "
               f"{RANKING / 'block_scores.csv'}, found {len(S)}")
    pct = 100 * S.div(S.max(axis=1), axis=0)
    rank = S.rank(axis=1, ascending=False, method="average").mean()

    rs = C.read_csv(RANKING / "rank_summary.csv", ["scope", "entry", "n_blocks", "mean_rank"])
    rs = rs[rs["scope"] == "B"].set_index("entry")
    for k in MODELS:
        if int(rs.loc[k, "n_blocks"]) != N_BLOCKS or abs(rs.loc[k, "mean_rank"] - rank[k]) > 1e-9:
            C.fail(f"{k}: mean rank {rank[k]} disagrees with rank_summary.csv scope B")
        got = float(C.half_up(pct[k].min(), 1))
        if got != WORST[k]:
            C.fail(f"{k}: worst block {got}% but §4.1.2 states {WORST[k]}%; no figure written")
    order = sorted(MODELS, key=lambda k: rank[k])
    ds_of = {b: b.split("/")[0] for b in S.index}
    if set(ds_of.values()) != set(DATASETS):
        C.fail(f"unexpected datasets in the blocks: {sorted(set(ds_of.values()))}")

    rng = np.random.default_rng(C.SEED)  # fixed jitter: rebuilds are byte-identical
    fig, ax = plt.subplots(figsize=(C.TEXT_WIDTH_IN * 0.9, 3.3))
    for i, k in enumerate(order):
        for b in S.index:
            d = ds_of[b]
            ax.scatter(i + OFFSET[d] + rng.uniform(-0.05, 0.05), pct.loc[b, k], s=20,
                       color=COLORS[d], edgecolors="white", lw=0.5, zorder=3)
        ax.plot([i - 0.36, i + 0.36], [pct[k].mean()] * 2, color=C.INK, lw=1.6, zorder=4)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([C.label(C.MODEL_LABEL, k, "model") for k in order])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(55, 102)
    ax.set_ylabel("Persentase AUPRC terhadap\nmodel terbaik (%)")
    ax.set_xlabel("Model")
    ax.yaxis.set_major_formatter(C.idn_formatter(0))
    ax.grid(axis="y", color=C.RULE, lw=0.4)
    ax.set_axisbelow(True)

    handles = [Line2D([], [], ls="", marker="o", ms=5.5, color=COLORS[d],
                      label=C.label(C.DATASET_LABEL, d, "dataset")) for d in DATASETS]
    handles.append(Line2D([], [], color=C.INK, lw=1.6, label="Rata-rata 11 blok"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=4, frameon=False, handletextpad=0.4, columnspacing=1.4)
    fig.tight_layout()
    C.save(fig, OUT)


if __name__ == "__main__":
    main()
