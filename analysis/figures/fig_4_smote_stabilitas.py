#!/usr/bin/env python3
"""Persentase AUPRC terhadap model terbaik per seed, tanpa SMOTE dan dengan
SMOTE (BAB 4 §4.1.2, <fig-4-smote-stabilitas>).

    python analysis/figures/fig_4_smote_stabilitas.py

Writes buku/resources/fig-4-smote-stabilitas.png. The measure of
<fig-4-stabilitas>, taken per seed instead of per seed-mean: a dot is a model's
test AUPRC in one (dataset, partition, SMOTE arm, seed) as a percentage of the
best test AUPRC among the six federated models in that same run group. Only the
5 federated blocks run both tanpa SMOTE and with SMOTE (PaySim and ULB IID and
Non-IID, BAF Non-IID), so each arm holds 5 x 10 seeds = 50 dots per model.
One column per model, in the order of <fig-4-stabilitas>; on the left the
tanpa SMOTE dots (hollow), on the right the SMOTE dots (filled), coloured by
dataset; a black bar marks each arm's median. Source: C.TEN_SEED_METRICS,
status ok.

Checks before drawing: 6 models in every run group, 50 dots per model and arm,
and the numbers §4.1.2 quotes (the minima for FFD, FT-Transformer and SVM, and
the five values below 40%, all FFD and FT-Transformer on BAF Non-IID with SMOTE).
"""

from __future__ import annotations

import numpy as np

import _common as C

OUT = "fig-4-smote-stabilitas.png"
ORDER = ["bert_fraud", "gbm", "fedxgbllr", "ffd", "lr", "svm"]  # as <fig-4-stabilitas>
DATASETS = ["paysim", "creditcard", "baf"]
COLORS = {"paysim": "#2a78d6", "creditcard": "#e8702a", "baf": "#2e9e6a"}
ARMS = {"none": -0.2, "smote": 0.2}
# minimum per model and arm, as §4.1.2 states
STATED = {("bert_fraud", "none"): "48.0", ("bert_fraud", "smote"): "30.0",
          ("ffd", "none"): "64.9", ("ffd", "smote"): "28.2", ("svm", "none"): "43.2"}
BELOW_40 = {("ffd", 2), ("ffd", 3), ("ffd", 42), ("bert_fraud", 2), ("bert_fraud", 42)}


def main() -> None:
    C.apply_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    m = C.read_csv(C.TEN_SEED_METRICS, ["seed", "dataset", "model", "condition", "smote",
                                        "status", "test_auprc"])
    m = m[(m.status == "ok") & (m.condition != "centralized") & m.model.isin(ORDER)
          & ~((m.dataset == "baf") & (m.condition == "iid"))].copy()
    grp = m.groupby(["dataset", "condition", "smote", "seed"])
    if not (grp.size() == len(ORDER)).all():
        C.fail(f"a run group in {C.TEN_SEED_METRICS} lacks one of the six federated models")
    m["pct"] = 100 * m.test_auprc / grp.test_auprc.transform("max")

    for k in ORDER:
        for arm in ARMS:
            g = m[(m.model == k) & (m.smote == arm)]
            if len(g) != 50:
                C.fail(f"{k}/{arm}: {len(g)} runs in {C.TEN_SEED_METRICS}, expected 50")
            if (k, arm) in STATED:
                got = C.half_up(g.pct.min(), 1)
                if got != STATED[(k, arm)]:
                    C.fail(f"{k}/{arm}: minimum {got}% but §4.1.2 states {STATED[(k, arm)]}%")
    low = m[m.pct < 40]
    if (set(zip(low.model, low.seed)) != BELOW_40
            or set(zip(low.dataset, low.condition, low.smote)) != {("baf", "noniid", "smote")}):
        C.fail(f"values below 40% differ from §4.1.2:\n{low}")

    rng = np.random.default_rng(C.SEED)  # fixed jitter: rebuilds are byte-identical
    fig, ax = plt.subplots(figsize=(C.TEXT_WIDTH_IN * 0.9, 3.4))
    for i, k in enumerate(ORDER):
        for arm, off in ARMS.items():
            g = m[(m.model == k) & (m.smote == arm)]
            for _, r in g.iterrows():
                c = COLORS[r.dataset]
                ax.scatter(i + off + rng.uniform(-0.09, 0.09), r.pct, s=13, zorder=3,
                           facecolors=c if arm == "smote" else "white", edgecolors=c, lw=0.8)
            ax.plot([i + off - 0.15, i + off + 0.15], [g.pct.median()] * 2,
                    color=C.INK, lw=1.6, zorder=4)
        if i:
            ax.axvline(i - 0.5, color=C.RULE, lw=0.6, zorder=0)

    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([C.label(C.MODEL_LABEL, k, "model") for k in ORDER])
    ax.set_xlim(-0.5, len(ORDER) - 0.5)
    ax.set_ylim(25, 102)
    ax.set_ylabel("Persentase AUPRC terhadap\nmodel terbaik (%)")
    ax.set_xlabel("Model")
    ax.yaxis.set_major_formatter(C.idn_formatter(0))
    ax.grid(axis="y", color=C.RULE, lw=0.4)
    ax.set_axisbelow(True)

    handles = [Line2D([], [], ls="", marker="o", ms=5, color=COLORS[d],
                      label=C.label(C.DATASET_LABEL, d, "dataset")) for d in DATASETS]
    handles += [
        Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=C.INK2, mew=0.8,
               label="Tanpa SMOTE (kiri)"),
        Line2D([], [], ls="", marker="o", ms=5, color=C.INK2, label="SMOTE (kanan)"),
        Line2D([], [], color=C.INK, lw=1.6, label="Median"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=6, frameon=False, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    C.save(fig, OUT)


if __name__ == "__main__":
    main()
