#!/usr/bin/env python3
"""Perubahan rata-rata AUPRC sepuluh seed akibat SMOTE pada pelatihan federated
(BAB 4 §4.2.3, <fig-4-smote-mean>). Replaces Tabel <tab-4-smote-dataset> (author,
2026-12-16); mean rather than median since 2026-12-16 (author), to match
<fig-4-iid-terpusat> / <fig-4-iid-noniid>.

    python analysis/figures/fig_4_smote_mean.py

Writes buku/resources/fig-4-smote-mean.png. Two panels, IID on top and Non-IID
below, in the lollipop design of <fig-4-iid-terpusat> / <fig-4-iid-noniid>: one
column per federated model (order of <fig-4-stabilitas>), one lollipop per
dataset. A lollipop is, as in <fig-4-iid-noniid>,
100 x (mean AUPRC with SMOTE / mean AUPRC tanpa SMOTE - 1) over the ten seeds, same
dataset, partition and model. BAF IID has no SMOTE run and is absent. Source: C.TEN_SEED_METRICS,
status ok.

Checks before drawing: ten paired seeds per cell, and the means §4.2.3 quotes.
"""

from __future__ import annotations

import _common as C

OUT = "fig-4-smote-mean.png"
ORDER = ["bert_fraud", "gbm", "fedxgbllr", "ffd", "lr", "svm"]  # as <fig-4-stabilitas>
COLORS = {"paysim": "#2a78d6", "creditcard": "#e8702a", "baf": "#2e9e6a"}
PANELS = [("iid", "IID", ["paysim", "creditcard"]),
          ("noniid", "Non-IID", ["paysim", "creditcard", "baf"])]
OFFSET = {2: {"paysim": -0.15, "creditcard": 0.15},
          3: {"paysim": -0.22, "creditcard": 0.0, "baf": 0.22}}
LABEL_FROM = 5.0
# (dataset, condition, model) -> mean change %, as §4.2.3 states
STATED = {("paysim", "iid", "ffd"): "9.9", ("paysim", "iid", "lr"): "5.7",
          ("creditcard", "iid", "lr"): "-0.5", ("creditcard", "iid", "svm"): "-0.6",
          ("creditcard", "iid", "gbm"): "16.0"}
BAF_NEGATIVE = {"ffd", "bert_fraud", "fedxgbllr", "lr", "svm"}  # mean change < 0 on BAF Non-IID


def main() -> None:
    C.apply_style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    m = C.read_csv(C.TEN_SEED_METRICS, ["seed", "dataset", "model", "condition", "smote",
                                        "status", "test_auprc"])
    m = m[(m.status == "ok") & (m.condition != "centralized") & m.model.isin(ORDER)]
    t = m.pivot_table(index=["dataset", "condition", "model", "seed"], columns="smote",
                      values="test_auprc").dropna()
    n = t.groupby(level=[0, 1, 2]).size()
    if len(n) != 30 or not (n == 10).all():
        C.fail(f"{C.TEN_SEED_METRICS}: expected 30 federated cells x 10 paired seeds")
    mean = t.groupby(level=[0, 1, 2]).mean()
    med = 100 * (mean.smote / mean["none"] - 1)

    for key, want in STATED.items():
        got = C.half_up(med[key], 1)
        if got != want:
            C.fail(f"{key}: mean change {got}% but §4.2.3 states {want}%; no figure written")
    neg = {k for k in ORDER if med[("baf", "noniid", k)] < 0}
    if neg != BAF_NEGATIVE:
        C.fail(f"BAF Non-IID negative mean changes {sorted(neg)}, §4.2.3 names {sorted(BAF_NEGATIVE)}")

    fig, axes = plt.subplots(2, 1, figsize=(C.TEXT_WIDTH_IN * 0.9, 4.9), sharex=True)
    lo, hi = float(med.min()), float(med.max())
    for ax, (cond, title, dss) in zip(axes, PANELS):
        ax.axhline(0, color=C.INK, lw=0.8, zorder=1)
        for i, k in enumerate(ORDER):
            for ds in dss:
                x, v = i + OFFSET[len(dss)][ds], float(med[(ds, cond, k)])
                ax.plot([x, x], [0, v], color=COLORS[ds], lw=1.6, zorder=2)
                ax.scatter(x, v, s=20, color=COLORS[ds], zorder=3)
                if abs(v) >= LABEL_FROM:
                    ax.annotate(C.idn(float(C.half_up(v, 1)), 1).replace("-", "−"), (x, v),
                                xytext=(0, 3 if v > 0 else -3), textcoords="offset points",
                                ha="center", va="bottom" if v > 0 else "top", fontsize=7,
                                color=COLORS[ds])
            if i:
                ax.axvline(i - 0.5, color=C.RULE, lw=0.6, zorder=0)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylim(min(-5, lo - 5), max(5, hi + 4))
        ax.yaxis.set_major_formatter(C.idn_formatter(0))
        ax.grid(axis="y", color=C.RULE, lw=0.4)
        ax.set_axisbelow(True)
        ax.set_ylabel("Perubahan rata-rata\nAUPRC (%)")
    axes[-1].set_xticks(range(len(ORDER)))
    axes[-1].set_xticklabels([C.label(C.MODEL_LABEL, k, "model") for k in ORDER])
    axes[-1].set_xlim(-0.5, len(ORDER) - 0.5)
    axes[-1].set_xlabel("Model")

    handles = [Line2D([], [], ls="", marker="o", ms=5, color=COLORS[d],
                      label=C.label(C.DATASET_LABEL, d, "dataset")) for d in COLORS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    C.save(fig, OUT)


if __name__ == "__main__":
    main()
