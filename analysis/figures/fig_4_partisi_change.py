#!/usr/bin/env python3
"""Perubahan rata-rata AUPRC antar kondisi pelatihan, tanpa SMOTE (BAB 4 §4.2.1).

    python analysis/figures/fig_4_partisi_change.py

Writes two PNGs of the same design into buku/resources/:

- fig-4-iid-terpusat.png (<fig-4-iid-terpusat>): IID relative to terpusat,
  100 x (mean IID AUPRC / mean terpusat AUPRC - 1). FedXGBllr has no terpusat
  run of its own; it is compared with XGBoost terpusat, as §4.2.1 does.
- fig-4-iid-noniid.png (<fig-4-iid-noniid>): Non-IID relative to IID,
  100 x (mean Non-IID AUPRC / mean IID AUPRC - 1).

Means are over the ten seeds, test AUPRC, tanpa SMOTE (C.TEN_SEED_METRICS,
status ok). One column per federated model in the order of <fig-4-stabilitas>,
one lollipop per dataset; changes of 5% or more are labelled.

Checks before drawing: ten seeds in every cell, and the numbers §4.2.1 quotes
(per-seed ULB differences, the LR/FFD bound, the four Non-IID changes).
"""

from __future__ import annotations

import _common as C

ORDER = ["bert_fraud", "gbm", "fedxgbllr", "ffd", "lr", "svm"]  # as <fig-4-stabilitas>
DATASETS = ["paysim", "creditcard", "baf"]
COLORS = {"paysim": "#2a78d6", "creditcard": "#e8702a", "baf": "#2e9e6a"}
OFFSET = {"paysim": -0.22, "creditcard": 0.0, "baf": 0.22}
LABEL_FROM = 5.0  # label a lollipop when |change| >= this many percent

# Non-IID vs IID changes (%) §4.2.1 quotes
STATED_NONIID = {("creditcard", "gbm"): "10.4", ("baf", "gbm"): "14.3",
                 ("baf", "svm"): "10.5", ("paysim", "bert_fraud"): "-10.2"}
# ULB per-seed IID - terpusat differences §4.2.1 quotes (model, comparator, seed) -> value
STATED_ULB = {("gbm", "gbm", 7): "-0.153", ("gbm", "gbm", 2024): "-0.147",
              ("fedxgbllr", "xgb", 7): "-0.153", ("fedxgbllr", "xgb", 2024): "-0.148",
              ("gbm", "gbm", 2): "-0.001"}
LR_FFD_SEED_MAX = "0.018"   # ULB, |IID - terpusat| per seed, LR and FFD
LR_FFD_MEAN_BOUND = 2.0     # % : "tidak pernah berbeda lebih dari 2%" on means


def main() -> None:
    C.apply_style()
    m = C.read_csv(C.TEN_SEED_METRICS, ["seed", "dataset", "model", "condition", "smote",
                                        "status", "test_auprc"])
    m = m[(m.status == "ok") & (m.smote == "none")]
    n = m.groupby(["dataset", "model", "condition"]).size()
    if not (n == 10).all():
        C.fail(f"a cell in {C.TEN_SEED_METRICS} has other than ten seeds:\n{n[n != 10]}")
    per = m.pivot_table(index=["dataset", "seed"], columns=["model", "condition"],
                        values="test_auprc")
    mean = m.groupby(["dataset", "model", "condition"]).test_auprc.mean()

    def central(ds, k):  # FedXGBllr has no terpusat run: XGBoost terpusat
        return mean[(ds, "xgb" if k == "fedxgbllr" else k, "centralized")]

    to_iid = {(ds, k): 100 * (mean[(ds, k, "iid")] / central(ds, k) - 1)
              for ds in DATASETS for k in ORDER}
    to_non = {(ds, k): 100 * (mean[(ds, k, "noniid")] / mean[(ds, k, "iid")] - 1)
              for ds in DATASETS for k in ORDER}

    # --- checks against the prose ---
    for key, want in STATED_NONIID.items():
        got = C.half_up(to_non[key], 1)
        if got != want:
            C.fail(f"Non-IID vs IID {key}: {got}% but §4.2.1 states {want}%")
    ulb = per.loc["creditcard"]
    for (k, ref, seed), want in STATED_ULB.items():
        got = C.half_up(ulb.loc[seed, (k, "iid")] - ulb.loc[seed, (ref, "centralized")], 3)
        if got != want:
            C.fail(f"ULB {k} vs {ref} terpusat seed {seed}: {got} but §4.2.1 states {want}")
    seed_max = max((ulb[(k, "iid")] - ulb[(k, "centralized")]).abs().max() for k in ("lr", "ffd"))
    if C.half_up(seed_max, 3) != LR_FFD_SEED_MAX:
        C.fail(f"ULB LR/FFD max |IID - terpusat| {seed_max} but §4.2.1 states {LR_FFD_SEED_MAX}")
    worst = max(abs(to_iid[(ds, k)]) for ds in DATASETS for k in ("lr", "ffd"))
    if worst >= LR_FFD_MEAN_BOUND:
        C.fail(f"LR/FFD mean IID vs terpusat differs by {worst:.2f}%, §4.2.1 says < 2%")

    sources = dict(C._SOURCES)  # save() clears them; both figures read the same CSV
    draw(to_iid, "fig-4-iid-terpusat.png", "Perubahan rata-rata AUPRC\nIID terhadap terpusat (%)")
    C._SOURCES.update(sources)
    draw(to_non, "fig-4-iid-noniid.png", "Perubahan rata-rata AUPRC\nNon-IID terhadap IID (%)")


def draw(change: dict, out: str, ylabel: str, note: str | None = None) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(C.TEXT_WIDTH_IN * 0.9, 3.2))
    ax.axhline(0, color=C.INK, lw=0.8, zorder=1)
    for i, k in enumerate(ORDER):
        for ds in DATASETS:
            x, v = i + OFFSET[ds], change[(ds, k)]
            ax.plot([x, x], [0, v], color=COLORS[ds], lw=1.6, zorder=2)
            ax.scatter(x, v, s=22, color=COLORS[ds], zorder=3)
            if abs(v) >= LABEL_FROM:
                ax.annotate(C.idn(float(C.half_up(v, 1)), 1).replace("-", "−"), (x, v),
                            xytext=(0, 4 if v > 0 else -4), textcoords="offset points",
                            ha="center", va="bottom" if v > 0 else "top", fontsize=7.5,
                            color=COLORS[ds])
        if i:
            ax.axvline(i - 0.5, color=C.RULE, lw=0.6, zorder=0)

    labels = [C.label(C.MODEL_LABEL, k, "model") for k in ORDER]
    if note:
        labels[ORDER.index("fedxgbllr")] += "*"
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.5, len(ORDER) - 0.5)
    lo, hi = min(change.values()), max(change.values())
    ax.set_ylim(min(-5, lo - 4), max(5, hi + 4))
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Model")
    ax.yaxis.set_major_formatter(C.idn_formatter(0))
    ax.grid(axis="y", color=C.RULE, lw=0.4)
    ax.set_axisbelow(True)
    if note:
        ax.text(0.99, 0.97, note, transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, color=C.INK2)

    handles = [Line2D([], [], ls="", marker="o", ms=5, color=COLORS[d],
                      label=C.label(C.DATASET_LABEL, d, "dataset")) for d in DATASETS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    C.save(fig, out)


if __name__ == "__main__":
    main()
