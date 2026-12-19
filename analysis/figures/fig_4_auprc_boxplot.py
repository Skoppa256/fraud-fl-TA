#!/usr/bin/env python3
"""Boxplot AUPRC test seluruh run per dataset (BAB 4 §4.1.1,
<fig-4-auprc-boxplot>).

    python analysis/figures/fig_4_auprc_boxplot.py

Writes buku/resources/fig-4-auprc-boxplot.png.

Source: the ten-seed bundle with SVM v2 (C.TEN_SEED_METRICS), the 960 rows
with status ok, read only. One box per dataset over every executed run: all
models (XGBoost included), all three conditions (Terpusat, IID, Non-IID), both
arms (SMOTE, tanpa SMOTE) and all ten seeds. The individual runs are drawn over
the box, because PaySim is bimodal (GBM and FedXGBllr near 0,996, the rest near
0,6) and a box alone hides that.

The prevalence in each x label is the training-set fraud rate from
C.TEN_SEED_PARTITIONS (IID clients summed; the 70/15/15 split is stratified, so
it equals the test-set rate, the "batas bawah" the prose divides by). It must
agree across the ten seeds to four decimals, or the script stops.
"""

from __future__ import annotations

import numpy as np

import _common as C

N_RUNS = 960
OUT = "fig-4-auprc-boxplot.png"


def pct_label(p: float) -> str:
    """Fraud rate as a percentage with at most two decimals and no trailing
    zero, Indonesian style: 0.00129 -> '0,13%', 0.01103 -> '1,1%'."""
    s = C.idn(100 * p, 2).rstrip("0").rstrip(",")
    return f"{s}%"


def main() -> None:
    C.apply_style()
    import matplotlib.pyplot as plt

    src = C.TEN_SEED_METRICS
    df = C.read_csv(src, ["seed", "dataset", "model", "condition", "smote",
                          "status", "test_auprc"])
    df = df[df["status"] == "ok"]
    if len(df) != N_RUNS:
        C.fail(f"expected {N_RUNS} runs with status ok in {src}, found {len(df)}")
    unknown = set(df["dataset"]) - set(C.DATASET_ORDER)
    if unknown:
        C.fail(f"unknown dataset code(s) {sorted(unknown)} in {src}")
    if df["test_auprc"].isna().any() or not df["test_auprc"].between(0, 1).all():
        C.fail(f"test_auprc outside [0, 1] or missing in {src}")

    part = C.read_csv(C.TEN_SEED_PARTITIONS, ["seed", "dataset", "condition",
                                              "n_total", "n_minority"])
    part = part[part["condition"] == "iid"]
    if part.empty:
        C.fail(f"no IID partition rows in {C.TEN_SEED_PARTITIONS}")
    rate = part.groupby(["dataset", "seed"])[["n_minority", "n_total"]].sum()
    rate = (rate["n_minority"] / rate["n_total"]).round(4)

    datasets = [d for d in C.DATASET_ORDER if d in set(df["dataset"])]
    values, labels = [], []
    for d in datasets:
        g = df[df["dataset"] == d]
        if d not in rate.index.get_level_values(0):
            C.fail(f"no IID partition for {d} in {C.TEN_SEED_PARTITIONS}")
        prev = float(C.one(rate.loc[d], f"training fraud rate for {d}"))
        values.append(g["test_auprc"].to_numpy(float))
        labels.append(f"{C.label(C.DATASET_LABEL, d, 'dataset')}\n({pct_label(prev)})")

    _fill, edge, dark = C.TINTS[0]
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    pos = np.arange(1, len(datasets) + 1)
    ax.boxplot(values, positions=pos, widths=0.5, showfliers=False,
               patch_artist=True,
               boxprops=dict(facecolor=_fill, edgecolor=edge, linewidth=1.0),
               whiskerprops=dict(color=edge, linewidth=1.0),
               capprops=dict(color=edge, linewidth=1.0),
               medianprops=dict(color=dark, linewidth=1.6))

    rng = np.random.default_rng(C.SEED)  # fixed jitter: rebuilds are byte-identical
    for x, v in zip(pos, values):
        ax.scatter(x + rng.uniform(-0.14, 0.14, len(v)), v, s=4, color=C.INK2,
                   alpha=0.4, linewidths=0, zorder=3)

    ax.set_xticks(pos)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Dataset (rasio fraud)")
    ax.set_ylabel("AUPRC test")
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(C.idn_formatter(1))
    ax.grid(axis="y", color=C.RULE, linewidth=0.5)
    ax.set_axisbelow(True)

    C.save(fig, OUT)


if __name__ == "__main__":
    main()
