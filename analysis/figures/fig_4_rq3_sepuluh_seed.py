#!/usr/bin/env python3
"""BAB 4 §4.3 over the ten seeds (2026-12-16 draft): three figures.

    python analysis/figures/fig_4_rq3_sepuluh_seed.py

Writes buku/resources/
  fig-4-rq3-model.png  <fig-4-rq3-model>  weighted between-client rank correlation of
                       every main federated cell (66 per seed x 10 seeds), one column per
                       model ordered by mean, dots coloured by dataset, mean marked.
  fig-4-rq3-noniid.png       <fig-4-rq3-noniid>        per model and dataset, % change of the
  fig-4-rq3-noniid-smote.png <fig-4-rq3-noniid-smote>  ten-seed mean correlation Non-IID vs IID,
                       tanpa SMOTE and SMOTE, in the design of <fig-4-iid-noniid> (author,
                       2026-12-16). Was one per-seed figure, then one two-panel figure.
  fig-4-rq3-smote.png  <fig-4-rq3-smote>  per model, % change of the ten-seed mean correlation
                       with SMOTE vs tanpa SMOTE, IID and Non-IID panels, in the design of
                       <fig-4-smote-mean> (author, 2026-12-16).
  fig-4-rq3-rank.png   <fig-4-rq3-rank>   per model, mean correlation against the mean
                       AUPRC rank of <tab-4-mean-rank> (11 federated blocks).

Cells, SVM v2 and the pairing come from analysis/rq3_ten_seeds.py, which checks
every number §4.3 quotes; this script checks the values it draws against the same
STATED table and draws nothing if one disagrees.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import _common as C

sys.path.insert(0, str(C.PROJECT_ROOT / "analysis"))
import rq3_ten_seeds as R  # noqa: E402

COLORS = {"paysim": "#2a78d6", "creditcard": "#e8702a", "baf": "#2e9e6a"}
DATASETS = ["paysim", "creditcard", "baf"]
RANKING = C.TEN_SEED_BUNDLE.parents[1] / "ranking"
LABEL_FROM = 5.0  # %, as <fig-4-iid-noniid>
ORDER_4_12 = ["bert_fraud", "gbm", "fedxgbllr", "ffd", "lr", "svm"]  # model order of <fig-4-iid-noniid>
# (arm, model, dataset) -> % change Non-IID vs IID, ten-seed means, checked before drawing
STATED_NONIID = {("none", "gbm", "creditcard"): "14.4", ("none", "gbm", "paysim"): "10.3",
                 ("none", "svm", "baf"): "9.9", ("none", "fedxgbllr", "paysim"): "-4.8",
                 ("smote", "svm", "paysim"): "-2.5"}
# (dataset, condition, model) -> % change with SMOTE vs tanpa SMOTE, ten-seed means, as §4.3.2 states
STATED_SMOTE = {("creditcard", "iid", "gbm"): "27.5", ("paysim", "iid", "gbm"): "13.9",
                ("creditcard", "dirichlet", "gbm"): "11.8", ("baf", "dirichlet", "bert_fraud"): "-7.8",
                ("paysim", "iid", "fedxgbllr"): "-5.8", ("creditcard", "dirichlet", "bert_fraud"): "-3.9",
                ("creditcard", "iid", "bert_fraud"): "-3.5"}
MEAN_RANK = {"bert_fraud": 2.09, "gbm": 2.55, "fedxgbllr": 2.64, "ffd": 3.36,
             "lr": 4.73, "svm": 5.64}  # as <tab-4-mean-rank> prints


def legend_handles():
    from matplotlib.lines import Line2D
    return [Line2D([], [], ls="", marker="o", ms=5, color=COLORS[d],
                   label=C.label(C.DATASET_LABEL, d, "dataset")) for d in DATASETS]


def fig_model(d, plt):
    mean = d.groupby("model").weighted_between.mean()
    for k, want in R.STATED["model_mean"].items():
        if R.r3(mean[k]) != want:
            C.fail(f"{k}: mean {R.r3(mean[k])}, §4.3 states {want}; no figure written")
    order = list(mean.sort_values(ascending=False).index)
    offset = {"paysim": -0.22, "creditcard": 0.0, "baf": 0.22}
    rng = np.random.default_rng(C.SEED)
    fig, ax = plt.subplots(figsize=(C.TEXT_WIDTH_IN * 0.9, 3.4))
    for i, k in enumerate(order):
        for ds in DATASETS:
            v = d[(d.model == k) & (d.dataset == ds)].weighted_between.to_numpy()
            ax.scatter(i + offset[ds] + rng.uniform(-0.06, 0.06, len(v)), v, s=9,
                       color=COLORS[ds], alpha=0.75, lw=0, zorder=3)
        ax.plot([i - 0.36, i + 0.36], [mean[k]] * 2, color=C.INK, lw=1.6, zorder=4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([C.label(C.MODEL_LABEL, k, "model") for k in order])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("Korelasi peringkat berbobot\nantar client")
    ax.set_xlabel("Model")
    ax.yaxis.set_major_formatter(C.idn_formatter(1))
    ax.grid(axis="y", color=C.RULE, lw=0.4)
    ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    h = legend_handles() + [Line2D([], [], color=C.INK, lw=1.6, label="Rata-rata")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4,
               frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    return fig


def noniid_change(d):
    """(arm, model, dataset) -> 100 x (mean Non-IID / mean IID - 1) of the weighted
    correlation over the ten seeds, the formula of <fig-4-iid-noniid>. Cross-checked
    against the pairs in results/rq3_seed_direction/deltas.csv."""
    m = d.groupby(["arm", "model", "dataset", "condition"]).weighted_between.mean().unstack()
    pct = (100 * (m["dirichlet"] / m["iid"] - 1)).dropna()
    dl = C.read_csv(R.DIRECTION / "deltas.csv", ["seed", "dataset", "model", "arm", "tier",
                                                  "svm_version", "stat_IID", "stat_Dirichlet",
                                                  "status"])
    dl = dl[(dl.tier == "main") & (dl.svm_version.isna() | (dl.svm_version == "v2"))
            & (dl.status == "ok")]
    if (dl.groupby("seed").size() != 30).any():
        C.fail(f"{R.DIRECTION / 'deltas.csv'}: expected 30 main pairs per seed")
    g = dl.groupby(["arm", "model", "dataset"])[["stat_IID", "stat_Dirichlet"]].mean()
    again = 100 * (g.stat_Dirichlet / g.stat_IID - 1)
    if len(again) != len(pct) or (again - pct.reindex(again.index)).abs().max() > 0.05:
        C.fail("deltas.csv and shap_summary_v2.csv disagree on the Non-IID vs IID change")
    for key, want in STATED_NONIID.items():
        if C.half_up(float(pct[key]), 1) != want:
            C.fail(f"{key}: change {float(pct[key]):.2f}%, expected {want}%; no figure written")
    return pct


def fig_change(pct, arm, plt):
    """One panel in the design of <fig-4-iid-noniid> (fig_4_partisi_change.py draw)."""
    from matplotlib.lines import Line2D
    dss = DATASETS if arm == "none" else ["paysim", "creditcard"]   # BAF has no SMOTE arm
    off = {3: {"paysim": -0.22, "creditcard": 0.0, "baf": 0.22},
           2: {"paysim": -0.11, "creditcard": 0.11}}[len(dss)]
    fig, ax = plt.subplots(figsize=(C.TEXT_WIDTH_IN * 0.9, 3.2))
    ax.axhline(0, color=C.INK, lw=0.8, zorder=1)
    for i, k in enumerate(ORDER_4_12):
        for ds in dss:
            x, v = i + off[ds], float(pct[(arm, k, ds)])
            ax.plot([x, x], [0, v], color=COLORS[ds], lw=1.6, zorder=2)
            ax.scatter(x, v, s=22, color=COLORS[ds], zorder=3)
            if abs(v) >= LABEL_FROM:
                ax.annotate(C.idn(float(C.half_up(v, 1)), 1).replace("-", "\u2212"), (x, v),
                            xytext=(0, 4 if v > 0 else -4), textcoords="offset points",
                            ha="center", va="bottom" if v > 0 else "top", fontsize=7.5,
                            color=COLORS[ds])
        if i:
            ax.axvline(i - 0.5, color=C.RULE, lw=0.6, zorder=0)
    ax.set_xticks(range(len(ORDER_4_12)))
    ax.set_xticklabels([C.label(C.MODEL_LABEL, k, "model") for k in ORDER_4_12])
    ax.set_xlim(-0.5, len(ORDER_4_12) - 0.5)
    allv = pct.to_numpy()   # one Y scale for both arms, so the two figures compare by eye
    ax.set_ylim(min(-5, allv.min() - 4), max(5, allv.max() + 4))
    ax.set_ylabel("Perubahan rata-rata korelasi\nberbobot Non-IID terhadap IID (%)")
    ax.set_xlabel("Model")
    ax.yaxis.set_major_formatter(C.idn_formatter(0))
    ax.grid(axis="y", color=C.RULE, lw=0.4)
    ax.set_axisbelow(True)
    handles = [Line2D([], [], ls="", marker="o", ms=5, color=COLORS[ds],
                      label=C.label(C.DATASET_LABEL, ds, "dataset")) for ds in dss]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=len(dss), frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    return fig


def smote_change(d):
    """(dataset, condition, model) -> 100 x (mean with SMOTE / mean tanpa SMOTE - 1) of the
    weighted correlation over the ten seeds, the formula of <fig-4-smote-mean>."""
    m = d.groupby(["dataset", "condition", "model", "arm"]).weighted_between.mean().unstack().dropna()
    if len(m) != 30:
        C.fail(f"expected 30 SMOTE pairs (as <fig-4-smote-mean>), found {len(m)}")
    pct = 100 * (m.smote / m["none"] - 1)
    for key, want in STATED_SMOTE.items():
        if C.half_up(float(pct[key]), 1) != want:
            C.fail(f"{key}: change {float(pct[key]):.2f}%, §4.3.2 states {want}%; no figure written")
    return pct


def fig_smote(pct, plt):
    """Two panels, IID over Non-IID, in the design of <fig-4-smote-mean> (author, 2026-12-16)."""
    panels = [("iid", "IID", ["paysim", "creditcard"]),
              ("dirichlet", "Non-IID", ["paysim", "creditcard", "baf"])]
    off = {2: {"paysim": -0.15, "creditcard": 0.15},
           3: {"paysim": -0.22, "creditcard": 0.0, "baf": 0.22}}
    fig, axes = plt.subplots(2, 1, figsize=(C.TEXT_WIDTH_IN * 0.9, 4.9), sharex=True)
    lo, hi = float(pct.min()), float(pct.max())
    for ax, (cond, title, dss) in zip(axes, panels):
        ax.axhline(0, color=C.INK, lw=0.8, zorder=1)
        for i, k in enumerate(ORDER_4_12):
            for ds in dss:
                x, v = i + off[len(dss)][ds], float(pct[(ds, cond, k)])
                ax.plot([x, x], [0, v], color=COLORS[ds], lw=1.6, zorder=2)
                ax.scatter(x, v, s=20, color=COLORS[ds], zorder=3)
                if abs(v) >= LABEL_FROM:
                    ax.annotate(C.idn(float(C.half_up(v, 1)), 1).replace("-", "\u2212"), (x, v),
                                xytext=(0, 3 if v > 0 else -3), textcoords="offset points",
                                ha="center", va="bottom" if v > 0 else "top", fontsize=7,
                                color=COLORS[ds])
            if i:
                ax.axvline(i - 0.5, color=C.RULE, lw=0.6, zorder=0)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylim(min(-5, lo - 5), max(5, hi + 5))
        ax.yaxis.set_major_formatter(C.idn_formatter(0))
        ax.grid(axis="y", color=C.RULE, lw=0.4)
        ax.set_axisbelow(True)
        ax.set_ylabel("Perubahan rata-rata\nkorelasi berbobot (%)")
    axes[-1].set_xticks(range(len(ORDER_4_12)))
    axes[-1].set_xticklabels([C.label(C.MODEL_LABEL, k, "model") for k in ORDER_4_12])
    axes[-1].set_xlim(-0.5, len(ORDER_4_12) - 0.5)
    axes[-1].set_xlabel("Model")
    fig.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.5, 0.02),
               ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    return fig


def fig_rank(d, plt):
    bs = C.read_csv(RANKING / "block_scores.csv", ["block", "entry", "seed_mean"])
    bs = bs[~bs["block"].str.contains("/centralized/") & bs["entry"].isin(R.MODELS)]
    S = bs.pivot_table(index="block", columns="entry", values="seed_mean")[R.MODELS]
    if len(S) != 11 or S.isna().any().any():
        C.fail(f"expected 11 complete federated blocks in {RANKING / 'block_scores.csv'}")
    rank = S.rank(axis=1, ascending=False, method="average").mean()
    for k, want in MEAN_RANK.items():
        if round(rank[k] + 1e-12, 2) != want:
            C.fail(f"{k}: mean rank {rank[k]:.4f}, <tab-4-mean-rank> prints {want}")
    mean = d.groupby("model").weighted_between.mean()
    fig, ax = plt.subplots(figsize=(C.TEXT_WIDTH_IN * 0.7, 3.2))
    for k in R.MODELS:
        ax.scatter(rank[k], mean[k], s=30, color=C.INK, zorder=3)
        ax.annotate(C.label(C.MODEL_LABEL, k, "model"), (rank[k], mean[k]),
                    xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xlim(1, 6.2)
    ax.set_ylim(0.92, 0.985)
    ax.set_xlabel("Rata-rata peringkat AUPRC (1 = terbaik)")
    ax.set_ylabel("Rata-rata korelasi peringkat\nberbobot antar client")
    ax.xaxis.set_major_formatter(C.idn_formatter(0))
    ax.yaxis.set_major_formatter(C.idn_formatter(2))
    ax.grid(color=C.RULE, lw=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def main() -> None:
    C.apply_style()
    import matplotlib.pyplot as plt

    d = R.load(read=lambda p: C.read_csv(p, ["dataset", "model", "condition", "arm", "bg",
                                             "explainer", "status", "weighted_between"]))
    figs = [("fig-4-rq3-model.png", lambda: fig_model(d, plt)),
            ("fig-4-rq3-noniid.png", lambda: fig_change(noniid_change(d), "none", plt)),
            ("fig-4-rq3-noniid-smote.png", lambda: fig_change(noniid_change(d), "smote", plt)),
            ("fig-4-rq3-smote.png", lambda: fig_smote(smote_change(d), plt)),
            ("fig-4-rq3-rank.png", lambda: fig_rank(d, plt))]
    built = [(name, make()) for name, make in figs]   # every check before any file is written
    sources = dict(C._SOURCES)   # each PNG records every input the script read
    for name, fig in built:
        C._SOURCES.update(sources)
        C.save(fig, name)


if __name__ == "__main__":
    main()
