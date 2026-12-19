#!/usr/bin/env python3
"""Instance hardness kasus fraud per dataset (BAB 4 §4.1.3, <fig-4-ih>).

    python analysis/figures/fig_4_ih.py

Writes buku/resources/fig-4-ih.png. Two panels, one row per dataset and
diagnostic model (LR and XGBoost, the same two scorers on all three datasets):

(a) the frauds' instance hardness, IH = 1 - p(fraud) from the out-of-fold
    score (Smith et al. 2014 with |L| = 1; BAB 3 @eq-ih), as a 100% stacked
    bar over four bins: < 0,1 / 0,1-0,5 / 0,5-0,9 / >= 0,9;
(b) the share of frauds the same scorer detects at FPR 1%, i.e. scored above
    99% of legit rows.

Reads analysis/10seeds/cache/{paysim,ulb,baf}_oof_{lr,xgb}.npy (written by
analysis/10seeds/19, 12 and 28) and the labels from data/. Checks before
drawing: the frauds per dataset, and every percentage §4.1.3 quotes.
"""

from __future__ import annotations

import numpy as np

import _common as C
import _diag as D

OUT = "fig-4-ih.png"
PREFIX = {"paysim": "paysim_oof_", "creditcard": "ulb_oof_", "baf": "baf_oof_"}
FRAUDS = {"paysim": 8213, "creditcard": 492, "baf": 11029}
SCORERS = {"lr": "LR", "xgb": "XGBoost"}
BINS = [(0.0, 0.1, "< 0,1"), (0.1, 0.5, "0,1–0,5"), (0.5, 0.9, "0,5–0,9"), (0.9, 1.01, "≥ 0,9")]
BIN_COLORS = ["#2a78d6", "#9cc3ee", "#f4b88a", "#e8702a"]
# (dataset, scorer) -> values §4.1.3 quotes
STATED = {("paysim", "xgb"): {"bin0": "88.5", "fpr1": "99.8"},
          ("creditcard", "xgb"): {"bin0": "74.4", "fpr1": "89.6"},
          ("baf", "xgb"): {"gt09": "67.6", "fpr1": "25.7"},  # prose: "di atas 0,9"
          ("paysim", "lr"): {"fpr1": "81.8"},
          ("creditcard", "lr"): {"fpr1": "87.2"},
          ("baf", "lr"): {"fpr1": "22.7"}}


def main() -> None:
    C.apply_style()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rows = []  # (label, bin shares, fpr1 share)
    for ds in C.DATASET_ORDER:
        y = D.labels(ds)
        f = y == 1
        D.expect(f"{ds} frauds", int(f.sum()), FRAUDS[ds])
        for sc, sc_label in SCORERS.items():
            s = C.load_npy(C.TEN_SEED_DIAG / f"{PREFIX[ds]}{sc}.npy")
            if len(s) != len(y):
                C.fail(f"{PREFIX[ds]}{sc}.npy holds {len(s)} scores for {len(y)} rows")
            ih = 1 - s[f]
            shares = [100 * np.mean((ih >= lo) & (ih < hi)) for lo, hi, _ in BINS]
            fpr1 = 100 * np.mean(s[f] > np.quantile(s[~f], 0.99))
            got = {f"bin{i}": C.half_up(v, 1) for i, v in enumerate(shares)}
            got.update(gt09=C.half_up(100 * np.mean(ih > 0.9), 1), fpr1=C.half_up(fpr1, 1))
            for k, want in STATED.get((ds, sc), {}).items():
                D.expect(f"{ds}/{sc} {k}", got[k], want)
            rows.append((f"{C.label(C.DATASET_LABEL, ds, 'dataset')} ({sc_label})", shares, fpr1))

    fig, (a, b) = plt.subplots(1, 2, figsize=(C.TEXT_WIDTH_IN, 2.9),
                               gridspec_kw={"width_ratios": [2.3, 1]}, sharey=True)
    ypos = np.array([7.0, 6.0, 4.0, 3.0, 1.0, 0.0])  # a gap between datasets
    for (lab, shares, fpr1), yy in zip(rows, ypos):
        left = 0.0
        for v, col in zip(shares, BIN_COLORS):
            a.barh(yy, v, left=left, color=col, height=0.75, edgecolor="white", lw=0.5)
            if v >= 7:
                a.text(left + v / 2, yy, C.idn(v, 0), ha="center", va="center", fontsize=7.5,
                       color="white" if col in (BIN_COLORS[0], BIN_COLORS[3]) else C.INK)
            left += v
        b.barh(yy, fpr1, color=C.INK2, height=0.75)
        b.text(fpr1 + 2, yy, C.idn(fpr1, 1), va="center", fontsize=7.5, color=C.INK)

    a.set_yticks(ypos)
    a.set_yticklabels([r[0] for r in rows])
    a.set_xlim(0, 100)
    a.set_xlabel("Persentase kasus fraud (%)")
    a.set_title("(a) Instance hardness kasus fraud", fontsize=9)
    b.set_xlim(0, 118)
    b.set_xticks([0, 25, 50, 75, 100])
    b.set_xlabel("Persentase kasus fraud (%)")
    b.set_title("(b) Terdeteksi pada FPR 1%", fontsize=9)
    for ax in (a, b):
        ax.xaxis.set_major_formatter(C.idn_formatter(0))
        ax.tick_params(axis="y", length=0)

    handles = [Patch(color=c, label=f"IH {lab}" if i in (0, 3) else lab)
               for i, (c, (_, _, lab)) in enumerate(zip(BIN_COLORS, BINS))]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.36, 0.02), ncol=4,
               frameon=False, handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(w_pad=1.0)
    C.save(fig, OUT)


if __name__ == "__main__":
    main()
