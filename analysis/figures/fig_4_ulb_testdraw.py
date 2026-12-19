#!/usr/bin/env python3
"""Kesulitan test set dan AUPRC terpusat ULB (BAB 4 §4.1.3, <fig-4-ulb-testdraw>).

    python analysis/figures/fig_4_ulb_testdraw.py

Writes buku/resources/fig-4-ulb-testdraw.png. Redraws
analysis/10seeds/14_ulb_testdraw_plot.py with one panel per model and nothing
else. x: AUPRC of the out-of-fold XGBoost (the diagnostic model) on each seed's
test set, from cache/ulb_oof_multi_by_seed.csv. y: the model's test AUPRC,
ULB terpusat tanpa SMOTE, from the ten-seed bundle with SVM v2
(C.TEN_SEED_METRICS). Seeds 7 and 2024, the two hardest test sets that BAB 4
names, are highlighted.

Checks before drawing: the two lowest-AUPRC seeds are 7 and 2024 for LR, GBM,
FFD and XGBoost and 2024 and 123 for SVM, as BAB 4 states.
"""

from __future__ import annotations

import _common as C
import _diag as D

OUT = "fig-4-ulb-testdraw.png"
MODELS = ["lr", "svm", "gbm", "ffd", "bert_fraud", "xgb"]
HIGHLIGHT = (7, 2024)
LOWEST = {"lr": {7, 2024}, "gbm": {7, 2024}, "ffd": {7, 2024},
          "xgb": {7, 2024}, "svm": {2024, 123}}


def main() -> None:
    C.apply_style()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    oof = C.read_csv(C.TEN_SEED_DIAG / "ulb_oof_multi_by_seed.csv",
                     ["seed", "oof_xgb"]).set_index("seed")["oof_xgb"]
    m = C.read_csv(C.TEN_SEED_METRICS, ["seed", "dataset", "model", "condition",
                                        "smote", "status", "test_auprc"])
    m = m[(m.dataset == "creditcard") & (m.condition == "centralized")
          & (m.smote == "none") & (m.status == "ok")]
    A = m.pivot_table(index="seed", columns="model", values="test_auprc")
    if sorted(A.index) != sorted(oof.index) or len(A) != 10:
        C.fail(f"seeds differ: bundle {sorted(A.index)}, diagnosis {sorted(oof.index)}")
    missing = [k for k in MODELS if k not in A.columns]
    if missing:
        C.fail(f"no ULB terpusat tanpa SMOTE rows for {missing} in {C.TEN_SEED_METRICS}")
    for k, want in LOWEST.items():
        D.expect(f"ULB terpusat {k}: two lowest seeds", set(A[k].nsmallest(2).index), want)

    fig, axes = plt.subplots(2, 3, figsize=(C.TEXT_WIDTH_IN, 4.1), sharex=True)
    for ax, k in zip(axes.flat, MODELS):
        v = A[k]
        for s in A.index:
            hi = s in HIGHLIGHT
            ax.scatter(oof[s], v[s], s=22 if hi else 14, c=D.HARD if hi else D.EASY,
                       edgecolors="white", lw=0.5, zorder=3)
            # seed 7 is always the leftmost point: label it on its left so it
            # never sits under seed 2024's label
            left = s == 7
            ax.annotate(str(s), (oof[s], v[s]), xytext=(-3 if left else 3, 2),
                        textcoords="offset points", ha="right" if left else "left",
                        fontsize=6.5, color=C.INK if hi else C.MUTED)
        ax.set_title("XGBoost terpusat" if k == "xgb" else C.label(C.MODEL_LABEL, k, "model"),
                     fontsize=9)
        ax.grid(color=C.RULE, lw=0.4)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(C.idn_formatter(2))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(C.idn_formatter(2))
        ax.margins(x=0.12, y=0.12)
    for ax in axes[:, 0]:
        ax.set_ylabel("AUPRC test")
    fig.supxlabel("AUPRC model diagnostik pada test set seed tersebut "
                  "(semakin kecil, semakin sulit)", fontsize=9)
    D.legend(fig, [D.dot(D.HARD, "Seed 7 dan 2024 (test set tersulit)", size=5),
                   D.dot(D.EASY, "Seed lainnya", size=5)], ncol=2, y=0.0)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    C.save(fig, OUT)


if __name__ == "__main__":
    main()
