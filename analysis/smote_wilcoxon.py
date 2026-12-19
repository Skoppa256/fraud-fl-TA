#!/usr/bin/env python3
"""Does SMOTE help, hurt, or make no significant difference? One verdict per
(dataset, model, condition) cell, for BAB 4 §4.2.3 <tab-4-smote-uji>.

    python analysis/smote_wilcoxon.py

Reads the ten-seed v2 bundle (metrics_long.csv, status ok), writes nothing.
Federated only (author, 2026-12-16). A cell is one model under one condition
(IID, Non-IID) that was run
both tanpa SMOTE and with SMOTE: ten paired test AUPRC values, one per seed.
Two-sided Wilcoxon signed-rank (scipy default, exact for n = 10); p < 0.05 with a
positive median difference = membantu, with a negative one = merugikan, else
tidak signifikan. A cell whose ten differences are all zero (GBM BAF Non-IID) is
tidak signifikan. No multiple-comparison correction: with n = 10 the smallest
exact p is 0.002, and Holm over 30 cells would remove every cell; the counts
are a description, not a confirmatory test.

The 10seeds README table (analysis/10seeds/README.md, "Across datasets") was
computed with SVM v1; with v2 the BAF SVM Non-IID cell moves from hurts to not
significant, so BAF reads 0 / 2 / 4 instead of 0 / 3 / 3.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "v2/results/svm/pages/v2/results/seeds/_bundle/metrics_long.csv"
# dataset -> (membantu, merugikan, tidak signifikan, sel), as <tab-4-smote-uji> states
STATED = {"paysim": (10, 0, 2, 12), "creditcard": (5, 0, 7, 12), "baf": (0, 2, 4, 6)}


def main() -> None:
    if not METRICS.is_file():
        sys.exit(f"missing {METRICS}")
    d = pd.read_csv(METRICS)
    d = d[(d.status == "ok") & (d.condition != "centralized")]  # federated only (author, 2026-12-16)
    t = d.pivot_table(index=["dataset", "model", "condition", "seed"], columns="smote",
                      values="test_auprc").dropna()
    rows = []
    for (ds, m, c), g in t.groupby(level=[0, 1, 2]):
        if len(g) != 10:
            sys.exit(f"{ds}/{m}/{c}: {len(g)} paired seeds, expected 10")
        diff = g["smote"] - g["none"]
        p = 1.0 if (diff == 0).all() else wilcoxon(g["smote"], g["none"]).pvalue
        verdict = ("membantu" if p < 0.05 and diff.median() > 0 else
                   "merugikan" if p < 0.05 else "tidak signifikan")
        rows.append(dict(dataset=ds, model=m, condition=c, up=int((diff > 0).sum()),
                         median_pct=100 * (g["smote"] / g["none"] - 1).median(), p=p,
                         verdict=verdict))
    R = pd.DataFrame(rows)
    print(R.round(4).to_string(index=False))
    bad = []
    for ds, want in STATED.items():
        r = R[R.dataset == ds]
        got = tuple(int((r.verdict == v).sum()) for v in ("membantu", "merugikan",
                                                          "tidak signifikan")) + (len(r),)
        print(f"{ds}: {got}  (stated {want})")
        if got != want:
            bad.append(ds)
    if bad:
        sys.exit(f"counts differ from <tab-4-smote-uji> for {bad}")


if __name__ == "__main__":
    main()
