#!/usr/bin/env python3
"""Sebaran fraud BAF pada t-SNE (BAB 4 §4.1.3, <fig-4-baf-tsne>).

    python analysis/figures/fig_4_baf_tsne.py

Writes buku/resources/fig-4-baf-tsne.png. Redraws analysis/10seeds/03_plot.py
(first figure): all 11,029 frauds, then the test sets of seeds 2, 3 and 7.
Reads the cached embedding (cache/tsne_{sel,emb}.npy: 20,000 legit + all
frauds), the out-of-fold XGBoost scores (cache/baf_oof_xgb.npy, from
analysis/10seeds/28_baf_oof_multi.py) and the per-seed test indices;
the labels come from data/baf/baf.csv. A fraud is easy when the out-of-fold
scorer rates it above 99% of legit rows (_diag.py). The easy counts BAB 4
quotes (seed 2: 436, seed 3: 420, seed 7: 402) are recounted here. Until
2026-12-16 the scorer was HistGradientBoosting (cache/oof.npy: 433/404/397).
"""

from __future__ import annotations

import numpy as np

import _common as C
import _diag as D

OUT = "fig-4-baf-tsne.png"
SEEDS = {2: 436, 3: 420, 7: 402}  # seed -> easy frauds in its test set


def main() -> None:
    C.apply_style()
    import matplotlib.pyplot as plt

    y = D.labels("baf")
    oof = C.load_npy(C.TEN_SEED_DIAG / "baf_oof_xgb.npy")
    easy = (y == 1) & (oof > np.quantile(oof[y == 0], 0.99))
    D.expect("BAF frauds", int((y == 1).sum()), 11029)

    sel = C.load_npy(C.TEN_SEED_DIAG / "tsne_sel.npy")
    E = C.load_npy(C.TEN_SEED_DIAG / "tsne_emb.npy")
    if len(sel) != len(E):
        C.fail("tsne_sel.npy and tsne_emb.npy differ in length")
    ys, es = y[sel], easy[sel]

    fig, axes = plt.subplots(2, 2, figsize=(C.TEXT_WIDTH_IN * 0.8, C.TEXT_WIDTH_IN * 0.84))
    panels = [(None, f"Seluruh fraud ({C.idn((y == 1).sum())})")]
    for s, want in SEEDS.items():
        te = D.test_mask("", s, len(y))
        n_te = int(((y == 1) & te).sum())
        # the stratified 15% test split holds 1,654 or 1,655 frauds by seed
        D.expect(f"BAF seed {s} frauds in test", n_te in (1654, 1655), True)
        D.expect(f"BAF seed {s} easy frauds in test", int((easy & te).sum()), want)
        panels.append((te, f"Test set seed {s}\n({want} fraud mudah dari {C.idn(n_te)})"))
    for ax, (te, title) in zip(axes.flat, panels):
        D.base(ax, E, ys == 0)
        keep = (ys == 1) if te is None else (ys == 1) & te[sel]
        sz = 0.8 if te is None else 1.6
        ax.scatter(*E[keep & ~es].T, s=sz, c=D.HARD, lw=0, rasterized=True)
        ax.scatter(*E[keep & es].T, s=sz, c=D.EASY, lw=0, rasterized=True)
        ax.set_title(title, fontsize=8.5)

    D.legend(fig, [D.dot(D.EASY, "Fraud mudah"), D.dot(D.HARD, "Fraud sulit"),
                   D.dot(D.LEGIT, "Transaksi sah")], ncol=3, y=0.02)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    C.save(fig, OUT)


if __name__ == "__main__":
    main()
