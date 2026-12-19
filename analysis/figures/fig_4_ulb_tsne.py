#!/usr/bin/env python3
"""Sebaran fraud ULB pada t-SNE (BAB 4 §4.1.3, <fig-4-ulb-tsne>).

    python analysis/figures/fig_4_ulb_tsne.py

Writes buku/resources/fig-4-ulb-tsne.png. Redraws
analysis/10seeds/13_ulb_tsne.py with three panels: all 492 frauds, then the
test set with the fewest hard frauds (seed 2, 8) and the one with the most
(seed 7, 15). Reads the cached embedding (all frauds + 20,000 legit + 24 legit
the out-of-fold XGBoost scored above 0.3, all drawn here as legit), the
out-of-fold scores and the per-seed test indices; the labels come from
data/creditcard/creditcard.csv. Hardness definition: _diag.py.
"""

from __future__ import annotations

import _common as C
import _diag as D

OUT = "fig-4-ulb-tsne.png"
SEEDS = {2: 8, 7: 15}  # seed -> hard frauds in its test set, as BAB 4 states


def main() -> None:
    C.apply_style()
    import matplotlib.pyplot as plt

    y = D.labels("creditcard")
    ox = C.load_npy(C.TEN_SEED_DIAG / "ulb_oof_xgb.npy")
    ol = C.load_npy(C.TEN_SEED_DIAG / "ulb_oof_lr.npy")
    hard = (y == 1) & (ox < D.kth_legit(ox, y, 100)) & (ol < D.kth_legit(ol, y, 100))
    D.expect("ULB frauds", int((y == 1).sum()), 492)
    D.expect("ULB hard frauds", int(hard.sum()), 72)

    sel = C.load_npy(C.TEN_SEED_DIAG / "ulb_tsne_sel.npy")
    E = C.load_npy(C.TEN_SEED_DIAG / "ulb_tsne_emb.npy")
    if len(sel) != len(E):
        C.fail("ulb_tsne_sel.npy and ulb_tsne_emb.npy differ in length")
    ys, hs = y[sel], hard[sel]

    fig, axes = plt.subplots(1, 3, figsize=(C.TEXT_WIDTH_IN, 2.45))
    panels = [(None, f"Seluruh fraud ({C.idn((y == 1).sum())})")]
    for s, want in SEEDS.items():
        te = D.test_mask("ulb_", s, len(y))
        D.expect(f"ULB seed {s} hard frauds in test", int((hard & te).sum()), want)
        panels.append((te, f"Test set seed {s}\n({want} fraud sulit "
                           f"dari {C.idn(((y == 1) & te).sum())})"))
    for ax, (te, title) in zip(axes, panels):
        D.base(ax, E, ys == 0)
        keep = (ys == 1) if te is None else (ys == 1) & te[sel]
        ax.scatter(*E[keep & ~hs].T, s=3, c=D.EASY, lw=0, rasterized=True)
        ax.scatter(*E[keep & hs].T, s=11, c=D.HARD, edgecolors=D.EDGE, lw=0.4)
        ax.set_title(title, fontsize=8.5)

    D.legend(fig, [D.dot(D.EASY, "Fraud mudah"),
                   D.dot(D.HARD, "Fraud sulit", edge=D.EDGE),
                   D.dot(D.LEGIT, "Transaksi sah")], ncol=3, y=0.04)
    fig.tight_layout(w_pad=0.6)
    C.save(fig, OUT)


if __name__ == "__main__":
    main()
