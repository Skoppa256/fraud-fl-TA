#!/usr/bin/env python3
"""Sebaran fraud PaySim pada t-SNE (BAB 4 §4.1.3, <fig-4-paysim-tsne>).

    python analysis/figures/fig_4_paysim_tsne.py

Writes buku/resources/fig-4-paysim-tsne.png. Redraws
analysis/10seeds/20_paysim_tsne.py with three panels: all frauds, then the test
set of the seed whose draw is easiest for the out-of-fold LR (seed 7) and of
the one whose draw is hardest (seed 42). Reads the cached embedding (all 8,213
frauds + 20,000 legit; money columns log-scaled for the picture only), the
out-of-fold scores and the per-seed test indices; the labels come from
data/paysim/paysim.csv. Hardness definitions: _diag.py.
"""

from __future__ import annotations

import _common as C
import _diag as D

OUT = "fig-4-paysim-tsne.png"
SEEDS = (7, 42)  # easiest and hardest test draw for the out-of-fold LR


def main() -> None:
    C.apply_style()
    import matplotlib.pyplot as plt

    y = D.labels("paysim")
    ol = C.load_npy(C.TEN_SEED_DIAG / "paysim_oof_lr.npy")
    ox = C.load_npy(C.TEN_SEED_DIAG / "paysim_oof_xgb.npy")
    lin = (y == 1) & (ol < D.kth_legit(ol, y, 5000))
    tree = (y == 1) & (ox < D.kth_legit(ox, y, 500))
    D.expect("PaySim frauds", int((y == 1).sum()), 8213)
    D.expect("PaySim frauds hard for parametric models", int(lin.sum()), 3029)
    D.expect("PaySim frauds hard for tree models", int(tree.sum()), 185)

    sel = C.load_npy(C.TEN_SEED_DIAG / "paysim_tsne_sel.npy")
    E = C.load_npy(C.TEN_SEED_DIAG / "paysim_tsne_emb.npy")
    if len(sel) != len(E):
        C.fail("paysim_tsne_sel.npy and paysim_tsne_emb.npy differ in length")
    ys, ls, ts = y[sel], lin[sel], tree[sel]

    fig, axes = plt.subplots(1, 3, figsize=(C.TEXT_WIDTH_IN, 2.45))
    panels = [(None, f"Seluruh fraud ({C.idn((y == 1).sum())})")]
    for s in SEEDS:
        te = D.test_mask("paysim_", s, len(y))
        panels.append((te, f"Test set seed {s}\n({C.idn((lin & te).sum())} fraud sulit "
                           f"dari {C.idn(((y == 1) & te).sum())})"))
    for ax, (te, title) in zip(axes, panels):
        D.base(ax, E, ys == 0)
        keep = (ys == 1) if te is None else (ys == 1) & te[sel]
        ax.scatter(*E[keep & ~ls].T, s=1.2, c=D.EASY, lw=0, rasterized=True)
        ax.scatter(*E[keep & ls].T, s=1.2, c=D.HARD, lw=0, rasterized=True)
        ax.scatter(*E[keep & ts].T, s=9, facecolors="none", edgecolors=D.EDGE, lw=0.5)
        ax.set_title(title, fontsize=8.5)

    D.legend(fig, [D.dot(D.EASY, "Fraud mudah"),
                   D.dot(D.HARD, "Fraud sulit bagi model parametrik"),
                   D.ring("Juga sulit bagi model berbasis tree"),
                   D.dot(D.LEGIT, "Transaksi sah")], ncol=2, y=0.04)
    fig.tight_layout(w_pad=0.6)
    C.save(fig, OUT)


if __name__ == "__main__":
    main()
