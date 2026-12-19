#!/usr/bin/env python3
"""Lokasi sampel sintetis SMOTE pada t-SNE (BAB 4 §4.2.3, <fig-4-smote-tsne>).

    python analysis/figures/fig_4_smote_tsne.py

Writes buku/resources/fig-4-smote-tsne.png. Redraws
analysis/10seeds/22_smote_tsne.py from its cached panels
(cache/smote_tsne_panels.pkl: one t-SNE per panel of up to 3,000 real frauds,
up to 3,000 synthetic samples and 10,000 legit rows of the seed-42 training
set). The percentage under each panel title is the share of legit rows among
the five nearest real training rows of a synthetic sample, computed in the
full feature space (cache/smote_knn.csv), not in the t-SNE plane. Both files
must agree, and the three values must be the ones §4.2.3 states. The forced-SMOTE
BAF panel (68%) that the analysis also cached was dropped on 2026-12-16 together
with its sentence (author).
"""

from __future__ import annotations

import _common as C
import _diag as D

OUT = "fig-4-smote-tsne.png"
# prefix of the panel title the analysis wrote -> (Indonesian title, % stated in §4.2.3)
PANELS = [
    ("PaySim: centralized SMOTE", "PaySim, SMOTE terpusat", 22),
    ("ULB: centralized SMOTE", "ULB, SMOTE terpusat", 17),
    ("BAF: Non-IID seed 42 client 1", "BAF Non-IID, client\ndengan 21 fraud asli", 79),
]


def main() -> None:
    C.apply_style()
    import matplotlib.pyplot as plt

    panels = C.load_pickle(C.TEN_SEED_DIAG / "smote_tsne_panels.pkl")
    knn = C.read_csv(C.TEN_SEED_DIAG / "smote_knn.csv",
                     ["panel", "synth_legit_share_k5"]).set_index("panel")
    by_title = {p[0]: p for p in panels}

    fig, axes = plt.subplots(1, 3, figsize=(C.TEXT_WIDTH_IN, C.TEXT_WIDTH_IN * 0.48))
    for ax, (prefix, title, want) in zip(axes.flat, PANELS):
        hits = [t for t in by_title if t.startswith(prefix)]
        if len(hits) != 1:
            C.fail(f"expected one panel starting {prefix!r} in smote_tsne_panels.pkl, "
                   f"found {hits}")
        t, E, lab, s_syn, _s_real = by_title[hits[0]]
        if abs(s_syn - float(knn.loc[t, "synth_legit_share_k5"])) > 1e-12:
            C.fail(f"{t}: smote_tsne_panels.pkl and smote_knn.csv disagree")
        D.expect(f"{t}: legit share among 5 nearest real rows (%)", round(100 * s_syn), want)
        D.base(ax, E, lab == 0)
        ax.scatter(*E[lab == 1].T, s=1.2, c=D.EASY, lw=0, rasterized=True)
        ax.scatter(*E[lab == 2].T, s=1.2, c=D.HARD, lw=0, rasterized=True)
        ax.set_title(f"{title}\n(transaksi sah di sekitar\nsampel sintetis: {want}%)",
                     fontsize=8)

    D.legend(fig, [D.dot(D.EASY, "Fraud asli (training set)"),
                   D.dot(D.HARD, "Sampel sintetis SMOTE"),
                   D.dot(D.LEGIT, "Transaksi sah")], ncol=3, y=0.02)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    C.save(fig, OUT)


if __name__ == "__main__":
    main()
