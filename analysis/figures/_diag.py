"""Shared pieces of the BAB 4 §4.1.3 / §4.2 diagnosis figures.

These figures redraw, with Indonesian labels and fewer panels, what the
ten-seed analysis (analysis/10seeds/) computed. Nothing is recomputed: the
out-of-fold scores, per-seed test indices and t-SNE embeddings are read from
C.TEN_SEED_DIAG, and every count a figure prints is recounted here and checked
against the value BAB 4 states, so a drifted cache stops the build instead of
drawing a figure that contradicts the prose.

Definitions (BAB 3 §3.4.5), identical to the analysis scripts:

* PaySim: a fraud is hard for parametric models when the out-of-fold LR scores
  it below the 5,000th-highest legit row; hard for tree models when the
  out-of-fold XGBoost scores it below the 500th-highest legit row.
* ULB: a fraud is hard when both out-of-fold scorers (LR and XGBoost) score it
  below the 100th-highest legit row.
* BAF: a fraud is easy when the out-of-fold XGBoost scores it above 99% of
  legit rows (HistGradientBoosting until 2026-12-16).

All three datasets are scored by the same LR and XGBoost settings, out-of-fold
over the same five folds (analysis/10seeds/12, 19, 28).
"""

from __future__ import annotations

import numpy as np

import _common as C

LEGIT = "#d4d4d4"     # transaksi sah
EASY = "#2a78d6"      # fraud mudah / fraud asli
HARD = "#e8702a"      # fraud sulit / sampel sintetis
EDGE = "#1f1f1f"

DATA = C.PROJECT_ROOT / "data"


def labels(dataset: str):
    """Fraud labels of the full raw dataset, row order as the caches index it."""
    path, col = {"paysim": (DATA / "paysim" / "paysim.csv", "isFraud"),
                 "creditcard": (DATA / "creditcard" / "creditcard.csv", "Class"),
                 "baf": (DATA / "baf" / "baf.csv", "fraud_bool")}[dataset]
    return C.read_csv(path, [col], usecols=[col])[col].to_numpy()


def kth_legit(score, y, k: int) -> float:
    """Score of the k-th highest legit row (k counted from 1)."""
    return float(np.sort(score[y == 0])[::-1][k - 1])


def test_mask(prefix: str, seed: int, n: int):
    """Boolean mask of the rows in seed `seed`'s test set."""
    m = np.zeros(n, bool)
    m[C.load_npy(C.TEN_SEED_DIAG / f"{prefix}test_idx_{seed}.npy")] = True
    return m


def expect(name: str, got, want) -> None:
    if got != want:
        C.fail(f"{name}: the cache gives {got}, BAB 4 states {want}. "
               f"Inputs under {C.TEN_SEED_DIAG} changed; no figure written.")


def base(ax, E, legit_mask) -> None:
    """Grey legit rows, no ticks: a t-SNE axis carries no meaning."""
    ax.scatter(*E[legit_mask].T, s=0.6, c=LEGIT, lw=0, rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(C.RULE)
        sp.set_linewidth(0.6)


def legend(fig, handles, ncol: int, y: float = 0.0) -> None:
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y),
               ncol=ncol, frameon=False, handletextpad=0.3, columnspacing=1.4)


def dot(color, label, size=5, edge=None):
    from matplotlib.lines import Line2D
    return Line2D([], [], ls="", marker="o", ms=size, mfc=color,
                  mec=edge or color, mew=0.6, label=label)


def ring(label):
    from matplotlib.lines import Line2D
    return Line2D([], [], ls="", marker="o", ms=6, mfc="none", mec=EDGE,
                  mew=0.7, label=label)
