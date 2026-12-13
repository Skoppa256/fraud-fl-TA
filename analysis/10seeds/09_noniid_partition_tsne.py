"""BAF Non-IID: where do each seed's training frauds sit, and how much aggregation weight do those clients get?

For the chosen seeds, recomputes the Non-IID (Dirichlet alpha = 0.5) client
partition with the repo's own cache recipe (experiments.data_cache, built in
--tmp and deleted afterwards), maps client rows back to rows of data/baf/baf.csv
through the same stratified split as preprocessing/baf.py, and checks every
client's row and fraud counts against results/seeds/_bundle/partitions.csv
(stops on any mismatch).

Plots the frauds on the t-SNE embedding from 02_tsne.py (cache/tsne_*.npy),
coloured by whether their client is small (< 5% of training rows, so it gets
< 5% of the FedAvg weight) or large. Writes figures/noniid_partition_tsne.png and
cache/noniid_client_of_row_seed<N>.npy (client id per baf.csv row, -1 = not in train).

    python analysis/10seeds/09_noniid_partition_tsne.py --tmp /path/to/scratch --seeds 2 3 7 5
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = HERE / "cache"
sys.path.insert(0, str(REPO))

from sklearn.model_selection import train_test_split  # noqa: E402

from experiments import data_cache  # noqa: E402

SMALL = 0.05  # a client with < 5% of training rows


def client_of_row(seed, y, tmp):
    idx = np.arange(len(y))
    idx_train, _ = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    parts, _ = data_cache.get_partition_indices("baf", seed, 0.5, "noniid", 5, cache_root=tmp)
    out = np.full(len(y), -1, dtype=np.int8)
    for k, ix in enumerate(parts):
        out[idx_train[ix]] = k
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2, 3, 7, 5])
    a = ap.parse_args()
    y = pd.read_csv(REPO / "data/baf/baf.csv", usecols=["fraud_bool"]).fraud_bool.to_numpy()
    P = pd.read_csv(REPO / "results/seeds/_bundle/partitions.csv")
    P = P[(P.dataset == "baf") & (P.condition == "noniid")]
    maps = {}
    for s in a.seeds:
        f = CACHE / f"noniid_client_of_row_seed{s}.npy"
        if f.is_file():
            maps[s] = np.load(f)
        else:
            tmp = Path(a.tmp) / f"nip_seed{s}"
            maps[s] = client_of_row(s, y, tmp)
            shutil.rmtree(tmp, ignore_errors=True)
        ref = P[P.seed == s].set_index("client_id")
        for k in range(5):
            n, fr = int((maps[s] == k).sum()), int(((maps[s] == k) & (y == 1)).sum())
            if n != int(ref.loc[k, "n_total"]) or fr != int(ref.loc[k, "n_minority"]):
                sys.exit(f"seed {s} client {k}: {n} rows / {fr} frauds, bundle says "
                         f"{int(ref.loc[k, 'n_total'])} / {int(ref.loc[k, 'n_minority'])}; stopping")
        np.save(f, maps[s])
        print(f"seed {s}: partition matches the bundle", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sel, E = np.load(CACHE / "tsne_sel.npy"), np.load(CACHE / "tsne_emb.npy")
    ys = y[sel]
    BG, INK, GREY, BLUE, ORANGE = "#fcfcfb", "#0b0b0b", "#d6d4cc", "#2a78d6", "#eb6834"
    n = len(a.seeds)
    cols = 2
    fig, ax = plt.subplots((n + 1) // cols, cols, figsize=(11, 5.3 * ((n + 1) // cols)), facecolor=BG, squeeze=False)
    for a_, s in zip(ax.flat, a.seeds):
        cm = maps[s]
        ref = P[P.seed == s].set_index("client_id")
        share = ref.n_total / ref.n_total.sum()
        small = set(share[share < SMALL].index)
        a_.scatter(*E[ys == 0].T, s=1.5, c=GREY, lw=0, rasterized=True)
        c_sel = cm[sel]
        fr_tr = (ys == 1) & (c_sel >= 0)
        is_small = np.isin(c_sel, list(small))
        a_.scatter(*E[fr_tr & ~is_small].T, s=3, c=BLUE, lw=0, rasterized=True)
        a_.scatter(*E[fr_tr & is_small].T, s=3, c=ORANGE, lw=0, rasterized=True)
        f_small = ref.loc[list(small), "n_minority"].sum() / ref.n_minority.sum() if small else 0.0
        w_small = share[list(small)].sum() if small else 0.0
        lines = [f"c{k}: {int(r.n_total):,} rows, {int(r.n_minority):,} frauds ({100 * r.fraud_rate:.1f}%)"
                 for k, r in ref.iterrows()]
        title = (f"Seed {s}: {100 * f_small:.0f}% of training frauds on clients with "
                 f"{100 * w_small:.1f}% of the rows" if small else
                 f"Seed {s}: no client below {100 * SMALL:.0f}% of the rows")
        a_.set_title(title, loc="left", fontsize=10.5, color=INK)
        a_.text(0.01, 0.01, "\n".join(lines), transform=a_.transAxes, fontsize=7.5, va="bottom", color=INK)
        a_.set_xticks([]); a_.set_yticks([]); a_.set_facecolor(BG)
    for a_ in list(ax.flat)[n:]:
        a_.axis("off")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], ls="", marker="o", color=ORANGE, label="fraud on a small client (< 5% of rows)"),
                        Line2D([], [], ls="", marker="o", color=BLUE, label="fraud on a large client"),
                        Line2D([], [], ls="", marker="o", color=GREY, label="legit (sample)")],
               loc="upper right", frameon=False, fontsize=9)
    fig.suptitle("BAF Non-IID partitions on the t-SNE of all frauds (training rows only)", x=0.02, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(HERE / "figures" / "noniid_partition_tsne.png", dpi=130, facecolor=BG)
    print("wrote", HERE / "figures" / "noniid_partition_tsne.png")


if __name__ == "__main__":
    main()
