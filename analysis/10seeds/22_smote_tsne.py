"""Where do SMOTE's synthetic frauds land? t-SNE plus a nearest-neighbour count, per dataset.

Uses each dataset's training split for seed 42 exactly as the models see it
(experiments.data_cache, standardized; cache built in --tmp and deleted).
Panels:
  ULB     centralized SMOTE as run (1:100, k = 5, random_state 42)
  PaySim  centralized SMOTE as run (1:100, k = 5, random_state 42)
  BAF     forced: SMOTE is never run on BAF centralized/IID (prevalence 1.10% is
          already above 1:100), so this panel synthesizes 5 per real fraud
          (about ULB/PaySim's ratio) on the full training split, NOT a thesis run
  BAF     as run: Non-IID seed 42 client 1 (21 real + 3,892 synthetic; count
          checked against results/seeds/_bundle/partitions.csv)
Number per panel: for synthetic frauds, the share of their 5 nearest REAL
training rows that are legit (full feature space, Euclidean); the same for real
frauds (excluding themselves) as the reference. Up to 3,000 points each.
t-SNE per panel on real frauds (≤ 3,000), synthetic (≤ 3,000), legit (10,000).
Writes cache/smote_knn.csv, cache/smote_tsne_panels.pkl and figures/smote_tsne.png
(--replot redraws the figure from the pickle).

    python analysis/10seeds/22_smote_tsne.py --tmp /path/to/scratch
"""
from __future__ import annotations
import argparse, shutil, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from imblearn.over_sampling import SMOTE
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import TSNE
from experiments import data_cache
from experiments.determinism import seed_everything
from preprocessing.smote import apply_smote

S, CAP, NLEG = 42, 3000, 10000


def knn_legit_share(X_real, y_real, Q, exclude_self=False, k=5):
    nn = NearestNeighbors(n_neighbors=k + int(exclude_self), n_jobs=8).fit(X_real)
    _, ix = nn.kneighbors(Q)
    if exclude_self:
        ix = ix[:, 1:]
    return float((y_real[ix] == 0).mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tmp", required=True)
    ap.add_argument("--replot", action="store_true", help="redraw from cache/smote_tsne_panels.pkl"); a = ap.parse_args()
    if a.replot:
        import pickle
        return plot(pickle.load(open(HERE / "cache" / "smote_tsne_panels.pkl", "rb")))
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    panels, rows = [], []
    P = pd.read_csv(REPO / "results/seeds/_bundle/partitions.csv")
    for ds, name in [("creditcard", "ULB"), ("paysim", "PaySim"), ("baf", "BAF")]:
        tmp = Path(a.tmp) / f"smt_{ds}"
        seed_everything(S)
        d, _ = data_cache.get_preprocessed(ds, S, cache_root=tmp)
        X, y = np.asarray(d["x_train"], np.float64), np.asarray(d["y_train"])
        cases = []
        if ds != "baf":
            Xr, yr = SMOTE(sampling_strategy=0.01, k_neighbors=5, random_state=S).fit_resample(X, y)
            cases.append((f"{name}: centralized SMOTE as run", X, y, Xr[len(y):], int(y.sum())))
        else:
            n_leg, n_fr = int((y == 0).sum()), int(y.sum())
            Xr, yr = SMOTE(sampling_strategy=6 * n_fr / n_leg, k_neighbors=5, random_state=S).fit_resample(X, y)
            cases.append((f"{name}: forced SMOTE, 5 synthetic per real (not a thesis run)", X, y, Xr[len(y):], n_fr))
            clients, _ = data_cache.get_partition_clients("baf", S, "dirichlet", 0.5, 5, cache_root=tmp)
            c = next(c for c in clients if int(c["client_id"]) == 1)
            n0 = len(c["y"]); r = apply_smote(dict(c), enabled=True, k_neighbors=5, sampling_strategy=0.01, base_seed=S)
            syn = np.asarray(r["x"], np.float64)[n0:]
            ref = int(P[(P.dataset == "baf") & (P.condition == "noniid") & (P.seed == S) & (P.client_id == 1)].smote_synthetic.iloc[0])
            if len(syn) != ref:
                sys.exit(f"BAF seed 42 client 1: {len(syn)} synthetic, bundle says {ref}; stopping")
            cases.append((f"{name}: Non-IID seed 42 client 1 as run ({int(c['y'].sum())} real + {len(syn):,} synthetic)",
                          X, y, syn, int(c["y"].sum())))
        for title, Xa, ya, syn, n_seed_real in cases:
            fr = np.where(ya == 1)[0]; lg = np.where(ya == 0)[0]
            q_syn = syn[rng.choice(len(syn), min(CAP, len(syn)), replace=False)]
            q_real = Xa[rng.choice(fr, min(CAP, len(fr)), replace=False)]
            s_syn = knn_legit_share(Xa, ya, q_syn)
            s_real = knn_legit_share(Xa, ya, q_real, exclude_self=True)
            rows.append(dict(panel=title, real_frauds_seeding=n_seed_real, n_synthetic=len(syn),
                             synth_legit_share_k5=s_syn, real_legit_share_k5=s_real))
            print(f"{title}: synthetic {s_syn:.3f} legit among 5-NN, real frauds {s_real:.3f}", flush=True)
            Z = np.vstack([q_real, q_syn, Xa[rng.choice(lg, NLEG, replace=False)]])
            lab = np.r_[np.full(len(q_real), 1), np.full(len(q_syn), 2), np.zeros(NLEG, int)]
            E = TSNE(2, perplexity=40, init="pca", random_state=0, n_jobs=8).fit_transform(Z)
            panels.append((title, E, lab, s_syn, s_real))
        shutil.rmtree(tmp, ignore_errors=True)
    pd.DataFrame(rows).to_csv(HERE / "cache" / "smote_knn.csv", index=False)
    import pickle
    pickle.dump(panels, open(HERE / "cache" / "smote_tsne_panels.pkl", "wb"))
    plot(panels)


def plot(panels):

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    BG, INK, GREY, BLUE, ORANGE = "#fcfcfb", "#0b0b0b", "#dcdad3", "#2a78d6", "#eb6834"
    fig, ax = plt.subplots(1, 4, figsize=(22, 6.4), facecolor=BG)
    for a_, (title, E, lab, s_syn, s_real) in zip(ax, panels):
        a_.scatter(*E[lab == 0].T, s=1.5, c=GREY, lw=0, rasterized=True)
        a_.scatter(*E[lab == 1].T, s=4, c=BLUE, lw=0, rasterized=True)
        a_.scatter(*E[lab == 2].T, s=3, c=ORANGE, lw=0, rasterized=True)  # synthetic on top
        a_.set_title(f"{title}\nlegit share among 5 nearest real rows: synthetic {100*s_syn:.0f}%, real frauds {100*s_real:.0f}%",
                     loc="left", fontsize=10, color=INK)
        a_.set_xticks([]); a_.set_yticks([]); a_.set_facecolor(BG)
        for sp in a_.spines.values(): sp.set_color(GREY)
    fig.legend(handles=[Line2D([], [], ls="", marker="o", color=BLUE, label="real fraud"),
                        Line2D([], [], ls="", marker="o", color=ORANGE, label="SMOTE synthetic fraud"),
                        Line2D([], [], ls="", marker="o", color=GREY, label="legit (10,000 sample)")],
               loc="upper right", ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Where SMOTE's synthetic frauds land (seed 42 training split, t-SNE per panel; percentages from the full feature space)",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = HERE / "figures" / "smote_tsne.png"
    fig.savefig(out, dpi=120, facecolor=BG); print("wrote", out)


if __name__ == "__main__":
    main()
