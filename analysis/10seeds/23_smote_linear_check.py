"""Why SMOTE helps a linear model on PaySim but not on ULB.

Replays the centralized LR (experiments/centralized_baseline/run_lr.py:
LogisticRegression(C=1, max_iter=1000, random_state=seed), predict_proba) on
seed 42 for ULB and PaySim, three ways:
  none      as logged
  smote     as logged (global SMOTE 1:100, k 5, random_state 42)
  weighted  no SMOTE, frauds weighted by (real+synthetic)/real, i.e. the same
            class balance SMOTE creates without new points (not a thesis run)
Gate: none and smote test AUPRC match results/seeds/seed42/logs/<ds>/centralized
within 1e-4, else it stops.
Reports: cosine between the coefficient vectors (none vs smote), test AUPRC
of each, and for the seed's test frauds split into hard / easy (ULB: both OOF
scorers below the 100th-highest legit, 12_; PaySim: OOF LR below the 5,000th-
highest legit, 19_): legit share among each fraud's 5 nearest real training
rows, and the median number of test legit rows scored above it (none → smote).
Writes cache/smote_linear_check.csv. Data cache in --tmp, deleted.
"""
from __future__ import annotations
import argparse, shutil, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from sklearn.neighbors import NearestNeighbors
from experiments import data_cache
from experiments.determinism import seed_everything

S = 42
C = HERE / "cache"


def hard_mask(ds, y_all):
    if ds == "creditcard":
        ox, ol = np.load(C / "ulb_oof_xgb.npy"), np.load(C / "ulb_oof_lr.npy")
        q = lambda s: np.sort(s[y_all == 0])[::-1][99]
        return (y_all == 1) & (ox < q(ox)) & (ol < q(ol)), np.load(C / f"ulb_test_idx_{S}.npy")
    ol = np.load(C / "paysim_oof_lr.npy")
    return (y_all == 1) & (ol < np.sort(ol[y_all == 0])[::-1][4999]), np.load(C / f"paysim_test_idx_{S}.npy")


def legit_above(scores, y):
    leg = np.sort(scores[y == 0])
    return len(leg) - np.searchsorted(leg, scores[y == 1], side="right")


def main():
    a = argparse.ArgumentParser(); a.add_argument("--tmp", required=True); a = a.parse_args()
    warnings.filterwarnings("ignore")
    out = []
    for ds, name, ycol in [("creditcard", "ULB", "Class"), ("paysim", "PaySim", "isFraud")]:
        y_all = pd.read_csv(REPO / f"data/{ds}/{ds}.csv", usecols=[ycol])[ycol].to_numpy()
        hard, tidx = hard_mask(ds, y_all)
        tmp = Path(a.tmp) / f"lin_{ds}"
        seed_everything(S)
        d, _ = data_cache.get_preprocessed(ds, S, cache_root=tmp)
        X, y, Xt, yt = (np.asarray(d[k]) for k in ("x_train", "y_train", "x_test", "y_test"))
        assert np.array_equal(y_all[tidx], yt), "test index order does not match x_test"
        h_t = hard[tidx][yt == 1]
        Xs, ys = SMOTE(sampling_strategy=0.01, k_neighbors=5, random_state=S).fit_resample(X, y)
        mult = ys.sum() / y.sum()
        fits = {}
        for var, (xx, yy, sw) in {"none": (X, y, None), "smote": (Xs, ys, None),
                                  "weighted": (X, y, np.where(y == 1, mult, 1.0))}.items():
            m = LogisticRegression(C=1.0, max_iter=1000, random_state=S).fit(xx, yy, sample_weight=sw)
            fits[var] = (m, m.predict_proba(Xt)[:, 1])
        lg = pd.read_csv(REPO / f"results/seeds/seed{S}/logs/{ds}/centralized/centralized_lr_{{}}_seed{S}.csv".format("none")).iloc[0].test_auprc
        ls = pd.read_csv(REPO / f"results/seeds/seed{S}/logs/{ds}/centralized/centralized_lr_smote_seed{S}.csv").iloc[0].test_auprc
        an, as_ = ap(yt, fits["none"][1]), ap(yt, fits["smote"][1])
        if abs(an - lg) > 1e-4 or abs(as_ - ls) > 1e-4:
            sys.exit(f"{name}: replay none {an:.6f} / smote {as_:.6f} vs logged {lg:.6f} / {ls:.6f}; stopping")
        cn, cs = fits["none"][0].coef_.ravel(), fits["smote"][0].coef_.ravel()
        cos = float(cn @ cs / np.linalg.norm(cn) / np.linalg.norm(cs))
        nn = NearestNeighbors(n_neighbors=5, n_jobs=8).fit(X)
        _, ix = nn.kneighbors(Xt[yt == 1]); lshare = (y[ix] == 0).mean(1)
        la = {v: legit_above(fits[v][1], yt) for v in fits}
        r = dict(dataset=name, synthetic_per_real=mult - 1, auprc_none=an, auprc_smote=as_, auprc_weighted=ap(yt, fits["weighted"][1]),
                 coef_cosine_none_vs_smote=cos, n_test_frauds=int(yt.sum()), n_hard=int(h_t.sum()),
                 hard_legit_share_k5=lshare[h_t].mean(), easy_legit_share_k5=lshare[~h_t].mean(),
                 hard_median_legit_above_none=np.median(la["none"][h_t]), hard_median_legit_above_smote=np.median(la["smote"][h_t]),
                 easy_median_legit_above_none=np.median(la["none"][~h_t]), easy_median_legit_above_smote=np.median(la["smote"][~h_t]),
                 frac_hard_improved=float((la["smote"][h_t] < la["none"][h_t]).mean()))
        out.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
    pd.DataFrame(out).to_csv(C / "smote_linear_check.csv", index=False)


if __name__ == "__main__":
    main()
