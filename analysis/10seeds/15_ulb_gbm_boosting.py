"""ULB Centralized: why GBM gains so much from SMOTE.

The logs show centralized GBM without SMOTE keeps n_iter_selected = 1 (a
single tree) on every seed, and 71-100 trees with SMOTE. This replays the
centralized GBM (experiments/centralized_baseline/run_gbm.py settings:
HistGradientBoostingClassifier max_iter 100, lr 0.1, max_depth 6,
early_stopping False, random_state = seed) and records validation and test
AUPRC after every boosting iteration, plus how many test rows have probability saturated at 1.

Gate: the best-validation prefix and its test AUPRC must match the logged
run (n_iter_selected exactly, test AUPRC within 1e-6), else it stops.

Variants (none of these are thesis settings):
  none        as logged, no oversampling
  smote       as logged, SMOTE 1:100 on the training split
  none_l2     no oversampling, l2_regularization = 1.0
Writes cache/ulb_gbm_boosting.csv. The data cache goes to --tmp and is deleted.
"""
from __future__ import annotations
import argparse, shutil, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score as ap
from imblearn.over_sampling import SMOTE
from experiments import data_cache
from experiments.determinism import seed_everything


def main():
    a = argparse.ArgumentParser(); a.add_argument("--tmp", required=True)
    a.add_argument("--seeds", type=int, nargs="+", default=[3, 7]); a = a.parse_args()
    warnings.filterwarnings("ignore")
    rows = []
    for s in a.seeds:
        tmp = Path(a.tmp) / f"ulbgbm{s}"
        seed_everything(s)
        d, _ = data_cache.get_preprocessed("creditcard", s, cache_root=tmp)
        for var in ["none", "smote", "none_l2"]:
            x, y = d["x_train"], d["y_train"]
            if var == "smote":
                x, y = SMOTE(sampling_strategy=0.01, k_neighbors=5, random_state=s).fit_resample(x, y)
            m = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_depth=6, random_state=s,
                                               early_stopping=False, l2_regularization=1.0 if var == "none_l2" else 0.0).fit(x, y)
            # predict_proba, as the repo scores it (saturated probabilities tie)
            vals = [ap(d["y_val"], p[:, 1]) for p in m.staged_predict_proba(d["x_val"])]
            tests, spread = [], []
            for p in m.staged_predict_proba(d["x_test"]):
                tests.append(ap(d["y_test"], p[:, 1]))
                spread.append(int((p[:, 1] >= 1 - 1e-12).sum()))  # test rows saturated at probability 1
            k = int(np.argmax(vals)) + 1
            if var in ("none", "smote"):
                lg = pd.read_csv(REPO / f"results/seeds/seed{s}/logs/creditcard/centralized/centralized_gbm_{var}_seed{s}.csv").iloc[0]
                if int(lg.n_iter_selected) != k or abs(tests[k - 1] - lg.test_auprc) > 1e-6:
                    sys.exit(f"seed {s} {var}: k {k} test {tests[k-1]:.6f} vs logged {lg.n_iter_selected} {lg.test_auprc:.6f}; stopping")
            print(f"seed {s} {var:8s} train frauds {int(y.sum()):5d} | k*={k:3d} val {vals[k-1]:.4f} test {tests[k-1]:.4f} | "
                  f"val@1 {vals[0]:.4f} @5 {vals[4]:.4f} @20 {vals[19]:.4f} @100 {vals[-1]:.4f} | "
                  f"test@100 {tests[-1]:.4f} | test rows at p=1: @k* {spread[k-1]} @100 {spread[-1]}", flush=True)
            rows += [dict(seed=s, variant=var, iter=i + 1, val_auprc=v, test_auprc=t, n_test_saturated=r)
                     for i, (v, t, r) in enumerate(zip(vals, tests, spread))]
        shutil.rmtree(tmp, ignore_errors=True)
    pd.DataFrame(rows).to_csv(HERE / "cache" / "ulb_gbm_boosting.csv", index=False)


if __name__ == "__main__":
    main()
