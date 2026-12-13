"""Follow-up to 04: where does FedAvg-SVM's round-to-round AUPRC swing come from?

Replays the as-run FedAvg-SVM loop on BAF IID for one seed (same code path as
04_svm_step_check.py, which reproduces the logged runs exactly) and saves the
global weights after every round. It then reports, per round:

  rel_change      ||w_r - w_(r-1)|| / ||w_r||  (does the model itself move?)
  cos_prev        cosine similarity of w_r and w_(r-1)
  val/test_auprc  the global model's AUPRC (as logged)
  tail_avg_*      AUPRC of the mean of the global weights over rounds 1..r
                  (Polyak-style averaging; does averaging steady the ranking?)
  local_val_*     each client's own local model's val AUPRC before averaging
                  (is the swing already present in every client?)

Writes analysis/10seeds/cache/svm_weight_check_seed<N>.csv and nothing else.
The data cache goes to --tmp and is deleted afterwards.

    python analysis/10seeds/05_svm_weight_check.py --tmp /path/to/scratch --seed 2
"""
from __future__ import annotations

import argparse
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from flwr.server.strategy.aggregate import aggregate  # noqa: E402
from sklearn.linear_model import SGDClassifier  # noqa: E402
from sklearn.metrics import average_precision_score as ap  # noqa: E402

from experiments import data_cache  # noqa: E402
from experiments.determinism import seed_everything  # noqa: E402
from models.fedavg_svm.client import FraudFLClient  # noqa: E402
from models.fedavg_svm.run import _load_base_cfg  # noqa: E402


def scores(w, b, x):
    m = SGDClassifier(loss="hinge")
    m.coef_, m.intercept_ = np.asarray(w, np.float64), np.asarray(b, np.float64)
    m.classes_, m.n_features_in_ = np.array([0, 1]), x.shape[1]
    return m.decision_function(x)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--tmp", required=True)
    ap_.add_argument("--seed", type=int, required=True)
    a = ap_.parse_args()
    warnings.filterwarnings("ignore")
    seed = a.seed
    tmp = Path(a.tmp) / f"svmw_seed{seed}"
    logged = pd.read_csv(REPO / f"results/seeds/seed{seed}/logs/baf/svm/svm_iid_alpha-_none_seed{seed}_rounds.csv")

    cfg = _load_base_cfg()
    cfg.update(dataset="baf", random_seed=seed, oversampling="none")
    seed_everything(seed)
    data, _ = data_cache.get_preprocessed("baf", seed, cache_root=tmp)
    clients, _ = data_cache.get_partition_clients("baf", seed, "iid", None, 5, cache_root=tmp)
    xv, yv, xt, yt = data["x_val"], data["y_val"], data["x_test"], data["y_test"]
    nf = xv.shape[1]

    params = [np.zeros((1, nf), np.float32), np.zeros(1, np.float32)]
    hist_w, hist_b, rows = [], [], []
    for rnd in range(1, int(cfg["num_rounds"]) + 1):
        res, local_val = [], []
        for c in clients:
            cl = FraudFLClient(client_data=c, cfg=cfg, seed=seed)
            p, n, _ = cl.fit(params, {"local_epochs": 1, "round": rnd})
            res.append((p, n))
            local_val.append(ap(yv, scores(p[0], p[1], xv)))
        params = aggregate(res)
        w, b = params[0].astype(np.float64).ravel(), params[1].astype(np.float64)
        hist_w.append(w); hist_b.append(b)
        aw, ab = np.mean(hist_w, 0), np.mean(hist_b, 0)
        r = dict(round=rnd, val_auprc=ap(yv, scores(w[None], b, xv)), test_auprc=ap(yt, scores(w[None], b, xt)),
                 tail_avg_val=ap(yv, scores(aw[None], ab, xv)), tail_avg_test=ap(yt, scores(aw[None], ab, xt)),
                 local_val_min=min(local_val), local_val_max=max(local_val), w_norm=np.linalg.norm(w))
        if rnd > 1:
            d = w - hist_w[-2]
            r["rel_change"] = np.linalg.norm(d) / np.linalg.norm(w)
            r["cos_prev"] = float(w @ hist_w[-2] / (np.linalg.norm(w) * np.linalg.norm(hist_w[-2])))
        rows.append(r)
    R = pd.DataFrame(rows)
    diff = float(np.max(np.abs(R.val_auprc.to_numpy() - logged.val_auprc.to_numpy())))
    if diff > 1e-6:
        raise SystemExit(f"replay does not reproduce the logged curve (max diff {diff}); stopping")
    out = HERE / "cache" / f"svm_weight_check_seed{seed}.csv"
    R.to_csv(out, index=False)
    shutil.rmtree(tmp, ignore_errors=True)
    pd.set_option("display.width", 200)
    print(R.round(4).to_string(index=False))
    print("reproduces logged val curve, max diff", diff, "->", out)


if __name__ == "__main__":
    main()
