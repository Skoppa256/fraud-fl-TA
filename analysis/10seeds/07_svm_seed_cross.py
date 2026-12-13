"""Does a seed's FedAvg-SVM level on BAF IID come from its data or from SGD's sample order?

Crosses the two sources of randomness that the run seed controls for SVM:

  data seed  - the 70/15/15 split and the IID client partition (results/cache recipe)
  SGD seed   - each client's SGDClassifier random_state (= SGD seed + client_id)

For each data seed d and SGD seed g in the 10 thesis seeds, it replays the as-run
FedAvg-SVM loop (same code path as 04_svm_step_check.py: the repo's client,
server evaluation and Flower's aggregate) and records val/test AUPRC per round.

Gate: every diagonal cell (g == d) must reproduce the logged run in
results/seeds/seed<d>/logs/baf/svm/ (per-round val AUPRC and final test AUPRC
within 1e-6, and the data and partition hashes); otherwise the script stops.

Writes analysis/10seeds/cache/svm_seed_cross/data<d>.csv only. The data cache
goes to --tmp and is deleted afterwards.

    python analysis/10seeds/07_svm_seed_cross.py --tmp /path/to/scratch --data-seeds 1 2 3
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
from sklearn.metrics import average_precision_score  # noqa: E402

from experiments import data_cache  # noqa: E402
from experiments.determinism import seed_everything  # noqa: E402
from models.fedavg_svm.client import FraudFLClient  # noqa: E402
from models.fedavg_svm.run import _load_base_cfg  # noqa: E402
from models.fedavg_svm.server import make_server_eval_fn  # noqa: E402

SEEDS = [1, 2, 3, 4, 5, 6, 7, 42, 123, 2024]


def test_auprc(params, x, y):
    m = SGDClassifier(loss="hinge")
    m.coef_, m.intercept_ = params[0].astype(np.float64), params[1].astype(np.float64)
    m.classes_, m.n_features_in_ = np.array([0, 1]), x.shape[1]
    return float(average_precision_score(y, m.decision_function(x)))


def replay(clients, cfg, sgd_seed, data, nf):
    eval_fn, state = make_server_eval_fn(cfg=cfg, x_val=data["x_val"], y_val=data["y_val"],
                                         x_test=data["x_test"], y_test=data["y_test"])
    params = [np.zeros((1, nf), np.float32), np.zeros(1, np.float32)]
    eval_fn(0, params, {})
    out = []
    for rnd in range(1, int(cfg["num_rounds"]) + 1):
        res = []
        for c in clients:  # client-id order
            cl = FraudFLClient(client_data=c, cfg=cfg, seed=sgd_seed)
            p, n, _ = cl.fit(params, {"local_epochs": int(cfg["local_epochs"]), "round": rnd})
            res.append((p, n))
        params = aggregate(res)
        _, met = eval_fn(rnd, params, {})
        out.append((rnd, met["val_auprc"], test_auprc(params, data["x_test"], data["y_test"])))
    return out, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--data-seeds", type=int, nargs="+", default=SEEDS)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    outdir = HERE / "cache" / "svm_seed_cross"
    outdir.mkdir(parents=True, exist_ok=True)
    for d in a.data_seeds:
        tmp = Path(a.tmp) / f"svmx_data{d}"
        log_dir = REPO / f"results/seeds/seed{d}/logs/baf/svm"
        logged = pd.read_csv(log_dir / f"svm_iid_alpha-_none_seed{d}.csv").iloc[0]
        logged_r = pd.read_csv(log_dir / f"svm_iid_alpha-_none_seed{d}_rounds.csv")
        cfg = _load_base_cfg()
        cfg.update(dataset="baf", random_seed=d, oversampling="none")
        seed_everything(d)
        data, dhash = data_cache.get_preprocessed("baf", d, cache_root=tmp)
        clients, phash = data_cache.get_partition_clients("baf", d, "iid", None, 5, cache_root=tmp)
        if dhash != logged.data_hash or phash != logged.partition_hash:
            raise SystemExit(f"data seed {d}: data/partition hash differs from the logged run; stopping")
        nf = int(data["x_train"].shape[1])
        rows = []
        for g in [d] + [s for s in SEEDS if s != d]:  # diagonal first, so the gate fails fast
            out, state = replay(clients, cfg, g, data, nf)
            if g == d:
                vd = float(np.max(np.abs(np.array([o[1] for o in out]) - logged_r.val_auprc.to_numpy())))
                td = abs(state["final_test"]["test_auprc"] - float(logged.test_auprc))
                if vd > 1e-6 or td > 1e-6:
                    raise SystemExit(f"data seed {d}: diagonal does not reproduce the logged run "
                                     f"(val {vd}, test {td}); stopping")
                print(f"data seed {d}: diagonal reproduces logged run (val diff {vd:.1e}, test diff {td:.1e})", flush=True)
            rows += [dict(data_seed=d, sgd_seed=g, round=r, val_auprc=v, test_auprc=t) for r, v, t in out]
            print(f"data seed {d} sgd seed {g}: round-20 test {out[-1][2]:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(outdir / f"data{d}.csv", index=False)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
