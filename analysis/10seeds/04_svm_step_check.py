"""Offline check: does FedAvg-SVM on BAF IID oscillate because each round restarts SGD's step size?

Replays the federated SVM loop without Flower, using the repo's own client
(`models.fedavg_svm.client.FraudFLClient`), server evaluation
(`models.fedavg_svm.server.make_server_eval_fn`) and Flower's own `aggregate`
(the weighted mean that FedAvg applies), with clients in id order as
`in_client_order` does. Two variants:

  as_run   - exactly what the sweep did: a fresh client each round, and
             sklearn's fit() resets the step counter t_ to 1.
  carry_t  - identical, except each client's step counter carries over from
             its previous round, so the "optimal" step size keeps shrinking.

Gate: as_run must reproduce the logged per-round validation AUPRC and the
final test AUPRC of results/seeds/seed<N>/logs/baf/svm/ (and the data and
partition hashes). If it does not, the script stops with an error.

Writes only analysis/10seeds/cache/svm_step_check_*.csv. The preprocessing and
partition caches it needs are built in a temporary directory (argument
--tmp), never in results/cache.

    python analysis/10seeds/04_svm_step_check.py --tmp /path/to/scratch [--seeds 2 7]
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
from models.fedavg_svm.client import FraudFLClient, _initialise_unfit  # noqa: E402
from models.fedavg_svm.run import _load_base_cfg  # noqa: E402
from models.fedavg_svm.server import make_server_eval_fn  # noqa: E402
from preprocessing.oversampling import apply_oversampling_to_all_clients  # noqa: E402

SEEDS = [1, 2, 3, 4, 5, 6, 7, 42, 123, 2024]


class CarrySGD(SGDClassifier):
    """SGDClassifier whose fit() starts from a carried step counter instead of 1."""

    carry_t: float | None = None

    @property
    def t_(self):
        return self._t

    @t_.setter
    def t_(self, value):
        # sklearn's _fit() writes t_ = 1.0 before training; replace that one write.
        if value == 1.0 and self.carry_t is not None:
            value = self.carry_t
        self._t = value


def run_variant(variant, clients, cfg, seed, data, n_features):
    eval_fn, state = make_server_eval_fn(
        cfg=cfg, x_val=data["x_val"], y_val=data["y_val"],
        x_test=data["x_test"], y_test=data["y_test"],
    )
    params = [np.zeros((1, n_features), np.float32), np.zeros(1, np.float32)]
    eval_fn(0, params, {})
    carried = {}
    rows = []
    for rnd in range(1, int(cfg["num_rounds"]) + 1):
        results = []
        for c in clients:  # client-id order, as in_client_order
            cl = FraudFLClient(client_data=c, cfg=cfg, seed=seed)
            if variant == "carry_t":
                m = CarrySGD(**cl.model.get_params())
                m.carry_t = carried.get(c["client_id"])
                _initialise_unfit(m, n_features)
                cl.model = m
            p, n, _ = cl.fit(params, {"local_epochs": int(cfg["local_epochs"]), "round": rnd})
            carried[c["client_id"]] = float(cl.model.t_)
            results.append((p, n))
        params = aggregate(results)
        _, met = eval_fn(rnd, params, {})
        ev = SGDClassifier(loss="hinge")
        ev.coef_ = params[0].astype(np.float64)
        ev.intercept_ = params[1].astype(np.float64)
        ev.classes_ = np.array([0, 1])
        ev.n_features_in_ = n_features
        test_auprc = float(average_precision_score(data["y_test"], ev.decision_function(data["x_test"])))
        rows.append(dict(seed=seed, variant=variant, round=rnd, val_auprc=met["val_auprc"],
                         test_auprc=test_auprc, step_counter_end=carried[clients[0]["client_id"]]))
    return rows, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", required=True, help="scratch dir for the data/partition caches")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    out_rounds = HERE / "cache" / "svm_step_check_rounds.csv"
    all_rows, gate = [], []
    for seed in a.seeds:
        tmp = Path(a.tmp) / f"svmcache_seed{seed}"
        log_dir = REPO / f"results/seeds/seed{seed}/logs/baf/svm"
        logged_sum = pd.read_csv(log_dir / f"svm_iid_alpha-_none_seed{seed}.csv").iloc[0]
        logged_rounds = pd.read_csv(log_dir / f"svm_iid_alpha-_none_seed{seed}_rounds.csv")

        cfg = _load_base_cfg()
        cfg.update(dataset="baf", random_seed=seed, oversampling="none")
        cfg["partition"] = {"scheme": "iid", "alpha": None}
        seed_everything(seed)
        data, dhash = data_cache.get_preprocessed("baf", seed, cache_root=tmp)
        clients, phash = data_cache.get_partition_clients("baf", seed, "iid", None, 5, cache_root=tmp)
        clients = apply_oversampling_to_all_clients(
            clients, method="none", k_neighbors=int(cfg.get("smote_k_neighbors", 5)),
            sampling_strategy=cfg.get("sampling_strategy", "auto"), base_seed=seed)
        n_features = int(data["x_train"].shape[1])

        for variant in ("as_run", "carry_t"):
            rows, state = run_variant(variant, clients, cfg, seed, data, n_features)
            all_rows += rows
            if variant == "as_run":
                mine = np.array([r["val_auprc"] for r in rows])
                maxdiff = float(np.max(np.abs(mine - logged_rounds.val_auprc.to_numpy())))
                tdiff = abs(state["final_test"]["test_auprc"] - float(logged_sum.test_auprc))
                ok = (dhash == logged_sum.data_hash and phash == logged_sum.partition_hash
                      and maxdiff < 1e-6 and tdiff < 1e-6)
                gate.append(dict(seed=seed, data_hash_match=dhash == logged_sum.data_hash,
                                 partition_hash_match=phash == logged_sum.partition_hash,
                                 max_val_diff=maxdiff, final_test_diff=tdiff, reproduces=ok))
                print(gate[-1], flush=True)
                if not ok:
                    raise SystemExit(f"seed {seed}: as_run does not reproduce the logged run; stopping")
        shutil.rmtree(tmp, ignore_errors=True)
        pd.DataFrame(all_rows).to_csv(out_rounds, index=False)
    pd.DataFrame(gate).to_csv(HERE / "cache" / "svm_step_check_gate.csv", index=False)
    print("wrote", out_rounds)


if __name__ == "__main__":
    main()
