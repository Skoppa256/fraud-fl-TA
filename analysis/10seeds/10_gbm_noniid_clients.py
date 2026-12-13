"""BAF Non-IID without SMOTE: what would each client's GBM have scored on test?

GBM's federated scheme is best-model selection: every client trains a
HistGradientBoostingClassifier on its own rows, the server cuts each one at the
boosting prefix with the best validation AUPRC, and keeps the single client
model with the highest validation AUPRC. Only that winner is ever scored on test.

This replays round 1 (clients retrain identically every round, so every round
picks the same winner) with the repo's own GBMClient and iteration selection,
and scores every client's model on test.

Gates (the script stops on failure):
  - each client's validation AUPRC matches the run.log line
    "[server] round 1 | client_k_auprc=..." to the 4 printed decimals;
  - the winner matches selected_client= in that line;
  - the winner's test AUPRC matches the logged test_auprc (1e-6).

Writes analysis/10seeds/cache/gbm_noniid_clients.csv (appends per seed). The
data cache goes to --tmp and is deleted afterwards.

    python analysis/10seeds/10_gbm_noniid_clients.py --tmp /path/to/scratch --seeds 123 2
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import yaml  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from experiments import data_cache  # noqa: E402
from experiments.determinism import seed_everything  # noqa: E402
from models.gbm_bestmodel.client import GBMClient  # noqa: E402
from models.gbm_bestmodel.iteration_selection import select_best_iteration, truncate_to_iterations  # noqa: E402
from preprocessing.oversampling import apply_oversampling_to_all_clients  # noqa: E402

OUT = HERE / "cache" / "gbm_noniid_clients.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    cfg = yaml.safe_load(open(REPO / "models/gbm_bestmodel/conf/base.yaml"))
    for seed in a.seeds:
        run_dir = REPO / f"results/seeds/seed{seed}/sweep/baf_no-smote_noniid_gbm_a0.5_s{seed}"
        line = next(l for l in (run_dir / "run.log").read_text().splitlines() if l.startswith("[server] round 1 |"))
        logged_val = {int(k): float(v) for k, v in re.findall(r"client_(\d)_auprc=([0-9.]+)", line)}
        logged_sel = int(re.search(r"selected_client=(\d+)", line).group(1))
        logged_test = float(pd.read_csv(
            REPO / f"results/seeds/seed{seed}/logs/baf/gbm/gbm_dirichlet_alpha0.5_none_seed{seed}.csv").iloc[0].test_auprc)

        tmp = Path(a.tmp) / f"gbmx_seed{seed}"
        seed_everything(seed)
        data, _ = data_cache.get_preprocessed("baf", seed, cache_root=tmp)
        clients, _ = data_cache.get_partition_clients("baf", seed, "dirichlet", 0.5, 5, cache_root=tmp)
        clients = apply_oversampling_to_all_clients(clients, method="none", k_neighbors=5,
                                                    sampling_strategy=cfg.get("sampling_strategy"), base_seed=seed)
        rows = []
        for c in clients:
            cl = GBMClient(x_local=c["x"], y_local=c["y"], client_id=c["client_id"], cfg=cfg, seed=seed)
            cl.fit([], {"round": 1})
            k, _, val = select_best_iteration(cl.model, data["x_val"], data["y_val"])
            mk = truncate_to_iterations(cl.model, k)
            test = float(average_precision_score(data["y_test"], mk.predict_proba(data["x_test"])[:, 1]))
            rows.append(dict(seed=seed, client_id=int(c["client_id"]), n_rows=int(len(c["y"])),
                             n_frauds=int(c["y"].sum()), k_star=k, val_auprc=val, test_auprc=test))
            if abs(round(val, 4) - logged_val[int(c["client_id"])]) > 1e-4:
                sys.exit(f"seed {seed} client {c['client_id']}: val {val:.4f} vs logged "
                         f"{logged_val[int(c['client_id'])]:.4f}; stopping")
        R = pd.DataFrame(rows)
        win = int(R.loc[R.val_auprc.idxmax(), "client_id"])
        if win != logged_sel:
            sys.exit(f"seed {seed}: winner {win} vs logged {logged_sel}; stopping")
        if abs(R.set_index("client_id").loc[win, "test_auprc"] - logged_test) > 1e-6:
            sys.exit(f"seed {seed}: winner test {R.set_index('client_id').loc[win, 'test_auprc']} "
                     f"vs logged {logged_test}; stopping")
        R["winner"] = R.client_id == win
        print(R.round(4).to_string(index=False), flush=True)
        prev = pd.read_csv(OUT) if OUT.is_file() else pd.DataFrame()
        if len(prev):
            prev = prev[prev.seed != seed]
        pd.concat([prev, R]).to_csv(OUT, index=False)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
