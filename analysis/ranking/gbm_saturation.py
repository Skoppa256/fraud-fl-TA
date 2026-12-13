"""GBM saturation check for the blocks where GBM's worst rank or max regret falls.

    ~/miniconda3/envs/fraud-fl/bin/python analysis/ranking/gbm_saturation.py \
        --tmp <scratch dir> --block baf/iid/none --seeds 1 2 3 4 5 6 7 42 123 2024

Federated GBM is best-model selection: each client fits a
HistGradientBoostingClassifier on its own rows (after SMOTE in the SMOTE arm), the
server cuts each at the boosting prefix with the best validation AUPRC and keeps
the client with the highest validation AUPRC. Clients retrain identically every
round, so round 1 is replayed with the repo's own GBMClient, oversampling and
iteration selection (the method of analysis/10seeds/16_ulb_gbm_iid_clients.py,
generalised to any dataset and arm).

For the winning client it records k* (trees kept) and the number of test rows
whose predicted probability is exactly 1.0 in float64, and, separately, >= 1 - 1e-12
(the count the 10seeds cache reports).

Gates (stops on failure, writes nothing for that seed):
  - every client's validation AUPRC equals run.log "[server] round 1 | client_k_auprc="
    to 4 decimals;
  - the winner equals selected_client=;
  - the winner's test AUPRC equals the logged test_auprc within 1e-6;
  - k* equals n_iter_selected in clean_summary.csv.

Writes results/ranking/gbm_saturation_replay.csv (rows replaced per seed and block).
Reads results/seeds/** only. The data cache goes in --tmp and is deleted.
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

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import yaml  # noqa: E402
from sklearn.metrics import average_precision_score as ap  # noqa: E402

from experiments import data_cache  # noqa: E402
from experiments.determinism import seed_everything  # noqa: E402
from models.gbm_bestmodel.client import GBMClient  # noqa: E402
from models.gbm_bestmodel.iteration_selection import select_best_iteration, truncate_to_iterations  # noqa: E402
from preprocessing.oversampling import apply_oversampling_to_all_clients  # noqa: E402

OUT = REPO / "results/ranking/gbm_saturation_replay.csv"
SCHEME = {"iid": ("iid", None, "ana"), "noniid": ("dirichlet", 0.5, "a0.5")}
LOGNAME = {"iid": "iid_alpha-", "noniid": "dirichlet_alpha0.5"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tmp", required=True)
    p.add_argument("--block", required=True, help="dataset/condition/arm, federated only")
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--sampling_strategy", type=float, default=0.01)
    a = p.parse_args()
    warnings.filterwarnings("ignore")
    ds, cond, arm = a.block.split("/")
    if cond not in SCHEME:
        sys.exit(f"{a.block}: only federated blocks (iid, noniid) are replayed here")
    scheme, alpha, tag = SCHEME[cond]
    cfg = yaml.safe_load(open(REPO / "models/gbm_bestmodel/conf/base.yaml"))
    armdir = "smote" if arm == "smote" else "no-smote"
    for seed in a.seeds:
        root = REPO / f"results/seeds/seed{seed}"
        run = root / f"sweep/{ds}_{armdir}_{cond}_gbm_{tag}_s{seed}/run.log"
        if not run.is_file():
            sys.exit(f"missing {run}")
        line = next((l for l in run.read_text().splitlines() if l.startswith("[server] round 1 |")), None)
        if line is None:
            sys.exit(f"{run}: no '[server] round 1 |' line")
        lv = {int(k): float(v) for k, v in re.findall(r"client_(\d)_auprc=([0-9.]+)", line)}
        lsel = int(re.search(r"selected_client=(\d+)", line).group(1))
        log = root / f"logs/{ds}/gbm/gbm_{LOGNAME[cond]}_{arm}_seed{seed}.csv"
        ltest = float(pd.read_csv(log).iloc[0].test_auprc)
        cs = pd.read_csv(root / "clean_summary.csv")
        sch_cs = "dirichlet" if cond == "noniid" else "iid"
        r_cs = cs[(cs.model == "gbm") & (cs.dataset == ds) & (cs.scheme == sch_cs) & (cs.oversampling == arm)]
        if len(r_cs) != 1:
            sys.exit(f"seed {seed}: {len(r_cs)} clean_summary rows for gbm {a.block}")
        n_iter_logged = int(r_cs.n_iter_selected.iloc[0])

        tmp = Path(a.tmp) / f"gbmsat_{ds}_{seed}"
        seed_everything(seed)
        d, _ = data_cache.get_preprocessed(ds, seed, cache_root=tmp)
        clients, _ = data_cache.get_partition_clients(ds, seed, scheme, alpha, 5, cache_root=tmp)
        clients = apply_oversampling_to_all_clients(
            clients, method="smote" if arm == "smote" else "none",
            k_neighbors=int(cfg.get("smote_k_neighbors", 5)),
            sampling_strategy=a.sampling_strategy, base_seed=seed)
        res = []
        for c in clients:
            cid = int(c["client_id"])
            cl = GBMClient(x_local=c["x"], y_local=c["y"], client_id=cid, cfg=cfg, seed=seed)
            cl.fit([], {"round": 1})
            k, _, val = select_best_iteration(cl.model, d["x_val"], d["y_val"])
            if abs(round(val, 4) - lv[cid]) > 1e-4:
                sys.exit(f"seed {seed} {a.block} client {cid}: val {val:.4f} vs logged {lv[cid]:.4f}; stopping")
            res.append((val, cid, k, cl.model))
        val, win, k, model = max(res, key=lambda t: (t[0], -t[1]))
        pt = truncate_to_iterations(model, k).predict_proba(d["x_test"])[:, 1]
        test = ap(d["y_test"], pt)
        if win != lsel or abs(test - ltest) > 1e-6 or k != n_iter_logged:
            sys.exit(f"seed {seed} {a.block}: winner {win}/{lsel}, test {test:.6f}/{ltest:.6f}, "
                     f"k {k}/{n_iter_logged}; stopping")
        row = dict(seed=seed, block=a.block, winner=win, k_star=k, n_iter_logged=n_iter_logged,
                   winner_train_rows=int(len(clients[win]["y"])), winner_train_frauds=int(np.sum(clients[win]["y"])),
                   test_auprc=test, test_rows_p1=int(np.sum(pt == 1.0)),
                   test_rows_ge_1m1e12=int(np.sum(pt >= 1 - 1e-12)), max_p=float(pt.max()))
        print(row, flush=True)
        prev = pd.read_csv(OUT) if OUT.is_file() else pd.DataFrame()
        if len(prev):
            prev = prev[~((prev.seed == seed) & (prev.block == a.block))]
        OUT.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([prev, pd.DataFrame([row])]).to_csv(OUT, index=False)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
