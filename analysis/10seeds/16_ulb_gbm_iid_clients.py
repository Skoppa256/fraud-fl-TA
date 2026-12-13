"""ULB IID without SMOTE: what each GBM client scored, and how many trees it kept.

Federated GBM is best-model selection: each client fits a
HistGradientBoostingClassifier on its own rows, the server cuts each at the
boosting prefix with the best validation AUPRC, and keeps the one client with
the highest validation AUPRC. This replays round 1 (clients retrain identically
each round) with the repo's GBMClient and iteration selection and scores every
client on test, with the number of test rows whose probability is exactly 1.

Variant (not a thesis setting): the same client with l2_regularization = 1.0.

Gates (stops on failure): each client's validation AUPRC matches the run.log
line "[server] round 1 | client_k_auprc=..." to 4 decimals; the winner matches
selected_client=; the winner's test AUPRC matches the logged test_auprc (1e-6).
Writes cache/ulb_gbm_iid_clients.csv (replaces rows per seed). Data cache in --tmp, deleted.
"""
from __future__ import annotations
import argparse, re, shutil, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score as ap
from experiments import data_cache
from experiments.determinism import seed_everything
from models.gbm_bestmodel.client import GBMClient
from models.gbm_bestmodel.iteration_selection import select_best_iteration, truncate_to_iterations

OUT = HERE / "cache" / "ulb_gbm_iid_clients.csv"


def main():
    ap_ = argparse.ArgumentParser(); ap_.add_argument("--tmp", required=True)
    ap_.add_argument("--seeds", type=int, nargs="+", required=True); a = ap_.parse_args()
    warnings.filterwarnings("ignore")
    cfg = yaml.safe_load(open(REPO / "models/gbm_bestmodel/conf/base.yaml"))
    for seed in a.seeds:
        run = REPO / f"results/seeds/seed{seed}/sweep/creditcard_no-smote_iid_gbm_ana_s{seed}/run.log"
        line = next(l for l in run.read_text().splitlines() if l.startswith("[server] round 1 |"))
        lv = {int(k): float(v) for k, v in re.findall(r"client_(\d)_auprc=([0-9.]+)", line)}
        lsel = int(re.search(r"selected_client=(\d+)", line).group(1))
        ltest = float(pd.read_csv(REPO / f"results/seeds/seed{seed}/logs/creditcard/gbm/gbm_iid_alpha-_none_seed{seed}.csv").iloc[0].test_auprc)
        tmp = Path(a.tmp) / f"ulbgbmiid{seed}"
        seed_everything(seed)
        d, _ = data_cache.get_preprocessed("creditcard", seed, cache_root=tmp)
        clients, _ = data_cache.get_partition_clients("creditcard", seed, "iid", None, 5, cache_root=tmp)
        rows = []
        for c in clients:
            cid = int(c["client_id"])
            cl = GBMClient(x_local=c["x"], y_local=c["y"], client_id=cid, cfg=cfg, seed=seed)
            cl.fit([], {"round": 1})
            k, _, val = select_best_iteration(cl.model, d["x_val"], d["y_val"])
            mk = truncate_to_iterations(cl.model, k)
            pt = mk.predict_proba(d["x_test"])[:, 1]
            if abs(round(val, 4) - lv[cid]) > 1e-4:
                sys.exit(f"seed {seed} client {cid}: val {val:.4f} vs logged {lv[cid]:.4f}; stopping")
            m2 = HistGradientBoostingClassifier(**{**cl.model.get_params(), "l2_regularization": 1.0}).fit(c["x"], c["y"])
            k2, _, val2 = select_best_iteration(m2, d["x_val"], d["y_val"])
            t2 = ap(d["y_test"], truncate_to_iterations(m2, k2).predict_proba(d["x_test"])[:, 1])
            rows.append(dict(seed=seed, client_id=cid, n_frauds=int(c["y"].sum()), k_star=k, val_auprc=val,
                             test_auprc=ap(d["y_test"], pt), test_rows_p1=int((pt >= 1 - 1e-12).sum()),
                             l2_k_star=k2, l2_val_auprc=val2, l2_test_auprc=t2))
        R = pd.DataFrame(rows)
        win = int(R.loc[R.val_auprc.idxmax(), "client_id"])
        if win != lsel or abs(R.set_index("client_id").loc[win, "test_auprc"] - ltest) > 1e-6:
            sys.exit(f"seed {seed}: winner {win} (logged {lsel}) or test differs from logged {ltest}; stopping")
        R["winner"] = R.client_id == win
        R["l2_winner"] = R.client_id == int(R.loc[R.l2_val_auprc.idxmax(), "client_id"])
        print(R.round(4).to_string(index=False), flush=True)
        prev = pd.read_csv(OUT) if OUT.is_file() else pd.DataFrame()
        if len(prev): prev = prev[prev.seed != seed]
        pd.concat([prev, R]).to_csv(OUT, index=False)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
