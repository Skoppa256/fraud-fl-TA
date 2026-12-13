"""ULB IID or Non-IID without SMOTE (--condition): how good are FedXGBllr's fixed client tree ensembles?

FedXGBllr builds each client's XGBoost once in round 0 and then trains only a
1D CNN over the 5 x 50 tree outputs; on ULB IID the CNN moves its validation
AUPRC by 0.0003-0.004 per round, so the trees set the level. This refits each
client's ensemble with the logged client settings (run.log XGBoost block:
50 trees, lr 0.1, depth 6, subsample 0.8, alpha 5, gamma 5, min_child_weight 1,
base_score 0.5, tree_method hist, random_state = seed) on the same IID partition
(data and partition hashes checked against the logged FedXGBllr run) and scores
on test:
  client_k     one client's ensemble alone
  sum5         the sum of the five ensembles' margins (no CNN)
  pooled       the same settings fit on all training rows (one big client)
APPROXIMATION: the logged trees were built on CUDA, this refit is on CPU, and
the CNN is not replayed, so nothing here is gated against the logged test AUPRC.
Writes cache/ulb_fedxgbllr_trees.csv (IID) or cache/ulb_fedxgbllr_trees_noniid.csv, with _smote appended for --smote
(synthetic counts per client are checked against results/seeds/_bundle/partitions.csv). Data cache in --tmp, deleted.
"""
from __future__ import annotations
import argparse, shutil, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score as ap
from experiments import data_cache
from experiments.determinism import seed_everything
from preprocessing.smote import apply_smote


def xgb(seed):
    return XGBClassifier(objective="binary:logistic", learning_rate=0.1, max_depth=6, n_estimators=50, subsample=0.8,
                         alpha=5, gamma=5, min_child_weight=1, base_score=0.5, tree_method="hist",
                         random_state=seed, n_jobs=8)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--tmp", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--condition", choices=["iid", "noniid"], default="iid")
    p.add_argument("--smote", action="store_true", help="per-client SMOTE as the FedXGBllr client does it"); a = p.parse_args()
    sm = "smote" if a.smote else "none"
    P = pd.read_csv(REPO / "results/seeds/_bundle/partitions.csv")
    P = P[(P.dataset == "creditcard") & (P.condition == a.condition)]
    scheme, alpha, tag = ("iid", None, "iid_alpha-") if a.condition == "iid" else ("dirichlet", 0.5, "dirichlet_alpha0.5")
    warnings.filterwarnings("ignore")
    rows = []
    for s in a.seeds:
        lg = pd.read_csv(REPO / f"results/seeds/seed{s}/logs/creditcard/fedxgbllr/fedxgbllr_{tag}_{sm}_seed{s}.csv").iloc[0]
        tmp = Path(a.tmp) / f"ulbfx{s}"
        seed_everything(s)
        d, dh = data_cache.get_preprocessed("creditcard", s, cache_root=tmp)
        clients, ph = data_cache.get_partition_clients("creditcard", s, scheme, alpha, 5, cache_root=tmp)
        if dh != lg.data_hash or ph != lg.partition_hash:
            sys.exit(f"seed {s}: data/partition hash differs from the logged FedXGBllr run; stopping")
        margins, r = [], dict(seed=s, logged_fedxgbllr=float(lg.test_auprc))
        for c in clients:
            if a.smote:  # models/fedxgbllr/hfedxgboost/client.py: apply_smote, k 5, strategy 0.01, base_seed = run seed
                n0 = len(c["y"])
                c = {**c, **apply_smote(dict(c), enabled=True, k_neighbors=5, sampling_strategy=0.01, base_seed=s)}
                ref = P[(P.seed == s) & (P.client_id == int(c["client_id"]))].iloc[0]
                if len(c["y"]) - n0 != int(ref.smote_synthetic if ref.smote_synthetic == ref.smote_synthetic else 0):
                    sys.exit(f"seed {s} client {c['client_id']}: {len(c['y']) - n0} synthetic, bundle says {ref.smote_synthetic}; stopping")
            m = xgb(s).fit(c["x"], c["y"])
            mg = m.predict(d["x_test"], output_margin=True); margins.append(mg)
            r[f"client_{int(c['client_id'])}"] = ap(d["y_test"], mg) if c["y"].sum() > 0 else float("nan")  # no frauds: undefined, not 0
        r["sum5"] = ap(d["y_test"], np.sum(margins, 0))
        r["pooled"] = ap(d["y_test"], xgb(s).fit(d["x_train"], d["y_train"]).predict(d["x_test"], output_margin=True))
        rows.append(r); print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
    out = HERE / "cache" / f"ulb_fedxgbllr_trees{'' if a.condition == 'iid' else '_noniid'}{'_smote' if a.smote else ''}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
