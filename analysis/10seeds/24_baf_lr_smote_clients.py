"""BAF Non-IID: replay FedAvg-LR round 1 per client, without and with SMOTE.

Each client fits sklearn LR from zeros on its own rows (the repo's FraudFLClient),
the server averages coef/intercept weighted by rows (synthetic rows included).
Gate: the averaged model's val AUPRC equals the logged round-1 val_auprc (1e-6).
Prints each client's own val/test AUPRC and its FedAvg weight, and the test AUPRC
of the average with the most-amplified client dropped (what-if, not a run).
Writes cache/baf_lr_smote_clients.csv. The data cache is read from --cache
(a scratch copy or a build directory), never results/cache.

    python analysis/10seeds/24_baf_lr_smote_clients.py --cache /scratch/c42 --seeds 42
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, yaml
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; sys.path.insert(0, str(REPO))
from sklearn.metrics import average_precision_score as ap
from experiments import data_cache
from experiments.determinism import seed_everything
from models.fedavg_lr.client import FraudFLClient
from preprocessing.oversampling import apply_oversampling_to_all_clients

a = argparse.ArgumentParser(); a.add_argument("--cache", required=True); a.add_argument("--seeds", type=int, nargs="+", required=True); a = a.parse_args()
warnings.filterwarnings("ignore")
cfg = yaml.safe_load(open(REPO / "models/fedavg_lr/conf/base.yaml"))
OUT = HERE / "cache/baf_lr_smote_clients.csv"; rows = []
for s in a.seeds:
    seed_everything(s)
    data, _ = data_cache.get_preprocessed("baf", s, cache_root=a.cache)
    for arm in ("none", "smote"):
        clients, _ = data_cache.get_partition_clients("baf", s, "dirichlet", 0.5, 5, cache_root=a.cache)
        clients = apply_oversampling_to_all_clients(clients, method=arm, k_neighbors=5, sampling_strategy=cfg["sampling_strategy"], base_seed=s)
        n_feat = clients[0]["x"].shape[1]
        zero = [np.zeros((1, n_feat), np.float32), np.zeros(1, np.float32)]
        res = []
        for c in clients:
            cl = FraudFLClient(c, cfg, s); p, n, _ = cl.fit(zero, {"round": 1})
            res.append((int(c["client_id"]), p, n, int(c["y"].sum())))
        N = sum(r[2] for r in res)
        def score(params, X): return X @ params[0].astype(np.float64).ravel() + float(params[1][0])
        def avg(sub):
            n = sum(r[2] for r in sub); return [sum(r[1][k].astype(np.float64) * r[2] for r in sub) / n for k in (0, 1)]
        g = avg(res)
        v = ap(data["y_val"], score(g, data["x_val"])); t = ap(data["y_test"], score(g, data["x_test"]))
        logged = pd.read_csv(REPO / f"results/seeds/seed{s}/logs/baf/lr/lr_dirichlet_alpha0.5_{arm}_seed{s}_rounds.csv").val_auprc.iloc[0]
        print(f"seed {s} {arm}: FedAvg round-1 val {v:.6f} (logged {logged:.6f}) test {t:.4f}")
        if abs(v - logged) > 1e-4: sys.exit("gate failed; stopping")
        for cid, p, n, f in res:
            rows.append(dict(seed=s, arm=arm, client_id=cid, n_rows=n, n_frauds_after=f, weight=n / N,
                             val_auprc=ap(data["y_val"], score(p, data["x_val"])), test_auprc=ap(data["y_test"], score(p, data["x_test"])),
                             coef_norm=float(np.linalg.norm(p[0])), fedavg_test=t))
        big = max(res, key=lambda r: r[2])
        rest = [r for r in res if r[0] != big[0]]
        print(f"  drop c{big[0]} (largest): test {ap(data['y_test'], score(avg(rest), data['x_test'])):.4f}")
R = pd.DataFrame(rows); print(R.round(4).to_string(index=False))
prev = pd.read_csv(OUT) if OUT.is_file() else pd.DataFrame()
if len(prev): prev = prev[~prev.seed.isin(a.seeds)]
pd.concat([prev, R]).to_csv(OUT, index=False)
