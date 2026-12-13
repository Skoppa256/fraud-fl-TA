"""PaySim Non-IID tanpa SMOTE, FedAvg-LR: replay round 1 client by client (compare 26_ for SVM v2).

Each client fits the repo's LR client (lbfgs, C=1, max_iter 1000) from zeros; the server
averages weighted by rows. Gate: the average's val AUPRC equals the logged round-1 val_auprc.
Per client: weight, |w|, |w| x weight, cosine to centralized LinearSVC (C=1) and to
centralized LR (C=1, max_iter 1000), own test AUPRC. Also the round-1 average with the
two largest clients dropped (what-if). Writes cache/paysim_lr_clients.csv.

    python analysis/10seeds/27_paysim_lr_clients.py --cache /scratch/p --seeds 6 42
"""
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, yaml
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; sys.path.insert(0, str(REPO))
from sklearn.metrics import average_precision_score as ap
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from experiments import data_cache
from experiments.determinism import seed_everything
from models.fedavg_lr.client import FraudFLClient
from preprocessing.oversampling import apply_oversampling_to_all_clients

a = argparse.ArgumentParser(); a.add_argument("--cache", required=True); a.add_argument("--seeds", type=int, nargs="+", required=True); a = a.parse_args()
warnings.filterwarnings("ignore")
cfg = yaml.safe_load(open(REPO / "models/fedavg_lr/conf/base.yaml"))
OUT = HERE / "cache/paysim_lr_clients.csv"; rows = []
cos = lambda u, v: float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
for s in a.seeds:
    seed_everything(s)
    data, _ = data_cache.get_preprocessed("paysim", s, cache_root=a.cache)
    wsvc = LinearSVC(C=1.0, random_state=s).fit(data["x_train"], data["y_train"]).coef_.ravel()
    clr = LogisticRegression(C=1.0, max_iter=1000).fit(data["x_train"], data["y_train"]); wlr = clr.coef_.ravel()
    print(f"seed {s}: centralized LR test {ap(data['y_test'], clr.decision_function(data['x_test'])):.4f}", flush=True)
    clients, _ = data_cache.get_partition_clients("paysim", s, "dirichlet", 0.5, 5, cache_root=a.cache)
    clients = apply_oversampling_to_all_clients(clients, method="none", k_neighbors=5, sampling_strategy=0.01, base_seed=s)
    nf = clients[0]["x"].shape[1]; zero = [np.zeros((1, nf), np.float32), np.zeros(1, np.float32)]
    res = []
    for c in clients:
        p, n, _ = FraudFLClient(c, cfg, s).fit(zero, {"round": 1})
        res.append((int(c["client_id"]), p[0].astype(np.float64).ravel(), float(p[1][0]), n, int(c["y"].sum())))
    def avg(sub):
        n = sum(r[3] for r in sub); return sum(r[1] * r[3] for r in sub) / n, sum(r[2] * r[3] for r in sub) / n
    w, b = avg(res); N = sum(r[3] for r in res)
    v = ap(data["y_val"], data["x_val"] @ w + b)
    logged = pd.read_csv(REPO / f"results/seeds/seed{s}/logs/paysim/lr/lr_dirichlet_alpha0.5_none_seed{s}_rounds.csv").val_auprc.iloc[0]
    print(f"seed {s}: round-1 val {v:.6f} logged {logged:.6f}", flush=True)
    if abs(v - logged) > 1e-4: sys.exit("gate failed; stopping")
    big = sorted(res, key=lambda r: -r[3])[:2]; wr, br = avg([r for r in res if r not in big])
    print(f"  without c{big[0][0]}, c{big[1][0]}: test {ap(data['y_test'], data['x_test'] @ wr + br):.4f}")
    for cid, wk, bk, n, f in res + [(-1, w, b, N, -1)]:
        rows.append(dict(seed=s, client_id=cid, n_rows=n, n_frauds=f, weight=n / N, w_norm=np.linalg.norm(wk), pull=np.linalg.norm(wk) * n / N,
                         b=bk, cos_svc=cos(wk, wsvc), cos_lr=cos(wk, wlr), own_test=ap(data["y_test"], data["x_test"] @ wk + bk)))
R = pd.DataFrame(rows); print(R.round(4).to_string(index=False))
prev = pd.read_csv(OUT) if OUT.is_file() else pd.DataFrame()
if len(prev): prev = prev[~prev.seed.isin(a.seeds)]
pd.concat([prev, R]).to_csv(OUT, index=False)
