"""PaySim Non-IID tanpa SMOTE, SVM v2 (eta0 1.0, decay 0.5): replay round 1 client by client.

Each client starts from zeros (the server's initial model) and fits with the v2 client
(fresh SGDClassifier, derive_seed(seed, 1, cid), averaged SGD, constant step 1/1.5, 5 epochs).
Gate: the row-weighted average equals round 1 of the saved trace (float32 tolerance).
Per client: rows, frauds, FedAvg weight, |w|, |w| x weight (its pull on the average),
cosine to centralized LinearSVC (C=1), and its own test AUPRC.
Data cache from --cache (scratch). Writes cache/paysim_svm_v2_clients.csv.

    python analysis/10seeds/26_paysim_svm_v2_clients.py --cache /scratch/p --seeds 42 6
"""
import argparse, copy, glob, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, yaml
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; sys.path.insert(0, str(REPO))
from sklearn.metrics import average_precision_score as ap
from sklearn.svm import LinearSVC
from experiments import data_cache
from experiments.determinism import seed_everything
from preprocessing.oversampling import apply_oversampling_to_all_clients
from v2.models.fedavg_svm_v2.client import FraudFLClient

a = argparse.ArgumentParser(); a.add_argument("--cache", required=True); a.add_argument("--seeds", type=int, nargs="+", required=True); a = a.parse_args()
warnings.filterwarnings("ignore")
cfg = yaml.safe_load(open(REPO / "v2/models/fedavg_svm_v2/conf/base.yaml"))
cfg["v2"].update(optimizer="bcd", eta0=1.0, decay=0.5)
OUT = HERE / "cache/paysim_svm_v2_clients.csv"; rows = []
for s in a.seeds:
    seed_everything(s)
    trace = (glob.glob(str(REPO / f"v2/results/svm/B_main/seed{s}/v2/paysim/svm_v2_dirichlet_alpha0.5_none_seed{s}_trace.csv")) if s != 42 else
             [p.replace("_v2.csv", "_trace.csv") for p in glob.glob(str(REPO / "v2/results/svm/B_grid/**/paysim/svm_v2_dirichlet*none*seed42_v2.csv"), recursive=True)
              if (lambda d: d.eta0.iloc[0] == 1.0 and d.decay.iloc[0] == 0.5)(pd.read_csv(p))])
    if len(trace) != 1: sys.exit(f"seed {s}: trace not found uniquely: {trace}")
    t1 = pd.read_csv(trace[0]).iloc[0]
    data, _ = data_cache.get_preprocessed("paysim", s, cache_root=a.cache)
    wc = LinearSVC(C=1.0, random_state=s).fit(data["x_train"], data["y_train"]).coef_.ravel()
    clients, _ = data_cache.get_partition_clients("paysim", s, "dirichlet", 0.5, 5, cache_root=a.cache)
    clients = apply_oversampling_to_all_clients(clients, method="none", k_neighbors=5, sampling_strategy=0.01, base_seed=s)
    nf = clients[0]["x"].shape[1]; zero = [np.zeros((1, nf), np.float32), np.zeros(1, np.float32)]
    res = []
    for c in clients:
        cl = FraudFLClient(c, copy.deepcopy(cfg), s); p, n, _ = cl.fit(zero, {"round": 1, "local_epochs": 1})
        res.append((int(c["client_id"]), p[0].astype(np.float64).ravel(), float(p[1][0]), n, int(c["y"].sum())))
    N = sum(r[3] for r in res)
    w = sum(r[1] * r[3] for r in res) / N; b = sum(r[2] * r[3] for r in res) / N
    wt = t1[[c for c in t1.index if c.startswith("coef_")]].to_numpy(float)
    err = max(np.abs(w - wt).max(), abs(b - t1.intercept)); print(f"seed {s}: round-1 average vs trace max |diff| {err:.2e}", flush=True)
    if err > 1e-3 * max(1, np.abs(wt).max(), abs(t1.intercept)): sys.exit("gate failed; stopping")
    for cid, wk, bk, n, f in res:
        rows.append(dict(seed=s, client_id=cid, n_rows=n, n_frauds=f, weight=n / N, w_norm=np.linalg.norm(wk),
                         pull=np.linalg.norm(wk) * n / N, b=bk, cos_central=float(wk @ wc / np.linalg.norm(wk) / np.linalg.norm(wc)),
                         own_test=ap(data["y_test"], data["x_test"] @ wk + bk)))
    rows.append(dict(seed=s, client_id=-1, n_rows=N, weight=1.0, w_norm=np.linalg.norm(w), b=b,
                     cos_central=float(w @ wc / np.linalg.norm(w) / np.linalg.norm(wc)), own_test=ap(data["y_test"], data["x_test"] @ w + b)))
R = pd.DataFrame(rows); print(R.round(4).to_string(index=False))
prev = pd.read_csv(OUT) if OUT.is_file() else pd.DataFrame()
if len(prev): prev = prev[~prev.seed.isin(a.seeds)]
pd.concat([prev, R]).to_csv(OUT, index=False)
