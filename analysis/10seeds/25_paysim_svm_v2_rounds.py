"""PaySim Non-IID tanpa SMOTE: FedAvg-SVM v2 global model, round by round, from its saved trace.

Reads v2/results/svm/B_main/seed<N>/v2/paysim/svm_v2_dirichlet_alpha0.5_none_seed<N>_trace.csv
(seed 42: the selected grid run, eta0 1.0 / decay 0.5) and scores each round's
(intercept, coef) with decision = X w + b on val and test. Gates: round-20 test AUPRC
equals the run's test_auprc_last, and the best-val round equals best_round.
Also prints the cosine between each round's w and centralized LinearSVC's w (C=1,
the repo's centralized SVM) fitted on the same seed's train split.
Data cache from --cache (scratch), never results/cache. Writes cache/paysim_svm_v2_rounds.csv.

    python analysis/10seeds/25_paysim_svm_v2_rounds.py --cache /scratch/p --seeds 42 6
"""
import argparse, glob, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; sys.path.insert(0, str(REPO))
from sklearn.metrics import average_precision_score as ap
from sklearn.svm import LinearSVC
from experiments import data_cache

a = argparse.ArgumentParser(); a.add_argument("--cache", required=True); a.add_argument("--seeds", type=int, nargs="+", required=True)
a.add_argument("--no-central", action="store_true"); a = a.parse_args()
warnings.filterwarnings("ignore")
OUT = HERE / "cache/paysim_svm_v2_rounds.csv"; rows = []
for s in a.seeds:
    if s == 42:
        f = [p for p in glob.glob(str(REPO / "v2/results/svm/B_grid/**/paysim/svm_v2_dirichlet*none*seed42_v2.csv"), recursive=True)
             if (lambda d: d.eta0.iloc[0] == 1.0 and d.decay.iloc[0] == 0.5)(pd.read_csv(p))]
    else:
        f = [str(REPO / f"v2/results/svm/B_main/seed{s}/v2/paysim/svm_v2_dirichlet_alpha0.5_none_seed{s}_v2.csv")]
    if len(f) != 1: sys.exit(f"seed {s}: expected one summary, found {f}")
    summ = pd.read_csv(f[0]).iloc[0]
    T = pd.read_csv(f[0].replace("_v2.csv", "_trace.csv"))
    data, _ = data_cache.get_preprocessed("paysim", s, cache_root=a.cache)
    wc = None
    if not a.no_central:
        m = LinearSVC(C=1.0, random_state=s).fit(data["x_train"], data["y_train"]); wc = m.coef_.ravel()
        print(f"seed {s}: centralized LinearSVC test {ap(data['y_test'], m.decision_function(data['x_test'])):.4f}", flush=True)
    for _, r in T.iterrows():
        w = r[[c for c in T.columns if c.startswith("coef_")]].to_numpy(float); b = float(r.intercept)
        rows.append(dict(seed=s, round=int(r["round"]), val=ap(data["y_val"], data["x_val"] @ w + b),
                         test=ap(data["y_test"], data["x_test"] @ w + b), w_norm=np.linalg.norm(w), b=b,
                         cos_central=float(w @ wc / np.linalg.norm(w) / np.linalg.norm(wc)) if wc is not None else np.nan))
    R = pd.DataFrame([x for x in rows if x["seed"] == s])
    if abs(R.test.iloc[-1] - summ.test_auprc_last) > 1e-6: sys.exit(f"seed {s}: round-20 test {R.test.iloc[-1]} vs {summ.test_auprc_last}")
    if int(R.loc[R.val.idxmax(), "round"]) != int(summ.best_round): sys.exit(f"seed {s}: best round mismatch")
    print(R.round(4).to_string(index=False), flush=True)
R = pd.DataFrame(rows); prev = pd.read_csv(OUT) if OUT.is_file() else pd.DataFrame()
if len(prev): prev = prev[~prev.seed.isin(a.seeds)]
pd.concat([prev, R]).to_csv(OUT, index=False)
