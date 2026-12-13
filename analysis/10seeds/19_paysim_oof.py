"""PaySim centralized: is a seed's test draw easy or hard?

Same idea as 11/12 for ULB. Features as preprocessing/paysim.py builds them
(identifiers dropped, two balance-error features, one-hot type). Two neutral
out-of-fold scorers over all 6,362,620 rows, 5-fold StratifiedKFold with
random_state 999 (independent of every thesis seed):
  lr   StandardScaler + LogisticRegression(C=1, max_iter=1000)  (as the thesis LR)
  xgb  XGBClassifier(300 trees, depth 6, lr 0.1, hist)
Per thesis seed, test indices are rebuilt with paysim.py's split (70/15/15,
stratified, random_state = seed) and each scorer's AUPRC on them is compared
with the logged PaySim centralized tanpa SMOTE test AUPRC (read only).
Writes cache/paysim_oof_{lr,xgb}.npy, cache/paysim_test_idx_<s>.npy and
cache/paysim_oof_by_seed.csv.
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score as ap
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from preprocessing.paysim import PaySimPreprocessor as PP, _TARGET_COLUMN

C = HERE / "cache"
SEEDS = [1, 2, 3, 4, 5, 6, 7, 42, 123, 2024]
df = pd.read_csv(REPO / "data/paysim/paysim.csv")
df = PP._one_hot_encode_type(PP._add_balance_error_features(PP._drop_identifier_columns(df)))
x_df, y = PP._split_features_and_target(df)
X = x_df.to_numpy(np.float64); del df
print("rows", len(y), "frauds", int(y.sum()), "features", list(x_df.columns), flush=True)
mk = {"lr": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
      "xgb": lambda: XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist", n_jobs=8, random_state=0)}
S = {}
for name, f in mk.items():
    p = C / f"paysim_oof_{name}.npy"
    if p.is_file():
        S[name] = np.load(p); continue
    o = np.zeros(len(y))
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=999).split(X, y)):
        o[te] = f().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        print(name, "fold", k, round(ap(y[te], o[te]), 4), flush=True)
    np.save(p, o); S[name] = o
    print(name, "all rows", round(ap(y, o), 4), flush=True)

M = pd.read_csv(REPO / "results/seeds/_bundle/metrics_long.csv")
M = M[(M.dataset == "paysim") & (M.condition == "centralized") & (M.smote == "none")]
T = M.pivot_table(index="seed", columns="model", values="test_auprc")
idx = np.arange(len(y)); rows = []
for s in SEEDS:
    itr, itmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=s)
    iva, ite = train_test_split(itmp, test_size=0.50, stratify=y[itmp], random_state=s)
    np.save(C / f"paysim_test_idx_{s}.npy", ite)
    rows.append({"seed": s, "fraud_test": int(y[ite].sum()),
                 **{f"oof_{k}": ap(y[ite], v[ite]) for k, v in S.items()},
                 **{f"oof_{k}_val": ap(y[iva], v[iva]) for k, v in S.items()}})
R = pd.DataFrame(rows).set_index("seed").join(T)
R.to_csv(C / "paysim_oof_by_seed.csv")
pd.set_option("display.width", 220)
print(R.round(4))
for sc in ["oof_lr", "oof_xgb"]:
    print(sc, {c: round(spearmanr(R[sc], R[c]).statistic, 2) for c in T.columns})
