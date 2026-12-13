"""ULB: the test-draw check of 11_ulb_oof.py with three neutral scorers.

11's HistGradientBoosting scorer reaches only 0.67 AUPRC on ULB, below every
thesis model, so this adds two scorers closer to the thesis models:
  lr   LogisticRegression (StandardScaler, max_iter 2000)
  xgb  xgboost XGBClassifier (300 trees, depth 6, lr 0.1)
  hgb  11's scorer (read from cache/ulb_oof.npy)
All are out-of-fold over the same 5 folds (StratifiedKFold, random_state 999),
independent of every thesis seed. Per seed, each scorer's AUPRC on that seed's
test rows (cache/ulb_test_idx_<s>.npy from 11) is compared with the logged
ULB centralized tanpa SMOTE test AUPRC (results/seeds/_bundle/metrics_long.csv,
read only). Writes cache/ulb_oof_<lr|xgb>.npy and cache/ulb_oof_multi_by_seed.csv.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score as ap
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = HERE / "cache"
SEEDS = [1, 2, 3, 4, 5, 6, 7, 42, 123, 2024]

df = pd.read_csv(REPO / "data/creditcard/creditcard.csv")
y = df["Class"].to_numpy(); X = df.drop(columns=["Class"]).to_numpy(np.float32)
scores = {"hgb": np.load(CACHE / "ulb_oof.npy")}
mk = {"lr": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
      "xgb": lambda: XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, n_jobs=8, random_state=0)}
for name, f in mk.items():
    p = CACHE / f"ulb_oof_{name}.npy"
    if p.is_file():
        scores[name] = np.load(p); continue
    o = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=999).split(X, y):
        o[te] = f().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    np.save(p, o); scores[name] = o
    print(name, "all-rows OOF AUPRC", round(ap(y, o), 4), flush=True)

M = pd.read_csv(REPO / "results/seeds/_bundle/metrics_long.csv")
M = M[(M.dataset == "creditcard") & (M.condition == "centralized") & (M.smote == "none")]
T = M.pivot_table(index="seed", columns="model", values="test_auprc")
rows = []
for s in SEEDS:
    ite = np.load(CACHE / f"ulb_test_idx_{s}.npy")
    rows.append({"seed": s, **{f"oof_{k}": ap(y[ite], v[ite]) for k, v in scores.items()}})
R = pd.DataFrame(rows).set_index("seed")
R["oof_mean"] = R.mean(1)
R = R.join(T)
R["models_mean"] = T.mean(1); R["models_mean_no_ft"] = T.drop(columns="bert_fraud").mean(1)
R.to_csv(CACHE / "ulb_oof_multi_by_seed.csv")
pd.set_option("display.width", 220)
print(R.round(4))
print("\nSpearman of each model (and the means) with each scorer, over 10 seeds:")
cols = list(T.columns) + ["models_mean", "models_mean_no_ft"]
S = pd.DataFrame({sc: {c: spearmanr(R[sc], R[c]).statistic for c in cols} for sc in ["oof_hgb", "oof_lr", "oof_xgb", "oof_mean"]})
print(S.round(2))
print("\nSpearman between the models themselves:")
print(T.corr("spearman").round(2))
