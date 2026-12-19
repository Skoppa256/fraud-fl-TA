"""BAF: out-of-fold scores with the PaySim/ULB scorers, so the three datasets
can be compared with the same models.

01_oof_scores.py scored BAF with HistGradientBoosting only, while PaySim (19)
and ULB (12) were scored with LR and XGBoost. This adds, for BAF, the scorers
of 19_paysim_oof.py exactly:
  lr   StandardScaler + LogisticRegression(C=1, max_iter=1000)
  xgb  XGBClassifier(300 trees, depth 6, lr 0.1, hist)
on the features 01 used (BAFPreprocessor._build_feature_frame; sentinel NaN
median-imputed on each fold's train part, as the thesis pipeline does), out-of-fold
over StratifiedKFold(5, shuffle=True, random_state=999), the folds of 01/12/19
and independent of every thesis seed.

Writes cache/baf_oof_lr.npy and cache/baf_oof_xgb.npy (skipped when present;
cache/oof.npy, the HGB scores BAB 4 uses, is not touched). Then prints, for
every dataset and scorer, the share of frauds scored above the legit
(1 - FPR) quantile at FPR 0.1%, 1% and 5%, and Smith et al.'s (2014) instance
hardness 1 - p(fraud) for the frauds. Nothing in buku/ reads these files.
"""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score as ap
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = HERE / "cache"
sys.path.insert(0, str(REPO))
from preprocessing.baf import BAFPreprocessor, _TARGET_COLUMN

p = BAFPreprocessor(str(REPO / "data/baf/baf.csv"))
df = pd.read_csv(p.data_path)
y = df[_TARGET_COLUMN].to_numpy()
X = p._build_feature_frame(df).to_numpy(np.float32); del df
print("BAF rows", len(y), "frauds", int(y.sum()), "features", X.shape[1], flush=True)

# The sentinel columns hold NaN until BAFPreprocessor._impute_sentinels fills
# them with the train median; SimpleImputer does the same on each fold's train
# part, for both scorers, so they see the features the thesis models see.
imp = lambda: SimpleImputer(strategy="median")
mk = {"lr": lambda: make_pipeline(imp(), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
      "xgb": lambda: make_pipeline(imp(), XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                                        tree_method="hist", n_jobs=8, random_state=0))}
for name, f in mk.items():
    out = CACHE / f"baf_oof_{name}.npy"
    if out.is_file():
        print(name, "present, not recomputed:", out); continue
    o = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=999).split(X, y)):
        o[te] = f().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        print(name, "fold", k, round(ap(y[te], o[te]), 4), flush=True)
    if np.isnan(o).any():
        raise SystemExit(f"{name}: rows left unscored; {out} not written")
    np.save(out, o)
    print(name, "all rows OOF AUPRC", round(ap(y, o), 4), flush=True)

# --- the three datasets, same scorers ---------------------------------------
LABELS = {"PaySim": (REPO / "data/paysim/paysim.csv", "isFraud"),
          "ULB": (REPO / "data/creditcard/creditcard.csv", "Class"),
          "BAF": (REPO / "data/baf/baf.csv", "fraud_bool")}
FILES = {"PaySim": {"lr": "paysim_oof_lr.npy", "xgb": "paysim_oof_xgb.npy"},
         "ULB": {"lr": "ulb_oof_lr.npy", "xgb": "ulb_oof_xgb.npy", "hgb": "ulb_oof.npy"},
         "BAF": {"lr": "baf_oof_lr.npy", "xgb": "baf_oof_xgb.npy", "hgb": "oof.npy"}}
rows = []
for ds, (path, col) in LABELS.items():
    yy = pd.read_csv(path, usecols=[col])[col].to_numpy(); fr = yy == 1
    for sc, fn in FILES[ds].items():
        fp = CACHE / fn
        if not fp.is_file():
            raise SystemExit(f"missing out-of-fold scores: {fp}")
        s = np.load(fp)
        if len(s) != len(yy):
            raise SystemExit(f"{fp}: {len(s)} scores for {len(yy)} rows in {path}")
        r = {"dataset": ds, "scorer": sc, "fraud_prior": fr.mean(), "oof_auprc": ap(yy, s)}
        for t in (0.001, 0.01, 0.05):
            r[f"caught_fpr{t}"] = np.mean(s[fr] > np.quantile(s[~fr], 1 - t))
        ih = 1 - s[fr]
        r.update(ih_median=np.median(ih), ih_mean=ih.mean(), ih_gt_half=np.mean(ih > 0.5))
        rows.append(r)
R = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(R.round(4).to_string(index=False))
