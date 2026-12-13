"""ULB centralized: is a seed's test draw easy or hard for a neutral scorer?

Same idea as 01_oof_scores.py for BAF. One fixed out-of-fold scorer
(HistGradientBoostingClassifier, 300 iterations, lr 0.05, 5-fold
StratifiedKFold with random_state 999, independent of every thesis seed)
scores every row of data/creditcard/creditcard.csv. Each thesis seed's test
indices are rebuilt with preprocessing/creditcard.py's split (70/15/15,
stratified, random_state = seed), and the scorer's AUPRC on those rows says how
hard that seed's test draw is.

Also per seed: how many test frauds the scorer ranks below the k-th highest
legit in that same test set (k = 10, 50), i.e. frauds that need many false
alarms before they are caught.

Writes analysis/10seeds/cache/ulb_oof.npy, cache/ulb_test_idx_<s>.npy and
cache/ulb_oof_by_seed.csv. Reads no results; writes nothing outside cache/.
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score as ap

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = HERE / "cache"
SEEDS = [1, 2, 3, 4, 5, 6, 7, 42, 123, 2024]

df = pd.read_csv(REPO / "data/creditcard/creditcard.csv")
y = df["Class"].to_numpy()
X = df.drop(columns=["Class"]).to_numpy(np.float32)
assert len(y) == 284807 and y.sum() == 492, (len(y), y.sum())
oof = np.zeros(len(y))
for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=999).split(X, y)):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(X[tr], y[tr])
    oof[te] = m.predict_proba(X[te])[:, 1]
    print("fold", k, round(ap(y[te], oof[te]), 4), flush=True)
np.save(CACHE / "ulb_oof.npy", oof)
print("all rows OOF AUPRC", round(ap(y, oof), 4))

idx = np.arange(len(y))
rows = []
for s in SEEDS:
    itr, itmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=s)
    iva, ite = train_test_split(itmp, test_size=0.50, stratify=y[itmp], random_state=s)
    np.save(CACHE / f"ulb_test_idx_{s}.npy", ite)
    yt, st = y[ite], oof[ite]
    legit_sorted = np.sort(st[yt == 0])[::-1]
    r = dict(seed=s, n_test=len(ite), fraud_test=int(yt.sum()),
             oof_auprc_test=ap(yt, st), oof_auprc_val=ap(y[iva], oof[iva]), oof_auprc_train=ap(y[itr], oof[itr]))
    for kk in (10, 50):
        r[f"fraud_below_legit{kk}"] = int(((yt == 1) & (st < legit_sorted[kk - 1])).sum())
    rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(CACHE / "ulb_oof_by_seed.csv", index=False)
pd.set_option("display.width", 200)
print(R.round(4).to_string(index=False))
