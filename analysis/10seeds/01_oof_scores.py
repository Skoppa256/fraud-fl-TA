from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = HERE / "cache"
import sys, numpy as np, pandas as pd
sys.path.insert(0, str(REPO))
from preprocessing.baf import BAFPreprocessor, _TARGET_COLUMN, _SIDE_COLUMN
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score as ap
OUT=str(CACHE)+'/'
p=BAFPreprocessor(str(REPO/'data/baf/baf.csv'))
df=pd.read_csv(p.data_path)
y=df[_TARGET_COLUMN].to_numpy(); month=df[_SIDE_COLUMN].to_numpy()
X=p._build_feature_frame(df).to_numpy(np.float32)
# one fixed out-of-fold scorer, independent of every thesis seed
oof=np.zeros(len(y))
for k,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=999).split(X,y)):
    m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,random_state=0).fit(X[tr],y[tr])
    oof[te]=m.predict_proba(X[te])[:,1]; print('fold',k,ap(y[te],oof[te]),flush=True)
np.save(OUT+'oof.npy',oof)
rows=[]
idx=np.arange(len(y))
for s in [1,2,3,4,5,6,7,42,123,2024]:
    itr,itmp=train_test_split(idx,test_size=0.30,stratify=y,random_state=s)
    iva,ite=train_test_split(itmp,test_size=0.50,stratify=y[itmp],random_state=s)
    np.save(OUT+f'test_idx_{s}.npy',ite)
    r=dict(seed=s,n_test=len(ite),fraud_test=int(y[ite].sum()),
           oof_auprc_test=ap(y[ite],oof[ite]),oof_auprc_val=ap(y[iva],oof[iva]),oof_auprc_train=ap(y[itr],oof[itr]))
    for mo in range(8): r[f'test_fraud_m{mo}']=int(((month[ite]==mo)&(y[ite]==1)).sum())
    rows.append(r)
R=pd.DataFrame(rows); R.to_csv(OUT+'oof_by_seed.csv',index=False)
pd.set_option('display.width',250); print(R.round(4))
