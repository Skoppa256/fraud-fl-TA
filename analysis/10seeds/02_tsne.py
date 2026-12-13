from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = HERE / "cache"
import sys, numpy as np, pandas as pd
sys.path.insert(0, str(REPO))
from preprocessing.baf import BAFPreprocessor, _TARGET_COLUMN
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score as ap
S=str(CACHE)+'/'
p=BAFPreprocessor(str(REPO/'data/baf/baf.csv'))
df=pd.read_csv(p.data_path); y=df[_TARGET_COLUMN].to_numpy()
X=p._build_feature_frame(df).to_numpy(np.float32)
X=np.where(np.isnan(X),np.nanmedian(X,0),X); X=StandardScaler().fit_transform(X)
oof=np.load(S+'oof.npy')
thr=np.quantile(oof[y==0],0.99)   # "easy" fraud = scored above 99% of legit rows
seeds=[1,2,3,4,5,6,7,42,123,2024]; T={s:np.load(S+f'test_idx_{s}.npy') for s in seeds}
rows=[]
for s in seeds:
    t=T[s]; f=t[y[t]==1]; l=t[y[t]==0]
    rows.append(dict(seed=s,oof_auprc=ap(y[t],oof[t]),easy_frauds=int((oof[f]>thr).sum()),
        legit_above_thr=int((oof[l]>thr).sum()),
        precision_in_top=(oof[f]>thr).sum()/((oof[f]>thr).sum()+(oof[l]>thr).sum())))
C=pd.DataFrame(rows).sort_values('oof_auprc'); C.to_csv(S+'easy_counts.csv',index=False); print(C.round(4).to_string(index=False))
rng=np.random.default_rng(0)
fr=np.where(y==1)[0]; lg=rng.choice(np.where(y==0)[0],20000,replace=False)
sel=np.concatenate([lg,fr])
E=TSNE(2,perplexity=30,init='pca',random_state=0,n_jobs=8).fit_transform(X[sel])
np.save(S+'tsne_sel.npy',sel); np.save(S+'tsne_emb.npy',E); print('tsne done')
