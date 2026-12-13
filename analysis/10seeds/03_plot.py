from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = HERE / "cache"
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=str(CACHE)+'/'
import sys; sys.path.insert(0,str(REPO))
y=pd.read_csv(str(REPO/'data/baf/baf.csv'),usecols=['fraud_bool']).fraud_bool.to_numpy()
oof=np.load(S+'oof.npy'); sel=np.load(S+'tsne_sel.npy'); E=np.load(S+'tsne_emb.npy')
thr=np.quantile(oof[y==0],0.99)
BG,INK,MUTED,GREY,BLUE,ORANGE='#fcfcfb','#0b0b0b','#52514e','#d6d4cc','#2a78d6','#eb6834'
plt.rcParams.update({'font.size':10,'axes.edgecolor':GREY,'text.color':INK,'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED})
C=pd.read_csv(S+'easy_counts.csv').set_index('seed')
ys=y[sel]; easy=(oof[sel]>thr)
fig,ax=plt.subplots(2,2,figsize=(11,10.5),facecolor=BG)
def base(a): a.scatter(E[ys==0,0],E[ys==0,1],s=1.5,c=GREY,lw=0,rasterized=True); a.set_xticks([]); a.set_yticks([]); a.set_facecolor(BG)
a=ax[0,0]; base(a)
a.scatter(*E[(ys==1)&~easy].T,s=3,c=ORANGE,lw=0,label='hard fraud (scored below top 1% of legit)')
a.scatter(*E[(ys==1)&easy].T,s=3,c=BLUE,lw=0,label='easy fraud (scored in top 1% of legit)')
a.set_title('All 11,029 BAF frauds + 20,000 sampled legit rows',loc='left',fontsize=11)
a.legend(loc='lower left',markerscale=4,frameon=False,fontsize=8.5)
inset=set(sel)
for a,s,lab in [(ax[0,1],2,'easiest'),(ax[1,0],7,'hardest'),(ax[1,1],3,'3rd hardest')]:
    base(a); t=np.load(S+f'test_idx_{s}.npy'); m=np.isin(sel,t)&(ys==1)
    a.scatter(*E[m&~easy].T,s=4,c=ORANGE,lw=0); a.scatter(*E[m&easy].T,s=6,c=BLUE,lw=0)
    r=C.loc[s]
    a.set_title(f'Seed {s} test frauds ({lab} test set)',loc='left',fontsize=11)
    a.text(0.02,0.02,f"easy frauds: {int(r.easy_frauds)} of 1,654\nlegit rows scored like fraud: {int(r.legit_above_thr):,}\nfixed-scorer AUPRC: {r.oof_auprc:.3f}",
           transform=a.transAxes,fontsize=9,va='bottom',color=INK)
fig.suptitle('BAF test splits by seed (t-SNE): the test sets cover the same regions',x=0.02,ha='left',fontsize=13)
fig.tight_layout(rect=(0,0,1,0.97)); fig.savefig(str(HERE/'figures/tsne_baf_splits.png'),dpi=130,facecolor=BG)

import pandas as pd
m=pd.read_csv(REPO/'results/seeds/_bundle/metrics_long.csv')
b=m[(m.dataset=='baf')&(m.condition=='centralized')]
A=b.pivot_table(index='seed',columns='model',values='test_auprc').mean(1)
fig,a=plt.subplots(figsize=(7,5),facecolor=BG); a.set_facecolor(BG)
x=C.oof_auprc.reindex(A.index); 
for s in A.index:
    hi=s in (3,7); a.scatter(x[s],A[s],s=70 if hi else 45,c=ORANGE if hi else BLUE,edgecolors=BG,linewidths=2,zorder=3)
    a.annotate(f'seed {s}',(x[s],A[s]),xytext=(7,-3),textcoords='offset points',fontsize=9,color=INK if hi else MUTED)
a.grid(color='#ecebe6',lw=0.8); [a.spines[k].set_visible(False) for k in ('top','right')]
a.set_xlabel('AUPRC of one fixed out-of-fold scorer on that seed\'s test set\n(measures how hard the test draw is; no thesis model involved)')
a.set_ylabel('Mean test AUPRC of the 6 thesis models (centralized)')
a.set_title('Hard test draw → low score (Spearman ρ = 0.82, p = 0.004)',loc='left',fontsize=11)
fig.tight_layout(); fig.savefig(str(HERE/'figures/testdraw_vs_models.png'),dpi=130,facecolor=BG)
from scipy.stats import spearmanr
print('spearman', spearmanr(x,A)); print('sd test-draw', np.std(C.oof_auprc,ddof=1), 'sd models', np.std(A,ddof=1))
