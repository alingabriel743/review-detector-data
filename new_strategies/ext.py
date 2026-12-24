import sys,json; sys.path.insert(0,'../src/experiments')
from common import *; from models import FIXED_XGB,base_model; import pandas as pd,numpy as np
from e07_external_polished import cluster_ci
S=pd.DataFrame([json.loads(l) for l in open('batch1.jsonl')]).drop_duplicates('id').set_index('id'); A=pd.read_csv('external_items.csv').set_index('id'); P=pd.read_csv('polished_items.csv').set_index('id'); df=load_corpus()
R=pd.read_csv('../data/polished_reviews.csv'); used=set(R.review_text.astype(str).str.strip()); pg=set(df[df.review_text.str.strip().isin(used)].group)
t=df[~df.group.isin(pg)]; c=base_model('XGBoost',t.label.values).set_params(**FIXED_XGB).fit(t[MARKER_NAMES].values,t.label.values); print('train',len(t))
out={}
def rep(n,X,g):
    p=c.predict_proba(X)[:,1]; f=p>.5; ci=cluster_ci(f,pd.Series(list(g)).reset_index(drop=True)); out[n]=dict(n=len(f),fp=int(f.sum()),fpr=float(f.mean()),ci=[float(x) for x in ci],fpr08=float((p>.8).mean())); print(n,out[n]); return f
for s in('iclr2024','elife','egu'): a=A[A.set==s]; rep(s,S.loc[a.index,MARKER_NAMES].values,a.group)
o=df.assign(t=df.review_text.str.strip()).drop_duplicates('t').set_index('t').loc[P.original.str.strip()]; q=S.loc[P.index,MARKER_NAMES]
f0=rep('original129',o[MARKER_NAMES].values,P.group); f1=rep('polished129',q.values,P.group); print('h>ai',int((~f0&f1).sum()),'ai>h',int((f0&~f1).sum()))
from scipy import stats
for m in MARKER_NAMES: print(f'{m:26s} {o[m].mean():.3f}->{q[m].mean():.3f} p {stats.wilcoxon(q[m].values,o[m].values).pvalue:.2g} | ',' '.join(f"{s} {S.loc[A[A.set==s].index,m].mean():.3f}" for s in('iclr2024','elife','egu')),f'| corpus human {df[df.label==0][m].mean():.3f}')
json.dump(out,open('ext_results.json','w'),indent=1)
