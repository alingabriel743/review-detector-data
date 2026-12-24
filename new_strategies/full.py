import sys,json; sys.path.insert(0,'../src/experiments')
from common import *; from models import FIXED_XGB,base_model; from e12_extractor_agreement import icc; import pandas as pd,numpy as np
W='../outputs/experiments/cli_rescoring/'; df=load_corpus(); C=set(df.review_text.str.strip())
s=pd.concat([pd.read_csv(W+'S1_items.csv'),pd.read_csv(W+'S1b_items.csv')]).set_index('id'); s=s[s.review_text.astype(str).str.strip().isin(C)]
F=pd.DataFrame([json.loads(l) for l in open('full_scores.jsonl')]).drop_duplicates('id').set_index('id')
t=df[~df.group.isin(set(s.group))]; c=base_model('XGBoost',t.label.values).set_params(**FIXED_XGB).fit(t[MARKER_NAMES].values,t.label.values)
A=s.loc[F.index,MARKER_NAMES]; B=F[MARKER_NAMES]; X=s[MARKER_NAMES].copy(); X.loc[F.index]=B.values; y=s.label.values
p0=c.predict_proba(s[MARKER_NAMES].values)[:,1]>.5; p1=c.predict_proba(X.values)[:,1]>.5
print('sample',len(s),'rescored full',len(F),s.loc[F.index].stratum.value_counts().to_dict())
for n,p in(('first 3000',p0),('complete',p1)): print(n,'acc',round((p==y).mean()*100,2),'FPR',round(p[y==0].mean()*100,2),'FNR',round((~p[y==1]).mean()*100,2))
print('agreement all',round((p0==p1).mean()*100,2),'on truncated',round((p0==p1)[s.index.isin(F.index)].mean()*100,2),'changed',int((p0!=p1).sum()))
print({m:(round((B[m]-A[m]).mean(),3),round(float(abs(B[m]-A[m]).mean()),3)) for m in MARKER_NAMES})
