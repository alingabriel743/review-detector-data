import sys,json; sys.path.insert(0,'../src/experiments')
from common import *; from e12_extractor_agreement import icc; from models import FIXED_XGB,base_model
import pandas as pd,numpy as np
o=pd.read_csv('retest_items.csv').set_index('id'); n=pd.DataFrame([json.loads(l) for l in open('retest.jsonl')]).drop_duplicates('id').set_index('id'); o=o.loc[n.index]
A,B=o[MARKER_NAMES],n[MARKER_NAMES]; print('n',len(n),o.source.value_counts().to_dict())
hum=(o.source=='peerread_iclr_2017').values
for m in MARKER_NAMES: print(f'{m:26s} ICC {icc(A[m].values,B[m].values)[0]:.3f} human-only {icc(A[m].values[hum],B[m].values[hum])[0]:.3f} MAD {abs(A[m]-B[m]).mean():.3f} mean shift {(B[m]-A[m]).mean():+.3f}')
df=load_corpus(); y=(~hum).astype(int); G=set(df.loc[[int(i[1:]) for i in o.index]].group); t=df[~df.group.isin(G)]
c=base_model('XGBoost',t.label.values).set_params(**FIXED_XGB).fit(t[MARKER_NAMES].values,t.label.values)
for k,X in(('original scores',A),('CLI rescored',B)): p=c.predict_proba(X.values)[:,1]>.5; print(k,'correct',(p==y).mean().round(3),'human flagged',int(p[hum].sum()),'/',hum.sum(),'AI missed',int((~p[~hum]).sum()),'/',(~hum).sum())
print('identical scores share',round(float((abs(A-B)<1e-9).values.mean()),3))
