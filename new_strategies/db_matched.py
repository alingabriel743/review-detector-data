import sys,json,glob; sys.path.insert(0,'../src/experiments')
import torch,numpy as np,pandas as pd; from common import *; import e16_distilbert_logo as e; from sklearn.metrics import roc_auc_score
df=load_corpus(); ids={p['paper_id'] for p in json.load(open('papers.json'))}; H=df[(df.source=='peerread_iclr_2017')&df.paper_id.astype(str).isin(ids)]; tr=df[~df.group.isin(set(H.group))]
g=pd.DataFrame([{'set':f[4:-6],**json.loads(l)} for f in sorted(glob.glob('gen_*_*.jsonl')) for l in open(f)]); out={}
for seed in (42,1,2):
    e.RANDOM_SEED=seed; m,tok=e.train(tr.review_text.tolist(),tr.label.values,'mps'); ph=e.predict(m,tok,H.review_text.values,'mps'); pa=e.predict(m,tok,g.review_text.values,'mps')
    o={'fpr':float((ph>=.5).mean())}
    for s in g.set.unique(): p=pa[(g.set==s).values]; o[s]={'n':len(p),'recall':float((p>=.5).mean()),'auc':float(roc_auc_score(np.r_[np.zeros(len(ph)),np.ones(len(p))],np.r_[ph,p]))}
    out[seed]=o; json.dump(out,open('db_matched.json','w'),indent=1); print(seed,{k:(v if k=='fpr' else (round(v['recall'],3),round(v['auc'],3))) for k,v in o.items()},flush=True)
