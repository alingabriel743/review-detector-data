import sys,json,glob; sys.path.insert(0,'../src/experiments')
from common import *; from models import FIXED_XGB,base_model; from textfeats import stylometric_frame; from feature_extractor import extract_markers_rulebased
from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score
import pandas as pd,numpy as np,os
df=load_corpus(); ids={p['paper_id'] for p in json.load(open('papers.json'))}
te_h=df[(df.source=='peerread_iclr_2017')&df.paper_id.astype(str).isin(ids)].reset_index(drop=True); G=set(te_h.group); tr=df[~df.group.isin(G)].reset_index(drop=True); y=tr.label.values; w=(y==0).sum()/(y==1).sum()
g=pd.DataFrame([{'set':f[4:-6],**json.loads(l)} for f in sorted(glob.glob('gen_*_*.jsonl')) for l in open(f)]); g['id']=g.set+'|'+g.paper_id
if os.path.exists('gen_scores.jsonl'): s=pd.DataFrame([json.loads(l) for l in open('gen_scores.jsonl')]).drop_duplicates('id'); g=g.merge(s,on='id',how='left')
print('train',len(tr),'human test',len(te_h),'papers',te_h.group.nunique(),'| AI',g.set.value_counts().to_dict(),'| median words human',te_h.n_words.median(),g.groupby('set').review_text.apply(lambda t:t.str.split().str.len().median()).to_dict())
rb=lambda t:pd.DataFrame([extract_markers_rulebased(x) for x in t])[MARKER_NAMES].values
X={'LLM markers, XGBoost':(tr[MARKER_NAMES].values,te_h[MARKER_NAMES].values,g[MARKER_NAMES].values if MARKER_NAMES[0] in g else None),'Rule-based markers, XGBoost':tuple(rb(t) for t in(tr.review_text,te_h.review_text,g.review_text)),'Stylometry, XGBoost':tuple(stylometric_frame(t).values for t in(tr.review_text,te_h.review_text,g.review_text))}
v=TfidfVectorizer(sublinear_tf=True,min_df=2,max_features=50000,ngram_range=(1,2)); X['Word TF-IDF, LR']=(v.fit_transform(tr.review_text),v.transform(te_h.review_text),v.transform(g.review_text))
out={}
for n,(a,b,c) in X.items():
    if c is None: continue
    ok=np.ones(len(g),bool) if 'LLM' not in n else ~np.isnan(c.astype(float)).any(1)
    m=(LogisticRegression(max_iter=5000,C=4.0,class_weight={0:1,1:w}) if 'TF-IDF' in n else base_model('XGBoost',y).set_params(**FIXED_XGB)).fit(a,y); ph=m.predict_proba(b)[:,1]; out[n]={'fpr':float((ph>.5).mean()),'fp':int((ph>.5).sum())}
    for st in sorted(g.set.unique()):
        k=((g.set==st)&ok).values
        if k.sum()<20: continue
        p=m.predict_proba(c[k])[:,1]; out[n][st]={'n':int(k.sum()),'recall':float((p>.5).mean()),'auc':float(roc_auc_score(np.r_[np.zeros(len(ph)),np.ones(len(p))],np.r_[ph,p]))}
    print(n,'FPR %.2f%%'%(100*out[n]['fpr']),{q:(z['n'],round(100*z['recall'],1),round(z['auc'],3)) for q,z in out[n].items() if isinstance(z,dict)},flush=True)
json.dump(out,open('matched_results.json','w'),indent=1)
if MARKER_NAMES[0] in g: print(pd.concat([g.groupby('set')[MARKER_NAMES].mean(),te_h[MARKER_NAMES].mean().rename('HUMAN same papers').to_frame().T]).round(2).to_string())
