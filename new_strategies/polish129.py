import sys,json; sys.path.insert(0,'../src/experiments')
from e13b_rescoring_analysis import *
C=set(load_corpus().review_text.str.strip()); s3=pd.read_csv(WORK/"S3_items.csv"); g3=load("S3","gemini"); s3=s3[s3.id.isin(g3.index)].join(g3[MARKER_NAMES],on="id")
o=s3[s3.version=="original"].set_index("pair").review_text.astype(str).str.strip()
s1=pd.concat([pd.read_csv(WORK/"S1_items.csv"),pd.read_csv(WORK/"S1b_items.csv")]).set_index("id"); s1=s1[s1.review_text.astype(str).str.strip().isin(C)]; X=load("S1","gemini")[MARKER_NAMES].loc[s1.index]
for n,keep in (("191 (as reported)",set(o.drop_duplicates().index)),("official only",set(o[o.isin(C)].drop_duplicates().index))):
    t=s3[s3.pair.isin(keep)]; a=t[t.version=="original"].set_index("pair")[MARKER_NAMES]; b=t[t.version=="polished"].set_index("pair")[MARKER_NAMES]; k=a.index.intersection(b.index); a,b=a.loc[k],b.loc[k]
    print("==",n,len(k)); 
    for m in MARKER_NAMES: print(f"  {m:26s} {a[m].mean():.3f} -> {b[m].mean():.3f} diff {(b[m]-a[m]).mean():+.3f} p {stats.wilcoxon(b[m],a[m]).pvalue:.3g}")
    pol=set(o.loc[list(set(o.drop_duplicates().index))]); kp=~s1.review_text.astype(str).str.strip().isin(set(o)); y=s1.label.values[kp.values]
    c=base_model("XGBoost",y).set_params(**FIXED_XGB).fit(X[kp.values].values,y); p,q=(c.predict_proba(z.values)[:,1]>=.5 for z in(a,b)); print("  train",len(y),(y==0).sum(),"FPR",round(p.mean()*100,2),"->",round(q.mean()*100,2),"h>ai",int((~p&q).sum()),"ai>h",int((p&~q).sum()),"n flagged",int(p.sum()),int(q.sum()))
