"""Adaptation: add AI reviews of k matched papers (all sets) to training, test on the other papers. 5 paper-level splits."""
import sys; src=open('matched.py').read().split("out={}\n")[0]; exec(src)
from sklearn.model_selection import KFold
P=np.array(sorted(ids)); res={}
ok=~g[MARKER_NAMES].isna().any(axis=1).values
A=g[ok].reset_index(drop=True); print('scored AI',len(A))
def feats(n,tx,mk): return {'LLM markers, XGBoost':lambda:mk,'Rule-based markers, XGBoost':lambda:rb(tx),'Stylometry, XGBoost':lambda:stylometric_frame(tx).values,'Word TF-IDF, LR':lambda:list(tx)}[n]()
for n in('LLM markers, XGBoost','Rule-based markers, XGBoost','Stylometry, XGBoost','Word TF-IDF, LR'):
    Ftr,Fh,Fa=feats(n,tr.review_text,tr[MARKER_NAMES].values),feats(n,te_h.review_text,te_h[MARKER_NAMES].values),feats(n,A.review_text,A[MARKER_NAMES].values)
    for k in(0,10,20,50):
        R=[];FP=[];AU=[]
        for r in range(5):
            pp=np.random.default_rng(r).permutation(P); add,test=set(pp[:k]),set(pp[50:])
            a,b=A.paper_id.isin(add).values,A.paper_id.isin(test).values; h_add,h=te_h.paper_id.astype(str).isin(add).values,te_h.paper_id.astype(str).isin(test).values
            yy=np.r_[y,np.zeros(h_add.sum()),np.ones(a.sum())]; ww=(yy==0).sum()/(yy==1).sum()
            if 'TF-IDF' in n:
                vv=TfidfVectorizer(sublinear_tf=True,min_df=2,max_features=50000,ngram_range=(1,2)); q=lambda L,m:[t for t,z in zip(L,m) if z]
                m=LogisticRegression(max_iter=5000,C=4.0,class_weight={0:1,1:ww}).fit(vv.fit_transform(Ftr+q(Fh,h_add)+q(Fa,a)),yy); pa,ph=m.predict_proba(vv.transform(q(Fa,b)))[:,1],m.predict_proba(vv.transform(q(Fh,h)))[:,1]
            else:
                m=base_model('XGBoost',yy).set_params(**FIXED_XGB).fit(np.vstack([Ftr,Fh[h_add],Fa[a]]),yy); pa,ph=m.predict_proba(Fa[b])[:,1],m.predict_proba(Fh[h])[:,1]
            R.append(pd.Series(pa>.5).groupby(A.set[b].values).mean()); FP.append((ph>.5).mean()); AU.append(roc_auc_score(np.r_[np.zeros(len(ph)),np.ones(len(pa))],np.r_[ph,pa]))
        M=pd.concat(R,axis=1).mean(axis=1); res[f'{n}|{k}']={'recall':M.to_dict(),'recall_all':float(M.mean()),'fpr':float(np.mean(FP)),'auc':float(np.mean(AU))}; print(f'{n:28s} k={k:2d} mean recall {100*M.mean():.1f} FPR {100*np.mean(FP):.2f} AUC {np.mean(AU):.3f}',{i:round(100*x) for i,x in M.items()},flush=True)
json.dump(res,open('adapt_results.json','w'),indent=1)
