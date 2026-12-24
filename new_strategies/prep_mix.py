"""Paragraph-level mixtures: a human block and an AI block written for the SAME manuscript; AI share 25/50/75% of ~400 words. Plus typography-normalized texts of the 400-review sample."""
import sys,json,re; sys.path.insert(0,'../src/experiments')
from common import *; import pandas as pd,numpy as np
df=load_corpus(); P=[p['paper_id'] for p in json.load(open('papers.json'))]; H=df[df.source=='peerread_iclr_2017'].assign(paper_id=lambda d:d.paper_id.astype(str)); rng=np.random.default_rng(42)
AI={k:{j['paper_id']:j['review_text'] for j in map(json.loads,open(f'gen_{k}.jsonl'))} for k in('neutral_claude','blind_claude','neutral_gemini','blind_gemini','blind_gpt')}
sent=lambda t:[x for x in re.split(r'(?<=[.!?])\s+',re.sub(r'\s+',' ',re.sub(r'[#*_>`|]+|-{3,}',' ',t)).strip()) if len(x.split())>2]
def take(t,n):
    S=sent(t); i=int(rng.integers(0,max(1,len(S)//3))); o=[];w=0
    for x in S[i:]+S[:i]:
        if w>=n: break
        o.append(x); w+=len(x.split())
    return ' '.join(o),w
R=[]; ks=list(AI)
for n,p in enumerate(P):
    h=H[H.paper_id==p].sort_values('n_words',ascending=False).iloc[0].review_text; k=ks[n%5]; k=k if p in AI[k] else 'blind_claude'
    for s in(25,50,75):
        a,wa=take(AI[k][p],4*s); b,wb=take(h,4*(100-s)); ai_first=bool(rng.integers(0,2)); R.append({'id':f'mix{s}|{p}','review_text':(a+'\n\n'+b) if ai_first else (b+'\n\n'+a),'share':wa/(wa+wb),'gen':k})
M=pd.DataFrame(R); print(M.groupby(M.id.str[:5]).share.agg(['count','mean','min']), M.review_text.str.split().str.len().median(), M.gen.value_counts().to_dict())
W='../outputs/experiments/cli_rescoring/'; s=pd.concat([pd.read_csv(W+'S1_items.csv'),pd.read_csv(W+'S1b_items.csv')]); s=s[s.review_text.astype(str).str.strip().isin(set(df.review_text.str.strip()))]
N=pd.DataFrame({'id':'norm|'+s.id,'review_text':[normalize_typography(t) for t in s.review_text]}); N=N[(N.review_text.values!=s.review_text.values)]; print('changed by normalization',len(N))
M.to_csv('mix_meta.csv',index=False); pd.concat([M[['id','review_text']],N]).to_csv('mix_items.csv',index=False); print(len(M)+len(N))
