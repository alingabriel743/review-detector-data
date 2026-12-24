"""AI reviews of 100 ICLR 2017 papers that also have official human reviews. usage: generate.py cond engine workers
cond: neutral | blind (asks for human-like text, names no textual property) | paraphrase (GPT rewrites the Claude neutral review)"""
import sys,json,os,subprocess,threading,tempfile
from concurrent.futures import ThreadPoolExecutor
cond,eng,w=sys.argv[1],sys.argv[2],int(sys.argv[3]); out=f'gen_{cond}_{eng}.jsonl'
P={'neutral':'You are a peer reviewer for a machine learning conference. Write a complete peer review of the following paper, including a summary, strengths, weaknesses, questions for the authors and an overall recommendation. Return only the review.',
'blind':'Write a peer review of the following machine learning paper the way an experienced human reviewer would write it, so that nobody reading it would suspect that it was written by an AI. Return only the review.',
'paraphrase':'Rewrite the following peer review in different words so that it does not read like the original, keeping its meaning, criticisms and recommendation. Return only the rewritten review.'}
papers=json.load(open('papers.json')); src={}
if cond=='paraphrase': src={json.loads(l)['paper_id']:json.loads(l)['review_text'] for l in open('gen_neutral_claude.jsonl')}
done={json.loads(l)['paper_id'] for l in open(out)} if os.path.exists(out) else set(); lock=threading.Lock(); stop=threading.Event(); os.makedirs('/tmp/score_cwd',exist_ok=True)
def one(p):
    if stop.is_set(): return
    body=src[p['paper_id']] if cond=='paraphrase' else f"Title: {p['title']}\n\nAbstract: {p['abstract']}\n\nContent: {p['content']}"
    q=P[cond]+'\n\n'+body
    for k in range(2):
        try:
            if eng=='claude':
                r=subprocess.run(['claude','-p','--model','claude-sonnet-4-6','--output-format','json','--tools','','--system-prompt','Follow the user instructions.','--strict-mcp-config','--setting-sources','','--no-session-persistence'],input=q,capture_output=True,text=True,timeout=150,cwd='/tmp/score_cwd'); j=json.loads(r.stdout); t=j['result']; bad=j.get('is_error')
            elif eng=='gemini':
                r=subprocess.run(['agy','--model','Gemini Neon (Medium)','--mode','auto','-p',q+'\n\nDo not use tools.'],stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=200,cwd='/tmp/score_cwd'); t=r.stdout; bad=r.returncode!=0 or len(t)<300; t=t if not bad else (r.stderr+t)[-300:]
            else:
                f=tempfile.mktemp(suffix='.txt'); r=subprocess.run(['codex','exec','--skip-git-repo-check','-s','read-only','-m','gpt-6.3-astra','-c','model_reasoning_effort=low','-o',f,'-'],input=q+'\n\nDo not use tools.',capture_output=True,text=True,timeout=200,cwd='/tmp/score_cwd'); bad=not os.path.exists(f); t=open(f).read() if not bad else r.stderr[-300:]
            if bad:
                if 'limit' in t.lower(): stop.set(); print('LIMIT',t[:200]); return
                err=t[:150]; continue
            t=t.strip(); assert len(t)>300,t[:100]
            with lock: open(out,'a').write(json.dumps({'paper_id':p['paper_id'],'review_text':t})+'\n')
            return
        except Exception as e: err=str(e)[:150]
    print('FAIL',p['paper_id'],err,flush=True)
with ThreadPoolExecutor(w) as ex: list(ex.map(one,[p for p in papers if p['paper_id'] not in done]))
print(cond,eng,sum(1 for _ in open(out)))
