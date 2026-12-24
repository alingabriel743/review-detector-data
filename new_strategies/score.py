"""Prompt B scoring, one review per call, Claude Sonnet 4.6 via the subscription CLI. usage: score.py items.csv out.jsonl workers"""
import sys,json,re,subprocess,csv,os,threading
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'../src'); csv.field_size_limit(10**9)
src=open('../src/feature_extractor.py').read(); a=src.index('EXTRACTION_PROMPT = """'); b=src.index('"""\n',src.index('Respond ONLY',a))+4
ns={}; exec(src[a:b],ns); PROMPT=ns['EXTRACTION_PROMPT']; KEYS=re.findall(r'^\d\. (\w+):',PROMPT,re.M); assert len(KEYS)==8
items,out,w=sys.argv[1],sys.argv[2],int(sys.argv[3]); cap=int(sys.argv[4]) if len(sys.argv)>4 else 3000
done={json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set(); rows=[r for r in csv.DictReader(open(items)) if r['id'] not in done]
lock=threading.Lock(); stop=threading.Event(); os.makedirs('/tmp/score_cwd',exist_ok=True)
def one(r):
    if stop.is_set(): return
    for k in range(3):
        try:
            p=subprocess.run(['claude','-p','--model','claude-sonnet-4-6','--output-format','json','--tools','','--system-prompt','Follow the user instructions.','--strict-mcp-config','--setting-sources','','--no-session-persistence'],input=PROMPT.format(review_text=r['review_text'][:cap]),capture_output=True,text=True,timeout=60,cwd='/tmp/score_cwd')
            j=json.loads(p.stdout); t=j['result']
            if j.get('is_error'):
                if 'limit' in t.lower(): stop.set(); print('LIMIT',t[:200]); return
                continue
            s=json.loads(re.search(r'\{[\s\S]*?\}',t)[0]); s={m:float(s[m]) for m in KEYS}; assert all(0<=x<=1 for x in s.values())
            with lock: open(out,'a').write(json.dumps({'id':r['id'],**s,'usage':j.get('usage',{}).get('input_tokens',0)+j.get('usage',{}).get('cache_creation_input_tokens',0)})+'\n')
            return
        except Exception as e: err=str(e)[:150]+(p.stderr[:150] if 'p' in dir() else '')
    print('FAIL',r['id'],err if 'err' in dir() else t[:100])
with ThreadPoolExecutor(w) as ex: list(ex.map(one,rows))
print('scored',sum(1 for _ in open(out)) if os.path.exists(out) else 0,'of',len(rows)+len(done))
