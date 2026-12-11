"""12 sampled zero-shot candidates per clip, rescored by the video's CTC likelihood.

Run from the repo root: python training/analysis/15_generate_and_rescore.py
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import sys,json,random,collections,time,numpy as np,torch,torch.nn.functional as F,urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'training/model'); sys.path.insert(0,'training/pipeline'); sys.path.insert(0,'backend/src')
import train as T, llm as L
from model import LipCTC
from lexicon import normalize, sentence_tokens, VOCAB
torch.set_num_threads(4)
key=[l.split('=',1)[1].strip() for l in open('.env') if l.startswith('CEREBRAS_API_KEY=')][0]
clips=T.load_clips(T.ROOT/'data/processed/vsr','slices.json'); held=[c for c in clips if c['take'] in (12,13)]
hyp={(json.loads(l)['take'],json.loads(l)['id']):json.loads(l)['hyp'] for sp in('val','test') for l in open(f'runs/a1/hyps_{sp}.jsonl')}
m=LipCTC(len(VOCAB),256,6,4,1024,0.1,32); m.load_state_dict(torch.load('runs/a1/best.pt',map_location='cpu')); m.eval()
lps=[]
with torch.no_grad():
    for c in held:
        x=torch.from_numpy(c['x'][:,4:92,4:92].astype(np.float32))/255-0.5; lps.append(F.log_softmax(m(x[None],torch.tensor([len(x)])).float(),-1)[0])
def words(s):
    out=[[]]
    for t in s.split():
        if t=='|': out.append([])
        else: out[-1].append(t)
    return [w for w in out if w]
def sample(prompt,temp):
    body=json.dumps({"model":L.MODEL,"messages":[{"role":"user","content":prompt}],"reasoning_effort":"none","max_tokens":120,"temperature":temp}).encode()
    for a in range(4):
        try:
            req=urllib.request.Request(L.URL,body,{"Authorization":f"Bearer {key}","Content-Type":"application/json","User-Agent":"mute-caveman"})
            t=(json.load(urllib.request.urlopen(req,timeout=60))["choices"][0]["message"].get("content") or "").strip()
            return (t.splitlines() or [""])[0].removeprefix("Sentence:").strip().lower().replace(',','').replace('.','').replace('?','').replace('!','')
        except Exception: time.sleep(2**a)
    return ""
K=12
jobs=[(i,k) for i in range(len(held)) for k in range(K)]
prompts=[L.build_prompt(words(hyp[(c['take'],c['id'])])) for c in held]
t0=time.time()
with ThreadPoolExecutor(3) as ex: outs=list(ex.map(lambda j:sample(prompts[j[0]],0.0 if j[1]==0 else 1.0),jobs))
print(f"generated {len(outs)} samples in {time.time()-t0:.0f}s")
cands=collections.defaultdict(list)
for (i,k),o in zip(jobs,outs): cands[i].append(o)
def wer(ref,hyp):
    n,m_=len(ref),len(hyp); D=list(range(m_+1))
    for i in range(1,n+1):
        p=D[:]; D[0]=i
        for j in range(1,m_+1): D[j]=min(p[j]+1,D[j-1]+1,p[j-1]+(ref[i-1]!=hyp[j-1]))
    return D[m_]/n
def score(lp,tok): return F.ctc_loss(lp[:,None],torch.tensor(tok)[None],torch.tensor([len(lp)]),torch.tensor([len(tok)]),reduction='sum',zero_infinity=True).item()/len(tok)
res=collections.defaultdict(list)
for i,c in enumerate(held):
    ref=normalize(c['text']); cs=collections.Counter(x for x in cands[i] if x)
    greedy=cands[i][0]; res['greedy (temp 0)'].append(wer(ref,greedy.split()))
    sc={}
    for s in cs:
        t=sentence_tokens(normalize(s)) if normalize(s) else None
        if t: sc[s]=score(lps[i],t)
    if not sc: continue
    best=min(sc,key=sc.get); res['best of 12 by CTC video score'].append(wer(ref,best.split()))
    lam=0.3; best2=min(sc,key=lambda s:sc[s]-lam*np.log(cs[s])); res['CTC score + sample-frequency prior'].append(wer(ref,best2.split()))
    res['oracle: best of the 12 candidates'].append(min(wer(ref,s.split()) for s in cs))
    res['candidate contains exact truth'].append(float(any(normalize(s)==ref for s in cs)))
    res['distinct candidates'].append(len(cs))
for k,v in res.items():
    v=np.array(v); print(f"{k:42} {v.mean():.3f}" + ("" if 'contains' in k or 'distinct' in k else ""))
