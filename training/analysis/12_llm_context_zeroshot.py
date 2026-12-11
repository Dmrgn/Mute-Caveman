"""Zero-shot value of a bag of on-screen words (0/50/100% of the answer's content words + 30 distractors).

Run from the repo root: python training/analysis/12_llm_context_zeroshot.py
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import sys,os,json,random,numpy as np,urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'backend/src'); sys.path.insert(0,'training/pipeline')
import llm as L
from lexicon import normalize
key=[l.split('=',1)[1].strip() for l in open('.env') if l.startswith('CEREBRAS_API_KEY=')][0]
rows=[json.loads(l) for sp in ('val','test') for l in open(f'runs/a1/hyps_{sp}.jsonl')]
def words(s):
    out=[[]]
    for t in s.split():
        if t=='|': out.append([])
        else: out[-1].append(t)
    return [w for w in out if w]
pool=sorted({w for r in rows for w in normalize(r['text'])})
STOP={'the','a','an','of','to','in','is','it','and','i','you','for','on','my','we','are','was','that','this','with','at','be'}
def prompt(ws,bank):
    base=L.build_prompt(ws)
    head,tail=base.rsplit("\n\nPhonemes:",1)
    ctx=("\n\nContext: these words are visible on the user's screen next to the text cursor (they may or may not be part of the sentence): "+", ".join(bank)) if bank else ""
    return head+ctx+"\n\nPhonemes:"+tail
def call(p):
    body=json.dumps({"model":L.MODEL,"messages":[{"role":"user","content":p}],"reasoning_effort":"none","max_tokens":300,"temperature":0}).encode()
    for a in range(4):
        try:
            req=urllib.request.Request(L.URL,body,{"Authorization":f"Bearer {key}","Content-Type":"application/json","User-Agent":"mute-caveman"})
            t=(json.load(urllib.request.urlopen(req,timeout=60))["choices"][0]["message"].get("content") or "").strip()
            return (t.splitlines() or [""])[0].removeprefix("Sentence:").strip()
        except Exception as e: import time; time.sleep(2**a)
    return ""
def wer(ref,hyp):
    n,m=len(ref),len(hyp); D=list(range(m+1))
    for i in range(1,n+1):
        p=D[:]; D[0]=i
        for j in range(1,m+1): D[j]=min(p[j]+1,D[j-1]+1,p[j-1]+(ref[i-1]!=hyp[j-1]))
    return D[m],n
def bank_for(r,frac,seed):
    rng=random.Random(seed); ref=normalize(r['text']); content=[w for w in ref if w not in STOP]
    keep=rng.sample(content,round(len(content)*frac)) if frac>0 else []
    distract=rng.sample([w for w in pool if w not in ref],30)
    b=keep+distract; rng.shuffle(b); return b
print("context = visible screen words; kept = fraction of the sentence's CONTENT words present on screen (+30 random distractor words)")
for label,frac in (("no context",None),("distractors only (0% of the answer's words)",0.0),("50% of content words on screen",0.5),("100% of content words on screen",1.0)):
    ps=[prompt(words(r['hyp']),None if frac is None else bank_for(r,frac,i)) for i,r in enumerate(rows)]
    with ThreadPoolExecutor(3) as ex: outs=list(ex.map(call,ps))
    e=n=ex_=0; per=[]
    for r,o in zip(rows,outs):
        ref=normalize(r['text']); hyp=o.lower().replace(',','').replace('.','').split(); d,m=wer(ref,hyp); e+=d;n+=m;ex_+=(ref==hyp);per.append(d/m)
    p=np.array(per); rng=np.random.default_rng(0); b=[p[rng.integers(0,len(p),len(p))].mean() for _ in range(1000)]
    print(f"{label:46} WER {p.mean():.3f} (95% CI {np.percentile(b,2.5):.2f}-{np.percentile(b,97.5):.2f})  exact {ex_}/{len(rows)}")
    if frac==1.0:
        for r,o in list(zip(rows,outs))[:5]: print(f"    truth: {r['text']}  ->  {o}")
