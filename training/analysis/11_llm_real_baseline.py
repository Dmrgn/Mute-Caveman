"""Few-shot Cerebras reconstruction from clean phonemes vs the real CTC hypotheses (88 held-out clips).

Run from the repo root: python training/analysis/11_llm_real_baseline.py <out.json>
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import sys,os,json,numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'backend/src'); sys.path.insert(0,'training/pipeline')
from llm import Cerebras
from lexicon import normalize
key=[l.split('=',1)[1].strip() for l in open('.env') if l.startswith('CEREBRAS_API_KEY=')][0]
llm=Cerebras(key)
rows=[json.loads(l) for sp in ('val','test') for l in open(f'runs/a1/hyps_{sp}.jsonl')]
def words(s): 
    out=[[]]
    for t in s.split():
        if t=='|': out.append([])
        else: out[-1].append(t)
    return [w for w in out if w]
def wer(ref,hyp):
    n,m=len(ref),len(hyp); D=list(range(m+1))
    for i in range(1,n+1):
        p=D[:]; D[0]=i
        for j in range(1,m+1): D[j]=min(p[j]+1,D[j-1]+1,p[j-1]+(ref[i-1]!=hyp[j-1]))
    return D[m],n
def run(r,kind):
    try: return llm(words(r[kind]))
    except Exception as e: return f"ERR {e}"
res={}
for kind in ('ref','hyp'):
    with ThreadPoolExecutor(3) as ex: outs=list(ex.map(lambda r:run(r,kind),rows))
    e=n=ex_=0; per=[]
    for r,o in zip(rows,outs):
        ref=normalize(r['text']); hyp=o.lower().replace(',','').replace('.','').split()
        d,m=wer(ref,hyp); e+=d; n+=m; ex_+= (ref==hyp); per.append(d/m)
    res[kind]=dict(wer=e/n,exact=ex_/len(rows),outs=outs)
    # bootstrap CI over sentences
    rng=np.random.default_rng(0); p=np.array(per); b=[p[rng.integers(0,len(p),len(p))].mean() for _ in range(1000)]
    print(f"{'clean phonemes (upper bound)' if kind=='ref' else 'real CTC hypotheses'}: word-level WER ~{e/n:.3f} (sentence-mean {p.mean():.3f}, 95% CI {np.percentile(b,2.5):.2f}-{np.percentile(b,97.5):.2f}); exact-match {ex_}/{len(rows)}")
json.dump({k:v['outs'] for k,v in res.items()},open(sys.argv[1],'w'))
for r,a,b in list(zip(rows,res['ref']['outs'],res['hyp']['outs']))[:6]:
    print(f"  truth: {r['text']}\n   clean→ {a}\n   real → {b}")
