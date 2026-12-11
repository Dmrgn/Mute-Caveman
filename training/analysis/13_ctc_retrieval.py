"""Rank of the true sentence by CTC likelihood of the video among unrelated candidate sentences.

Run from the repo root: python training/analysis/13_ctc_retrieval.py   (needs runs/a1/best.pt)
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import sys,json,math,random,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,'training/model'); sys.path.insert(0,'training/pipeline')
import train as T
from model import LipCTC
from lexicon import normalize, sentence_tokens, VOCAB
torch.set_num_threads(6)
clips=T.load_clips(T.ROOT/'data/processed/vsr','slices.json'); held=[c for c in clips if c['take'] in (12,13)]
m=LipCTC(len(VOCAB),256,6,4,1024,0.1,32); m.load_state_dict(torch.load('runs/a1/best.pt',map_location='cpu')); m.eval()
lps=[]
with torch.no_grad():
    for c in held:
        x=torch.from_numpy(c['x'][:,4:92,4:92].astype(np.float32))/255-0.5
        lps.append(F.log_softmax(m(x[None],torch.tensor([len(x)])).float(),-1)[0])
# candidate pools: the 88 held-out sentences, plus unseen corpus sentences (never in the VSR training data)
sents=json.load(open('data/interim/llm2/sentences.json')); corpus=[s for s in sents['train'] if 4<=len(s.split())<=12]
random.Random(0).shuffle(corpus)
train_texts={normalize(r['text']).__str__() for r in json.load(open('data/processed/vsr/slices.json'))}
def toks(text):
    w=normalize(text); return sentence_tokens(w) if w else None
extra=[]; 
for s in corpus:
    t=toks(s)
    if t is not None and str(normalize(s)) not in train_texts: extra.append((s,t))
    if len(extra)>=2000: break
true=[toks(c['text']) for c in held]
def score(lp,tok):   # negative CTC log-likelihood of the candidate token sequence
    return F.ctc_loss(lp[:,None],torch.tensor(tok)[None],torch.tensor([len(lp)]),torch.tensor([len(tok)]),reduction='sum',zero_infinity=True).item()
def rank_eval(pool_toks,pool_ids,norm):
    ranks=[]
    for i,(lp,tt) in enumerate(zip(lps,true)):
        cand=[(j,t) for j,t in zip(pool_ids,pool_toks)]
        sc={}
        for j,t in cand: sc[j]=score(lp,t)/(len(t) if norm else 1)
        sc[('true',i)]=score(lp,tt)/(len(tt) if norm else 1)
        r=sorted(sc.values()).index(sc[('true',i)])+1; ranks.append(r)
    ranks=np.array(ranks); return ranks
import time; t0=time.time()
for name,extra_n in (("88 held-out + 100 unseen",100),("88 held-out + 500 unseen",500),("88 held-out + 2000 unseen",2000)):
    pool_t=[tt for tt in true]+[t for _,t in extra[:extra_n]]; ids=[('h',j) for j in range(len(true))]+[('e',j) for j in range(extra_n)]
    for norm in (True,):
        # the true sentence is scored separately; remove its duplicate from the pool by id
        ranks=[]
        for i,(lp,tt) in enumerate(zip(lps,true)):
            sc=np.array([score(lp,t)/len(t) for t in pool_t])
            own=sc[i]; ranks.append(int((sc<own).sum())+1)
        r=np.array(ranks); n=len(pool_t)
        print(f"pool {name:28} (n={n}): top-1 {np.mean(r==1):.2f}  top-5 {np.mean(r<=5):.2f}  top-10 {np.mean(r<=10):.2f}  median rank {np.median(r):.0f}  (chance top-1 {1/n:.3f})  [{time.time()-t0:.0f}s]")
        if extra_n==100: 
            for tk in (12,13): 
                rr=r[[k for k,c in enumerate(held) if c['take']==tk]]; print(f"      take {tk}: top-1 {np.mean(rr==1):.2f}, top-5 {np.mean(rr<=5):.2f}")
