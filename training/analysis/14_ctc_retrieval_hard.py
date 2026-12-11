"""The same against hard negatives: 1-3 words swapped for lip-identical (viseme-equivalent) or random same-length words.

Run from the repo root: python training/analysis/14_ctc_retrieval_hard.py
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import sys,json,random,collections,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,'training/model'); sys.path.insert(0,'training/pipeline')
import train as T
from model import LipCTC
from lexicon import normalize, sentence_tokens, VOCAB, word_phones
torch.set_num_threads(6)
clips=T.load_clips(T.ROOT/'data/processed/vsr','slices.json'); held=[c for c in clips if c['take'] in (12,13)]
m=LipCTC(len(VOCAB),256,6,4,1024,0.1,32); m.load_state_dict(torch.load('runs/a1/best.pt',map_location='cpu')); m.eval()
lps=[]
with torch.no_grad():
    for c in held:
        x=torch.from_numpy(c['x'][:,4:92,4:92].astype(np.float32))/255-0.5
        lps.append(F.log_softmax(m(x[None],torch.tensor([len(x)])).float(),-1)[0])
G={'P B M':'bil','F V':'lab','TH DH':'den','S Z T D N L':'alv','SH ZH CH JH':'pal','K G NG HH':'vel','R W ER Y':'gli','AA AE AH AW AY':'vop','EH EY IH IY':'vfr','AO OW OY UW UH':'vro'}
cls={p:g for k,g in G.items() for p in k.split()}
sents=json.load(open('data/interim/llm2/sentences.json'))
vocab=collections.Counter(w for s in sents['train'] for w in normalize(s))
for r in json.load(open('data/processed/vsr/slices.json')): vocab.update(r['words'])
words=[w for w,c in vocab.items() if c>=2 and word_phones(w)]
ph={w:word_phones(w) for w in words}
key=lambda w: tuple(cls[p] for p in ph[w])
homo=collections.defaultdict(list)
for w in words: homo[key(w)].append(w)
bylen=collections.defaultdict(list)
for w in words: bylen[len(ph[w])].append(w)
rng=random.Random(1)
def swap(ref,k,mode):
    idx=[i for i,w in enumerate(ref) if w in ph]
    if len(idx)<k: return None
    out=list(ref)
    for i in rng.sample(idx,k):
        w=ref[i]
        pool=[x for x in homo[key(w)] if x!=w] if mode=='homophene' else [x for x in bylen[len(ph[w])] if x!=w and key(x)!=key(w)]
        if not pool: return None
        out[i]=rng.choice(pool)
    return out
def score(lp,tok): return F.ctc_loss(lp[:,None],torch.tensor(tok)[None],torch.tensor([len(lp)]),torch.tensor([len(tok)]),reduction='sum',zero_infinity=True).item()/len(tok)
N=80
avail=[]; 
print(f"true sentence vs {N} hard negatives per clip, ranked by CTC likelihood of the video (nearest-neighbour candidates an LLM might propose)")
print("negatives                                    top-1   (mean rank of truth; chance top-1 = 1/%d)"%(N+1))
for label,k,mode in (("1 word swapped for a lip-identical word (homophene)",1,'homophene'),("2 words swapped for lip-identical words",2,'homophene'),("3 words swapped for lip-identical words",3,'homophene'),("1 word swapped for a random same-length word",1,'random'),("2 words swapped for random same-length words",2,'random')):
    hits=[];ranks=[];nn=[]
    for lp,c in zip(lps,held):
        ref=normalize(c['text']); tt=sentence_tokens(ref)
        negs=[]; tries=0
        while len(negs)<N and tries<N*20:
            tries+=1; n=swap(ref,k,mode)
            if n and n!=ref: 
                t=sentence_tokens(n)
                if t is not None: negs.append(t)
        if len(negs)<20: continue
        s0=score(lp,tt); sc=np.array([score(lp,t) for t in negs]); r=int((sc<s0).sum())+1; hits.append(r==1); ranks.append(r); nn.append(len(negs))
    print(f"{label:52} {np.mean(hits):.2f}   (mean rank {np.mean(ranks):.1f}, n clips {len(hits)}, {np.mean(nn):.0f} negatives each)")
