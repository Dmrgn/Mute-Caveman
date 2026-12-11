"""Per-phone accuracy / deletion / top confusions and stability of the held-out confusion matrices.

Run from the repo root: python training/analysis/06_confusion_consistency.py   (reads runs/a1)
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import sys,json,numpy as np
sys.path.insert(0,'training/pipeline'); sys.path.insert(0,'training/model')
from lexicon import VOCAB
IPA=dict(AA='ɑ',AE='æ',AH='ʌ',AO='ɔ',AW='aʊ',AY='aɪ',B='b',CH='tʃ',D='d',DH='ð',EH='ɛ',ER='ɝ',EY='eɪ',F='f',G='ɡ',HH='h',IH='ɪ',IY='i',JH='dʒ',K='k',L='l',M='m',N='n',NG='ŋ',OW='oʊ',OY='ɔɪ',P='p',R='ɹ',S='s',SH='ʃ',T='t',TH='θ',UH='ʊ',UW='u',V='v',W='w',Y='j',Z='z',ZH='ʒ')
IPA['|']='│'
name=lambda i:'DEL' if i==41 else 'INS' if i==41 else IPA[VOCAB[i]]
C={s:np.load(f'runs/a1/confusion_{s}.npy').astype(float) for s in('train','val','test')}
H=C['val']+C['test']
P=range(1,41)  # phones 1..39 and '|'=40
print("tokens per split (ref phones only, excl |):",{s:int(C[s][1:40,:].sum()) for s in C})
# --- 1. per-phone: accuracy, deletion rate, and how concentrated the substitutions are
rows=[]
for i in range(1,40):
    n=H[i].sum()
    if n<25: continue
    ok=H[i,i]/n; dele=H[i,41]/n
    sub=H[i].copy(); sub[i]=0; sub[41]=0
    top=np.argsort(-sub)[:2]
    rows.append((n,i,ok,dele,sub.sum()/n,sub[top[0]]/max(sub.sum(),1),top[0],sub[top[1]]/max(sub.sum(),1),top[1]))
rows.sort(key=lambda r:-r[0])
print("\nphone   n   correct  deleted  substituted | top confusion (share of its subs) , 2nd")
for n,i,ok,dele,sub,s1,t1,s2,t2 in rows:
    print(f"  {name(i):3} {int(n):4}   {ok:.2f}    {dele:.2f}      {sub:.2f}     | →{name(t1):3} {s1:.2f}   →{name(t2):3} {s2:.2f}")
# --- 2. stability across takes: does the confusion of take 12 predict take 13?
def rowdist(M,i):
    r=M[i].copy(); return r/r.sum() if r.sum() else r
common=[i for i in range(1,40) if C['val'][i].sum()>=15 and C['test'][i].sum()>=15]
cos=[]; agree=0
for i in common:
    a,b=rowdist(C['val'],i),rowdist(C['test'],i)
    cos.append(a@b/np.linalg.norm(a)/np.linalg.norm(b))
    agree+= np.argmax(np.where(np.arange(42)==i,0,C['val'][i]))==np.argmax(np.where(np.arange(42)==i,0,C['test'][i]))
print(f"\nStability val→test over {len(common)} phones: mean row cosine {np.mean(cos):.2f}; same top wrong answer in both takes for {agree}/{len(common)} phones")
tr=[i for i in common if C['train'][i].sum()>=15]
print("train→test mean row cosine:",round(float(np.mean([rowdist(C['train'],i)@rowdist(C['test'],i)/np.linalg.norm(rowdist(C['train'],i))/np.linalg.norm(rowdist(C['test'],i)) for i in tr])),2),"(train is in-sample, so its errors are much fewer)")
# --- 3. entropy of prediction given truth, vs uniform-error baseline
def cond_entropy(M):
    tot=0;n=0
    for i in range(1,40):
        r=M[i,:41+1]; s=r.sum()
        if s==0: continue
        p=r[r>0]/s; tot+=-(p*np.log2(p)).sum()*s; n+=s
    return tot/n
print(f"\nH(pred | true phone), held-out: {cond_entropy(H):.2f} bits  (log2 of 41 tokens = 5.4 bits would be pure noise; 0 = fully deterministic)")
print(f"H(pred | true phone), train    : {cond_entropy(C['train']):.2f} bits")
