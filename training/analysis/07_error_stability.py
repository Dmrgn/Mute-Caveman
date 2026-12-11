"""Error breakdown, error-only cosine between takes, lookup-denoiser test, viseme-group share, simulated noise ceiling.

Run from the repo root: python training/analysis/07_error_stability.py <work>   (reads runs/a1)
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import json,numpy as np,collections
IPA=dict(AA='ɑ',AE='æ',AH='ʌ',AO='ɔ',AW='aʊ',AY='aɪ',B='b',CH='tʃ',D='d',DH='ð',EH='ɛ',ER='ɝ',EY='eɪ',F='f',G='ɡ',HH='h',IH='ɪ',IY='i',JH='dʒ',K='k',L='l',M='m',N='n',NG='ŋ',OW='oʊ',OY='ɔɪ',P='p',R='ɹ',S='s',SH='ʃ',T='t',TH='θ',UH='ʊ',UW='u',V='v',W='w',Y='j',Z='z',ZH='ʒ')
def align(a,b):
    n,m=len(a),len(b); D=np.zeros((n+1,m+1),int); D[:,0]=range(n+1); D[0]=range(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1): D[i,j]=min(D[i-1,j]+1,D[i,j-1]+1,D[i-1,j-1]+(a[i-1]!=b[j-1]))
    i,j,o=n,m,[]
    while i or j:
        if i and j and D[i,j]==D[i-1,j-1]+(a[i-1]!=b[j-1]): o.append((a[i-1],b[j-1])); i-=1;j-=1
        elif i and D[i,j]==D[i-1,j]+1: o.append((a[i-1],None)); i-=1
        else: o.append((None,b[j-1])); j-=1
    return o[::-1]
def pairs(split):
    out=[]
    for l in open(f'runs/a1/hyps_{split}.jsonl'):
        r=json.loads(l)
        out+=[(a,b) for a,b in align(r['ref'].split(),r['hyp'].split()) if a!='|' and b!='|']
    return out
P={s:pairs(s) for s in('train','val','test')}
# 1. where do errors go?
for s in('train','val','test'):
    c=collections.Counter('ok' if a==b else 'del' if b is None else 'ins' if a is None else 'sub' for a,b in P[s]); n=sum(v for k,v in c.items() if k!='ins')
    print(f"{s:5} of {n} ref phones: correct {c['ok']/n:.0%}  substituted {c['sub']/n:.0%}  deleted {c['del']/n:.0%}   (+{c['ins']/n:.0%} inserted)")
# 2. error-only stability between the two held-out takes
def subs(p):
    M=collections.defaultdict(collections.Counter)
    for a,b in p:
        if a and b and a!=b: M[a][b]+=1
    return M
Sv,St=subs(P['val']),subs(P['test'])
cs=[];top=0;k=0;w=[]
for a in Sv:
    if sum(Sv[a].values())>=8 and sum(St[a].values())>=8:
        ks=set(Sv[a])|set(St[a]); u=np.array([Sv[a][x] for x in ks],float); v=np.array([St[a][x] for x in ks],float)
        cs.append(u@v/np.linalg.norm(u)/np.linalg.norm(v)); w.append(sum(Sv[a].values())+sum(St[a].values()))
        k+=1; top+= Sv[a].most_common(1)[0][0]==St[a].most_common(1)[0][0]
print(f"\nSubstitutions only (diagonal & deletions removed), take 12 vs take 13, {k} phones with ≥8 subs each:")
print(f"  cosine between the two error distributions: mean {np.mean(cs):.2f}, weighted {np.average(cs,weights=w):.2f}; same #1 wrong answer for {top}/{k}")
# 3. lookup denoiser: hyp phone -> most likely true phone, fitted on ONE take, applied to the OTHER
def fit(p,prior_smooth=0.0):
    M=collections.defaultdict(collections.Counter)
    for a,b in p:
        if b is not None: M[b][a]+=1   # a may be None (insertion)
    return {h:c.most_common(1)[0][0] for h,c in M.items()}
def score(mapping,p):
    raw=fx=n=0
    for a,b in p:
        if b is None: continue     # deleted phones: no emitted token to fix
        n+=1; raw+=(a==b); fx+=(a==mapping.get(b,b))
    return raw/n,fx/n,n
for tr,te in(('val','test'),('test','val'),('train','test')):
    r,f,n=score(fit(P[tr]),P[te]); print(f"  denoiser fit on {tr:5} → applied to {te:4}: emitted phones correct {r:.1%} → {f:.1%}  (n={n})")
# 4. inside vs outside visually-equivalent groups
G={'bilabial p b m':'P B M','labiodental f v':'F V','dental θ ð':'TH DH','alveolar s z t d n l':'S Z T D N L','postalveolar ʃ ʒ tʃ dʒ':'SH ZH CH JH',
 'velar/glottal k ɡ ŋ h':'K G NG HH','glides ɹ w ɝ j':'R W ER Y','open vowels ɑ æ ʌ aʊ aɪ':'AA AE AH AW AY','front vowels ɛ eɪ ɪ i':'EH EY IH IY','round vowels ɔ oʊ ɔɪ u ʊ':'AO OW OY UW UH'}
cls={p:g for g,ps in G.items() for p in ps.split()}
inn=out=0; exp=0
allp=list(cls)
for a,b in P['val']+P['test']:
    if a and b and a!=b:
        if cls[a]==cls[b]: inn+=1
        else: out+=1
        exp+= (sum(cls[x]==cls[a] for x in allp)-1)/(len(allp)-1)
t=inn+out
print(f"\nSubstitutions that stay inside a visually-similar group: {inn/t:.0%} (chance if errors were random: {exp/t:.0%})")
gc=collections.defaultdict(lambda:[0,0,0])
for a,b in P['val']+P['test']:
    if a and cls[a]:
        g=gc[cls[a]]; g[0]+=1; g[1]+=(b==a); g[2]+=(b is not None and b!=a and cls[b]==cls[a])
print("group                               n   exact  wrong-but-same-group")
for g,(n,ok,ins) in sorted(gc.items(),key=lambda x:-x[1][0]): print(f"  {g:32}{n:5}  {ok/n:.2f}   {ins/n:.2f}")

# 5. noise ceiling: if the channel were perfectly consistent (pooled confusion = truth), what would two takes of THIS size score?
rng=np.random.default_rng(0)
pool=subs(P['val']+P['test']); nv={a:sum(Sv[a].values()) for a in Sv}; nt={a:sum(St[a].values()) for a in St}
def stat(A,B):
    cs=[];top=0;k=0
    for a in A:
        if sum(A[a].values())>=8 and sum(B[a].values())>=8:
            ks=sorted(set(A[a])|set(B[a])); u=np.array([A[a][x] for x in ks],float); v=np.array([B[a][x] for x in ks],float)
            cs.append(u@v/np.linalg.norm(u)/np.linalg.norm(v)); k+=1; top+=A[a].most_common(1)[0][0]==B[a].most_common(1)[0][0]
    return np.mean(cs),top/k,k
res=[]
for _ in range(500):
    S=[]
    for n in (nv,nt):
        M=collections.defaultdict(collections.Counter)
        for a,cnt in n.items():
            ks=list(pool[a]); p=np.array([pool[a][x] for x in ks],float); p/=p.sum()
            for x in rng.choice(len(ks),cnt,p=p): M[a][ks[x]]+=1
        S.append(M)
    res.append(stat(*S))
res=np.array(res)
print(f"\nSimulated PERFECTLY consistent channel, same sample sizes: cosine {res[:,0].mean():.2f} (95% range {np.percentile(res[:,0],2.5):.2f}–{np.percentile(res[:,0],97.5):.2f}), same #1 wrong answer {res[:,1].mean():.0%}")
print(f"Observed: cosine 0.58, same #1 wrong answer {6/21:.0%}")
