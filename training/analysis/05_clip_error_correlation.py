"""Spearman correlation of per-clip video features with per-sentence PER on the 88 held-out clips.

Run from the repo root: python training/analysis/05_clip_error_correlation.py <work>   (needs 04)
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import pickle,json,numpy as np,sys
S=sys.argv[1]; rows=pickle.load(open(S+'/clips_feat.pkl','rb')); by={(r['take'],r['id']):r for r in rows}
def ed(a,b):
    n,m=len(a),len(b); D=list(range(m+1))
    for i in range(1,n+1):
        p=D[:]; D[0]=i
        for j in range(1,m+1): D[j]=min(p[j]+1,D[j-1]+1,p[j-1]+(a[i-1]!=b[j-1]))
    return D[m]
held=[]
for sp in ('val','test'):
    for l in open(f'runs/a1/hyps_{sp}.jsonl'):
        h=json.loads(l); ref=[t for t in h['ref'].split() if t!='|']; hyp=[t for t in h['hyp'].split() if t!='|']
        r=by[(h['take'],h['id'])]; r=dict(r); r['per']=ed(ref,hyp)/len(ref); held.append(r)
def rank(x): 
    o=np.argsort(np.argsort(x)); return o.astype(float)
def sp(a,b): 
    a,b=rank(a),rank(b); return np.corrcoef(a,b)[0,1]
keys=['pitch','yaw','open_amp','open_mean','mouth_w','face_lum','bright','contrast','sharp','mouth_sharp','motion','head_move','rate','dur','nph','ipd']
for r in held: r['nph']=r['nph']
print(f"per-sentence PER on the {len(held)} held-out clips: mean {np.mean([r['per'] for r in held]):.3f}; take 12 mean {np.mean([r['per'] for r in held if r['take']==12]):.3f}, take 13 mean {np.mean([r['per'] for r in held if r['take']==13]):.3f}")
print("\nSpearman correlation of per-clip video feature with per-sentence PER (n=88; |rho|>0.21 ~ p<0.05; within-take n=44: |rho|>0.30)")
print("feature        pooled   take12   take13")
for k in keys:
    v=[r.get(k,np.nan) for r in held]; ok=[i for i,x in enumerate(v) if not np.isnan(x)]
    f=lambda idx:sp(np.array([v[i] for i in idx]),np.array([held[i]['per'] for i in idx]))
    i12=[i for i in ok if held[i]['take']==12]; i13=[i for i in ok if held[i]['take']==13]
    print(f"{k:12}  {f(ok):+.2f}    {f(i12):+.2f}    {f(i13):+.2f}")
# composite "distance from training distribution": clip-level z vs training CLIPS, mean |z| over shift features
tr=[r for r in rows if r['take']<=11 and 'pitch' in r]
sk=['pitch','open_mean','mouth_w','open_amp','motion','face_lum','head_move']
mu={k:np.mean([r[k] for r in tr]) for k in sk}; sd={k:np.std([r[k] for r in tr]) for k in sk}
for r in held: r['shift']=np.mean([abs((r[k]-mu[k])/sd[k]) for k in sk])
print("\nclip-level 'distance from training' (mean |z| over pitch, mouth open/width/amp, motion, face lum, head move):")
for t in (12,13): print(f"  take {t}: mean {np.mean([r['shift'] for r in held if r['take']==t]):.2f}")
print(f"  training takes 1-11 (clip level, vs themselves): mean {np.mean([np.mean([abs((r[k]-mu[k])/sd[k]) for k in sk]) for r in tr]):.2f}")
print("Spearman(shift, PER): pooled %+.2f | take12 %+.2f | take13 %+.2f"%(sp([r['shift'] for r in held],[r['per'] for r in held]),
  sp([r['shift'] for r in held if r['take']==12],[r['per'] for r in held if r['take']==12]),sp([r['shift'] for r in held if r['take']==13],[r['per'] for r in held if r['take']==13])))
q=sorted(held,key=lambda r:r['shift']); h=len(q)//2
print(f"PER of the 44 clips closest to training: {np.mean([r['per'] for r in q[:h]]):.3f}   vs the 44 furthest: {np.mean([r['per'] for r in q[h:]]):.3f}")
for t in (12,13):
    qq=sorted([r for r in held if r['take']==t],key=lambda r:r['shift']); hh=len(qq)//2
    print(f"  within take {t}: closer half {np.mean([r['per'] for r in qq[:hh]]):.3f}  further half {np.mean([r['per'] for r in qq[hh:]]):.3f}")
