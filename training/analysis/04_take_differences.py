"""Per-take table, z-scores of takes 12/13 against takes 1-11, distance of every take to the rest.

Run from the repo root: python training/analysis/04_take_differences.py <work>   (needs 02, 03)
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import pickle,json,numpy as np,sys
S=sys.argv[1]
rows=pickle.load(open(S+'/clips.pkl','rb'))
COLS=['ipd','face_h','nose_x','nose_y','roll','yaw','pitch','mouth_open','mouth_w','face_lum','bg_lum','mouth_sharp','face_std','crop_mean','crop_std','face_area','t']
L={n:np.load(f'{S}/lmk/lmk_{n:02d}.npy') for n in range(1,14)}
def cl_feats(n,t0,t1):
    a=L[n]; m=(a[:,-1]>=t0)&(a[:,-1]<=t1)&~np.isnan(a[:,0]); a=a[m]
    if len(a)<3: return None
    d=dict(zip(COLS,a.T)); 
    return dict(ipd=d['ipd'].mean(),pitch=d['pitch'].mean(),yaw=d['yaw'].mean(),roll=d['roll'].mean(),nose_y=d['nose_y'].mean(),
        open_amp=np.percentile(d['mouth_open'],95)-np.percentile(d['mouth_open'],5),open_mean=d['mouth_open'].mean(),mouth_w=d['mouth_w'].mean(),
        mouth_w_amp=np.percentile(d['mouth_w'],95)-np.percentile(d['mouth_w'],5),face_lum=d['face_lum'].mean(),mouth_sharp=d['mouth_sharp'].mean(),
        head_move=d['nose_x'].std()/d['ipd'].mean()+d['nose_y'].std()/d['ipd'].mean())
for r in rows:
    f=cl_feats(r['take'],r['t0'],r['t1']); r.update(f or {})
keys=['ipd','pitch','yaw','roll','open_amp','open_mean','mouth_w','mouth_w_amp','face_lum','mouth_sharp','head_move','bright','contrast','sharp','motion','rate','dur']
T={n:{k:np.nanmean([r[k] for r in rows if r['take']==n and k in r]) for k in keys} for n in range(1,14)}
print("PER-TAKE (speech frames only; ipd = eye-corner distance in px of the 960-high frame; angles in deg / ratios of ipd)")
print("take   ipd  pitch   yaw   roll  mouthOpen(amp) mouthW  faceLum  mSharp  headMove | ROIbright contrast motion rate")
for n in range(1,14):
    t=T[n]; print(f"{n:3d}  {t['ipd']:5.0f}  {t['pitch']:5.2f} {t['yaw']:5.2f} {t['roll']:5.1f}   {t['open_mean']:.3f} ({t['open_amp']:.3f})  {t['mouth_w']:.3f}  {t['face_lum']:6.1f}  {t['mouth_sharp']:6.0f}   {t['head_move']:.3f}  |  {t['bright']:6.1f}  {t['contrast']:5.1f}  {t['motion']:5.2f} {t['rate']:5.2f}")
# z-score of the two held-out takes vs the 11 training takes
tr=list(range(1,12)); print("\nHELD-OUT TAKES vs TRAINING TAKES 1-11  (z = (value - mean of training takes) / sd of training takes)")
print("feature        train mean±sd     take12   z12    take13   z13")
Z={12:{},13:{}}
for k in keys:
    v=np.array([T[n][k] for n in tr]); mu,sd=v.mean(),v.std(ddof=1)
    for h in (12,13): Z[h][k]=(T[h][k]-mu)/sd
    flag=lambda z:'  <<<' if abs(z)>1.5 else ''
    print(f"{k:12} {mu:9.3f} ± {sd:7.3f}   {T[12][k]:8.3f} {Z[12][k]:+5.1f}{flag(Z[12][k])}   {T[13][k]:8.3f} {Z[13][k]:+5.1f}{flag(Z[13][k])}")
# how far is each take from the rest, in the standardised feature space
F=np.array([[T[n][k] for k in keys] for n in range(1,14)]); F=(F-F.mean(0))/F.std(0)
D=np.linalg.norm(F[:,None]-F[None],axis=2)
print("\nNearest other TRAINING take (standardised feature distance) and distance:")
for n in range(1,14):
    cand=[m for m in tr if m!=n]; j=min(cand,key=lambda m:D[n-1,m-1]); print(f"  take {n:2d}: nearest = take {j:2d}  d={D[n-1,j-1]:.2f}   (mean distance to training takes {np.mean([D[n-1,m-1] for m in cand]):.2f})")
pickle.dump(rows,open(S+'/clips_feat.pkl','wb'))
