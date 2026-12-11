"""Mouth size in the aligned ROI frame under similarity (current) / rotation+x-y scale / full-affine alignment.

Run from the repo root: python training/analysis/09_alignment_eval.py <work>   (needs 02, 08)
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import numpy as np,cv2,pickle,sys
S=sys.argv[1]
REF=np.load('training/pipeline/mean_face.npy')
ref=np.vstack([REF[36:42].mean(0),REF[42:48].mean(0),REF[31:36].mean(0),REF[48:68].mean(0)]).astype(np.float32)
EYE_R=[33,133,160,159,158,144,145,153]; EYE_L=[362,263,385,386,387,373,374,380]; NOSE=[98,97,2,326,327]; MOUTH=[61,291,0,17,13,14,78,308]
def stable(q): return np.array([q[EYE_R,:2].mean(0),q[EYE_L,:2].mean(0),q[NOSE,:2].mean(0),q[MOUTH,:2].mean(0)],np.float32)
def A(p): return cv2.estimateAffinePartial2D(p,ref,method=cv2.LMEDS)[0]                      # current pipeline: rotation + uniform scale
def C(p):                                                                                     # full affine (6 DoF), least squares
    X=np.hstack([p,np.ones((4,1),np.float32)]); return np.linalg.lstsq(X,ref,rcond=None)[0].T
def B(p):                                                                                     # rotation from eye line, then separate x / y scale (5 DoF)
    d=p[1]-p[0]; dr=ref[1]-ref[0]; th=np.arctan2(dr[1],dr[0])-np.arctan2(d[1],d[0]); c,s=np.cos(th),np.sin(th); R=np.array([[c,-s],[s,c]],np.float32)
    pr=(p-p.mean(0))@R.T; M=np.zeros((2,3),np.float32)
    for k in (0,1):
        a=np.vstack([pr[:,k],np.ones(4)]).T; sol=np.linalg.lstsq(a,ref[:,k]-0,rcond=None)[0]; M[k,:2]=sol[0]*R[k]; M[k,2]=sol[1]-sol[0]*(R[k]@p.mean(0))
    return M
def B2(p):   # like B but only the eyes+mouth centre (nose base moves with pitch and would bias the y fit)
    return B(p)
VAR={'A similarity (current)':A,'B rotation + x/y scale':B,'C full affine':C}
def ap(M,q): return q[:,:2]@M[:,:2].T+M[:,2]
import pickle; rows=pickle.load(open(S+'/clips.pkl','rb'))
res={v:{} for v in VAR}
for n in range(1,14):
    F=np.load(f'{S}/full/full_{n:02d}.npy'); t=(np.arange(len(F))+1)/3
    win=np.zeros(len(F),bool)
    for r in rows:
        if r['take']==n: win|=(t>=r['t0'])&(t<=r['t1'])
    ok=win&~np.isnan(F[:,0,0]); F=F[ok]
    for v,f in VAR.items():
        W=[];O=[];Hh=[];T=[]
        for q in F:
            M=f(stable(q)); w=np.linalg.norm(ap(M,q[[61]])-ap(M,q[[291]])); o=np.linalg.norm(ap(M,q[[13]])-ap(M,q[[14]])); h=np.linalg.norm(ap(M,q[[0]])-ap(M,q[[17]]))
            W.append(w);O.append(o);Hh.append(h)
        W,O,Hh=map(np.array,(W,O,Hh))
        res[v][n]=dict(w=np.median(W),o_amp=np.percentile(O,95)-np.percentile(O,5),o95=np.percentile(O,95),h=np.median(Hh),w_sd=W.std())
    res.setdefault('pitch',{})[n]=np.median([(stable(q)[2,1]-stable(q)[:2,1].mean())/np.linalg.norm(stable(q)[0]-stable(q)[1]) for q in F])
tr=list(range(1,12))
print("Mouth size measured in the ALIGNED frame (256-px frame; the ROI is a 96-px crop of it at the same scale), median over speech frames")
for v in VAR:
    print(f"\n== {v}")
    print("take: "+"  ".join(f"{n:5d}" for n in range(1,14)))
    for k,lab in (('w','width  '),('o95','open95 '),('o_amp','openAmp'),('h','outerH  ')):
        vals=np.array([res[v][n][k] for n in range(1,14)]); mu,sd=vals[:11].mean(),vals[:11].std(ddof=1)
        print(f"{lab} "+"  ".join(f"{x:5.1f}" for x in vals)+f"   | train mean {mu:5.1f} sd {sd:4.1f} (CV {100*sd/mu:.1f}%)  z12 {(vals[11]-mu)/sd:+.1f}  z13 {(vals[12]-mu)/sd:+.1f}")
    w=np.array([res[v][n]['w'] for n in range(1,14)]); pit=np.array([res['pitch'][n] for n in range(1,14)])
    print(f"   corr(take pitch proxy, mouth width in aligned frame) over 13 takes: {np.corrcoef(pit,w)[0,1]:+.2f}")
pickle.dump(res,open(S+'/align_res.pkl','wb'))
