"""Per-take median mouth width / opening and the renorm factors -> data/processed/vsr/take_stats.json (used by train.py --renorm).

Run from the repo root: python training/analysis/10_norm_stats.py <work>   (needs 02, 08, 09)
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import numpy as np,pickle,json,sys
sys.argv=[sys.argv[0],sys.argv[1]]; S=sys.argv[1]
exec(open(__import__('pathlib').Path(__file__).with_name('09_alignment_eval.py')).read().split("import pickle; rows")[0])   # reuse A(), stable(), ref, ap()
rows=pickle.load(open(S+'/clips.pkl','rb'))
per={}; tab={}
for n in range(1,14):
    F=np.load(f'{S}/full/full_{n:02d}.npy'); t=(np.arange(len(F))+1)/3
    cw=[];co=[];allw=[];allo=[]
    for r in [r for r in rows if r['take']==n]:
        idx=np.where((t>=r['t0'])&(t<=r['t1'])&~np.isnan(F[:,0,0]))[0]
        if len(idx)<8: continue
        W=[];O=[]
        for q in F[idx]:
            M=A(stable(q)); W.append(np.linalg.norm(ap(M,q[[61]])-ap(M,q[[291]]))); O.append(np.linalg.norm(ap(M,q[[13]])-ap(M,q[[14]])))
        cw.append(np.median(W)); co.append(np.percentile(O,95)); allw+=W; allo+=O
    per[n]=dict(w_clip=np.array(cw),o_clip=np.array(co))
    tab[n]=dict(width=float(np.median(allw)),open95=float(np.percentile(allo,95)))
print("take | width: median, sd across clips (CV) | open95: median, sd across clips (CV)")
for n in range(1,14):
    c=per[n]; print(f"{n:3d}   {tab[n]['width']:5.1f}  {c['w_clip'].std():4.1f} ({100*c['w_clip'].std()/c['w_clip'].mean():4.1f}%)   {tab[n]['open95']:5.1f}  {c['o_clip'].std():4.1f} ({100*c['o_clip'].std()/c['o_clip'].mean():4.1f}%)")
# within-take drift: first half vs second half of the take
print("\nwithin-take drift (mean clip width / open95 of first half vs second half of each take):")
for n in range(1,14):
    c=per[n]; h=len(c['w_clip'])//2
    print(f"  take {n:2d}: width {c['w_clip'][:h].mean():5.1f} → {c['w_clip'][h:].mean():5.1f}    open95 {c['o_clip'][:h].mean():5.1f} → {c['o_clip'][h:].mean():5.1f}")
ref_w=np.mean([tab[n]['width'] for n in range(1,12)]); ref_o=np.mean([tab[n]['open95'] for n in range(1,12)])
out={str(n):dict(width=tab[n]['width'],open95=tab[n]['open95'],sx=ref_w/tab[n]['width'],sy=ref_o/tab[n]['open95']) for n in range(1,14)}
out['ref']=dict(width=ref_w,open95=ref_o)
json.dump(out,open('data/processed/vsr/take_stats.json','w'),indent=1)
print("\nnormalisation factors (reference = mean of takes 1-11): sx = ref_width/take_width, sy = ref_open95/take_open95")
for n in range(1,14): print(f"  take {n:2d}: sx {out[str(n)]['sx']:.2f}  sy {out[str(n)]['sy']:.2f}")
