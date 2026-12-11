"""Per-clip ROI features (brightness, contrast, sharpness, motion, speaking rate) for all 551 clips.

Run from the repo root: python training/analysis/02_clip_features.py <work>/clips.pkl
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import json,sys,math,numpy as np,cv2,collections,pickle
sys.path.insert(0,'training/pipeline')
from lexicon import sentence_tokens, VOCAB
script=json.load(open('training/pipeline/script.json')); sl=json.load(open('data/processed/vsr/slices.json'))
FPS=30
rows=[]
for n in range(1,14):
    roi=np.load(f'data/processed/vsr/roi_take_{n:02d}.npy',mmap_mode='r'); cl=[r for r in sl if r['take']==n]
    ns=sum(1 for r in script if r['take']==n)
    for r in cl:
        f0,f1=int(r['t0']*FPS),min(int(math.ceil(r['t1']*FPS)),len(roi)); x=np.asarray(roi[f0:f1]).astype(np.float32)
        tok=sentence_tokens(r['words']); nph=sum(1 for t in tok if t!=len(VOCAB)-1)
        lap=np.mean([cv2.Laplacian(fr,cv2.CV_32F).var() for fr in x[::3]])
        mot=np.abs(np.diff(x,axis=0)).mean()
        # lip aperture proxy: vertical dark-band energy is hard; use per-clip temporal std of pixels (articulation amplitude)
        tstd=x.std(0).mean()
        rows.append(dict(take=n,id=r['id'],text=r['text'],dur=r['t1']-r['t0'],nph=nph,nw=len(r['words']),rate=nph/(r['t1']-r['t0']),
            bright=x.mean(),contrast=x.std(axis=(1,2)).mean(),sharp=lap,motion=mot,tstd=tstd,t0=r['t0'],t1=r['t1'],match=r['match']))
pickle.dump(rows,open(sys.argv[1],'wb'))
print(len(rows),'clips')
