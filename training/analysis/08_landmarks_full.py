"""All 478 landmarks at 3 fps for one take (input of 09/10).

Run from the repo root: python training/analysis/08_landmarks_full.py <take> <work>/full
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import sys,subprocess,numpy as np,mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
n=int(sys.argv[1]); W,H=540,960; FPSS=3
v=f"data/raw/take_{n:02d}.MOV"
opts=vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path="data/models/face_landmarker.task"),running_mode=vision.RunningMode.VIDEO,num_faces=1)
p=subprocess.Popen(["ffmpeg","-v","error","-i",v,"-map","0:v:0","-vf",f"fps={FPSS},scale={W}:{H}","-f","rawvideo","-pix_fmt","rgb24","-"],stdout=subprocess.PIPE)
out=[]; i=0; sz=W*H*3
with vision.FaceLandmarker.create_from_options(opts) as lm:
    while (b:=p.stdout.read(sz)) and len(b)==sz:
        rgb=np.frombuffer(b,np.uint8).reshape(H,W,3)
        r=lm.detect_for_video(mp.Image(mp.ImageFormat.SRGB,np.ascontiguousarray(rgb)),int(i*1000/FPSS)); i+=1
        out.append(np.array([[a.x*W,a.y*H,a.z*W] for a in r.face_landmarks[0]],np.float32) if r.face_landmarks else np.full((478,3),np.nan,np.float32))
np.save(f"{sys.argv[2]}/full_{n:02d}.npy",np.array(out)); print("done",n,len(out),flush=True)
