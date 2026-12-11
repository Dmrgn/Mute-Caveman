"""MediaPipe pose/mouth geometry from raw frames at 3 fps for one take (ipd, pitch, yaw, mouth opening/width, luminance).

Run from the repo root: python training/analysis/03_landmarks_pose.py <take> <work>/lmk   (13 takes, 4 in parallel ~15 min)
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import sys,subprocess,numpy as np,cv2,mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
n=int(sys.argv[1]); W,H=540,960; FPSS=3
v=f"data/raw/take_{n:02d}.MOV"
opts=vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path="data/models/face_landmarker.task"),running_mode=vision.RunningMode.VIDEO,num_faces=1)
p=subprocess.Popen(["ffmpeg","-v","error","-i",v,"-map","0:v:0","-vf",f"fps={FPSS},scale={W}:{H}","-f","rawvideo","-pix_fmt","rgb24","-"],stdout=subprocess.PIPE)
out=[]; i=0; sz=W*H*3
with vision.FaceLandmarker.create_from_options(opts) as lm:
    while (b:=p.stdout.read(sz)) and len(b)==sz:
        rgb=np.frombuffer(b,np.uint8).reshape(H,W,3); g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        r=lm.detect_for_video(mp.Image(mp.ImageFormat.SRGB,np.ascontiguousarray(rgb)),int(i*1000/FPSS)); i+=1
        if not r.face_landmarks: out.append([np.nan]*17); continue
        q=np.array([[a.x*W,a.y*H] for a in r.face_landmarks[0]]); e1,e2=q[33],q[263]; ipd=np.linalg.norm(e1-e2)
        mid=(e1+e2)/2; nose=q[1]; ang=np.degrees(np.arctan2(e2[1]-e1[1],e2[0]-e1[0]))
        mc=(q[61]+q[291])/2; x0,x1=int(max(mc[0]-70,0)),int(min(mc[0]+70,W)); y0,y1=int(max(mc[1]-50,0)),int(min(mc[1]+50,H)); crop=g[y0:y1,x0:x1]
        fx0,fx1,fy0,fy1=int(q[:,0].min()),int(q[:,0].max()),int(q[:,1].min()),int(q[:,1].max())
        face=g[max(fy0,0):fy1,max(fx0,0):fx1]
        out.append([ipd,np.linalg.norm(q[10]-q[152]),nose[0],nose[1],ang,(nose[0]-mid[0])/ipd,(nose[1]-mid[1])/ipd,
                    np.linalg.norm(q[13]-q[14])/ipd,np.linalg.norm(q[61]-q[291])/ipd,face.mean(),g[:, :60].mean(),cv2.Laplacian(crop,cv2.CV_32F).var(),
                    face.std(),crop.mean(),crop.std(),(fx1-fx0)*(fy1-fy0)/(W*H),i/FPSS])
np.save(f"{sys.argv[2]}/lmk_{n:02d}.npy",np.array(out,np.float32)); print("done",n,len(out),flush=True)
