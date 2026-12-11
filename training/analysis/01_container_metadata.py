"""ffprobe metadata + face-detection rate of every take (all takes: HEVC 10-bit HLG, 1080x1920, 9.2 Mbps).

Run from the repo root: python training/analysis/01_container_metadata.py
<work> is any scratch directory (intermediate pickles / landmark arrays); see docs/stage1-experiments.md.
"""
import json,subprocess,numpy as np
print("take  WxH(coded) rot  fps    codec pix_fmt     transfer   Mbps  dur(s)  frames  valid%  roiN")
for n in range(1,14):
    v=f"data/raw/take_{n:02d}.MOV"
    j=json.loads(subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_streams","-show_format","-of","json",v],capture_output=True,text=True).stdout)
    s=j["streams"][0]; f=j["format"]
    rot=int(s.get("tags",{}).get("rotate",0)) or next((int(d["rotation"]) for d in s.get("side_data_list",[]) if "rotation" in d),0)
    fps=eval(s["avg_frame_rate"]); val=np.load(f"data/processed/vsr/valid_take_{n:02d}.npy"); roi=np.load(f"data/processed/vsr/roi_take_{n:02d}.npy",mmap_mode="r")
    print(f"{n:3d}  {s['width']}x{s['height']:<5} {rot:4d} {fps:6.2f} {s['codec_name']:5} {s['pix_fmt']:11} {s.get('color_transfer','-'):10} {int(f['bit_rate'])/1e6:5.1f} {float(f['duration']):7.1f} {s.get('nb_frames','?'):>6}  {100*val.mean():5.1f}  {len(roi)}")
