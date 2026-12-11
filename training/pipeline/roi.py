"""Video -> per-frame 96x96 grayscale mouth ROI, aligned to a mean face (Auto-AVSR style), from MediaPipe landmarks.

    python training/pipeline/roi.py 1 2 3            # take numbers -> data/raw/take_NN.*
    python training/pipeline/roi.py --video x.MOV --name clip   # any file

Writes data/processed/vsr/roi_<name>.npy   (N,96,96) uint8   frame i is at time i/30 s
       data/processed/vsr/valid_<name>.npy (N,) bool         a face was detected (gaps are interpolated)

Pass 1 finds landmarks on plain decoded frames; pass 2 re-decodes (tone-mapped if the file is HLG/HDR) and warps.
Recorded phone clips are HDR/HLG (unavoidable on recent iOS) and get tone-mapped here; the browser camera the model
sees at inference time is SDR regardless, so a train/deploy look mismatch is expected either way.
The server (backend/src/pipeline.py) calls extract() on browser recordings (mp4/webm, any size): frames are scaled to
960 px high with the width following the aspect ratio, which is exactly 540x960 for portrait 9:16 phone video.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/processed/vsr"
MODEL = ROOT / "data/models/face_landmarker.task"
REF = np.load(Path(__file__).parent / "mean_face.npy")  # (68,2) mean face in a 256 px frame
H, FPS, SIZE = 960, 30, 96
TONEMAP = ("scale={w}:{h},zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable,"
           "zscale=t=bt709:m=bt709:r=tv,format=rgb24")

EYE_R = [33, 133, 160, 159, 158, 144, 145, 153]  # MediaPipe indices of the eyes, nose base and mouth
EYE_L = [362, 263, 385, 386, 387, 373, 374, 380]
NOSE = [98, 97, 2, 326, 327]
MOUTH = [61, 291, 0, 17, 13, 14, 78, 308]


def is_hdr(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_transfer",
                          "-of", "csv=p=0", str(video)], capture_output=True, text=True).stdout
    return "arib-std-b67" in out or "smpte2084" in out


def frame_size(video):
    """(W, H) the frames are decoded at: 960 high, width from the displayed aspect ratio (rotation metadata applied)."""
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(video)],
                                  capture_output=True, text=True).stdout)["streams"][0]
    w, h = s["width"], s["height"]
    rot = int(s.get("tags", {}).get("rotate", 0)) or next((int(d["rotation"]) for d in s.get("side_data_list", []) if "rotation" in d), 0)
    if abs(rot) % 180 == 90:
        w, h = h, w
    return int(round(w * H / h / 2)) * 2, H


def frames(video, vf, w, h):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v:0", "-vf", vf, "-r", str(FPS),
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size = w * h * 3
    while (buf := p.stdout.read(size)) and len(buf) == size:
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    p.wait()


def stable_points(lm, w, h):
    xy = lm[:, :2] * [w, h]
    return np.array([xy[EYE_R].mean(0), xy[EYE_L].mean(0), xy[NOSE].mean(0), xy[MOUTH].mean(0)], np.float32)


def landmarks(video, w, h, log=None):
    opts = vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
                                        running_mode=vision.RunningMode.VIDEO, num_faces=1)
    pts = []
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        for i, rgb in enumerate(frames(video, f"scale={w}:{h}", w, h)):
            res = lm.detect_for_video(mp.Image(mp.ImageFormat.SRGB, np.ascontiguousarray(rgb)), round(i * 1000 / FPS))
            pts.append(stable_points(np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]]), w, h) if res.face_landmarks
                       else np.full((4, 2), np.nan, np.float32))
            if log and i % 1000 == 0:
                log(f"  landmarks {i}")
    return np.array(pts)


def fill_and_smooth(pts, half=6):
    """Interpolate frames without a face, then smooth over +-6 frames keeping the frame centre (as Auto-AVSR does)."""
    valid = ~np.isnan(pts).any((1, 2))
    if not valid.any():
        raise RuntimeError("no face found in the whole video")
    t = np.arange(len(pts))
    flat = pts.reshape(len(pts), -1)
    for c in range(flat.shape[1]):
        flat[:, c] = np.interp(t, t[valid], flat[valid, c])
    pts = flat.reshape(pts.shape)
    out = np.empty_like(pts)
    for i in range(len(pts)):
        m = min(half, i, len(pts) - 1 - i)
        sm = pts[i - m:i + m + 1].mean(0)
        out[i] = sm + pts[i].mean(0) - sm.mean(0)
    return out, valid


def extract(video, log=None):
    """Video file -> (roi (N,96,96) uint8, valid (N,) bool). Frame i is at time i/30 s."""
    w, h = frame_size(video)
    pts, valid = fill_and_smooth(landmarks(video, w, h, log))
    ref = np.vstack([REF[36:42].mean(0), REF[42:48].mean(0), REF[31:36].mean(0), REF[48:68].mean(0)]).astype(np.float32)
    mats = [cv2.estimateAffinePartial2D(p, ref, method=cv2.LMEDS)[0] for p in pts]
    half = SIZE // 2
    roi = np.zeros((len(pts), SIZE, SIZE), np.uint8)
    for i, rgb in enumerate(frames(video, TONEMAP.format(w=w, h=h) if is_hdr(video) else f"scale={w}:{h}", w, h)):
        if i >= len(pts):
            break
        g = cv2.warpAffine(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), mats[i], (256, 256), flags=cv2.INTER_LINEAR)
        mx, my = mats[i][:, :2] @ pts[i][3] + mats[i][:, 2]  # mouth centre in the aligned frame
        x0, y0 = int(round(mx)) - half, int(round(my)) - half
        roi[i] = np.pad(g, half + 8)[y0 + half + 8:y0 + half + 8 + SIZE, x0 + half + 8:x0 + half + 8 + SIZE]
        if log and i % 1000 == 0:
            log(f"  warp {i}")
    return roi, valid


def process(video, name):
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{name}: {video}", flush=True)
    roi, valid = extract(video, log=lambda m: print(m, flush=True))
    np.save(OUT / f"roi_{name}.npy", roi)
    np.save(OUT / f"valid_{name}.npy", valid)
    print(f"{name}: {len(roi)} frames ({len(roi) / FPS / 60:.1f} min), face in {valid.mean():.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("takes", nargs="*", type=int)
    ap.add_argument("--video")
    ap.add_argument("--name")
    a = ap.parse_args()
    if a.video:
        process(Path(a.video), a.name or Path(a.video).stem)
    for n in a.takes:
        v = next((p for e in ("MOV", "mov", "mp4", "MP4") if (p := ROOT / f"data/raw/take_{n:02d}.{e}").exists()), None)
        if v is None:
            print(f"take {n}: no video in data/raw"); continue
        process(v, f"take_{n:02d}")
