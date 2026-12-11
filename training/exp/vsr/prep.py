"""Decode the clip and cut mouth ROI patches (Auto-AVSR style) + 224x224 RGB face crops (VALLR style).

Uses the MediaPipe Face Landmarker landmarks already in data/processed/features.npz (same 540x960
portrait geometry as extract.py) instead of Auto-AVSR's own face detector.

Outputs in data/interim/vsr/:
  roi_tm.npy     (N,160,160) uint8 gray, mouth-centred patches in mean-face-aligned space (256 px frame),
                 frames decoded with HLG->SDR tone mapping
  roi_plain.npy  same but plain ffmpeg conversion (washed-out HLG), for the lighting diagnostic
  face224.npy    (N,224,224,3) uint8 RGB square face crop (tone mapped)
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/interim/vsr"
VIDEO = ROOT / "data/raw/IMG_1072.MOV"
W, H, FPS = 540, 960, 30
REF = np.load(OUT / "auto_avsr/pipelines/detectors/mediapipe/20words_mean_face.npy")  # (68,2) in 256px space

TM = ("scale=540:960,zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable,"
      "zscale=t=bt709:m=bt709:r=tv,format=rgb24")
PLAIN = "scale=540:960"

EYE_R = [33, 133, 160, 159, 158, 144, 145, 153]   # subject's right eye (image left, unmirrored)
EYE_L = [362, 263, 385, 386, 387, 373, 374, 380]
NOSE = [98, 97, 2, 326, 327]
MOUTH = [61, 291, 0, 17, 13, 14, 78, 308]


def frames(vf):
    cmd = ["ffmpeg", "-v", "error", "-i", str(VIDEO), "-map", "0:v:0", "-vf", vf, "-r", str(FPS),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = W * H * 3
    while (buf := p.stdout.read(size)) and len(buf) == size:
        yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    p.wait()


def stable_points(lm):  # lm (478,3) normalized -> 4 points in pixels
    xy = lm[:, :2] * [W, H]
    return np.array([xy[EYE_R].mean(0), xy[EYE_L].mean(0), xy[NOSE].mean(0), xy[MOUTH].mean(0)], np.float32)


def stable_reference():
    return np.vstack([REF[36:42].mean(0), REF[42:48].mean(0), REF[31:36].mean(0), REF[48:68].mean(0)]).astype(np.float32)


def smooth(pts, half=6):  # Auto-AVSR smooths landmarks over a +-6 frame window (keeping the frame centre)
    out = np.empty_like(pts)
    n = len(pts)
    for i in range(n):
        m = min(half, i, n - 1 - i)
        sm = pts[i - m:i + m + 1].mean(0)
        out[i] = sm + pts[i].mean(0) - sm.mean(0)
    return out


def main():
    d = np.load(ROOT / "data/processed/features.npz")
    lms, det = d["landmarks"], d["detected"]
    n = len(lms)
    pts = np.array([stable_points(l) if ok else np.full((4, 2), np.nan, np.float32) for l, ok in zip(lms, det)])
    assert det.all()
    pts = smooth(pts)
    ref = stable_reference()
    mats = [cv2.estimateAffinePartial2D(p, ref, method=cv2.LMEDS)[0] for p in pts]
    mouth_ref = ref[3]  # mouth centre in the aligned 256 frame
    H2 = 80
    which = sys.argv[1] if len(sys.argv) > 1 else "tm"
    for name, vf in ((which, TM if which == "tm" else PLAIN),):
        roi = np.zeros((n, 2 * H2, 2 * H2), np.uint8)
        face = np.zeros((n, 224, 224, 3), np.uint8) if name == "tm" else None
        for i, rgb in enumerate(frames(vf)):
            if i >= n:
                break
            g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            wg = cv2.warpAffine(g, mats[i], (256, 256), flags=cv2.INTER_LINEAR)
            cx, cy = mouth_ref  # transformed mouth centre == reference mouth centre (approx.)
            mp_ = (mats[i][:, :2] @ pts[i][3] + mats[i][:, 2])  # actual transformed mouth centre
            x0, y0 = int(round(mp_[0] - H2)), int(round(mp_[1] - H2))
            pad = np.pad(wg, H2 + 8)
            roi[i] = pad[y0 + H2 + 8:y0 + H2 + 8 + 2 * H2, x0 + H2 + 8:x0 + H2 + 8 + 2 * H2]
            if face is not None:
                # VALLR FaceCropper: tight bbox around all face landmarks, stretched to 224x224 (no roll fix)
                xy = lms[i][:, :2] * [W, H]
                x_min, y_min = np.floor(xy.min(0)).astype(int)
                x_max, y_max = np.ceil(xy.max(0)).astype(int)
                crop = rgb[max(y_min, 0):y_max, max(x_min, 0):x_max]
                face[i] = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
            if i % 500 == 0:
                print(name, i, flush=True)
        np.save(OUT / f"roi_{name}.npy", roi)
        if face is not None:
            np.save(OUT / "face224.npy", face)
    print("done")


if __name__ == "__main__":
    main()
