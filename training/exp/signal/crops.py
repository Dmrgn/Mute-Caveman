"""Per-frame mouth crops from the full-res clip, placed with the stored MediaPipe landmarks.

Crop = square of side 0.8*face-width, roll-corrected with the eye line, centred 0.31*face-width below the
nose tip (a face-rigid anchor, so jaw/lip motion shows up as pixel motion, not as crop motion). Anchor,
angle and scale are median-smoothed (5 frames) to kill landmark jitter.
Output: data/interim/signal/crops.npz  rgb96 (N,96,96,3) uint8, gray64 (N,64,64) uint8
"""
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[3]
W, H, FPS = 1080, 1920, 30
SIDE, DOWN, HI = 0.8, 0.31, 192


def geometry():
    d = np.load(ROOT / "data/processed/features.npz")
    L = d["landmarks"][:, :, :2] * [W, H]
    fw = np.linalg.norm(L[:, 454] - L[:, 234], axis=1)
    e = L[:, 263] - L[:, 33]
    ang = np.arctan2(e[:, 1], e[:, 0])
    nose = L[:, 1]
    sm = lambda a: median_filter(a, size=(5,) + (1,) * (a.ndim - 1), mode="nearest")
    return sm(nose), sm(fw), sm(ang), d["detected"]


def main():
    nose, fw, ang, det = geometry()
    N = len(nose)
    rgb96 = np.zeros((N, 96, 96, 3), np.uint8); g64 = np.zeros((N, 64, 64), np.uint8)
    cmd = ["ffmpeg", "-v", "error", "-i", str(ROOT / "data/raw/IMG_1072.MOV"), "-map", "0:v:0",
           "-vf", f"scale={W}:{H}", "-r", str(FPS), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = W * H * 3
    for i in range(N):
        buf = p.stdout.read(size)
        if len(buf) != size: raise RuntimeError(f"short read at {i}")
        fr = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        c, s = np.cos(ang[i]), np.sin(ang[i])
        u, v = np.array([c, s]), np.array([-s, c])  # face x axis, face y axis (down)
        ctr = nose[i] + v * DOWN * fw[i]
        sc = HI / (SIDE * fw[i])  # source px -> HI px
        # affine mapping crop pixel (x,y) in HI grid -> source: ctr + ((x-HI/2)*u + (y-HI/2)*v)/sc
        M = np.array([[u[0], v[0]], [u[1], v[1]]]) / sc
        t = ctr - M @ np.array([HI / 2, HI / 2])
        A = np.hstack([M, t[:, None]])
        hi = cv2.warpAffine(fr, A, (HI, HI), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rgb96[i] = cv2.resize(hi, (96, 96), interpolation=cv2.INTER_AREA)
        g64[i] = cv2.resize(cv2.cvtColor(hi, cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA)
        if i % 500 == 0: print(i, flush=True)
    p.wait()
    np.savez_compressed(ROOT / "data/interim/signal/crops.npz", rgb96=rgb96, gray64=g64)
    print("done", rgb96.shape)


if __name__ == "__main__":
    main()
