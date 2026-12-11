"""Video -> per-frame face landmarks + blendshapes (Python MediaPipe).

Decodes through ffmpeg (handles iPhone HEVC and applies the rotation metadata), runs the
MediaPipe Face Landmarker in VIDEO mode at the native frame rate, and writes one npz:

    t          (N,)         frame timestamp in seconds
    detected   (N,)         bool, a face was found
    landmarks  (N,478,3)    normalized image coords (x,y in 0..1, z relative), NaN if no face
    blend      (N,52)       ARKit blendshape scores, NaN if no face
    pose       (N,4,4)      facial transformation matrix, NaN if no face

Usage: python training/extract.py [video] [out.npz]
"""
import subprocess
import sys
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
VIDEO = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/raw/IMG_1072.MOV"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data/processed/features.npz"
MODEL = ROOT / "data/models/face_landmarker.task"
W, H, FPS = 540, 960, 30  # half-res portrait; ffmpeg applies the rotation metadata


def frames():
    cmd = ["ffmpeg", "-v", "error", "-i", str(VIDEO), "-map", "0:v:0",
           "-vf", f"scale={W}:{H}", "-r", str(FPS), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = W * H * 3
    while (buf := p.stdout.read(size)) and len(buf) == size:
        yield np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    p.wait()


def main():
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    t, det, lms, bl, pose = [], [], [], [], []
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        for i, rgb in enumerate(frames()):
            res = lm.detect_for_video(mp.Image(mp.ImageFormat.SRGB, np.ascontiguousarray(rgb)),
                                      round(i * 1000 / FPS))
            t.append(i / FPS)
            ok = bool(res.face_landmarks)
            det.append(ok)
            if ok:
                lms.append([[p.x, p.y, p.z] for p in res.face_landmarks[0]])
                bl.append([c.score for c in res.face_blendshapes[0]])
                pose.append(res.facial_transformation_matrixes[0])
            else:
                lms.append(np.full((478, 3), np.nan))
                bl.append(np.full(52, np.nan))
                pose.append(np.full((4, 4), np.nan))
            if i % 300 == 0:
                print(f"frame {i}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, t=np.array(t, np.float32), detected=np.array(det),
                        landmarks=np.array(lms, np.float32), blend=np.array(bl, np.float32),
                        pose=np.array(pose, np.float32))
    print(f"{len(t)} frames, {sum(det)} with a face -> {OUT}")


if __name__ == "__main__":
    main()
