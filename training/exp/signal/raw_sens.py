"""Sensitivity of the raw-pixel ridge to crop resolution and PCA size (k=3, fusion off)."""
import cv2, numpy as np
import linear
from linear import run
from cvlib import *
g = np.load(SIG / "crops.npz")["gray64"]
for res, d in ((12, 64), (16, 64), (32, 64), (24, 16), (24, 32), (24, 128)):
    linear.PCA_D = d
    X = np.stack([cv2.resize(x, (res, res), interpolation=cv2.INTER_AREA).ravel() for x in g]).astype(np.float32)
    run(f"sens_res{res}_pca{d}", 3, pix=X, use_lm=False)
