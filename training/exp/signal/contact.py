"""Contact sheet: 6 random crops per viseme, rows = classes."""
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[3]
import sys; sys.path.insert(0, str(ROOT / "training"))
from visemes import VISEMES
c = np.load(ROOT / "data/interim/signal/crops.npz")["rgb96"]
lab = np.load(ROOT / "data/processed/labels_30fps.npz")["frame_labels"]
rng = np.random.default_rng(1)
rows = []
for k, v in enumerate(VISEMES):
    idx = rng.choice(np.where(lab == k)[0], 8, replace=False)
    row = np.hstack([c[i] for i in idx])
    row = cv2.putText(row.copy(), v, (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    rows.append(row)
sheet = np.vstack(rows)
cv2.imwrite(str(ROOT / "data/interim/signal/contact.png"), sheet[:, :, ::-1])
cv2.imwrite(str(ROOT / "data/interim/signal/contact_top.png"), np.vstack(rows[:7])[:, :, ::-1])
cv2.imwrite(str(ROOT / "data/interim/signal/contact_bot.png"), np.vstack(rows[7:])[:, :, ::-1])
