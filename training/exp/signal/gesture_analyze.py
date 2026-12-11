"""How reliably is each volitional gesture detected by MediaPipe outputs?

    python gesture_analyze.py features.npz cues.json [--offset SEC] [--video clip.mp4]

features.npz comes from training/extract.py on the gesture video (blendshapes, 4x4 pose, landmarks).
For every gesture and every channel (52 blendshapes, head pitch/yaw/roll, translation): the channel is chosen on
repetition 1 (best absolute AUC of gesture frames vs. all other frames, the 'neutral' and rest frames included), and
scored on repetition 2: AUC, true-positive rate at 5% false-positive rate. Gestures with test AUC < 0.9 are not reliably
visible in MediaPipe and need the pixel pathway (or must be dropped). With --video, a montage of the mid-hold frame
of every gesture is saved (gesture_montage.png) so tongue / cheek gestures can be checked by eye.
"""
import json, sys
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/../../")  # training/
from make_probe import BLEND

arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
d = np.load(sys.argv[1]); cues = json.load(open(sys.argv[2]))["cues"]; off = float(arg("--offset", 0.0))
t = d["t"] + 0.0; B, P = d["blend"], d["pose"]
R = P[:, :3, :3]; Tr = P[:, :3, 3]
pose = np.stack([np.degrees(np.arctan2(R[:, 2, 1], R[:, 2, 2])), np.degrees(np.arctan2(-R[:, 2, 0], np.hypot(R[:, 2, 1], R[:, 2, 2]))),
                 np.degrees(np.arctan2(R[:, 1, 0], R[:, 0, 0])), Tr[:, 0], Tr[:, 1], Tr[:, 2]], 1)
X = np.hstack([B, pose, np.abs(pose - np.nanmedian(pose, 0))])  # also |deviation| so nod/shake/tilt work either direction
names = BLEND + ["pitch", "yaw", "roll", "tx", "ty", "tz"] + ["|d" + n + "|" for n in ("pitch", "yaw", "roll", "tx", "ty", "tz")]
X = np.nan_to_num(X, nan=0.0)

def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0: return np.nan
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

def mask(c, margin=0.7):  # gesture frames, trimming the onset/offset of the hold
    return (t >= c["start"] + off + margin) & (t <= c["end"] + off - 0.3)
def mask_all(cs): return np.any([mask(c) for c in cs], 0) if cs else np.zeros(len(t), bool)

print("| gesture | best channel (rep 1) | AUC rep 1 | AUC rep 2 | TPR@5%FPR rep 2 | runner-up channels |\n|---|---|---|---|---|---|")
for name in dict.fromkeys(c["name"] for c in cues):
    g1 = [c for c in cues if c["name"] == name and c["rep"] == 1]; g2 = [c for c in cues if c["name"] == name and c["rep"] == 2]
    m1, m2 = mask_all(g1), mask_all(g2)
    rep1_other = mask_all([c for c in cues if c["rep"] == 1 and c["name"] != name]); rep2_other = mask_all([c for c in cues if c["rep"] == 2 and c["name"] != name])
    if not (m1.any() and m2.any()):
        print(f"| {name} | (no frames in the video for this cue) | | | | |"); continue
    a1 = np.array([auc(X[m1, j], X[rep1_other, j]) for j in range(X.shape[1])])
    sc = np.nan_to_num(np.abs(a1 - 0.5)); order = np.argsort(-sc); j = order[0]
    sign = 1 if a1[j] >= 0.5 else -1
    a2 = auc(sign * X[m2, j], sign * X[rep2_other, j])
    thr = np.percentile(sign * X[rep2_other, j], 95); tpr = np.mean(sign * X[m2, j] > thr) if m2.any() else np.nan
    print(f"| {name} | {names[j]} ({'+' if sign > 0 else '-'}) | {a1[j]:.2f} | {a2:.2f} | {tpr:.2f} | {', '.join(names[k] for k in order[1:4])} |")

if arg("--video"):
    import cv2
    cap = cv2.VideoCapture(arg("--video")); tiles = []
    for name in dict.fromkeys(c["name"] for c in cues):
        c = [c for c in cues if c["name"] == name][0]; cap.set(cv2.CAP_PROP_POS_MSEC, (c["start"] + off + 2.5) * 1000)
        ok, fr = cap.read()
        if ok:
            fr = cv2.resize(fr, (320, int(320 * fr.shape[0] / fr.shape[1]))); cv2.putText(fr, name, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2); tiles.append(fr)
    cols = 5; rows = [np.hstack(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols]))) for i in range(0, len(tiles), cols)]
    cv2.imwrite("gesture_montage.png", np.vstack(rows)); print("wrote gesture_montage.png")
