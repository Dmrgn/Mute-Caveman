"""Record the gesture inventory (about 8 minutes) from a laptop webcam, or just play the cues while you film on a phone.

    python gesture_record.py                    # webcam 0: writes gestures.mp4 + gestures_cues.json
    python gesture_record.py --cues-only        # no camera: prints/beeps the prompts; film on your phone yourself.
                                                # Clap once right when the script says GO; the analyzer's --offset is the
                                                # time of that clap in the phone video.
    python gesture_record.py --dry-run          # just list the schedule

Each gesture is held for 5 s (2.5 s rest between), every gesture twice (second pass shuffled). The video is saved
un-mirrored; the on-screen preview is mirrored. 'YOUR left' = the side of the person, as when looking in a mirror.
Afterwards: python training/extract.py gestures.mp4 gestures.npz   then   python gesture_analyze.py gestures.npz gestures_cues.json
"""
import json, sys, time
from gestures import schedule, HOLD

arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
out = arg("--out", "gestures")
cues, total = schedule()

if "--dry-run" in sys.argv:
    for c in cues: print(f"{c['start']:6.1f}-{c['end']:6.1f}  rep{c['rep']}  {c['name']:15s} {c['text']}")
    print(f"total {total:.0f} s"); sys.exit()

def prompt_at(t):
    for c in cues:
        if c["start"] - 1.5 <= t < c["end"]:
            return c, ("HOLD" if t >= c["start"] else "GET READY")
    return None, ""

if "--cues-only" in sys.argv:
    input("Start filming on the phone (face in frame, portrait). Press Enter, then clap when it says GO: ")
    print("GO (clap now)"); t0 = time.time() + 3; time.sleep(3)
    shown = set()
    while (t := time.time() - t0) < total:
        c, phase = prompt_at(t)
        if c and phase == "GET READY" and id(c) not in shown:
            print(f"\a[{t:5.1f}s] next: {c['name']} - {c['text']}", flush=True); shown.add(id(c))
        time.sleep(0.05)
    json.dump(dict(cues=cues, clap_at=0.0, note="cue times are relative to the clap + 3 s"), open(f"{out}_cues.json", "w"), indent=1)
    print("done; pass --offset <seconds from video start to the clap + 3> to gesture_analyze.py"); sys.exit()

import cv2
cap = cv2.VideoCapture(int(arg("--cam", 0)))
ok, fr = cap.read()
if not ok: sys.exit("no camera frame")
h, w = fr.shape[:2]; fps = 30.0
vw = cv2.VideoWriter(f"{out}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
t0 = time.time(); stamps = []
while (t := time.time() - t0) < total:
    ok, fr = cap.read()
    if not ok: break
    vw.write(fr); stamps.append(t)
    c, phase = prompt_at(t); show = cv2.flip(fr, 1).copy()
    if c:
        remain = c["end"] - t if phase == "HOLD" else c["start"] - t
        cv2.putText(show, f"{phase} {remain:.0f}s  {c['name']}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(show, c["text"][:70], (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.imshow("gestures (q to abort)", show)
    if cv2.waitKey(1) & 0xFF == ord("q"): break
vw.release(); cap.release()
real_fps = len(stamps) / stamps[-1]
print(f"captured {len(stamps)} frames, effective {real_fps:.1f} fps (the saved mp4 is written at nominal 30 fps: cue times below are corrected).")
# frames were written at nominal 30 fps; map wall-clock cue times to the video timeline
scale = real_fps / fps
for c in cues: c["start"] *= scale; c["end"] *= scale
json.dump(dict(cues=cues, clap_at=0.0), open(f"{out}_cues.json", "w"), indent=1)
