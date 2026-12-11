"""Gesture inventory: shared protocol (which volitional gestures, in what order, for how long)."""
import random

HOLD, REST, LEAD = 5.0, 2.5, 4.0   # seconds per gesture, rest between, lead-in
GESTURES = [
    ("neutral",        "Relax the face, mouth closed, look at the camera"),
    ("tongue_out",     "Stick the tongue straight out and hold it"),
    ("tongue_left",    "Tongue out, pointed to YOUR left"),
    ("tongue_right",   "Tongue out, pointed to YOUR right"),
    ("tongue_up",      "Mouth open, tongue tip up to the roof of the mouth (like 'la')"),
    ("cheek_puff",     "Puff both cheeks with air, lips sealed"),
    ("cheek_left",     "Push the tongue into the inside of your LEFT cheek (bulge), lips closed"),
    ("cheek_right",    "Push the tongue into the inside of your RIGHT cheek (bulge), lips closed"),
    ("jaw_left",       "Shift the jaw sideways to YOUR left, lips closed"),
    ("jaw_right",      "Shift the jaw sideways to YOUR right, lips closed"),
    ("jaw_forward",    "Push the lower jaw forward (underbite)"),
    ("mouth_wide",     "Open the mouth as wide as is comfortable and hold (say 'aaah', silently)"),
    ("mouth_taps",     "Open and close the mouth once per second, 5 times, wide each time"),
    ("pucker",         "Lips pursed forward, like a kiss / 'oo'"),
    ("smile_wide",     "Broad smile with teeth"),
    ("lips_rolled_in", "Roll both lips inward (hide the lips), press"),
    ("brow_raise",     "Raise both eyebrows high and hold"),
    ("brow_frown",     "Pull the eyebrows down and together (frown)"),
    ("blink_slow",     "Slow, deliberate full blinks, about one per second"),
    ("wink_left",      "Close YOUR left eye only, hold"),
    ("wink_right",     "Close YOUR right eye only, hold"),
    ("eyes_left",      "Look far to YOUR left without turning the head"),
    ("eyes_right",     "Look far to YOUR right without turning the head"),
    ("nose_wrinkle",   "Wrinkle the nose (sneer)"),
    ("nod",            "Nod the head 'yes' about once per second"),
    ("shake",          "Shake the head 'no' about once per second"),
    ("tilt_left",      "Tilt the head to YOUR left (ear towards shoulder), hold"),
    ("tilt_right",     "Tilt the head to YOUR right, hold"),
]

def schedule(seed=0):
    """two repetitions: rep 1 in the listed order, rep 2 shuffled (so a gesture is not always next to the same neighbours)"""
    rng = random.Random(seed); second = GESTURES[1:]; rng.shuffle(second)
    order = [(1, g) for g in GESTURES] + [(2, g) for g in [GESTURES[0]] + second]
    t = LEAD; cues = []
    for rep, (name, text) in order:
        cues.append(dict(rep=rep, name=name, text=text, start=t, end=t + HOLD)); t += HOLD + REST
    return cues, t + 2.0
