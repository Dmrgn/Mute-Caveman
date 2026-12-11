"""Screenshot of the machine the server runs on (the laptop), as JPEG bytes ready for a vision model.

Tries the platform's own tool (no extra Python dependency): grim (Wayland), maim / ImageMagick import (X11), screencapture (macOS),
PowerShell (Windows). Set SCREENSHOT_CMD to a command containing {out} (a .png path) to override, e.g. to grab one monitor:
    SCREENSHOT_CMD='maim -g 1920x1080+0+0 {out}'
"""
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

MAX_WIDTH = 1600  # downscale: small text stays legible, the request stays small and fast


class ScreenError(Exception):
    pass


def _commands(out):
    if os.environ.get("SCREENSHOT_CMD"):
        return [shlex.split(os.environ["SCREENSHOT_CMD"].format(out=out))]
    if sys.platform == "darwin":
        return [["screencapture", "-x", "-t", "png", out]]
    if sys.platform == "win32":
        ps = ("Add-Type -AssemblyName System.Windows.Forms,System.Drawing;$b=[System.Windows.Forms.SystemInformation]::VirtualScreen;"
              "$i=New-Object System.Drawing.Bitmap $b.Width,$b.Height;[System.Drawing.Graphics]::FromImage($i).CopyFromScreen($b.Location,[System.Drawing.Point]::Empty,$b.Size);"
              f"$i.Save('{out}')")
        return [["powershell", "-NoProfile", "-Command", ps]]
    cmds = [["grim", out]] if os.environ.get("WAYLAND_DISPLAY") else []
    return cmds + [["maim", out], ["import", "-window", "root", out], ["grim", out], ["gnome-screenshot", "-f", out]]


def grab():
    """-> (jpeg bytes, (width, height) sent). Raises ScreenError if no tool works (headless server, missing tool, denied)."""
    with tempfile.TemporaryDirectory() as tmp:
        out, last = str(Path(tmp) / "s.png"), "no screenshot tool found (install maim, or grim on Wayland, or set SCREENSHOT_CMD)"
        for cmd in _commands(out):
            if not shutil.which(cmd[0]):
                continue
            try:
                r = subprocess.run(cmd, capture_output=True, timeout=10)
            except subprocess.TimeoutExpired:
                last = f"{cmd[0]} timed out"
                continue
            img = cv2.imread(out) if r.returncode == 0 else None
            if img is not None:
                break
            last = f"{cmd[0]} failed: {r.stderr.decode(errors='replace').strip()[:120] or r.returncode}"
        else:
            raise ScreenError(last)
    h, w = img.shape[:2]
    if w > MAX_WIDTH:
        img, (h, w) = cv2.resize(img, (MAX_WIDTH, round(h * MAX_WIDTH / w)), interpolation=cv2.INTER_AREA), (round(h * MAX_WIDTH / w), MAX_WIDTH)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jpg.tobytes(), (w, h)
