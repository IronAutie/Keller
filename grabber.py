#!/usr/bin/env python3
"""Keller capture: grab a frame from the screen, save a frame as a file.

Routines:
    grab_frame(monitor=0)  -> a PIL Image of one screen (0 is all
                              screens fused, 1 is the primary, 2 and up
                              are the additional screens, the indices
                              mss prints)
    save_frame(image, path) -> saves an image (a PIL Image, or a NumPy
                              array) to a file and returns the path

Channel order note: mss delivers BGRA; grab_frame swaps it to RGB,
so the image it returns and the file save_frame writes are ordinary
RGB pictures.

As a command it keeps its first-light behavior: capture one screen,
save it as a PNG, and report the run lengths along the middle row,
so the calibration frame's fax stripes can be checked against their
known values (runs of 4, 8, 16, 32, 64 pixels).

Usage: grabber.py [monitor_index] [output_png]
"""

import sys

import numpy as np
import mss
from PIL import Image


def grab_frame(monitor=0):
    """Capture one screen and return it as an RGB PIL Image."""
    with mss.MSS() as sct:
        shot = sct.grab(sct.monitors[monitor])
    arr = np.array(shot)[:, :, :3][:, :, ::-1]  # BGRA -> RGB
    return Image.fromarray(arr)


def save_frame(image, path):
    """Save an image to a file; returns the path it was saved to."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    image.save(path)
    return path


def runs_of_row(img, y, x0=0, x1=None):
    """Run lengths of dark/light along row y, over columns [x0, x1)."""
    if x1 is None:
        x1 = img.shape[1]
    row = img[y, x0:x1]
    dark = row.mean(axis=1) < 128
    runs = []
    cur = bool(dark[0])
    n = 1
    for v in dark[1:]:
        if bool(v) == cur:
            n += 1
        else:
            runs.append((cur, n))
            cur = bool(v)
            n = 1
    runs.append((cur, n))
    return runs


def main():
    mon_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    out = sys.argv[2] if len(sys.argv) > 2 else "grab.png"
    img = grab_frame(mon_idx)
    save_frame(img, out)
    print("saved", out, "from monitor", mon_idx, "size", img.size)
    arr = np.asarray(img)
    y = arr.shape[0] // 2
    print("mid-row runs (first 20):", runs_of_row(arr, y)[:20])


if __name__ == "__main__":
    main()
