#!/usr/bin/env python3
"""Puff Creek Tool 1: framebuffer grabber (first light).

Captures one screen with mss, saves it as a PNG, and reports the
run lengths along one chosen row, so the calibration frame's fax
stripes can be checked against their known values (runs of
4, 8, 16, 32, 64 pixels). Channel order note: mss delivers BGRA;
darkness checks do not care, color checks must swap B and R.

Usage: grabber.py [monitor_index] [output_png]
Monitor indices are the ones mss prints: 0 is all screens fused,
1 is the primary, 2 and up are the additional screens.
"""

import sys

import numpy as np
import mss
from PIL import Image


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
    with mss.MSS() as sct:
        print("monitors:", sct.monitors)
        mon = sct.monitors[mon_idx]
        shot = sct.grab(mon)
    img = np.array(shot)[:, :, :3]
    Image.fromarray(img[:, :, ::-1]).save(out)  # BGR -> RGB for the saved PNG
    print("saved", out, "from monitor", mon_idx, "shape", img.shape)
    h = img.shape[0]
    y = h // 2
    print("mid-row runs (first 20):", runs_of_row(img, y)[:20])


if __name__ == "__main__":
    main()
