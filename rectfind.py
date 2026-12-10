"""Find the dashed Keller rectangle in a frame capture.

The Keller Tile is framed by a dotted rectangle: one dot per glyph seat,
two design pixels thick, centered on its edge. This routine locates that
rectangle in a captured frame and returns its coordinates as a tuple

    (t, b, w, h)

t = top edge (first ink row of the top dot row)
b = bottom edge (last ink row of the bottom dot row)
w = width in pixels (right outer edge minus left outer edge)
h = height in pixels (b minus t)

Coordinates are the rectangle's outer edges as rendered, good to a pixel
or so of antialiasing. Returns None when no rectangle passes the checks;
it never raises on a picture that simply has no tile in it.

Method, in the order applied:
  1. Luminance, then a hard ink threshold. The Keller signal lives in
     where the light is, never in its color, so the capture is reduced
     to black and white before anything else happens.
  2. Row projection. A dot row is thin (a couple of pixels), carries
     moderate ink, and spans wide, with near-empty rows a few pixels
     above and below it. Glyph rows are thick and heavy and mostly fail
     the thinness test; the survivors are settled by the dash test.
  3. Dash trains. On a candidate row the ink must resolve into a train
     of about EXPECTED_DASHES short runs of near-equal length on a
     regular pitch. The train is built greedily, so foreign ink on the
     same scanline (a sidebar rule, a window edge) is left out of the
     train instead of poisoning it. The pitch is measured from the row
     itself, so the finder works at any zoom.
  4. Geometry. The left and right edges are half a pitch out from the
     first and last dash centers (the corner glyphs' seats). The bottom
     edge must be a dash row of the same count and pitch, near where
     the tile's proportions predict it, and the height to width ratio
     must match the tile's.
  5. Side testimony. The predicted side columns must carry the periodic
     side dots (ink in a middle fraction of their height), and the
     columns just outside them must be near-empty air.

Usage:
    from rectfind import find_dashed_rectangle
    box = find_dashed_rectangle(image)   # a PIL Image, a NumPy array,
                                         # an mss screenshot, or a path
    python rectfind.py grab.png                  # prints the tuple

Andrew Fine / Puff Creek. The finder is Muse's implementation work;
the rectangle it finds is Andrew's design.
"""

import numpy as np
from PIL import Image

INK_THRESHOLD = 80      # luminance above this counts as ink
MIN_ROW_INK = 150       # a dot row carries at least this many ink pixels
MIN_SPAN = 300          # ... spread across at least this many columns
THIN_RATIO = 0.35       # rows 4 px away must hold at most this fraction
EXPECTED_DASHES = 36    # dot seats across the top (and bottom) edge
DASH_TOLERANCE = 6      # accepted dash count is expected plus/minus this
PITCH_CV_MAX = 0.15     # dash pitch regularity (std / mean of spacings)
RATIO_RANGE = (1.2, 1.7)  # tile height / width must land in here
LINE_PITCH_RATIO = 1.38   # text line pitch / glyph pitch, measured on
                          # the bench at two zooms (1.40 and 1.37)


def _to_luminance(image):
    """Reduce an image argument to a 2-D luminance array.

    Accepts a NumPy array (H x W, or H x W x 3 or 4 in any channel
    order; the mean of the first three channels is the same sum
    however they are ordered), a PIL Image, an mss screenshot (which
    carries its pixels in .rgb with its .size), or a path to an image
    file, which is how the command line passes one in.
    """
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=2)
        return arr
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("L"))
    if hasattr(image, "rgb") and hasattr(image, "size"):
        w, h = image.size
        arr = np.frombuffer(image.rgb, dtype=np.uint8).reshape(h, w, 3)
        return arr.mean(axis=2)
    return np.asarray(Image.open(image).convert("L"))


def _runs(mask, min_len=2):
    """Runs of True in a 1-D mask, as (start, length) pairs."""
    runs = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            if i - start >= min_len:
                runs.append((start, i - start))
            start = None
    if start is not None and len(mask) - start >= min_len:
        runs.append((start, len(mask) - start))
    return runs


def _dash_train(mask):
    """The longest regular train of dashes in a row, or None.

    Returns (runs, pitch) for the best train whose length is within
    DASH_TOLERANCE of EXPECTED_DASHES. Greedy extension from every
    possible starting run: a spacing joins the train while it stays
    within 0.6 to 1.5 times the running median spacing, so one foreign
    run cannot break or stretch the train.
    """
    runs = _runs(mask)
    best = None
    for i in range(len(runs)):
        train = [runs[i]]
        spacings = []
        for j in range(i + 1, len(runs)):
            spacing = runs[j][0] - train[-1][0]
            if spacings:
                med = float(np.median(spacings))
                if not (0.6 * med <= spacing <= 1.5 * med):
                    break
            spacings.append(spacing)
            train.append(runs[j])
        if best is None or len(train) > len(best[0]):
            best = (train, spacings)
    if best is None:
        return None
    train, spacings = best
    if not (EXPECTED_DASHES - DASH_TOLERANCE <= len(train)
            <= EXPECTED_DASHES + DASH_TOLERANCE):
        return None
    if len(spacings) < 2:
        return None
    pitch = float(np.median(spacings))
    if pitch <= 0 or float(np.std(spacings)) / pitch > PITCH_CV_MAX:
        return None
    lengths = np.array([n for _, n in train], dtype=float)
    if lengths.std() / lengths.mean() > 0.35:
        return None
    return train, pitch


def _candidate_bands(ink, row_ink):
    """Thin, wide, moderate rows, grouped into bands of adjacent rows."""
    height = ink.shape[0]
    candidates = []
    for y in range(4, height - 4):
        if row_ink[y] < MIN_ROW_INK:
            continue
        if row_ink[y - 4] > THIN_RATIO * row_ink[y]:
            continue
        if row_ink[y + 4] > THIN_RATIO * row_ink[y]:
            continue
        xs = np.where(ink[y])[0]
        if xs.max() - xs.min() < MIN_SPAN:
            continue
        candidates.append(y)
    bands = []
    for y in candidates:
        if bands and y - bands[-1][-1] <= 2:
            bands[-1].append(y)
        else:
            bands.append([y])
    return bands


def find_dashed_rectangle(image):
    lum = _to_luminance(image)
    ink = lum > INK_THRESHOLD
    row_ink = ink.sum(axis=1)
    bands = _candidate_bands(ink, row_ink)

    # Analyze each band once: its strongest row's dash train, if any.
    analyzed = []
    for band in bands:
        row = max(band, key=lambda y: row_ink[y])
        found = _dash_train(ink[row])
        analyzed.append((band, found))

    for ti, (top_band, top_found) in enumerate(analyzed):
        if top_found is None:
            continue
        runs, pitch = top_found
        centers = [s + n / 2.0 for s, n in runs]
        left = int(round(centers[0] - pitch / 2.0))
        right = int(round(centers[-1] + pitch / 2.0))
        w = right - left
        if w <= 0:
            continue
        t = top_band[0]
        predicted_h = (EXPECTED_DASHES - 1) * LINE_PITCH_RATIO * pitch \
            + pitch * LINE_PITCH_RATIO
        # Bottom candidates: dash bands below, nearest the prediction first.
        bottoms = []
        for bottom_band, bottom_found in analyzed[ti + 1:]:
            if bottom_found is None:
                continue
            b_runs, b_pitch = bottom_found
            if abs(len(b_runs) - len(runs)) > 1:
                continue
            if abs(b_pitch - pitch) > 0.1 * pitch:
                continue
            b_centers = [s + n / 2.0 for s, n in b_runs]
            if abs(b_centers[0] - centers[0]) > pitch / 2.0:
                continue
            b = bottom_band[-1]
            bottoms.append((abs((b - t) - predicted_h), b))
        bottoms.sort()
        for _, b in bottoms:
            h = b - t
            if not (RATIO_RANGE[0] <= h / w <= RATIO_RANGE[1]):
                continue
            if _sides_testify(ink, t, b, left, right, h):
                return (t, b, w, h)
    return None


def _sides_testify(ink, t, b, left, right, h):
    """Side dots present down both edges, air just outside them.

    There is deliberately no test for the dots stopping below the
    bottom edge: in the chat the tile is followed by ordinary prose
    whose left margin aligns with the tile's, and that prose is not
    the rectangle's business. The bottom edge stands on its own dash
    train and the height ratio.
    """
    span = slice(t, b + 1)
    for col, outside in ((left, left - 3), (right - 1, right + 2)):
        col_ink = ink[span, max(col, 0):col + 2].any(axis=1)
        if not (0.15 <= col_ink.mean() <= 0.65):
            return False
        if 0 <= outside < ink.shape[1]:
            if ink[span, outside].mean() > 0.05:
                return False
    return True


if __name__ == "__main__":
    import sys
    print(find_dashed_rectangle(sys.argv[1]))
