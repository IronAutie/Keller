"""Find the dashed braille frame in a frame capture.

The braille tile is framed by a dashed rim one cell thick: the top and
bottom edges are rows of U+2824 (dots 3 and 6, a dash at the third dot
row), the left edge is U+2806 (dots 2 and 3) and the right edge U+2830
(dots 5 and 6). This routine locates that frame in a captured frame
and returns its coordinates as a tuple

    (t, l, r, b)

t = top edge (the rim cells' top edge)
l = left edge (the rim cells' left edge)
r = right edge (the rim cells' right edge)
b = bottom edge (the rim cells' bottom edge)

The edges are the rim cells' outer edges as rendered, good to a pixel
or so of antialiasing. Returns None when no frame passes the checks;
it never raises on a picture that simply has no tile in it.

Method, in the order applied:
  1. Luminance, then a hard ink threshold. The braille signal lives
     in where the light is, never in its color, so the capture is
     reduced to black and white before anything else happens.
  2. Row projection. The top rim's ink is a single dot row (the third
     dot row of the rim line; the rim's other dot rows are bare
     except at the two side columns), thin and wide, with near-empty
     rows a few pixels above and below it. Interior dot rows repeat
     every dot pitch and fail the thinness test; the rim rows pass.
  3. Dash trains. On a candidate row the ink must resolve into a
     train of about EXPECTED_RUNS short runs (two dots per rim cell)
     on a regular pitch. The train is built greedily, so foreign ink
     on the same scanline is left out of the train instead of
     poisoning it. The pitch is measured from the row itself, so the
     finder works at any zoom. The spacings alternate between the
     within-cell dot gap and the between-cell gap, and the two are
     not always near-equal (measured 2026-12-10 at a cell pitch of
     11.5: gaps of 4 to 5 against 7 to 8), so regularity is judged
     within each parity of the spacing sequence, never across it.
  4. Geometry. The run train spans the rim's dot columns: the first
     run's center is the first cell's left dot column, the last
     run's center is the last cell's right dot column, and the cell
     pitch follows from the span and the known cell count. The rim
     cells' top edge is two and a half dot pitches above the rim
     row's center (the rim ink sits at dot row three). The bottom
     edge must be a rim row of the same count and pitch, one line
     pitch times the line count below the top, and the height to
     width ratio must match the tile's.
  5. Side testimony. The predicted side dot columns must carry the
     rim's side dots (ink in a middle fraction of their height), and
     the columns just outside them must be near-empty air.
  6. One-rim fallback. When no pair of rims passes, the tile may
     still be found from a single good rim: a grab taken with the
     tile scrolled to the top of the chat window has its top rim
     faded by the page's scroll fade (measured 2026-12-10: the top
     rim's dots peak at luminance 100, the bottom rim's at 209, in
     the same grab). Rim rows are collected without the band test,
     which foreign ink on a shared scanline poisons, and each is
     tried as an anchor. The line pitch is measured from the
     interior lines on the anchor's inner side, the far rim's row
     is predicted from it, and that row is searched over a ladder
     of thresholds until its ink resolves into a dash train
     matching the anchor's. The geometry, ratio and side tests
     then run exactly as in the paired search.

Usage:
    from rectfind_braille import find_dashed_rectangle, \
        crop_inside_rectangle
    box = find_dashed_rectangle(image)   # a PIL Image, a NumPy array,
                                         # an mss screenshot, or a path
    tile = crop_inside_rectangle(image, box)   # the tile inside the frame
    python rectfind_braille.py grab.png            # prints the tuple
    python rectfind_braille.py grab.png tile.png   # also saves the crop

The tile this finder knows is the 32 by 32 braille tile inside its
one-cell dashed rim: thirty-four cells across and thirty-four lines
tall, frame included. First built 2026-12-10 for the sample tile
filled with the base64 lazy-brown-dog message, whose rim rows
measured 68 runs each, spanning the full width, at a line pitch of
21 pixels and a cell pitch of 10.24 in a 1920 by 1080 grab. The
one-rim fallback was added the same day, for the grab that caught
the tile under the chat window's scroll fade.

Andrew Fine / Puff Creek. The finder is Muse's implementation work;
the frame it finds is Andrew's design.
"""

import numpy as np
from PIL import Image

INK_THRESHOLD = 100     # luminance above this counts as ink; braille
                        # dots render bright, and their antialiasing
                        # halo sits under this line
MIN_ROW_INK = 120       # a rim row carries at least this many ink pixels
MIN_SPAN = 200          # ... spread across at least this many columns
THIN_RATIO = 0.4        # rows 4 px away must hold at most this fraction;
                        # the rim row's own halo reaches about 0.37 of it,
                        # a true neighbouring dot row reaches about 1.0
EXPECTED_RUNS = 68      # dot runs across the top (and bottom) rim
RUN_TOLERANCE = 6       # accepted run count is expected plus/minus this
TILE_CELLS = 34         # cells across (and lines down), frame included
PITCH_CV_MAX = 0.2      # run pitch regularity (std / mean of spacings)
RATIO_RANGE = (1.8, 2.3)  # tile height / width must land in here
FALLBACK_THRESHOLDS = range(35, 111, 5)
                        # the one-rim fallback's threshold ladder,
                        # scanned nearest the standard threshold
                        # first; a faded rim row resolves only in
                        # narrow windows (measured: 40 to 55 for a
                        # rim peaking at 100, 65 to 105 for one
                        # peaking at 209), so the ladder walks the
                        # whole plausible range in steps of 5
LINE_PITCH_LAGS = (12, 40)
                        # autocorrelation lags for the line pitch:
                        # the dot period (about 5) sits under 12, and
                        # 40 covers line pitches to about twice the
                        # measured 21


def _to_luminance(image):
    """Reduce an image argument to a 2-D luminance array.

    Accepts a NumPy array (H x W, or H x W x 3 or 4 in any channel
    order; the mean of the first three channels is the same sum
    however they are ordered), a PIL Image, an mss screenshot (which
    carries its pixels in .rgb with its .size), or a path to an
    image file.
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
    """The longest regular train of runs in a row, or None.

    Returns (runs, pitch) for the best train whose length is within
    RUN_TOLERANCE of EXPECTED_RUNS. Greedy extension from every
    possible starting run: a spacing joins the train while it stays
    within 0.6 to 1.5 times the running median of its own parity,
    so one foreign run cannot break or stretch the train. The first
    two spacings join unjudged: they establish the two parities,
    and the gap kinds can differ by more than the corridor (4
    against 8, measured on a rim row of the 2026-12-10 evening
    grab), so judging the second spacing against the first would
    kill the train at birth. The rim's
    spacings alternate between the within-cell dot gap and the
    between-cell gap; the two gaps take turns, so each is regular
    only among its own kind, and the regularity tests below are
    per-parity as well. The pitch returned is the mean spacing,
    the representative dot pitch across both gaps.
    """
    runs = _runs(mask)
    best = None
    for i in range(len(runs)):
        train = [runs[i]]
        spacings = []
        for j in range(i + 1, len(runs)):
            spacing = runs[j][0] - train[-1][0]
            if len(spacings) >= 2:
                history = spacings[len(spacings) % 2::2]
                med = float(np.median(history))
                if not (0.6 * med <= spacing <= 1.5 * med):
                    break
            spacings.append(spacing)
            train.append(runs[j])
        if best is None or len(train) > len(best[0]):
            best = (train, spacings)
    if best is None:
        return None
    train, spacings = best
    if not (EXPECTED_RUNS - RUN_TOLERANCE <= len(train)
            <= EXPECTED_RUNS + RUN_TOLERANCE):
        return None
    if len(spacings) < 2:
        return None
    pitch = float(np.mean(spacings))
    if pitch <= 0:
        return None
    for part in (spacings[0::2], spacings[1::2]):
        if len(part) >= 2:
            mean = float(np.mean(part))
            if mean <= 0 or float(np.std(part)) / mean > PITCH_CV_MAX:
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
    box = _find_paired_rims(ink, row_ink)
    if box is not None:
        return box
    return _find_one_rim(lum)


def _find_paired_rims(ink, row_ink):
    bands = _candidate_bands(ink, row_ink)

    # Analyze each band once: the best run train among the rows in
    # or beside the band, if any. The strongest row is tried first;
    # a rim row sliced near a dot's edge can split its runs and
    # fail, where the row beside it reads clean, and a row can also
    # resolve only part of the rim (65 of 68 runs, measured on the
    # 2026-12-10 evening grab, where the fuller row beside it read
    # all 68), so the longest train wins, not the first.
    analyzed = []
    for band in bands:
        rows = sorted(range(max(0, band[0] - 1),
                            min(ink.shape[0], band[-1] + 2)),
                      key=lambda y: -row_ink[y])
        found = None
        for row in rows:
            train = _dash_train(ink[row])
            if train is not None and (found is None
                                      or len(train[0]) > len(found[0])):
                found = train
        analyzed.append((band, found))

    for ti, (top_band, top_found) in enumerate(analyzed):
        if top_found is None:
            continue
        runs, pitch = top_found
        centers = [s + n / 2.0 for s, n in runs]
        # The train spans dot columns: first run center is cell 0's
        # left dot column, last run center is the last cell's right
        # dot column, one dot pitch in from that cell's right edge.
        cell_pitch = (centers[-1] - centers[0] + pitch) / TILE_CELLS
        left = int(round(centers[0] - pitch / 2.0))
        right = int(round(left + TILE_CELLS * cell_pitch))
        w = right - left
        if w <= 0:
            continue
        # The rim ink sits at dot row three of the rim line: the
        # cells' top edge is two and a half dot pitches above the
        # band's center. The dot pitch in y is measured from the
        # band's own thickness: a dot is about one pitch tall is too
        # coarse, so use the x pitch, which the same font renders
        # near-equal at these sizes, and let the bottom pairing and
        # the ratio test settle the rest.
        band_center = (top_band[0] + top_band[-1]) / 2.0
        t = int(round(band_center - 2.5 * pitch))
        # Bottom candidates: rim bands below, same count and pitch.
        bottoms = []
        for bottom_band, bottom_found in analyzed[ti + 1:]:
            if bottom_found is None:
                continue
            b_runs, b_pitch = bottom_found
            if abs(len(b_runs) - len(runs)) > 2:
                continue
            if abs(b_pitch - pitch) > 0.1 * pitch:
                continue
            b_centers = [s + n / 2.0 for s, n in b_runs]
            if abs(b_centers[0] - centers[0]) > pitch / 2.0:
                continue
            b_center = (bottom_band[0] + bottom_band[-1]) / 2.0
            line_pitch = (b_center - band_center) / (TILE_CELLS - 1)
            b = int(round(t + TILE_CELLS * line_pitch))
            bottoms.append((b, line_pitch))
        for b, line_pitch in bottoms:
            h = b - t
            if not (RATIO_RANGE[0] <= h / w <= RATIO_RANGE[1]):
                continue
            if _sides_testify(ink, t, b, left, right, pitch):
                return (t, left, right, b)
    return None


def _row_center(ink, y, x0, x1):
    """The ink-weighted center of a rim dot row, over the rows
    beside y, within the rim's span: the row itself can sit on a
    dot's edge, so the band's weight decides."""
    ys = list(range(max(0, y - 2), min(ink.shape[0], y + 3)))
    weights = np.array([ink[yy, x0:x1].sum() for yy in ys],
                       dtype=float)
    if weights.sum() == 0:
        return float(y)
    return float((np.array(ys) * weights).sum() / weights.sum())


def _line_pitch(ink, y, x0, x1, direction):
    """The interior line pitch beside an anchor rim row, from the
    autocorrelation of the row-ink profile over the rim's span.
    The profile starts a few rows inside the anchor and runs
    toward the tile's middle, whichever way that is."""
    if direction > 0:
        profile = ink[y + 3:y + 803, x0:x1].sum(axis=1)
    else:
        profile = ink[max(0, y - 802):y - 2, x0:x1].sum(axis=1)[::-1]
    profile = profile.astype(float)
    if len(profile) < 2 * LINE_PITCH_LAGS[1]:
        return None
    profile = profile - profile.mean()
    best = None
    for lag in range(LINE_PITCH_LAGS[0], LINE_PITCH_LAGS[1] + 1):
        score = float((profile[:-lag] * profile[lag:]).sum())
        if best is None or score > best[1]:
            best = (lag, score)
    return best[0]


def _train_near(lum, y, first_center, pitch):
    """The best dash train on the rows near a predicted rim row, at
    whatever ladder threshold makes a row resolve. A train counts
    only when its first run's center lands within half a dot pitch
    of the anchor's, as in the paired search; among those, the
    longest wins, since a row sliced near a dot's edge can resolve
    only part of the rim. Returns (row, train, threshold) or None.
    """
    thresholds = sorted(FALLBACK_THRESHOLDS,
                        key=lambda v: abs(v - INK_THRESHOLD))
    best = None
    for row in range(y - 3, y + 4):
        if row < 0 or row >= lum.shape[0]:
            continue
        for threshold in thresholds:
            found = _dash_train(lum[row] > threshold)
            if found is None:
                continue
            runs, _ = found
            center = runs[0][0] + runs[0][1] / 2.0
            if abs(center - first_center) > pitch / 2.0:
                continue
            if best is None or len(runs) > len(best[1][0]):
                best = (row, found, threshold)
    return best


def _find_one_rim(lum):
    """The one-rim fallback: find the frame from a single rim row
    whose dash train resolves at the standard threshold, when the
    paired search found nothing (the far rim may be faded past
    that threshold, as in the scroll-fade grab)."""
    ink = lum > INK_THRESHOLD
    row_ink = ink.sum(axis=1)
    anchors = []
    for y in range(3, ink.shape[0] - 3):
        if row_ink[y] < MIN_ROW_INK:
            continue
        if row_ink[y] < row_ink[y - 3:y + 4].max():
            continue
        xs = np.where(ink[y])[0]
        if xs.max() - xs.min() < MIN_SPAN:
            continue
        found = _dash_train(ink[y])
        if found is None:
            continue
        # The row beside the anchor can carry the fuller train, as
        # in the paired search: keep the longest of the three.
        anchor_y = y
        for beside in (y - 1, y + 1):
            if 0 <= beside < ink.shape[0]:
                train = _dash_train(ink[beside])
                if train is not None and len(train[0]) > len(found[0]):
                    found, anchor_y = train, beside
        anchors.append((int(row_ink[y]), anchor_y, found))
    anchors.sort(key=lambda anchor: -anchor[0])
    for _, ay, (runs, pitch) in anchors:
        centers = [s + n / 2.0 for s, n in runs]
        cell_pitch = (centers[-1] - centers[0] + pitch) / TILE_CELLS
        left = int(round(centers[0] - pitch / 2.0))
        right = int(round(left + TILE_CELLS * cell_pitch))
        if right - left <= 0:
            continue
        x0, x1 = int(centers[0]), int(centers[-1]) + 1
        anchor_center = _row_center(ink, ay, x0, x1)
        for direction in (1, -1):
            line_pitch = _line_pitch(ink, ay, x0, x1, direction)
            if line_pitch is None:
                continue
            predicted = anchor_center \
                + direction * (TILE_CELLS - 1) * line_pitch
            got = _train_near(lum, int(round(predicted)),
                              centers[0], pitch)
            if got is None:
                continue
            other_y, (o_runs, o_pitch), threshold = got
            if abs(len(o_runs) - len(runs)) > 2:
                continue
            if abs(o_pitch - pitch) > 0.1 * pitch:
                continue
            other_center = _row_center(lum > threshold, other_y,
                                       x0, x1)
            if direction > 0:
                top_center, bottom_center = anchor_center, other_center
            else:
                top_center, bottom_center = other_center, anchor_center
            line_pitch = (bottom_center - top_center) / (TILE_CELLS - 1)
            t = int(round(top_center - 2.5 * pitch))
            b = int(round(t + TILE_CELLS * line_pitch))
            if not (RATIO_RANGE[0] <= (b - t) / (right - left)
                    <= RATIO_RANGE[1]):
                continue
            if _sides_testify(ink, t, b, left, right, pitch):
                return (t, left, right, b)
    return None


def _sides_testify(ink, t, b, left, right, dot_pitch):
    """Side dots present down both edges, air just outside them.

    The left rim carries dots 2 and 3 of every line in its left dot
    column, the right rim dots 5 and 6 in its right dot column, so
    each side column carries ink in a middle fraction of the tile's
    height. Each side is sampled across a window straddling its dot
    column, and the air column stands four pixels clear outside the
    tile's edge.
    """
    span = slice(t, b + 1)
    for center, outside in ((left + dot_pitch / 2.0, left - 4),
                            (right - dot_pitch / 2.0, right + 4)):
        cols = [c for c in range(int(center) - 2, int(center) + 3)
                if 0 <= c < ink.shape[1]]
        if not cols:
            return False
        col_ink = ink[span][:, cols].any(axis=1)
        if not (0.15 <= col_ink.mean() <= 0.65):
            return False
        if 0 <= outside < ink.shape[1]:
            if ink[span, outside].mean() > 0.05:
                return False
    return True


def _to_array(image):
    """The image argument as a NumPy array of its original pixels,
    plus the kind to hand back: 'array', or 'pil' for everything else.
    """
    if isinstance(image, np.ndarray):
        return image, "array"
    if isinstance(image, Image.Image):
        return np.asarray(image), "pil"
    if hasattr(image, "rgb") and hasattr(image, "size"):
        w, h = image.size
        arr = np.frombuffer(image.rgb, dtype=np.uint8).reshape(h, w, 3)
        return arr, "pil"
    return np.asarray(Image.open(image)), "pil"


def crop_inside_rectangle(image, box=None):
    """Crop to the tile inside the dashed braille frame.

    The crop is the braille tile without its rim: lines 1 to 32 of
    the 34 (the rim lines are 0 and 33), cells 1 to 32 of the 34
    (the rim cells are 0 and 33). What remains is the 32 by 32
    interior, in its original pixels.

    box is the (t, l, r, b) tuple from find_dashed_rectangle; omit
    it and the frame is found first. The cell pitch is the box's
    width over its 34 cells and the line pitch its height over its
    34 lines. Returns the cropped image in the same kind as the
    input (a NumPy array for an array, a PIL Image otherwise), or
    None when the frame cannot be verified.
    """
    if box is None:
        box = find_dashed_rectangle(image)
        if box is None:
            return None
    t, l, r, b = box
    cell_pitch = (r - l) / float(TILE_CELLS)
    line_pitch = (b - t) / float(TILE_CELLS)
    y0 = int(round(t + line_pitch))
    y1 = int(round(t + (TILE_CELLS - 1) * line_pitch))
    x0 = int(round(l + cell_pitch))
    x1 = int(round(l + (TILE_CELLS - 1) * cell_pitch))
    arr, kind = _to_array(image)
    crop = arr[y0:y1, x0:x1]
    if kind == "array":
        return crop
    return Image.fromarray(crop)


if __name__ == "__main__":
    import sys
    image = Image.open(sys.argv[1])
    box = find_dashed_rectangle(image)
    print(box)
    if len(sys.argv) > 2 and box is not None:
        tile = crop_inside_rectangle(image, box)
        if tile is not None:
            tile.save(sys.argv[2])
            print("saved", sys.argv[2], tile.size)
