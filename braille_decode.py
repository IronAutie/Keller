"""Turn a cropped braille tile's dots into a datastream.

The input is the tile's interior as cropped by rectfind_braille's
crop_inside_rectangle: thirty-two lines of thirty-two braille
cells, nothing else. The output is the byte stream the tile
carries.

Each cell's value is its braille pattern read as a number: dot 1
is bit 0, dot 2 is bit 1, and so on through dot 8 as bit 7, the
same numbering as the Unicode braille patterns, so a cell's value
is its codepoint minus U+2800. In the datastream format the cell
values are base64 digits under the direct mapping: a value is the
index of its character in the base64 alphabet (A is 0, / is 63),
dots 1 to 6 only, one cell per character, four characters to
three bytes. A full interior of 1,024 cells carries 1,024
characters, which is 768 bytes.

Method, in the order applied:
  1. Luminance, then a hard ink threshold, as in the finders.
  2. Projections. The column projection's bands are the dot
     columns and the row projection's bands are the dot rows:
     contiguous runs over a fraction of the projection's peak,
     each band's center its ink-weighted centroid. A dot row or
     column that no cell in the line uses leaves no band, which
     is itself the reading for that row or column.
  3. Lattice fit. The bands lie on a grouped lattice: the dot
     positions repeat cell by cell at fixed offsets within the
     cell, but they are not evenly spaced (measured 2026-12-10
     on the BRRL tile's crop: dot rows 4.4 to 4.6 apart within a
     line and 13.0 across the empty fourth row to the next line;
     dot columns alternating 4.5 to 4.8 within a cell and 7.0 to
     7.1 between cells), and a fitted pitch can drift a few
     pixels from the crop's nominal measure across its height,
     so positions predicted from the crop's edges walk off the
     dots. The bands are therefore taken in order: the formats
     this reads populate the same dot positions in every line
     (dots 1 to 6 under the direct mapping, so dot rows 1 to 3
     and never row 4; all four rows for eight-dot data), so the
     band count divides by the line count and the bands assign
     in sequence. The cell pitch and the per-dot offsets are then
     fitted from those assignments, and the fit must be
     consistent: every band within a quarter dot pitch of its
     fitted place, each dot position's offset steady across all
     32 lines, and the fitted pitch near the crop's own measure.
     A band count that does not divide, or an inconsistent fit,
     means the picture is not a crop this decoder can read, and
     the answer is None rather than a wrong stream.
  4. Sampling. Each dot is read at the crossing of its row and
     column band centers, the brightest pixel in a small window
     around the crossing deciding. Reading at the measured band
     centers, rather than at positions predicted from the crop's
     edges, is what carries the read: a crop's true pitch can
     drift a few pixels from the nominal one across its height
     (measured 2026-12-10 on the BRRL tile's crop, about 3 pixels
     by the bottom lines), and predicted positions walk off the
     dots, where measured centers do not.

Usage:
    from braille_decode import read_datastream, decode_cells
    data = read_datastream(image)   # bytes, or None
    cells = decode_cells(image)     # 1,024 cell values, or None
    python braille_decode.py crop.png          # prints the length
    python braille_decode.py crop.png out.bin  # also saves the stream

The image argument is a PIL Image, a NumPy array, an mss
screenshot, or a path, as in rectfind_braille. First built
2026-12-10 for the BRRL tile, whose 768 bytes (a CRC32, the magic
BRRL, and 760 random bytes, base64 under the direct mapping) read
back exact from its crop: no wrong cells in 1,024, the checksum
closing on the decoded stream.

Andrew Fine / Puff Creek. The decoder is Muse's implementation
work; the tile format it reads is Andrew's design.
"""

import base64

import numpy as np
from PIL import Image

INK_THRESHOLD = 100     # luminance above this counts as ink, as in
                        # rectfind_braille: the dots render bright
                        # and their antialiasing halo sits under it
BAND_FRACTION = 0.25    # a projection band is a run over this
                        # fraction of the projection's peak
CELLS = 32              # cells across and lines down in the crop
DOT_ROWS = 4            # dot rows per line
DOT_COLS = 2            # dot columns per cell
ALPHABET = ("ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "abcdefghijklmnopqrstuvwxyz"
            "0123456789+/")
BITS = {(0, 0): 0x01, (1, 0): 0x02, (2, 0): 0x04, (3, 0): 0x40,
        (0, 1): 0x08, (1, 1): 0x10, (2, 1): 0x20, (3, 1): 0x80}


def _to_luminance(image):
    """Reduce an image argument to a 2-D luminance array, accepting
    the same kinds as rectfind_braille: a NumPy array, a PIL Image,
    an mss screenshot, or a path."""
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


def _band_centers(projection):
    """The ink-weighted centers of the projection's bands."""
    threshold = max(3.0, float(projection.max()) * BAND_FRACTION)
    centers = []
    i = 0
    while i < len(projection):
        if projection[i] > threshold:
            j = i
            while j < len(projection) and projection[j] > threshold:
                j += 1
            weights = projection[i:j].astype(float)
            centers.append(float((np.arange(i, j) * weights).sum()
                                 / weights.sum()))
            i = j
        else:
            i += 1
    return centers


def _fit_lattice(centers, extent, per_cell, cells=CELLS):
    """Assign the bands along one axis to the dot lattice, in
    order, and fit the lattice to them.

    per_cell is the dot positions per cell on this axis (4 down,
    2 across). The populated positions are the first ones (dots 1
    upward; the unused dots are the high ones), the same in every
    line, so the band count must divide by the line count.
    Returns a dict from grid index (cell * per_cell + dot
    position) to measured band center, or None when the bands do
    not fit.
    """
    if len(centers) < cells or len(centers) % cells:
        return None
    populated = len(centers) // cells
    if populated < 1 or populated > per_cell:
        return None
    centers = np.array(centers, dtype=float)
    nominal = extent / cells
    cell_of = np.repeat(np.arange(cells), populated)
    dot_of = np.tile(np.arange(populated), cells)
    offsets = np.array([(k + 0.5) / per_cell * nominal
                        for k in range(per_cell)])
    pitch = nominal
    for _ in range(2):
        slope, _ = np.polyfit(cell_of, centers - offsets[dot_of], 1)
        if slope <= 0 or abs(slope - nominal) > 0.15 * nominal:
            return None
        pitch = float(slope)
        for k in range(populated):
            offsets[k] = float(np.mean(
                centers[dot_of == k] - pitch * cell_of[dot_of == k]))
    fitted = pitch * cell_of + offsets[dot_of]
    if np.abs(centers - fitted).max() > pitch / per_cell / 4.0:
        return None
    for k in range(populated):
        spread = (centers[dot_of == k]
                  - pitch * cell_of[dot_of == k]).std()
        if spread > 1.0:
            return None
    return {int(cell * per_cell + dot): float(center)
            for cell, dot, center in zip(cell_of, dot_of, centers)}


def decode_cells(image):
    """The crop's 1,024 cell values, in reading order, or None when
    the picture's bands do not fit a braille tile's lattice."""
    lum = _to_luminance(image)
    ink = (lum > INK_THRESHOLD).astype(float)
    rows = _fit_lattice(_band_centers(ink.sum(axis=1)),
                        lum.shape[0], DOT_ROWS)
    cols = _fit_lattice(_band_centers(ink.sum(axis=0)),
                        lum.shape[1], DOT_COLS)
    if rows is None or cols is None:
        return None
    values = []
    for line in range(CELLS):
        for cell in range(CELLS):
            value = 0
            for (dr, dc), bit in BITS.items():
                y = rows.get(line * DOT_ROWS + dr)
                x = cols.get(cell * DOT_COLS + dc)
                if y is None or x is None:
                    continue
                window = lum[max(0, int(y) - 2):int(y) + 3,
                             max(0, int(x) - 2):int(x) + 3]
                if window.size and window.max() > INK_THRESHOLD:
                    value |= bit
            values.append(value)
    return values


def cells_to_stream(cells):
    """The byte stream carried by cell values under the direct
    mapping, or None when a value is not a base64 digit."""
    if any(v > 63 for v in cells):
        return None
    text = "".join(ALPHABET[v] for v in cells)
    return base64.b64decode(text)


def read_datastream(image):
    """The byte stream a cropped braille tile carries, or None."""
    cells = decode_cells(image)
    if cells is None:
        return None
    return cells_to_stream(cells)


if __name__ == "__main__":
    import sys
    data = read_datastream(sys.argv[1])
    print(None if data is None else "%d bytes" % len(data))
    if len(sys.argv) > 2 and data is not None:
        with open(sys.argv[2], "wb") as f:
            f.write(data)
        print("saved", sys.argv[2])
