# Keller

Optical Binary Recognition via text stream.

A Keller is a 16-bit valued optical interchange glyph: a Unicode
codepoint whose glyph is a 4 by 4 field of cells, each cell either a
hollow ring (0) or a filled kernel (1), carrying the sixteen bits of
its own value, with a five-pel cross reticule at its center for
registration. Where OCR recovers letters for humans, a Keller recovers
bits for machines. Where a QR code must travel as an image, a Keller
travels as text through any text channel and becomes optical only at
the moment of display.

Design: Andrew Jonathan Fine. Implementation assistance: Muse.

## Parts

- **Keller Serif** (`keller-font/`): the font. One OpenType Collection
  with three faces under one family name: the donor (Noto Serif,
  alphabet untouched, OFL license strings preserved in the file), and
  two Keller faces of 32,768 glyphs each, carrying all 65,536 patterns
  across Plane 15 (U+F0000 and up) and Plane 16 (U+100000 and up).
  Built by `build_keller_serif.py`, checked glyph by glyph against
  the design bitmap by `verify_keller.py`: all test symbols exact.
- **The Keller Tile** (`keller-font/keller-tile.txt`, and the numbered
  specimens `tile-001.txt` to `tile-010.txt`): one framed tile of
  2,070 bytes. A ring of all-ones glyphs (the bottom right corner is
  the all-zero orientation key) carries a header row holding the full
  22-byte Aldones descriptor (magic, checksum, sequence, Kiai, Kata,
  slice, constant) and a 2,048-byte payload. Tile-010 adds the outer
  dotted rectangle, one dot per glyph seat, two pixels wide, which is
  the reader's crop signal. The Keller Tile is the out-of-wifi loading
  path for the Aldones machine, and the Aldones tile adheres to this
  format: same size on the screen and in the machine.
- **The reader** (this directory): `grabber.py` captures a frame from
  the screen; `rectfind.py` finds the dotted rectangle in a capture
  and returns its coordinates as (t, l, r, b), or None when no
  complete rectangle is in the frame. `console/calibration-frame.png`
  is the calibration frame the grabber was first proved against.

## Status, 2026-12-09

- Font built and verified; first light the same day (glyphs returned
  through this project's chat channel and read back).
- Reference mark redesigned to the cross reticule and rebuilt;
  confirmed clearer at the bench.
- Tile-010 typed into the chat and verified complete from a capture:
  36 dashes on the top and bottom edges, no surplus, whole tile in
  one frame at 90 percent zoom.
- `rectfind.py` verified on that capture: it returns
  (161, 561, 1076, 884), matching hand measurement, and returns None
  on captures with no rectangle and on captures where the rectangle
  is cut off.

## Provenance

Copied from the Puff Creek tree on 2026-12-09 at Andrew's direction,
to give Project Keller a home of its own. Puff Creek is unchanged and
remains the home of the wider bench toolset. Nothing here is
published; the repo is local until Andrew says otherwise.

## Paper

Working title: "The Keller - Optical Binary Recognition Via Text
Stream". The approved abstract draft is at
`keller-font/keller-paper-abstract-draft.md`.
