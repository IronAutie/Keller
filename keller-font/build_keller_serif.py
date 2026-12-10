#!/usr/bin/env python3
"""Build KellerSerif.ttc: Noto Serif donor face + two Keller symbol faces.

Specification (Andrew's rulings, 2026-12-09):
- A Keller is a 16 bit valued optical interchange glyph: a 4x4 field of
  cells on a 25x25 design grid; cell = 5x5 px, gutter 1 px, pitch 6 px,
  1 px margin. Bit order: English reading order, top-left cell = MSB.
- Cell alphabet: 0 = hollow ring (5x5 perimeter), 1 = filled 3x3 kernel
  centered in the cell. Every cell is always drawn.
- Every glyph carries the reference mark: a 9x9 plus (1 px arms) centered,
  with a 5 px bar on each terminus, drawn in the gutter cross.
- Symbols 0..32767 -> Plane 15 (U+F0000 + n); symbols 32768..65535 ->
  Plane 16 (U+100000 + (n - 32768)). The plane carries bit 15.
- Packaging: one .ttc, family "Keller Serif": donor face (alphabet,
  glyphs untouched, renamed), then the two Keller faces.
- Keller glyphs are composites of three shared components (ring, kernel,
  cross) to keep the file small.
"""
import copy

from fontTools.ttLib import TTFont, TTCollection
from fontTools.ttLib.tables._g_l_y_f import Glyph, GlyphComponent
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.fontBuilder import FontBuilder

U = 40  # font units per design pixel; 25 px * 40 = 1000 upem
UPM = 1000


def rect_pen(pen, cx0, cy0, cx1, cy1, design=True, ccw=True):
    """Draw a rectangle. With design=True, coords are design pixels
    (origin top-left, y down); otherwise raw font units (y up)."""
    if design:
        x0, x1 = cx0 * U, cx1 * U
        y0, y1 = (25 - cy1) * U, (25 - cy0) * U
    else:
        x0, y0, x1, y1 = cx0, cy0, cx1, cy1
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if not ccw:
        pts = [pts[0], pts[3], pts[2], pts[1]]
    pen.moveTo(pts[0])
    for p in pts[1:]:
        pen.lineTo(p)
    pen.closePath()


def ring_glyph():
    """Hollow 5x5 square in a cell-local 200x200 frame (font units)."""
    pen = TTGlyphPen(None)
    rect_pen(pen, 0, 0, 200, 200, design=False, ccw=True)      # outer
    rect_pen(pen, 40, 40, 160, 160, design=False, ccw=False)   # hole
    return pen.glyph()


def kernel_glyph():
    """Filled 3x3 square centered in the cell-local 200x200 frame."""
    pen = TTGlyphPen(None)
    rect_pen(pen, 40, 40, 160, 160, design=False, ccw=True)
    return pen.glyph()


def cross_glyph():
    """The cross reticule: five single pels on gutter ground at the
    ends of the gutter cross and its center: (12,1), (12,23), (1,12),
    (23,12), (12,12) in design coordinates. (Ruled 2026-12-09 ~15:31,
    replacing the capped 9x9 plus of the first build.)"""
    pen = TTGlyphPen(None)
    for (x, y) in [(12, 1), (12, 23), (1, 12), (23, 12), (12, 12)]:
        rect_pen(pen, x, y, x + 1, y + 1, design=True, ccw=True)
    return pen.glyph()


def keller_glyph(symbol):
    """Composite glyph for one 16-bit symbol value."""
    comps = []
    for i in range(16):
        bit = (symbol >> (15 - i)) & 1
        r, c = divmod(i, 4)
        comp = GlyphComponent()
        comp.glyphName = 'k_kernel' if bit else 'k_ring'
        comp.x = (1 + 6 * c) * U
        comp.y = (19 - 6 * r) * U
        comp.flags = 0x0001 | 0x0002 | 0x0004  # words, xy values, round
        comps.append(comp)
    cross = GlyphComponent()
    cross.glyphName = 'k_cross'
    cross.x = 0
    cross.y = 0
    cross.flags = 0x0001 | 0x0002 | 0x0004
    comps.append(cross)
    comps[0].flags |= 0x0400  # OVERLAP_COMPOUND
    g = Glyph()
    g.components = comps
    g.numberOfContours = -1
    return g


def build_keller_face(plane_base, first_symbol, style):
    names = ['.notdef', 'k_ring', 'k_kernel', 'k_cross']
    names += [f'k{n}' for n in range(32768)]
    glyphs = {'.notdef': Glyph(), 'k_ring': ring_glyph(),
              'k_kernel': kernel_glyph(), 'k_cross': cross_glyph()}
    cmap = {}
    for n in range(32768):
        glyphs[f'k{n}'] = keller_glyph(first_symbol + n)
        cmap[plane_base + n] = f'k{n}'
    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(names)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics({name: (UPM, 0) for name in names})
    fb.setupHorizontalHeader(ascent=1000, descent=0, lineGap=0)
    fb.setupNameTable({
        'familyName': 'Keller Serif',
        'styleName': style,
        'uniqueFontIdentifier': f'KellerSerif-{style};2026',
        'fullName': f'Keller Serif {style}',
        'psName': f'KellerSerif-{style}',
        'version': 'Version 1.000',
    })
    fb.setupOS2(sTypoAscender=1000, sTypoDescender=0, sCapHeight=1000,
                usWinAscent=1000, usWinDescent=0)
    fb.setupPost()
    fb.font['post'].formatType = 3.0
    return fb.font


def _rect_glyph(rects):
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    pen = TTGlyphPen(None)
    for (x0, y0, x1, y1) in rects:
        pen.moveTo((x0, y0))
        pen.lineTo((x1, y0))
        pen.lineTo((x1, y1))
        pen.lineTo((x0, y1))
        pen.closePath()
    return pen.glyph()


# Rectangle glyphs (Andrew, 2026-12-09): eight extra characters in the
# donor face, BMP Private Use Area, composing a rectangle around the
# entire tile. First built as a solid 1px stroke; the solid stroke
# starved at chat sizes and the right corners did not seal. Andrew's
# ruling, same day: a REGULAR DOTTED line, two design pixels wide.
# Each side glyph carries one dot: 12 design px long (480 units),
# 2 design px thick (80 units), centered in the glyph on its edge, so
# the rhythm is one dot per glyph with no phase break anywhere,
# corners included; a corner glyph carries the centered dot of each
# arm, and the rectangle's corner point is where the arms' centerlines
# cross.
#   U+E000 top side      U+E004 top-left corner
#   U+E001 bottom side   U+E005 top-right corner
#   U+E002 left side     U+E006 bottom-left corner
#   U+E003 right side    U+E007 bottom-right corner
LINE_GLYPHS = [
    (0xE000, 'kellerDotTop', [(260, 920, 740, 1000)]),
    (0xE001, 'kellerDotBottom', [(260, 0, 740, 80)]),
    (0xE002, 'kellerDotLeft', [(0, 280, 80, 760)]),
    (0xE003, 'kellerDotRight', [(920, 280, 1000, 760)]),
    (0xE004, 'kellerDotTL', [(260, 920, 740, 1000), (0, 280, 80, 760)]),
    (0xE005, 'kellerDotTR', [(260, 920, 740, 1000), (920, 280, 1000, 760)]),
    (0xE006, 'kellerDotBL', [(260, 0, 740, 80), (0, 280, 80, 760)]),
    (0xE007, 'kellerDotBR', [(260, 0, 740, 80), (920, 280, 1000, 760)]),
    # U+E008: a blank seat, advance 1000, no ink. The header row's seats
    # past the descriptor are unoccupied air, which cannot hold the
    # rectangle's right side; blanks pad that row inside the rectangle.
    (0xE008, 'kellerBlank', []),
]


def add_line_glyphs(f):
    order = f.getGlyphOrder()
    glyf = f['glyf']
    for cp, gname, rects in LINE_GLYPHS:
        order.append(gname)
        glyf[gname] = _rect_glyph(rects)
        f['hmtx'][gname] = (1000, min((r[0] for r in rects), default=0))
    f.setGlyphOrder(order)
    f['maxp'].numGlyphs = len(order)
    for table in f['cmap'].tables:
        if table.isUnicode():
            for cp, gname, _rects in LINE_GLYPHS:
                table.cmap[cp] = gname
    return f


def build_donor():
    f = TTFont('NotoSerif-Regular.ttf')
    name = f['name']
    for nid, val in [(1, 'Keller Serif'), (4, 'Keller Serif Regular'),
                     (6, 'KellerSerif-Regular'), (16, 'Keller Serif'),
                     (17, 'Regular')]:
        name.setName(val, nid, 3, 1, 0x409)
        name.setName(val, nid, 1, 0, 0)
    name.setName('KellerSerif-Regular;2026', 3, 3, 1, 0x409)
    return add_line_glyphs(f)


def main():
    donor = build_donor()
    face15 = build_keller_face(0xF0000, 0, 'K15')
    print('face15 glyphs:', face15['maxp'].numGlyphs)
    face16 = build_keller_face(0x100000, 32768, 'K16')
    print('face16 glyphs:', face16['maxp'].numGlyphs)
    ttc = TTCollection()
    ttc.fonts = [donor, face15, face16]
    ttc.save('KellerSerif.ttc')
    print('saved KellerSerif.ttc')


if __name__ == '__main__':
    main()
