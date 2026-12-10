"""Verify KellerSerif.ttc vector data against the design bitmap.

Flattens each composite glyph through fontTools (components expanded),
then tests each design pixel's center with the nonzero winding rule.
Also confirms cmap coverage and the donor face's alphabet.
"""
from fontTools.ttLib import TTCollection

RETICULE = [(12,1),(12,23),(1,12),(23,12),(12,12)]

def design_bitmap(sym):
    px = [[0]*25 for _ in range(25)]
    for i in range(16):
        bit = (sym >> (15-i)) & 1
        r, c = divmod(i, 4)
        x0, y0 = 1+6*c, 1+6*r
        for dy in range(5):
            for dx in range(5):
                if bit:
                    if 1 <= dx <= 3 and 1 <= dy <= 3: px[y0+dy][x0+dx] = 1
                else:
                    if dx in (0,4) or dy in (0,4): px[y0+dy][x0+dx] = 1
    for (x,y) in RETICULE:
        px[y][x] = 1
    return px

def winding(px_, py_, contours):
    wn = 0
    for pts in contours:
        for i in range(len(pts)):
            x0, y0 = pts[i]
            x1, y1 = pts[(i+1) % len(pts)]
            if y0 <= py_:
                if y1 > py_ and (x1-x0)*(py_-y0) - (px_-x0)*(y1-y0) > 0:
                    wn += 1
            else:
                if y1 <= py_ and (x1-x0)*(py_-y0) - (px_-x0)*(y1-y0) < 0:
                    wn -= 1
    return wn != 0

def glyph_bitmap(glyf, name):
    g = glyf[name]
    coords, ends, _ = g.getCoordinates(glyf)
    contours, start = [], 0
    for e in ends:
        contours.append([tuple(p) for p in coords[start:e+1]])
        start = e + 1
    px = [[0]*25 for _ in range(25)]
    for dy in range(25):
        for dx in range(25):
            cx, cy = (dx + 0.5) * 40, (25 - dy - 0.5) * 40
            px[dy][dx] = 1 if winding(cx, cy, contours) else 0
    return px

if __name__ == '__main__':
    ttc = TTCollection('KellerSerif.ttc')
    donor, f15, f16 = ttc.fonts
    assert donor.getBestCmap()[0x41] is not None
    print('donor glyphs:', donor['maxp'].numGlyphs,
          '| Keller faces:', f15['maxp'].numGlyphs, f16['maxp'].numGlyphs)
    tests = [0x0000, 0xFFFF, 0xF99F, 0xA5C3, 0x8000, 0x0001, 0x5A5A, 0x1234,
             0x7FFF, 0xC3C3, 0x0FF0, 0xDEAD, 0x4000, 0xBEEF]
    ok = True
    for sym in tests:
        if sym < 32768:
            face, cp = f15, 0xF0000 + sym
        else:
            face, cp = f16, 0x100000 + (sym - 32768)
        name = face.getBestCmap()[cp]
        a, b = design_bitmap(sym), glyph_bitmap(face['glyf'], name)
        diff = sum(1 for y in range(25) for x in range(25) if a[y][x] != b[y][x])
        print(f'symbol 0x{sym:04X} (U+{cp:05X}): differing pixels = {diff}')
        ok = ok and diff == 0
    print('ALL EXACT' if ok else 'MISMATCH')
