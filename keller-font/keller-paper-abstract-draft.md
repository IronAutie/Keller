# The Keller - Optical Binary Recognition Via Text Stream

## Abstract (approved by Andrew as it stands, "for now," 2026-12-09)

A Keller is a 16-bit valued optical interchange glyph: a single Unicode
character, drawn from a supplementary private use plane, whose rendered
form is a 4 by 4 field of binary cells, a hollow ring for 0 and a filled
kernel for 1, around a five-point registration reticule. Optical
character recognition recovers letters for human readers; optical
binary recognition recovers bits for machines. Like a QR code, a Keller
is read from its rendered image, but it carries no fixed geometry
limit, because it does not travel as an image. It travels as text,
through any channel that carries characters, and becomes optical only
at the moment of display, where a camera or framebuffer reader recovers
its sixteen bits. Screen-to-camera transmission is thereby folded into
the ordinary text stream: the payload is text-native, and the picture
is only its arrival form.
