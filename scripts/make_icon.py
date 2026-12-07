#!/usr/bin/env python3
"""Draws the Notkara icon (1024×1024 PNG) with the standard library only.

A terracotta rounded square (macOS icon grid, soft shadow) with a cream sound wave that turns
into lines of text: a recording becoming notes. Run it again after changing the design:

    python3 scripts/make_icon.py

It writes, in apps/notkara/assets/icon/: notkara.png (1024, for the macOS .icns and Linux),
notkara-256.png (the window icon) and notkara.ico (the Windows .exe icon).
"""

import math
import struct
import sys
import zlib
from pathlib import Path

S = 1024
# macOS Big Sur grid: 824 px body, 100 px inset, ~185 px corner radius.
BODY = (100, 100, 924, 924)
RADIUS = 185
TOP = (0xD2, 0x6E, 0x42)
BOTTOM = (0xA8, 0x46, 0x22)
INK = (0xFB, 0xF4, 0xEC)

# Sound wave: five bars centred at x, with these heights, around y = 400.
BARS = [(352, 120), (432, 250), (512, 360), (592, 230), (672, 130)]
BAR_W = 52
WAVE_Y = 400
# Text lines below: (x0, x1, y).
LINES = [(300, 724, 640), (300, 664, 712), (300, 560, 784)]
LINE_H = 30


def rounded_box(px, py, x0, y0, x1, y1, r):
    """Signed distance to a rounded rectangle (negative inside)."""
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 2 - r, (y1 - y0) / 2 - r
    dx, dy = abs(px - cx) - hx, abs(py - cy) - hy
    outside = math.hypot(max(dx, 0.0), max(dy, 0.0))
    inside = min(max(dx, dy), 0.0)
    return outside + inside - r


# Output pixels per design pixel; the anti-aliasing ramp is one output pixel wide.
SCALE = 1.0


def coverage(d):
    """Anti-aliased coverage from a signed distance (one-output-pixel ramp)."""
    return min(max(0.5 - d * SCALE, 0.0), 1.0)


def ink_distance(x, y):
    d = 1e9
    for cx, h in BARS:
        d = min(d, rounded_box(x, y, cx - BAR_W / 2, WAVE_Y - h / 2, cx + BAR_W / 2, WAVE_Y + h / 2, BAR_W / 2))
    for x0, x1, ly in LINES:
        d = min(d, rounded_box(x, y, x0, ly - LINE_H / 2, x1, ly + LINE_H / 2, LINE_H / 2))
    return d


def pixel(x, y):
    px, py = (x + 0.5) / SCALE, (y + 0.5) / SCALE
    body = rounded_box(px, py, *BODY, RADIUS)
    # Soft shadow: the body shape, 12 px lower, blurred over ~36 px.
    sd = rounded_box(px, py - 12, *BODY, RADIUS)
    shadow = 0.28 * min(max(1 - (sd + 6) / 36, 0.0), 1.0) ** 2
    a_body = coverage(body)
    if a_body <= 0:
        return (0, 0, 0, round(255 * shadow))
    t = (py - BODY[1]) / (BODY[3] - BODY[1])
    bg = [TOP[i] + (BOTTOM[i] - TOP[i]) * t for i in range(3)]
    a_ink = coverage(ink_distance(px, py))
    rgb = [bg[i] + (INK[i] - bg[i]) * a_ink for i in range(3)]
    # Composite the body over its shadow.
    alpha = a_body + shadow * (1 - a_body)
    rgb = [c * a_body / alpha for c in rgb] if alpha > 0 else rgb
    return (round(rgb[0]), round(rgb[1]), round(rgb[2]), round(255 * alpha))


def png_bytes(size, rows):
    raw = b"".join(b"\x00" + bytes(v for px in row for v in px) for row in rows)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    return png


def render(size):
    global SCALE
    SCALE = size / S
    return png_bytes(size, [[pixel(x, y) for x in range(size)] for y in range(size)])


def ico(png256):
    """A one-entry ICO wrapping a 256×256 PNG (Windows Vista and later)."""
    header = struct.pack("<HHH", 0, 1, 1)
    entry = struct.pack("<BBBBHHII", 0, 0, 0, 0, 1, 32, len(png256), 6 + 16)
    return header + entry + png256


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent.parent / "apps/notkara/assets/icon")
    out.mkdir(parents=True, exist_ok=True)
    (out / "notkara.png").write_bytes(render(1024))
    small = render(256)
    (out / "notkara-256.png").write_bytes(small)
    (out / "notkara.ico").write_bytes(ico(small))
    print(out)


if __name__ == "__main__":
    main()
