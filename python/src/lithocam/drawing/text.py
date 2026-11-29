# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Single-stroke text in a Hershey font (data and notice in drawing/data, see HERSHEY_NOTICE.txt).

The .jhf format (James Hurt): one glyph per record: a 5-character number, a 3-character vertex count (the left and
right bearing pair counts as one), then the left and right bearings and the vertices as character pairs, each
coordinate the character code minus ord('R'); the pair " R" lifts the pen. y runs down. The ASCII fonts hold the 96
glyphs of codes 32 to 127 in order. Long records may continue on the next lines; the parser reads by the count.

text_strokes lays out a string: the cap height (of 'H') scaled to `height` mm, advance from the bearings, extra
letter spacing `tracking` (a fraction of the height), lines split at newlines with `line_spacing` x height.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
FONTS = {"futural": "futural.jhf", "rowmans": "rowmans.jhf"}
_R = ord("R")


def parse_jhf(text: str) -> List[Tuple[int, int, List[np.ndarray]]]:
    """Glyphs as (left, right, strokes); strokes are (n, 2) arrays in font units, y down."""
    lines = [ln.rstrip("\r\n") for ln in text.splitlines()]
    out = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        i += 1
        if not ln.strip():
            continue
        try:
            count = int(ln[5:8])
        except ValueError:
            raise ValueError("jhf: bad record header '{}'".format(ln[:8])) from None
        data = ln[8:]
        while len(data) < 2 * count and i < len(lines):     # continuation lines
            data += lines[i]
            i += 1
        if len(data) < 2 * count:
            raise ValueError("jhf: record shorter than its count")
        left, right = ord(data[0]) - _R, ord(data[1]) - _R
        strokes, cur = [], []
        for k in range(1, count):
            a, b = data[2 * k], data[2 * k + 1]
            if a == " " and b == "R":
                if len(cur) > 1:
                    strokes.append(np.asarray(cur, float))
                cur = []
            else:
                cur.append((ord(a) - _R, ord(b) - _R))
        if len(cur) > 1:
            strokes.append(np.asarray(cur, float))
        elif len(cur) == 1:                                   # a single point (a dot): a tiny stroke
            strokes.append(np.asarray([cur[0], cur[0]], float))
        out.append((left, right, strokes))
    return out


@lru_cache(maxsize=4)
def load_font(name: str = "futural") -> Dict[str, Tuple[int, int, List[np.ndarray]]]:
    """Glyphs by character (ASCII 32..127)."""
    if name not in FONTS:
        raise ValueError("unknown font '{}'; fonts: {}".format(name, ", ".join(FONTS)))
    glyphs = parse_jhf((DATA / FONTS[name]).read_text(encoding="ascii"))
    return {chr(32 + i): g for i, g in enumerate(glyphs[:96])}


def text_strokes(text: str, height: float, font: str = "futural", tracking: float = 0.0,
                 line_spacing: float = 1.6, align: str = "left") -> List[np.ndarray]:
    """Polylines (mm, y up) of `text` with the cap height `height` mm; the first line's baseline at y = 0 and its
    start at x = 0 (align left, centre or right). Characters the font lacks are refused (ValueError)."""
    g = load_font(font)
    H = g["H"]
    ys = np.concatenate([s[:, 1] for s in H[2]])
    top, base = float(ys.min()), float(ys.max())          # y down: the cap top is the smallest y
    s = float(height) / (base - top)
    out: List[np.ndarray] = []
    for row, line in enumerate(str(text).split("\n")):
        bad = sorted({c for c in line if c not in g})
        if bad:
            raise ValueError("the font has no glyph for {}".format(", ".join(repr(c) for c in bad)))
        x = 0.0
        strokes = []
        for c in line:
            left, right, st = g[c]
            for p in st:
                q = np.c_[(p[:, 0] - left) * s + x, (base - p[:, 1]) * s - row * line_spacing * height]
                strokes.append(q)
            x += (right - left) * s + tracking * height
        width = x - tracking * height if line else 0.0
        dx = {"left": 0.0, "centre": -width / 2, "center": -width / 2, "right": -width}.get(align)
        if dx is None:
            raise ValueError("align is left, centre or right")
        out += [q + [dx, 0.0] for q in strokes]
    return out
