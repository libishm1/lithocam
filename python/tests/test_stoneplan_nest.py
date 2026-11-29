# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
"""Slab nesting into holes (Frahan NesterTests.PlacedParts_ZeroOverlap_AndContained with an independent shapely-free
oracle: pyclipper intersection area + probe depth; the Lean statement is lean/Lithocam/Nfp.lean)."""
import math

import numpy as np
import pytest

pytest.importorskip("pyclipper")
from lithocam.stoneplan import nest as N  # noqa: E402


def rect(w, h, x=0.0, y=0.0):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def blob(r, lobes, seed, notch=False):
    rng = np.random.default_rng(seed)
    pts = []
    for k in range(18):
        t = 2 * math.pi * k / 18
        rad = r * (1 + 0.18 * math.cos(lobes * t + rng.random()))
        if notch and abs(t - 1.1) < 0.45:
            rad *= 0.5
        pts.append((rad * math.cos(t) + 500, rad * math.sin(t) - 300))   # off-origin on purpose
    return pts


def _oracle(res, sheet, holes, parts, spacing=0.0):
    """Independent checks: every placed outline inside the sheet, clear of defects and of every other non-host part."""
    outs = res.placements
    for pl in outs:
        o = N.placed_outline(parts[pl.part], pl)
        assert np.allclose(o, pl.outer, atol=1e-6)                      # the placement reproduces the outline
        a = abs(N.signed_area(o))
        assert N._intersect_area(o, sheet) >= a - 1e-3 * a
        for h in holes:
            assert N._intersect_area(o, h) <= 1e-3 * a + 1e-6
    for i, p in enumerate(outs):
        for q in outs[i + 1:]:
            if p.nested and q.part == p.host or q.nested and p.part == q.host:
                continue
            ai = abs(N.signed_area(p.outer))
            assert N._intersect_area(p.outer, q.outer) <= 1e-3 * ai + 1e-6
            assert N.penetration_depth(p.outer, q.outer)[0] <= 1e-3


def test_rectangles_zero_overlap_and_contained():
    sheet = rect(1000, 600)
    parts = [N.Part(rect(300, 200)), N.Part(rect(250, 250)), N.Part(rect(400, 150)), N.Part(rect(200, 100)),
             N.Part(rect(150, 150))]
    r = N.pack(sheet, parts)
    assert r.valid and r.placed == 5
    _oracle(r, sheet, [], parts)


def test_irregular_parts_with_a_defect_hole_seeded():
    sheet = [(0, 0), (1600, 0), (1600, 700), (1100, 700), (1100, 1100), (0, 1100)]
    defect = rect(150, 150, 700, 400)
    parts = [N.Part(blob(r, l, s, n)) for r, l, s, n in ((220, 3, 1, True), (180, 2, 2, False), (150, 4, 3, True),
                                                         (120, 3, 4, False), (100, 2, 5, True))]
    r = N.pack(sheet, parts, [defect], contact_rotations=4)
    assert r.valid and r.placed >= 4
    _oracle(r, sheet, [defect], parts)


def test_part_nested_into_a_host_hole():
    sheet = rect(1200, 800)
    frame = N.Part(rect(500, 500), [rect(300, 300, 100, 100)])
    small = N.Part(rect(200, 200))
    r = N.pack(sheet, [frame, small])
    assert r.valid and r.placed == 2 and r.holes_filled == 1
    nested = [p for p in r.placements if p.nested][0]
    assert nested.part == 1 and nested.host == 0 and nested.host_hole == 0
    _oracle(r, sheet, [], [frame, small])


def test_spacing_keeps_a_kerf_between_parts():
    parts = [N.Part(rect(300, 300)), N.Part(rect(300, 300))]
    assert N.pack(rect(1000, 301), parts, spacing=0.0).placed == 2   # an exact-height fit has a degenerate IFP
    r = N.pack(rect(1000, 320), parts, spacing=5.0)
    assert r.valid and r.placed == 2
    a, b = r.placements[0].outer, r.placements[1].outer
    gap = min(math.hypot(p[0] - q[0], p[1] - q[1]) for p in a for q in b)
    xs = sorted([(min(x for x, _ in a), max(x for x, _ in a)), (min(x for x, _ in b), max(x for x, _ in b))])
    assert xs[1][0] - xs[0][1] >= 5.0 - 1e-3 or gap >= 5.0 - 1e-3


def test_multi_sheet_overflow():
    parts = [N.Part(rect(400, 400)) for _ in range(5)]
    r = N.pack_sheets([(rect(820, 420), []), (rect(820, 420), []), (rect(820, 420), [])], parts)
    assert r.placed == 5 and r.valid and {p.sheet for p in r.placements} == {0, 1, 2}
