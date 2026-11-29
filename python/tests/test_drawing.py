# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.drawing: SVG and DXF readers, stipple, hatch, Hershey text, and drawing on a surface."""
import math

import numpy as np
import pytest

from lithocam import conformal as C
from lithocam.drawing import Drawing, dxf, hatch, order_dots, stipple, surface, svg, text


def _radius_ok(P, c, r, tol):
    return np.max(np.abs(np.linalg.norm(P - c, axis=1) - r)) <= tol


def test_svg_arcs_beziers_transforms_and_units():
    doc = """<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="50mm" viewBox="0 0 200 100">
      <path d="M 10 50 A 40 40 0 0 1 90 50 A 40 40 0 0 1 10 50 Z"/>
      <path d="m 100,10 c 0,20 40,20 40,0 s 40,-20 40,0 q 10,10 0,20 t -20,0 h -10 v 10 l -5 5"/>
      <g transform="translate(150 60) rotate(90)"><line x1="0" y1="0" x2="20" y2="0"/></g>
      <rect x="0" y="80" width="40" height="20" rx="5"/>
      <circle cx="170" cy="90" r="5"/>
      <text x="0" y="0">ignored</text>
    </svg>"""
    d = svg.read_svg_text(doc, tol=0.01)
    assert any("0.5 mm per user unit" in n for n in d.notes)
    assert any("text" in n for n in d.notes)
    circ = d.paths[0]
    # the two arcs make a circle: centre (50, 50) user units -> (25, 25) mm after the y flip about 100
    assert _radius_ok(circ, np.array([25.0, 25.0]), 20.0, 0.011)
    bez = d.paths[1]
    assert np.allclose(bez[0], [50.0, 45.0])                       # (100, 10) user -> (50, 45) mm
    # the rotated line runs from (150, 60) down the SVG y axis to (150, 80): y up in mm is 20 -> 10
    line = d.paths[2]
    assert np.allclose(line, [[75.0, 20.0], [75.0, 10.0]], atol=1e-9)
    rect = d.paths[3]
    lo, hi = rect.min(0), rect.max(0)
    assert np.allclose(lo, [0, 0], atol=1e-6) and np.allclose(hi, [20, 10], atol=1e-6)
    assert _radius_ok(d.paths[4], np.array([85.0, 5.0]), 2.5, 0.011)


def test_svg_bezier_flatness():
    d = svg.read_svg_text('<svg xmlns="http://www.w3.org/2000/svg"><path d="M0,0 C0,100 100,100 100,0"/></svg>',
                          tol=0.05)
    P = d.paths[0]
    t = np.linspace(0, 1, 2001)[:, None]
    B = (1 - t) ** 3 * [0, 0] + 3 * (1 - t) ** 2 * t * [0, 100] + 3 * (1 - t) * t ** 2 * [100, 100] + t ** 3 * [100, 0]
    B[:, 1] = -B[:, 1]                                            # y flip (no viewBox: about 0)
    # every vertex lies on the curve, and the curve stays within the tolerance of the polyline's segments
    on = np.min(np.linalg.norm(P[:, None, :] - B[None, :, :], axis=2), axis=1)
    assert on.max() < 0.1
    a, b = P[:-1], P[1:]
    ab = b - a
    t = np.clip(np.einsum("kij,ij->ki", B[:, None, :] - a[None], ab) / np.sum(ab * ab, 1), 0, 1)
    seg = np.linalg.norm(B[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=2).min(1)
    assert seg.max() < 0.06
    assert np.allclose(P[0], [0, 0]) and np.allclose(P[-1], [100, 0])


DXF = """0
SECTION
2
HEADER
9
$INSUNITS
70
4
0
ENDSEC
0
SECTION
2
ENTITIES
0
LINE
8
0
10
0
20
0
11
10
21
0
0
LWPOLYLINE
90
2
70
0
10
0
20
0
42
1.0
10
20
20
0
0
ARC
10
5
20
5
40
3
50
0
51
90
0
CIRCLE
10
50
20
50
40
10
0
SPLINE
71
2
40
0
40
0
40
0
40
1
40
1
40
1
10
0
20
0
10
5
20
10
10
10
20
0
0
TEXT
1
hello
0
ENDSEC
0
EOF
"""


def test_dxf_entities():
    d = dxf.read_dxf_text(DXF, tol=0.01)
    assert any("millimetres" in n for n in d.notes) and any("TEXT" in n for n in d.notes)
    line, bul, arc, circ, spl = d.paths
    assert np.allclose(line, [[0, 0], [10, 0]])
    # bulge 1 = a half circle from (0, 0) to (20, 0), counter-clockwise: below the chord, centre (10, 0), r 10
    assert _radius_ok(bul, np.array([10.0, 0.0]), 10.0, 1e-6)
    assert bul[:, 1].min() < -9.9 and bul[:, 1].max() < 1e-9
    assert _radius_ok(arc, np.array([5.0, 5.0]), 3.0, 1e-9)
    assert np.allclose(arc[0], [8, 5]) and np.allclose(arc[-1], [5, 8])
    assert _radius_ok(circ, np.array([50.0, 50.0]), 10.0, 1e-9)
    # quadratic Bezier as a clamped spline: ends at the end control points, apex height 5 at t = 0.5
    assert np.allclose(spl[0], [0, 0]) and np.allclose(spl[-1], [10, 0], atol=1e-6)
    assert abs(spl[:, 1].max() - 5.0) < 0.01


def test_stipple_follows_the_density():
    D = np.zeros((40, 80))
    D[:, 40:] = 1.0                       # right half black
    D[:, :40] = 0.1
    P, info = stipple.stipple(D, 400, 80.0, iterations=20, seed=1)
    right = (P[:, 0] > 40).sum()
    assert len(P) == 400 and right > 0.8 * 400
    assert P[:, 0].min() >= 0 and P[:, 0].max() <= 80 and P[:, 1].max() <= 40


def test_hatch_only_where_dark_and_polygon_fill():
    D = np.zeros((50, 50))
    D[10:40, 10:40] = 0.9
    L = hatch.hatch_image(D, 50.0, spacing=2.0, levels=(0.5,), angles=(0,))
    P = np.concatenate(L)
    assert len(L) > 5 and P[:, 0].min() >= 9.0 and P[:, 0].max() <= 41.0
    sq = [np.array([[0, 0], [10, 0], [10, 10], [0, 10.0]]), np.array([[3, 3], [7, 3], [7, 7], [3, 7.0]])]
    segs = hatch.hatch_polygon(sq, 1.0, 0.0)
    mids = np.array([s.mean(0) for s in segs])
    inner = (mids[:, 0] > 3) & (mids[:, 0] < 7) & (mids[:, 1] > 3) & (mids[:, 1] < 7)
    assert not inner.any()                  # the hole stays empty


def test_hershey_text():
    g = text.load_font("futural")
    assert len(g) == 96 and "A" in g and "~" in g
    s = text.text_strokes("HI", 10.0)
    P = np.concatenate(s)
    assert abs(P[:, 1].max() - 10.0) < 1e-9 and abs(P[:, 1].min()) < 1e-9     # cap height 10, baseline 0
    w = np.ptp(P[:, 0])
    c = np.concatenate(text.text_strokes("HI", 10.0, align="centre"))
    assert abs(c[:, 0].min() + c[:, 0].max()) < w * 0.2
    with pytest.raises(ValueError):
        text.text_strokes("é", 5.0)


def test_order_dots_visits_all():
    P = np.random.default_rng(0).random((300, 2)) * 100
    Q = order_dots(P)
    assert len(Q) == 300 and np.allclose(np.sort(Q, axis=0), np.sort(P, axis=0))


def _bump(n=40, size=300.0, amp=60.0):
    V, F = [], []
    for j in range(n + 1):
        for i in range(n + 1):
            x, y = size * i / n, size * j / n
            V.append([x, y, amp * math.exp(-((x - size / 2) ** 2 + (y - size / 2) ** 2) / (2 * (size / 5) ** 2))])
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            F += [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
    return np.array(V), np.array(F)


def test_dots_are_evenly_spaced_in_3d_with_the_area_correction():
    V, F = _bump()
    m = C.ConformalMap.build(V, F)
    assert m.scale.max() / m.scale.min() > 1.2            # the bump stretches the map: a real test
    good = surface.dots_on_surface(m, 12.0, iterations=40, seed=3)
    bad = surface.dots_on_surface(m, 12.0, count=good["requested"], corrected=False, iterations=40, seed=3)
    assert good["placed"] == good["requested"]

    def interior(X):                                       # away from the border of the patch
        return (X[:, 0] > 30) & (X[:, 0] < 270) & (X[:, 1] > 30) & (X[:, 1] < 270)
    sg = surface.dot_spacing_stats(good["X"], interior(good["X"]))
    sb = surface.dot_spacing_stats(bad["X"], interior(bad["X"]))
    assert sg["cv"] < sb["cv"]
    assert abs(sg["mean"] - 12.0) < 0.15 * 12.0
    # the dots near the bump top (stretched) are not thinner than on the flat in 3D
    top = np.linalg.norm(good["X"][:, :2] - 150, axis=1) < 50
    flat = np.linalg.norm(good["X"][:, :2] - 150, axis=1) > 110
    st, sf = surface.dot_spacing_stats(good["X"], top), surface.dot_spacing_stats(good["X"], flat)
    assert abs(st["mean"] - sf["mean"]) < 0.12 * sf["mean"]


def test_pen_moves_press_lift_and_links():
    V, F = _bump(30)
    m = C.ConformalMap.build(V, F)
    d = Drawing([np.array([[-60.0, 0], [60, 0]]), np.array([[-60.0, 30], [60, 30]])],
                np.array([[0.0, -40.0], [20.0, -40.0]]))
    placed, s = surface.place(m, d, m.uv_of_plan([[150, 150]])[0], width=120.0)
    mp = surface.map_drawing(m, placed, 1.0)
    assert mp["off_chart"] == 0 and len(mp["strokes"]) == 2
    skim = surface.HeightSkim(m.V, m.F, 2.0)
    moves, rep = surface.pen_moves(mp["strokes"], mp["dots"], press=1.5, lift=5.0, skim=skim)
    assert rep.strokes == 2 and rep.dots == 2
    kinds = [mv[0] for mv in moves]
    assert kinds.count("plunge") == 4
    # pressed points lie 1.5 mm under the surface along the normal; samples at most 1 mm apart in 3D
    X, N = mp["strokes"][0]
    feeds = [mv for mv in moves if mv[0] == "feed"]
    assert all(abs(np.linalg.norm(mv[2]) - 1) < 1e-9 for mv in moves)
    assert np.max(np.linalg.norm(np.diff(X, axis=0), axis=1)) <= 1.0 + 1e-6
    P = np.array([mv[1] for mv in feeds])
    assert len(P) > 100
    # every straight move between rapids stays clear of the surface (pen up never drags)
    def zsurf(x, y, size=300.0, amp=60.0):
        return amp * np.exp(-((x - size / 2) ** 2 + (y - size / 2) ** 2) / (2 * (size / 5) ** 2))
    for a, b in zip(moves[:-1], moves[1:]):
        if a[0] == "rapid" and b[0] == "rapid":
            t = np.linspace(0, 1, 50)[:, None]
            S = a[1] + t * (b[1] - a[1])
            assert np.all(S[:, 2] >= zsurf(S[:, 0], S[:, 1]) + 1.0)
