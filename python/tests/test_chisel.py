# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.chisel and SdfStock.cut_chisel: stroke geometry and the material each stroke removes."""
import math

import numpy as np
import pytest

from lithocam import chisel as K
from lithocam import conformal as C
from lithocam.sdfstock import SdfStock


def flat_stroke(L=30.0, depth=2.0, attack=30.0, z=20.0):
    n = int(L) * 2 + 1
    X = np.c_[np.linspace(10, 10 + L, n), np.full(n, 25.0), np.full(n, z)]
    N = np.tile([0, 0, 1.0], (n, 1))
    return K.stroke_from_surface(X, N, attack, depth)


def cut(kind, depth=2.0, attack=30.0, cell=0.5, L=30.0, **kw):
    st = SdfStock.from_box([0, 0, 0], [50, 50, 20], cell)
    sp = K.example_spec(kind)
    for k, v in kw.items():
        setattr(sp, k, v)
    s = flat_stroke(L, depth, attack)
    return K.simulate(st, [s], sp), sp


def test_stroke_geometry():
    s = flat_stroke(30.0, 2.0, 30.0)
    # the axis makes the attack angle with the surface and leans back against the stroke direction (+x)
    a = s.axis[10]
    assert abs(math.degrees(math.asin(a @ [0, 0, 1])) - 30.0) < 1e-9 and a[0] < 0
    assert np.allclose(s.blade[10], [0, 1, 0])
    # the ramp reaches the depth after depth / tan(attack) mm, then the tip stays at the depth
    ramp = 2.0 / math.tan(math.radians(30))
    d = s.surface[:, 2] - s.tip[:, 2]
    x = s.surface[:, 0] - 10
    assert np.allclose(d[x >= ramp + 1e-9], 2.0) and d[0] == 0.0
    assert np.all(np.diff(d) >= -1e-12)


def test_flat_chisel_removes_width_x_depth_x_length():
    L, depth = 30.0, 2.0
    v, sp = cut("flat", depth, L=L)
    ramp = depth / math.tan(math.radians(30))
    expect = sp.width * depth * (L - ramp / 2)
    assert abs(v - expect) < 0.05 * expect


def test_tooth_removes_its_tooth_fraction_and_point_less():
    vf, sf = cut("flat")
    vt, st = cut("tooth")
    vp, _ = cut("point")
    frac = st.teeth / (2 * st.teeth - 1)
    assert abs(vt / vf - frac) < 0.08
    assert 0 < vp < vt


def test_deeper_and_steeper_strokes():
    v1, _ = cut("point", 1.0)
    v2, _ = cut("point", 2.5)
    assert v2 > v1 > 0
    with pytest.raises(ValueError):
        flat_stroke(attack=0.0)


def test_spec_from_tool_and_examples():
    class T:
        id, profile, kerf, flutes, tip_angle, flute_length = "C1", "tooth", 24.0, 6, 40.0, 50.0
    s = K.spec_from_tool(T())
    assert (s.kind, s.width, s.teeth, s.half_angle_deg, s.length) == ("tooth", 24.0, 6, 20.0, 50.0)
    s2 = K.spec_from_tool(T(), kind="flat", width=0.0)
    assert s2.kind == "flat" and s2.width == 24.0

    class U:
        id, profile, kerf, flutes, tip_angle, flute_length = "C2", "", 0.0, 0, 0.0, 0.0
    s3 = K.spec_from_tool(U(), kind="flat")
    assert "example" in s3.source and s3.width == K.EXAMPLE_WIDTH["flat"]
    with pytest.raises(ValueError):
        K.example_spec("gouge")


def test_layout_and_moves_on_a_map():
    V, F = [], []
    n = 10
    for j in range(n + 1):
        for i in range(n + 1):
            V.append([20.0 * i, 15.0 * j, 50.0])
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            F += [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
    m = C.ConformalMap.build(np.array(V), np.array(F))
    lo, hi = m.uv.min(0), m.uv.max(0)
    strokes, info = K.strokes_on_map(m, (lo[0], lo[1], hi[0], hi[1]), 20.0, 10.0, 5.0, 90.0, True, 30.0, 2.0)
    assert info["strokes"] == len(strokes) > 20 and info["off_surface"] == 0
    for s in strokes:                   # strokes along plan y (the map is aligned with the plan)
        d = s.surface[-1] - s.surface[0]
        assert abs(d[0]) < 1e-6 and abs(np.linalg.norm(d) - 20.0) < 1e-6
    mv = K.stroke_moves(strokes, 5.0)
    assert [m_[0] for m_ in mv].count("plunge") == len(strokes)
    # retracts end clear of the surface
    outs = [m_[1] for m_, nx in zip(mv, mv[1:]) if m_[0] == "rapid" and nx[0] != "feed"]
    assert all(p[2] >= 50.0 + 4.9 for p in outs if p is not None)
