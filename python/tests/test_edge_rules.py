# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Edge rules (lithocam.edge_rules): the chipping numbers of Galos and Gyurika 2014 reproduce, a chamfer narrower
than the measured chip depth is refused, and lead-in / lead-out arcs on milling passes enter tangentially, stay clear
of the part and above the floor."""
import math

import numpy as np
import pytest

from lithocam import edge_rules as ER


def test_tapered_shell_reproduces_table_1():
    row = ER.CHIP_ROWS["galos2014_G1"]
    printed = [1.6495, 1.5617, 2.5045, 0.8976, 1.8187, 0.2418, 0.6428]     # Table 1, volume of tapered shell
    for (h, a, b, _), v in zip(row.chips, printed):
        assert ER.tapered_shell_volume(a, b, h) == pytest.approx(v, rel=2e-3)
    mean_concrete = np.mean([c[3] for c in row.chips])
    mean_shell = np.mean([ER.tapered_shell_volume(c[1], c[2], c[0]) for c in row.chips])
    assert mean_concrete == pytest.approx(ER.MEAN_VOLUMES["G1"][0], abs=1e-4)
    assert mean_shell / mean_concrete == pytest.approx(0.9897, abs=2e-3)       # Table 1: 98.97 %
    assert row.mmax == pytest.approx(2.1522)


def test_average_chipping_rate_formula():
    # Eq. 4: Mavg = 4 sum(V) / (pi L); a 45 mm edge with the seven chips of Table 1
    v = [c[3] for c in ER.CHIP_ROWS["galos2014_G1"].chips]
    assert ER.average_chipping_rate(v, 45.0) == pytest.approx(4 * sum(v) / (math.pi * 45.0))


def test_chamfer_refuses_widths_below_the_chip_depth():
    with pytest.raises(ValueError, match="below"):
        ER.check_chamfer(2.0, row="galos2014_G1")
    ok = ER.check_chamfer(2.2, row="galos2014_G1")
    assert ok["checked"] and ok["required_mm"] == pytest.approx(2.1522)
    with pytest.raises(ValueError, match="below"):
        ER.check_chamfer(2.2, row="galos2014_G1", rule="shell")             # the section needs more
    assert ER.required_width([(1.0, 1.0)], rule="shell") == pytest.approx(math.sqrt(2))
    assert ER.required_width(mmax=1.0, half_angle_deg=60.0) == pytest.approx(math.tan(math.radians(60)))
    assert not ER.check_chamfer(0.5)["checked"]                             # nothing measured: no check
    with pytest.raises(ValueError, match="unknown"):
        ER.check_chamfer(3.0, row="nope")


def _straight_passes(z=5.0):
    """Two x passes at height z with the cam.py link pattern."""
    mv = []
    for y in (0.0, 10.0):
        s, e = np.array([0.0, y, z]), np.array([40.0, y, z])
        mv += [("rapid", np.array([0.0, y, 30.0])), ("rapid", np.array([0.0, y, z + 2])), ("plunge", s)]
        mv += [("feed", np.array([x, y, z])) for x in np.linspace(5, 40, 8)]
        mv.append(("rapid", np.array([e[0], e[1], 30.0])))
    return mv


def test_arcs_are_tangent_and_avoid_a_wall():
    wall = lambda x, y: 20.0 if y > 12.0 else -math.inf          # noqa: E731  part above y = 12
    out, rep = ER.lead_arcs(_straight_passes(), 4.0, wall, lambda x, y: 0.0)
    assert rep.passes == 2 and rep.lead_in == 2 and rep.lead_out == 2 and rep.kept_plunge == 0
    chk = ER.check_arcs(out, wall, lambda x, y: 0.0)
    assert chk["part_clearance_mm"] >= -1e-9 and chk["floor_clearance_mm"] >= -1e-9
    for y in (0.0, 10.0):
        s = np.array([0.0, y, 5.0])
        k = next(i for i, m in enumerate(out) if m[0] == "feed" and np.allclose(m[1], s))
        d = out[k][1][:2] - out[k - 1][1][:2]                       # the last arc chord points along +x
        assert abs(math.atan2(d[1], d[0])) < math.radians(10)
        p = max(i for i in range(k) if out[i][0] == "plunge")
        assert not np.allclose(out[p][1][:2], s[:2])                 # the plunge moved off the pass start
        for q in out[p - 2:p]:                                      # and the rapids with it
            assert q[0] == "rapid" and np.allclose(q[1][:2], out[p][1][:2])
        assert np.linalg.norm(out[p][1][:2] - s[:2]) == pytest.approx(4.0 * math.sqrt(2), rel=1e-6)
        assert abs(out[p][1][1] - y) == pytest.approx(4.0, rel=1e-6)   # quarter arc: 4 mm to the side
        # the first pass takes the preferred left side; the second would reach the wall at y > 12 and turns right
        assert (out[p][1][1] - y) > 0 if y == 0.0 else (out[p][1][1] - y) < 0


def test_arc_that_would_gouge_keeps_the_plunge():
    everywhere = lambda x, y: 6.0 if (x < -10 or x > 50) else -math.inf   # noqa: E731  walls clear of the arcs
    hole = lambda x, y: 50.0 if abs(y % 10.0) > 0.01 else -math.inf          # noqa: E731  only the pass line free
    out, rep = ER.lead_arcs(_straight_passes(), 4.0, hole)
    assert rep.kept_plunge == 2 and rep.lead_in == 0
    assert ER.check_arcs(out, hole)["part_clearance_mm"] >= -1e-9
    out2, rep2 = ER.lead_arcs(_straight_passes(), 4.0, everywhere)
    assert rep2.lead_in == 2 and ER.check_arcs(out2, everywhere)["part_clearance_mm"] >= -1e-9


# ---------------------------------------------------------------- studio steps
try:
    from lithocam.studio.core import lc  # noqa: F401
    HAVE_CORE = True
except ImportError:
    HAVE_CORE = False


def _tool(kind_ops):
    from lithocam.studio.core import lc
    for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools):
        if kind_ops(t):
            return t
    pytest.skip("no tool of the kind in the libraries")


@pytest.mark.skipif(not HAVE_CORE, reason="_lithocam not built")
@pytest.mark.parametrize("kind", ["face", "raster", "rough_plane", "waterline"])
def test_milling_steps_with_lead_arcs_stay_off_the_part(kind):
    from lithocam.studio import cam, catalog, stone_ops
    from lithocam.studio.core import lc
    assert any(p[0] == "lead_arc" for p in catalog.BY_ID[kind].params)
    n = 20
    xs = np.linspace(-25, 25, n + 1)
    H = np.array([[max(0.0, 10 * (1 - (x * x + y * y) / 625.0)) for x in xs] for y in xs])
    tris = cam.heightfield_tris(H, 50.0, 50.0, 15.0)
    mesh = cam.trimesh(tris)
    stock = cam.stock_box(tris, 5.0)
    tool = {t.id: t for t in lc.stone_tool_library().tools}["S1"] if kind != "raster" else \
        _tool(lambda t: lc.has_cutter(t) and "raster" in [str(o) for o in lc.tool_operations(t.kind)])
    kw = {"face": dict(depth=1.0), "raster": dict(stepover=6.0), "rough_plane": dict(stepdown=4.0, stepover=8.0),
          "waterline": dict(stepdown=3.0)}[kind]
    plain = cam.GENERATORS[kind](tris, mesh, tool, stock, **kw)
    led = cam.GENERATORS[kind](tris, mesh, tool, stock, lead_arc=4.0, **kw)
    rep = stone_ops.REPORTS[kind]
    assert rep["passes"] > 0 and rep["lead_in"] + rep["kept_plunge"] == rep["passes"]
    assert rep["lead_in"] > 0
    zf = stone_ops.height_fn(tool, mesh)
    a, b = ER.check_arcs(plain, zf), ER.check_arcs(led, zf, lambda x, y: stock["zmin"])
    assert b["part_clearance_mm"] >= min(a["part_clearance_mm"], 0.0) - 0.02      # no new gouge
    assert b["floor_clearance_mm"] >= -1e-9


@pytest.mark.skipif(not HAVE_CORE, reason="_lithocam not built")
def test_studio_chamfer_refuses_below_measured_chipping():
    mf = pytest.importorskip("manifold3d")
    from lithocam.studio import cam, stone_ops
    from lithocam.studio.core import lc
    me = mf.Manifold.cube([40, 30, 10]).to_mesh()
    tris = np.asarray(me.vert_properties)[:, :3][np.asarray(me.tri_verts)].astype(float)
    mesh = cam.trimesh(tris)
    stock = cam.stock_box(tris, 2.0)
    tool = _tool(lambda t: "chamfer" in [str(o) for o in lc.tool_operations(t.kind)] and
                 0 < float(getattr(t, "tip_angle", 0) or 0) < 180 and float(t.diameter) >= 8)
    with pytest.raises(ValueError, match="below"):
        cam.GENERATORS["chamfer"](tris, mesh, tool, stock, width=1.5, chip_depth=2.0)
    mv = cam.GENERATORS["chamfer"](tris, mesh, tool, stock, width=min(3.0, float(tool.diameter) / 2), chip_depth=2.0)
    assert mv and stone_ops.REPORTS["chamfer"]["checked"]
