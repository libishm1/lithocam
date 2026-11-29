# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Pointing and plunge roughing (lithocam.pointing, studio step 'pointing'): every hole stops at the part plus the
stock to leave, the depths are the pointing machine's (stock top to target), stages never go below the target, and the
step simulates and posts from the headless API."""
import math

import numpy as np
import pytest

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401

from lithocam import pointing as PT


def test_grid_is_centred_and_serpentine():
    g = PT.grid((0, 100, 0, 50), 20.0)
    assert len(g) == 6 * 3
    assert np.allclose(sorted(set(np.round(g[:, 0], 6))), [0, 20, 40, 60, 80, 100])
    assert g[5, 0] == 100 and g[6, 0] == 100            # second row runs back
    s = PT.grid((0, 100, 0, 50), 20.0, stagger=True)
    assert np.all(s[:, 0] <= 100 + 1e-9)
    with pytest.raises(ValueError, match="pitch"):
        PT.grid((0, 1, 0, 1), 0.0)


def _dome(x, y, r=40.0, h=20.0, base=10.0):
    d2 = x * x + y * y
    return base + h * math.sqrt(max(0.0, 1 - d2 / r ** 2)) if d2 < r * r else -math.inf


def test_points_mode_depths_are_the_needle_reading():
    xy = PT.grid((-50, 50, -50, 50), 25.0)
    p = PT.plan(xy, _dome, top=35.0, floor=10.0, allowance=2.0, mode="points")
    for (x, y), z, d in zip(p.xy, p.target, p.depth):
        h = _dome(x, y)
        want = (h if math.isfinite(h) else 10.0) + 2.0
        assert z == pytest.approx(want) and d == pytest.approx(35.0 - want)
    assert p.stage_depths()[0] == pytest.approx(p.target)
    rep = p.report()
    assert rep["holes"] == len(p.xy) and len(rep["table"]) == len(p.xy)
    assert rep["over_part"] > 0 and rep["depth_max_mm"] == pytest.approx(35.0 - 12.0)


def test_plunge_stages_reach_but_never_pass_the_target():
    xy = PT.grid((-50, 50, -50, 50), 10.0)
    p = PT.plan(xy, _dome, top=35.0, floor=10.0, allowance=1.0, mode="plunge", stepdown=6.0, pitch=10.0, radius=8.0)
    stages = p.stage_depths()
    assert p.levels[0] == pytest.approx(29.0) and p.levels[-1] == pytest.approx(11.0)
    for s in stages:
        assert np.all(s >= p.target - 1e-12)
    assert np.allclose(stages[-1], p.target)
    assert all(np.all(a >= b - 1e-12) for a, b in zip(stages, stages[1:]))     # each stage goes deeper or stays
    assert p.report()["pillars_between_holes"] is False                       # 10 <= 16 / sqrt(2)
    assert PT.pillars_left(25.0, 8.0) and not PT.pillars_left(11.3, 8.0)
    with pytest.raises(ValueError, match="stepdown"):
        PT.plan(xy, _dome, 35.0, 10.0, mode="plunge")


def test_moves_plunge_only_down_to_each_stage_and_retract():
    xy = PT.grid((-20, 20, -20, 20), 20.0)
    p = PT.plan(xy, _dome, top=35.0, floor=10.0, allowance=1.0, mode="plunge", stepdown=8.0)
    mv = PT.moves(p, clear_z=55.0, retract_height=2.0, peck=3.0, dwell=0.5)
    plunges = [m for m in mv if m[0] == "plunge"]
    lowest = {}
    for m in plunges:
        k = (round(m[1][0], 6), round(m[1][1], 6))
        lowest[k] = min(lowest.get(k, math.inf), m[1][2])
    for (x, y), z in zip(p.xy, p.target):
        assert lowest[(round(x, 6), round(y, 6))] == pytest.approx(z)
    assert all(m[1][2] >= min(p.target) - 1e-9 for m in mv)
    assert mv[-1][0] == "rapid" and mv[-1][1][2] == pytest.approx(55.0)
    assert any(m[0] == "dwell" for m in mv)
    for a, b in zip(mv, mv[1:]):                      # every plunge is vertical
        if b[0] == "plunge":
            assert np.allclose(a[1][:2], b[1][:2])


def test_ray_depths_match_the_needle():
    V = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0]], float)
    F = np.array([[0, 1, 2]])
    d = PT.ray_depths(V, F, np.array([[1, 1, 5.0], [20, 20, 5.0]]), (0, 0, -1))
    assert d[0] == pytest.approx(5.0) and math.isinf(d[1])


# ---------------------------------------------------------------- studio step
try:
    from lithocam.studio.core import lc  # noqa: F401
    HAVE_CORE = True
except ImportError:
    HAVE_CORE = False


@pytest.mark.skipif(not HAVE_CORE, reason="_lithocam not built")
def test_studio_step_is_registered_and_gouge_free():
    from lithocam.studio import cam, catalog, stone_ops
    from lithocam.studio.core import lc
    assert "pointing" in catalog.BY_ID and "pointing" in cam.GENERATORS
    n = 24
    xs = np.linspace(-30, 30, n + 1)
    H = np.array([[max(0.0, 12 * (1 - (x * x + y * y) / 900.0)) for x in xs] for y in xs])
    tris = cam.heightfield_tris(H, 60.0, 60.0, 20.0)
    mesh = cam.trimesh(tris)
    stock = cam.stock_box(tris, 5.0)
    tool = {t.id: t for t in lc.stone_tool_library().tools}["S1"]
    mv = cam.GENERATORS["pointing"](tris, mesh, tool, stock, mode="plunge", pitch=12.0, stepdown=5.0, allowance=1.0)
    cutter = lc.cutter_of(tool)
    for k, p, *_ in mv:
        if k == "plunge":
            z = lc.drop_cutter(cutter, mesh, float(p[0]), float(p[1]))
            assert p[2] >= z + 1.0 - 1e-6
    rep = stone_ops.REPORTS["pointing"]
    assert rep["mode"] == "plunge" and rep["stages"] >= 2 and rep["cutter_model"]


@pytest.mark.skipif(not HAVE_CORE, reason="_lithocam not built")
def test_pointing_posts_urscript_and_cl(tmp_path):
    from lithocam.studio import api, program
    from test_studio_api import write_dome_stl
    stl = tmp_path / "dome.stl"
    write_dome_stl(stl)
    s = api.Session("ur10e", material="granite")
    example_cable(s)        # EXAMPLE cable data (tests/cable_example.py)
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame([0.55, 0.15, 0.05])
    s.add_target("approach", joints=np.degrees(program.HOME["ur10e"]).tolist())
    p = s.program("Main")
    p.add("set_tool", tool="S1")
    p.add("movej", target="approach", speed=20.0)
    p.add("pointing", tool="S1", mode="points", pitch=20.0, allowance=2.0, feed=300.0, rpm=4000.0)
    p.add("movej", target="approach")
    r = s.simulate("Main")
    assert r.ok, r.summary() + "\n" + "\n".join(r.messages)
    text = s.post("Main", "urscript", collisions=False, allow_no_collisions=True)
    assert "movel(" in text and text.count("movel(") > 10
    assert s.post("Main", "cl", collisions=False, allow_no_collisions=True).strip()
