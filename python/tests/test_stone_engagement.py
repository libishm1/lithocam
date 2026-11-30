# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The engagement rule of the Finish stone guard (studio.stock_guard, O69; owner decision 2026-11-30): a cut sample is
refused when stone that may lie more than the tool's limit (allowance + tolerance, job data per tool, no default)
above the finished part meets the cutting part, counted along the full flute length from the tool data. Stone above
the flute is the body clearance's, not this rule's. One case is cross-checked against tools/stone_check.py (the
independent check that found O69). The limits (4 mm unit cases; 1.5 mm, the owner's EXAMPLE for electroplated
balls) and the B16 sizes are EXAMPLE values."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lithocam.sdfstock import SdfStock
from lithocam.studio import program
from lithocam.studio import stock_guard as SG

TOOLS = Path(__file__).resolve().parents[1] / "tools"
FACES = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6),
         (3, 0, 4), (3, 4, 7)]
PART_LO, PART_HI = (-25.0, -25.0, -20.0), (25.0, 25.0, 0.0)       # the finished part: its top at z 0
B16 = SimpleNamespace(id="B16", kind="BallEndMill", diameter=16.0, flute_length=40.0, shank_diameter=16.0,
                      stickout=60.0)                                # EXAMPLE sizes: ball r 8, flute 40 mm
LIMIT = 4.0                                                         # EXAMPLE: allowance 3 + tolerance 1
TIP, AXIS = np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]])   # the ball on the part's top


@pytest.fixture(autouse=True)
def _short_reach(monkeypatch):
    # speed only: the stock's far bound (bodies) reaches 60 mm instead of 250; the engagement rule has its own reach
    monkeypatch.setattr(SG, "EDT_REACH_MM", 60.0)


def box_mesh(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    V = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    return V, np.array(FACES, np.int64)


def guard_for(blank_lo, blank_hi, cell=3.0, station=None, limit=None):
    """A stone guard whose stone is the blank box (stock and blank clip), over the part box."""
    st = SdfStock.from_box(list(blank_lo), list(blank_hi), cell)
    m = SG.StockModel(st.sdf, st.origin, st.cell, st.band, part=box_mesh(PART_LO, PART_HI), allowance=3.0,
                      blank=SG.BlankClip(*box_mesh(blank_lo, blank_hi)))
    g = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, m, [], {})
    if station is None:
        station = program.Station(stone_engagement_mm={"B16": {"mm": LIMIT if limit is None else limit,
                                                                "source": "EXAMPLE (unit case)"}})
    got, why = SG.engagement_of(station, B16)
    if got is not None:
        g.set_engagement(*got)
    else:
        g.engage_why = why
    return g


@pytest.mark.parametrize("top, refused", [(3.5, False), (4.5, True)])
def test_stone_over_the_limit_above_the_part_refuses(top, refused):
    """A stone layer on the part's top, 3.5 mm thick: the ball takes 3.5 mm, under the limit 4 (passes); 4.5 mm
    thick: refused."""
    g = guard_for((-30.0, -30.0, -20.0), (30.0, 30.0, top))
    assert g.engage["L"] == 40.0 and g.engage["ball"] and g.engage["r"] == 8.0
    assert g.engaged(TIP, AXIS).tolist() == [refused]


@pytest.mark.parametrize("top, refused", [(1.4, False), (1.6, True)])
def test_the_owner_limit_for_electroplated_balls(top, refused):
    """Owner decision 2026-11-30 (late): electroplated ball tools take at most 1.5 mm (EXAMPLE; paper rows E182,
    F031), job data per tool. A 1.4 mm layer passes, 1.6 mm refuses."""
    g = guard_for((-30.0, -30.0, -20.0), (30.0, 30.0, top), limit=1.5)
    assert g.engage["lim"] == 1.5
    assert g.engaged(TIP, AXIS).tolist() == [refused]


def test_stone_far_up_the_flute_refuses():
    """A ledge of stone 28 to 32 mm above the part reaches 4 mm into the flute (x 4 to 8 at 30 mm up a 40 mm
    flute): the flute cuts it, so the sample is refused although the ball meets no stone."""
    g = guard_for((4.0, -30.0, 28.0), (40.0, 30.0, 32.0))
    assert g.engaged(TIP, AXIS)[0]
    # the same ledge moved out of the cutter's radius: passes
    assert not guard_for((9.0, -30.0, 28.0), (40.0, 30.0, 32.0)).engaged(TIP, AXIS)[0]


def test_stone_above_the_flute_is_not_this_rules():
    """Stone from 41.5 mm up (the flute ends at 40): not the engagement rule's (the body clearance applies there)."""
    g = guard_for((-30.0, -30.0, 41.5), (30.0, 30.0, 60.0))
    assert not g.engaged(TIP, AXIS)[0]
    # the same block reaching 38 mm: inside the flute, refused
    assert guard_for((-30.0, -30.0, 38.0), (30.0, 30.0, 60.0)).engaged(TIP, AXIS)[0]


def test_no_limit_in_the_job_data_refuses_with_the_reason():
    """No value for the tool (or not a number, or a tool without a flute length): every cut sample is refused and
    the reason names the tool and the station key. There is no default."""
    for st in (program.Station(), program.Station(stone_engagement_mm={"B12": 4.0}),
               program.Station(stone_engagement_mm={"B16": "four"})):
        got, why = SG.engagement_of(st, B16)
        assert got is None and "B16" in why and "stone_engagement_mm" in why
    g = guard_for((-30.0, -30.0, -20.0), (30.0, 30.0, 1.0), station=program.Station())
    assert g.engage is None and g.engaged(np.repeat(TIP, 3, 0), np.repeat(AXIS, 3, 0)).all()
    got, why = SG.engagement_of(program.Station(stone_engagement_mm={"B16": 4.0}),
                                SimpleNamespace(id="B16", kind="BallEndMill", diameter=16.0, flute_length=0.0))
    assert got is None and "flute length" in why
    # a NaN pose is refused
    g = guard_for((-30.0, -30.0, -20.0), (30.0, 30.0, 1.0))
    assert g.engaged(np.array([[np.nan, 0.0, 0.0]]), AXIS)[0]


def test_tilted_sample_counts_the_wall_along_the_flute():
    """A tool tilted 60 deg from the vertical, its ball on the part's top beside a stone wall 20 mm high: the flute
    passes through the wall far above the limit and is refused; vertical and clear of the wall it passes."""
    g = guard_for((12.0, -30.0, -20.0), (30.0, 30.0, 20.0))
    a = np.array([[np.sin(np.radians(60.0)), 0.0, np.cos(np.radians(60.0))]])
    assert g.engaged(TIP, a)[0]
    assert not g.engaged(TIP, AXIS)[0]


def test_an_open_part_mesh_does_not_hide_excess_stone():
    """Review of 2026-11-30, item 3: the excess grid read a node's inside flag (ray parity votes) and took h - d for
    it. On an open part mesh the votes can be wrong: here two open sheets (x = 0 and y = 0, z 0 to 30) stand on the
    part box, so the nodes over its top at x > 0, y > 0 vote inside. A 10 mm stone layer there lies 6 mm over the
    limit; the ball on the top at (12, 12, 0) meets it. The rule takes d + h for every node and refuses."""
    Vb, Fb = box_mesh(PART_LO, PART_HI)
    sx = np.array([[0.0, -25.0, 0.0], [0.0, 25.0, 0.0], [0.0, 25.0, 30.0], [0.0, -25.0, 30.0]])
    sy = np.array([[-25.0, 0.0, 0.0], [25.0, 0.0, 0.0], [25.0, 0.0, 30.0], [-25.0, 0.0, 30.0]])
    V = np.vstack([Vb, sx, sy])
    F = np.vstack([Fb, [[8, 9, 10], [8, 10, 11], [12, 13, 14], [12, 14, 15]]])
    st = SdfStock.from_box([-30.0, -30.0, -20.0], [30.0, 30.0, 10.0], 3.0)
    m = SG.StockModel(st.sdf, st.origin, st.cell, st.band, part=(V, F), allowance=3.0)
    k = np.round((np.array([12.0, 12.0, 6.0]) - m.origin) / m.cell).astype(int)
    assert m.part_inside[tuple(k)]                     # the parity votes say inside, 6 mm over the part's top
    g = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, m, [], {})
    g.set_engagement(*SG.engagement_of(program.Station(stone_engagement_mm={"B16": LIMIT}), B16)[0])
    assert g.engaged(np.array([[12.0, 12.0, 0.0]]), AXIS)[0]


def test_the_limit_is_a_number_not_a_bool_or_a_text():
    """Review of 2026-11-30, item 6: True and "4" are not limits (before, float() read them as 1 and 4 mm)."""
    for v in (True, False, "4", "4.0", {"mm": True}, {"mm": "4"}, None, float("inf"), -1.0):
        got, why = SG.engagement_of(program.Station(stone_engagement_mm={"B16": v}), B16)
        assert got is None and "stone_engagement_mm" in why, v
    for v in (4, 4.0, np.float64(4.0), {"mm": 4}):
        assert SG.engagement_of(program.Station(stone_engagement_mm={"B16": v}), B16)[0][3] == 4.0


def test_no_shank_body_over_the_flute_top_refuses():
    """Review of 2026-11-30, item 5: the engagement rule counts along the flutes, the shank body's clearance above
    them. A tool with no shank body between the flute top and the collet face (no stickout or no shank diameter in
    the tool data, or no body built for the guard) leaves that stone to neither rule: (None, why)."""
    st = program.Station(stone_engagement_mm={"B16": LIMIT})
    for t in (SimpleNamespace(**dict(vars(B16), stickout=0.0)), SimpleNamespace(**dict(vars(B16), shank_diameter=0.0))):
        got, why = SG.engagement_of(st, t)
        assert got is None and "shank" in why
    got, why = SG.engagement_of(st, B16, [])                     # the guard built no body
    assert got is None and "shank" in why
    assert SG.engagement_of(st, B16)[0] is not None
    # flutes up to the collet face: nothing between them, no shank needed
    assert SG.engagement_of(st, SimpleNamespace(**dict(vars(B16), stickout=40.0)), [])[0] is not None


class _Free:
    checks_collision = True

    def in_collision(self, q, e1=None):
        return False


def test_wrap_never_skips_the_rule_of_a_finishing_step():
    """Review of 2026-11-30, item 1: a finishing step (it carries the stock reference) gets no StockGuard without a
    collision check or without a roughing chain before it; every cut sample is then refused with the reason (before,
    the plain backend came back and the rule was not asked). A step that is not a finishing step: nothing."""
    robot = program.load_robot("irb6700")
    lim = program.Station(stone_engagement_mm={"B16": LIMIT})
    ref = {SG.REF_KEY: {"why": "no roughing step before it"}}
    for backend in (None, _Free()):
        for st in (program.Station(), lim):
            b, notes, model, refuse = SG.wrap(backend, robot, np.eye(4), np.eye(4), 0.0, ref, st, None, B16)
            assert b is backend and model is None
            assert "no stone model" in refuse and ("no roughing step" in refuse or "collision" in refuse)
            assert ("stone_engagement_mm" in refuse) == (st is not lim)
    assert SG.wrap(_Free(), robot, np.eye(4), np.eye(4), 0.0, {}, lim, None, B16)[3] == ""


@pytest.mark.parametrize("limit", [None, 4.0])
def test_a_finish_step_with_no_roughing_before_it_posts_no_cut(tmp_path, limit):
    """Review of 2026-11-30, item 1, end to end: statue_finish5 with no statue_rough before it (no stone model),
    with and without a limit for its tool. Before, the step posted its cuts with no error; now every cut sample is
    refused and the plan carries the error with the reason."""
    from cable_example import example_cable
    from lithocam.studio import cam
    from lithocam.studio.core import lc
    from test_statue import mushroom
    from test_statue_studio import FIN, TOOLS_CSV, _write_stl
    V, F = mushroom()
    _write_stl(tmp_path / "part.stl", V, F)
    (tmp_path / "tools.csv").write_text(TOOLS_CSV)
    tools = {t.id: t for t in lc.read_tool_library(str(tmp_path / "tools.csv")).tools}
    tris = cam.load_stl(tmp_path / "part.stl")
    st = example_cable(program.Station(
        robot="irb6700", work_xyz=[2.0, 0.0, 0.9], part_path=str(tmp_path / "part.stl"),
        stock={"xmin": -56, "xmax": 56, "ymin": -56, "ymax": 56, "zmin": 0, "zmax": 70},
        tool_library=str(tmp_path / "tools.csv"), material="marble",
        turntable={"diameter": 0.12, "height": 0.02, "driven": "e1", "e1_limits_deg": [-400, 400],
                   "e1_speed_deg_s": 30, "e1_max_step_deg": 10},
        stone_engagement_mm=None if limit is None else {"B6": limit}))
    prog = program.Program("F", [program.Step("movej", {"joints": [0, 0, 0, 0, 30, 0]}),
                                 program.Step("setup", {"yaw": 0.0}),
                                 program.Step("statue_finish5", dict(FIN, table="e1"))])
    ex = program.expand(st, program.load_robot("irb6700"), prog, tools, (tris, cam.trimesh(tris)))
    err = [e for e in ex.errors if "every cut sample refused (engagement rule)" in e]
    assert err, ex.errors
    assert ("stone_engagement_mm" in err[0]) == (limit is None) and "no stone model" in err[0]
    assert not [r for r in ex.records if r.kind == "movel" and r.data.get("cut")]


@pytest.fixture(scope="module")
def sc():
    spec = importlib.util.spec_from_file_location("stone_check", str(TOOLS / "stone_check.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("top", [3.0, 4.5])
def test_cross_check_with_the_independent_stone_check(sc, top):
    """The same case through tools/stone_check.py (shares no code with the guard): a stone layer `top` mm thick on
    the part, the B16 ball on the part's top, limit = allowance 3 + tol 1. Both refuse 4.5 mm and pass 3 mm."""
    Vb, Fb = box_mesh((-30.0, -30.0, -20.0), (30.0, 30.0, top))
    Vp, Fp = box_mesh(PART_LO, PART_HI)
    sol = sc.Solids(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), 1.0, 1.0, False)
    S = {"idx": np.arange(1), "tip": TIP.copy(), "axis": AXIS.copy(), "group": np.zeros(1, int),
         "groups": [{"stack": [("shank", "shank", 8.0, 40.0, 60.0)], "cutter": (True, 8.0, 40.0)}],
         "cut": np.array([True]), "links": {}}
    rep, A, _ = sc.run_check(Vb[Fb], Vp[Fp], sol, S, 0.5, 3.0, 1.0, 0.1, log=lambda s: None)
    g = guard_for((-30.0, -30.0, -20.0), (30.0, 30.0, top))
    assert bool(A["eng_flag"][0]) == bool(g.engaged(TIP, AXIS)[0]) == (top > LIMIT)
