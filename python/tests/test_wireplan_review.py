# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Fixes from the independent review of lithocam.wireplan (2026-11-25), one test per finding: the stone distance
never overestimates (after a freed piece is removed, and near a convex edge), a one-pose or gappy sweep is never
clear, a joint jump inside a cut is refused and not bridged, the lead check (tol bound, sampling margin, fixture),
the chord sag of the wire between rulings, the fixture frame and the explicit no-fixture flag, the figure shows the
plan's verdict, the table check on a real and on a broken plan, determinism."""
import json
import math
import os

import pytest

np = pytest.importorskip("numpy")

from lithocam import offcut  # noqa: E402
from lithocam.sdfstock import SdfStock  # noqa: E402
from lithocam.wireplan._common import box_sdf, cylinder_sdf, grid_sdf  # noqa: E402
from lithocam.wireplan.leads import LeadRules, leads  # noqa: E402
from lithocam.wireplan.reach import Bow, ReachRules, group_reach, pose  # noqa: E402
from lithocam.wireplan.sweep import SweepRules, sample_sweep, sweep_check  # noqa: E402


# ---------------------------------------------------------------- 1. the stone distance never overestimates

def test_stone_distance_after_a_freed_piece_is_removed():
    """A slab cut off the top of a 200 mm cube and removed: 2 mm above the kept body the old interpolation read
    8 mm (the removed nodes were set to +3 cells). The bound must stay at or below the distance to the body."""
    seq = offcut.CutSequence({"xmin": 0, "xmax": 200, "ymin": 0, "ymax": 200, "zmin": 0, "zmax": 200},
                             offcut.Support(table_z=0.0), wire_radius=3.5, cell=10.0)
    n = np.array([0, 0, 1.0])
    rul = [(np.array([x, -50.0, 150.0]), np.array([x, 250.0, 150.0]), n) for x in (-50.0, 100.0, 250.0)]
    rep = seq.cut(rul, ordered=True, analyse_fall=False)
    seq.remove([p.id for p in rep.pieces])
    g = grid_sdf(seq.occ.stock, kerf_excess=0.0)          # the bound of the model itself
    top = 150.0 - seq.kerf_r                                # the kerf (radius max(wire, 0.6 cell)) took the rest
    body = box_sdf([0, 0, 0], [200, 200, top])              # the kept body lies inside this box
    Q = np.array([[x, y, z] for x in (20.0, 100.0, 185.0) for y in (35.0, 100.0) for z in np.arange(top + 2, 200, 2.0)])
    assert np.all(g(Q) <= body(Q) + 1e-6)
    assert float(g(np.array([[100.0, 100.0, top + 2.0]]))[0]) <= 2.0 + 1e-6      # the reviewer's point


def test_stone_distance_near_a_convex_edge():
    st = SdfStock.from_box([0.0, 0.0, 0.0], [101.0, 101.0, 101.0], 10.0)
    g, ex = grid_sdf(st, kerf_excess=0.0), box_sdf([0, 0, 0], [101, 101, 101])
    rng = np.random.default_rng(0)
    P = rng.uniform([90, 90, 20], [125, 125, 80], size=(100000, 3))
    assert float(np.max(g(P) - ex(P))) <= 1e-6
    # and the bound is useful: below the truth by at most a cell diagonal (stated error)
    far = ex(P) > 0
    assert float(np.max(ex(P)[far] - g(P)[far])) <= 10.0 * math.sqrt(3) + 1e-6


# ---------------------------------------------------------------- 2. one pose, missing poses

BODY = {"block": np.array([[x, y, z] for x in (-20, 20) for y in (-20, 20) for z in (-20, 20)], float)}
SR = SweepRules(max_step=10.0, clearance=2.0, grid_step=8.0, min_grid_step=2.0)


def _T(p):
    T = np.eye(4)
    T[:3, 3] = p
    return T


def test_one_pose_inside_the_stone_is_not_clear():
    stone = box_sdf([0, 0, 0], [200, 200, 200])
    sw = sample_sweep([_T([100.0, 100.0, 100.0])], BODY, SR.max_step)
    v = sweep_check(sw, None, stone, None, SR)
    assert not v.clear and v.bodies[0].whole_cut == "contact"


def test_missing_poses_are_not_clear():
    stone = box_sdf([0, 0, 0], [200, 200, 200])
    sw = sample_sweep([_T([400.0, 100.0, 100.0]), None, _T([400.0, 140.0, 100.0])], BODY, SR.max_step)
    v = sweep_check(sw, None, stone, None, SR)
    assert not v.clear and v.missing == 1


# ---------------------------------------------------------------- 3. a joint jump inside a cut

def test_a_break_is_not_bridged_by_the_sweep():
    poses = [_T([400.0, y, 100.0]) for y in (0.0, 30.0, 60.0, 90.0)]
    sw = sample_sweep(poses, BODY, 5.0, breaks=[2])
    k = np.asarray(sw.param)
    assert not np.any((k > 1.0 + 1e-9) & (k < 2.0 - 1e-9))         # no sample between ruling 1 and ruling 2
    assert sw.segments == [(0, 1), (2, 3)]


def test_a_joint_jump_with_every_ruling_chosen_is_refused_by_the_pipeline():
    from test_wireplan_pipeline import PARAMS, STOCK, SUPPORT, _toy_cell
    from lithocam.wireplan.groups import adjacency_from_json
    from lithocam.wireplan.pipeline import run
    from wireplan_shapes import prism
    cell = _toy_cell(1.3)
    base = cell.ik

    def flip(T, seed=None):                       # a wrist flip on one side of the part: the joints jump 3 rad
        out = base(T, seed)
        return [np.r_[q[:3], q[3] + (3.0 if T[1, 3] > 0.0 else 0.0), q[4:]] for q in out]
    cell.ik = flip
    rep, adj = prism(4, radius=70.0, height=200.0, z0=50.0)
    plan = run(rep, adjacency_from_json(adj), STOCK, SUPPORT, cell, PARAMS)
    loop = plan.plans[0]
    assert loop.reach.counts()["chosen"] == len(loop.rulings)       # every ruling has a choice ...
    assert loop.reach.breaks                                         # ... but the choice breaks
    assert "joint_jump" in [r.code for r in loop.refusals]


# ---------------------------------------------------------------- 4. leads

R3 = np.array([[[x, 0.0, 50.0], [x, 100.0, 50.0]] for x in (10.0, 50.0, 90.0)])
N3 = np.tile([0, 0, 1.0], (3, 1))
STOCK_PTS = np.array([[x, y, z] for x in (-100, 100) for y in (-10, 110) for z in (0, 200)], float)


def test_lead_tol_must_stay_below_the_wire_radius():
    with pytest.raises(ValueError):
        leads(R3, N3, STOCK_PTS, None, 3.5, LeadRules(clearance=10.0, step=2.0, tol=3.5),
              part_sdf=box_sdf([200, 0, 0], [300, 10, 10]))


def test_lead_sampling_margin_finds_a_thin_wall_between_samples():
    """A 1 mm wall of the part stands where the lead passes, half way between two samples 10 mm apart."""
    wall = box_sdf([-5.5, -10.0, 0.0], [-4.5, 110.0, 51.0])          # its top 2.5 mm under the wire centre
    res = leads(R3, N3, STOCK_PTS, None, 3.5, LeadRules(clearance=10.0, step=10.0, tol=0.0), part_sdf=wall)
    assert res.refusal is not None and res.refusal.code == "lead_gouges_part"


def test_lead_through_the_fixture_is_refused():
    fix = box_sdf([-60.0, -10.0, 0.0], [-40.0, 110.0, 60.0])        # a clamp the lead-in would cut into
    res = leads(R3, N3, STOCK_PTS, None, 3.5, LeadRules(clearance=10.0, step=2.0, tol=0.0),
                part_sdf=box_sdf([200, 0, 0], [300, 10, 10]), fixture_sdf=fix)
    assert res.refusal is not None and res.refusal.code == "lead_hits_fixture"


# ---------------------------------------------------------------- 5. chord sag between rulings

def test_wire_chord_between_coarse_rulings_on_a_cylinder_sags_into_the_part():
    from lithocam.wireplan.sweep import chord_sag
    r = 100.0
    bow = Bow(span=(-0.1, 0.1), depth=0.25, end_margins=(0.02, 0.02), wire_radius=0.0035)

    def poses(n):
        out = []
        for a in np.linspace(0.0, math.pi / 4, n):
            p0 = np.array([r * math.cos(a), r * math.sin(a), 0.0])
            nn = np.array([math.cos(a), math.sin(a), 0.0])
            T = pose(p0 * 1e-3, (p0 + [0, 0, 60.0]) * 1e-3, nn, 0.0, 0.0, bow)
            T[:3, 3] /= 1e-3
            out.append(T)
        return out
    bow_mm = (bow.span[0] / 1e-3, bow.span[1] / 1e-3, bow.depth / 1e-3)
    from lithocam.wireplan._common import mesh_sdf
    th = np.linspace(0, 2 * math.pi, 241)[:-1]                       # the cylinder as a fine mesh (exact distance)
    ring0 = np.c_[r * np.cos(th), r * np.sin(th), np.zeros(len(th))]
    V = np.vstack([ring0, ring0 + [0, 0, 60.0], [[0, 0, 0], [0, 0, 60.0]]])
    m = len(th)
    F = [[i, (i + 1) % m, m + (i + 1) % m] for i in range(m)] + [[i, m + (i + 1) % m, m + i] for i in range(m)]
    F += [[2 * m, (i + 1) % m, i] for i in range(m)] + [[2 * m + 1, m + i, m + (i + 1) % m] for i in range(m)]
    part = mesh_sdf(V, np.array(F))
    coarse = chord_sag(poses(4), bow_mm, part, 3.5, sag_tol=1.0, step=1.0)
    assert not coarse["ok"] and coarse["depth"] > 1.0                 # 15 degree steps: the wire dips into the part
    fine = chord_sag(poses(46), bow_mm, part, 3.5, sag_tol=1.0, step=1.0)
    assert fine["ok"]
    with pytest.raises(ValueError):
        chord_sag(poses(4), bow_mm, part, 3.5, sag_tol=0.5, step=1.0)  # margin 0.71 above the tolerance


# ---------------------------------------------------------------- 6. fixture frame, no silent default

def test_table_top_has_no_default_and_no_fixture_is_refused_unless_allowed():
    from lithocam.wireplan.pipeline import CellData
    from test_wireplan_pipeline import _toy_cell
    with pytest.raises(TypeError):
        CellData(ik=None, in_collision=None, work=np.eye(4), units=1e-3, bow=None, bodies={}, wrist=(3, 4, 5))
    from lithocam.wireplan.groups import adjacency_from_json
    from lithocam.wireplan.pipeline import run
    from test_wireplan_pipeline import PARAMS, STOCK, SUPPORT
    from wireplan_shapes import prism
    cell = _toy_cell(1.3)
    cell.fixture_sdf = None
    cell.allow_no_fixture = False
    rep, adj = prism(4, radius=70.0, height=200.0, z0=50.0)
    plan = run(rep, adjacency_from_json(adj), STOCK, SUPPORT, cell, PARAMS)
    assert "fixture_not_checked" in [r.code for r in plan.refusals]
    assert plan.to_dict()["flags"]["fixture_not_checked"]


def test_a_world_fixture_turns_against_the_table():
    from lithocam.wireplan.pipeline import fixture_at
    from lithocam.wireplan.table import TableAxis
    post = box_sdf([200, -10, 0], [220, 10, 100])                     # a post fixed in the cell at +x
    f90 = fixture_at(post, "world", TableAxis((0, 0, 0), (0, 0, 1)), 90.0)
    # with the part turned +90 degrees, the post sits at -y of the part frame
    assert f90(np.array([[0.0, -210.0, 50.0]]))[0] < 0 < f90(np.array([[210.0, 0.0, 50.0]]))[0]
    assert fixture_at(post, "table", TableAxis((0, 0, 0), (0, 0, 1)), 90.0) is post


# ---------------------------------------------------------------- 7. the figure shows the plan's verdict

def test_figure_title_is_the_plans_verdict(tmp_path):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from lithocam.wireplan.figure import SweepFigureData, sweep_figure
    from test_wireplan_figure import _box
    part = _box([0, 0, 0], [100, 100, 100])
    stock = SdfStock.from_box([-20, -20, -20], [120, 120, 120], 5.0)
    poses = [_T([140.0, y, 50.0]) for y in np.linspace(-50, 150, 3)]
    R = np.array([[[100.0, y, 0.0], [100.0, y, 100.0]] for y in np.linspace(-50, 150, 3)])
    d = SweepFigureData("box", 0, "profile", 0.0, poses, R, np.tile([1.0, 0, 0], (3, 1)), 3.5,
                        {"block": BODY["block"] / 2}, stock, part, clearance=5.0, max_step=10.0, point_step=5.0,
                        plan_verdict="REFUSED: frame_near_stone (the plan's proof)", kerf_excess=0.0)
    info = sweep_figure(tmp_path / "f.png", d)
    assert info["verdict"] == "REFUSED: frame_near_stone (the plan's proof)"


# ---------------------------------------------------------------- 8, 9. table check on real plans, determinism

def _toy_plan():
    from lithocam.wireplan.groups import adjacency_from_json
    from lithocam.wireplan.pipeline import run
    from test_wireplan_pipeline import PARAMS, STOCK, SUPPORT, _toy_cell
    from wireplan_shapes import prism
    rep, adj = prism(4, radius=70.0, height=200.0, z0=50.0)
    return run(rep, adjacency_from_json(adj), STOCK, SUPPORT, _toy_cell(1.3), PARAMS)


def test_table_check_on_a_real_plan_and_on_a_broken_one():
    from lithocam.wireplan.pipeline import plan_table_check
    plan = _toy_plan()
    assert plan.table_check is None and plan_table_check(plan) is None
    rows = plan.plans[plan.order.order[0]].rulings
    rows[len(rows) // 2]["table_deg"] = (rows[0]["table_deg"] or 0.0) + 15.0     # a turn inside the cut
    ref = plan_table_check(plan)
    assert ref is not None and ref.code == "table_move_in_cut"


def test_the_plan_is_deterministic():
    a = json.dumps(_toy_plan().to_dict(), sort_keys=True)
    b = json.dumps(_toy_plan().to_dict(), sort_keys=True)
    assert a == b


def test_the_wire_itself_is_checked_against_the_table():
    from lithocam.wireplan.sweep import wire_band
    table = cylinder_sdf([0, 0, -40.0], [0, 0, 1], 300.0, 40.0)        # table top at z = 0
    bow_mm = (-200.0, 200.0, 250.0)

    def vertical_wire_at(z_mid):                                        # tool x (the wire) along z, wire at x = 150
        T = np.eye(4)
        T[:3, :3] = np.column_stack([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
        T[:3, 3] = [150.0 + 250.0, 0.0, z_mid]
        return T
    low = wire_band([vertical_wire_at(150.0), vertical_wire_at(160.0)], bow_mm, table, 3.5 + 0.71, 1.0)
    assert not low["ok"]                                                # the wire reaches down to z = -50
    high = wire_band([vertical_wire_at(260.0), vertical_wire_at(270.0)], bow_mm, table, 3.5 + 0.71, 1.0)
    assert high["ok"]
