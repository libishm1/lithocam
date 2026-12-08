# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Touch is a hit (orchestrator decision 2026-12-06, robot.TOUCH_TOL_MM): a pair not allowed to touch is in contact at
or under its clearance; with clearance 0, touching is a hit. The independent checker's relief finding
(qms/records/verify_findings/20261206T183914_relief_shank_touch): the cutter_body shank on the relief tile hull at
exact distance 0, Bullet 0.012 mm, called clear. Planted fault: the tolerance set to 0 brings the false clear back."""
import math
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tesseract_robotics")

import lithocam  # noqa: E402
from lithocam import cellscene, robot  # noqa: E402
from lithocam.studio import api, program, stock_guard  # noqa: E402
from lithocam.studio.planner import make_backend  # noqa: E402

# the finding's samples (record 23 and record 24 of the reproducer), UR10e, B8, relief at work (0.55, 0.15, 0.05)
Q_TOUCH = [[-0.051564732421874995, -1.6117371191406251, 2.284893322265625, -2.2439522031249997, -1.570796,
            -1.62236173046875],
           [-0.051564, -1.611724, 2.284881, -2.243953, -1.570796, -1.622361]]


@pytest.fixture(scope="module")
def relief(tmp_path_factory):
    """The checker's relief (BQS fixture: 32 px, B8; EXAMPLE values) in the planner's own cell."""
    d = tmp_path_factory.mktemp("relief")
    lib = str(Path(lithocam.__file__).resolve().parents[3] / "examples" / "data" / "temple_relief_tools.csv")
    s = api.Session("ur10e", material="granite", tool_library=lib)
    s.set_work_frame([0.55, 0.15, 0.05])
    x = np.linspace(-1.0, 1.0, 32)
    X, Y = np.meshgrid(x, x)
    np.savez(d / "relief.npz", heights=np.clip(1.0 - (X ** 2 + Y ** 2), 0.0, None) * 8.0,
             width_mm=np.float64(120.0), relief_mm=np.float64(8.0), base_mm=np.float64(20.0))
    s.load_part(str(d / "relief.npz"))
    be = make_backend(s.station, program.CELLS)
    errs, _ = cellscene.prepare(be, s.station)
    assert not errs, errs
    be.set_tool_mode("spindle")
    be.set_cutter(s._tool_map()["B8"])
    return be


def _pairs(cell, q, margin_data):
    """The contact pairs Bullet reports at q with these margins: {(a, b): distance mm}."""
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    m = cell.env.getDiscreteContactManager()
    m.setActiveCollisionObjects(cell.env.getActiveLinkNames())
    m.setCollisionMarginData(margin_data)
    cell._solver.setState(cell.joint_names, np.asarray(q, float))
    st = cell._solver.getState()
    m.setCollisionObjectsTransform(st.link_transforms)
    res = ContactResultMap()
    m.contactTest(res, ContactRequest(ContactTestType_ALL))
    v = ContactResultVector()
    res.flattenMoveResults(v)
    return {tuple(sorted((str(v[i].link_names[0]), str(v[i].link_names[1])))): 1000.0 * float(v[i].distance)
            for i in range(len(v))}


def test_margins_carry_the_touch_tolerance():
    """Every contact margin is the clearance plus TOUCH_TOL_M: the default (clearance 0) and a body-clearance pair."""
    # pinned at or over the discrete study's largest Bullet overestimate, 0.255 mm (docs/GPU.md, touch tolerance):
    # a smaller value goes back to a false clear on a touch (touch-is-hit audit, mutant 0.26 -> 0.02 survived)
    assert robot.TOUCH_TOL_MM >= 0.26
    assert math.isclose(robot.TOUCH_TOL_M, robot.TOUCH_TOL_MM / 1000.0)
    assert robot.TOUCH_TOL_MM < 1.0                # under the field proofs' MARGIN_MM and the GPU's 1 mm
    from lithocam import collfield
    assert robot.TOUCH_TOL_MM < collfield.MARGIN_MM
    c = robot.Cell("ur10e")
    c.obstacles.append("part")
    md = c.margin_data(0.0)
    assert math.isclose(md.getCollisionMargin("forearm_link", "anything"), robot.TOUCH_TOL_M, abs_tol=1e-12)
    assert math.isclose(c.margin_data(0.002).getCollisionMargin("a", "b"), 0.002 + robot.TOUCH_TOL_M,
                        abs_tol=1e-12)


def test_relief_shank_touch_is_a_hit(relief):
    """The finding's samples: a hit in the discrete, batched (certificates) and swept checks; only the shank against
    the part; the cutting part against the part stays allowed."""
    cell = relief.cell
    for q in Q_TOUCH:
        cell._mgr = None
        assert cell.in_collision(np.asarray(q)), "shank touching the relief must be a hit"
    assert relief.in_collision_many(np.asarray(Q_TOUCH)).all()
    assert relief.in_collision_swept(np.asarray(Q_TOUCH[0]), np.asarray(Q_TOUCH[1]))
    got = _pairs(cell, Q_TOUCH[0], cell.margin_data(0.0))
    assert set(got) == {("cutter_body", "part")}, got
    assert got[("cutter_body", "part")] < robot.TOUCH_TOL_MM
    # the cutting contact keeps working: cutter_tip against the part is in the allowed-collision matrix, never reported
    acm = cell.env.getAllowedCollisionMatrix()
    assert acm.isCollisionAllowed("cutter_tip", "part")
    assert ("cutter_tip", "part") not in _pairs(cell, Q_TOUCH[0], cell.margin_data(0.005))


def test_planted_fault_no_tolerance_calls_the_touch_clear(relief, monkeypatch):
    """Planted fault: without the tolerance (contact margin = clearance 0) Bullet calls the touching shank clear, the
    finding as reported. The fixed rule above turns the same sample into a hit."""
    cell = relief.cell
    monkeypatch.setattr(robot, "TOUCH_TOL_M", 0.0)
    monkeypatch.setattr(robot, "TOUCH_TOL_MM", 0.0)
    cell._mgr = None
    if cell.part_field is not None:
        cell.part_field.cache.clear()
    try:
        assert not cell.in_collision(np.asarray(Q_TOUCH[0])), "the planted fault must reproduce the false clear"
    finally:
        cell._mgr = None
        if cell.part_field is not None:
            cell.part_field.cache.clear()


def _base_point(cell):
    """The rearmost (least x) vertex of base_link's collision geometry, robot base frame (m)."""
    st = cell.env.getState()                         # each Tesseract object held while it is read
    lt = st.link_transforms
    T = lt["base_link"]
    L = np.array(T.matrix(), dtype=float)
    best = None
    link = cell.env.getLink("base_link")            # held: its collision elements live as long as it does
    cols = link.collision
    for j in range(len(cols)):
        c = cols[j]
        O = L @ np.asarray(c.origin.matrix())
        g = c.geometry
        v = g.getVertices()
        P = np.array([v[i] for i in range(len(v))], float).reshape(-1, 3) @ O[:3, :3].T + O[:3, 3]
        k = int(np.argmin(P[:, 0]))
        if best is None or P[k, 0] < best[0]:
            best = P[k]
    return best


@pytest.mark.parametrize("gap,clearance,hit", [(0.15, None, True), (5.0, None, False), (5.0, 30.0, True),
                                               (40.0, 30.0, False)])
def test_static_check_keeps_each_pair_clearance(gap, clearance, hit):
    """Touch-is-hit audit (S2): static_check used the bare tolerance, so a fixture 5 mm from base_link with an
    arm-pedestal clearance of 30 mm passed set-up. A 200 mm box behind the base, its face `gap` mm (exact) from the
    base's rearmost vertex: refused at or under the pair's clearance plus the tolerance, also at 0.15 mm with none."""
    st = program.Station(robot="kr120")
    be = make_backend(st, program.CELLS)
    p = _base_point(be.cell)
    C = np.eye(4)
    C[:3, 3] = [p[0] - gap / 1000.0 - 0.1, p[1], p[2]]
    O = np.linalg.inv(st.work_frame()) @ C
    st.fixtures = [{"name": "blk", "size_mm": [200, 200, 200],
                    "origin": {"xyz": (O[:3, 3] * 1000.0).tolist(), "rpy": [0, 0, 0]}}]
    st.body_clearance = None if clearance is None else {"arm": {"pedestal": clearance}}
    errs, _ = cellscene.prepare(be, st)
    assert bool(errs) is hit, errs
    if hit:
        assert "base_link" in errs[0] and "fixture_blk" in errs[0]


class _Margins(stock_guard.StockGuard):
    """A StockGuard reading the given (gap - clearance) margins (mm) for every pose and robot sample."""
    ARM_MOVE_MM, SWEPT_MAX = 5.0, 1000

    def __init__(self, m):
        self.m, self.checks, self.hit_count = float(m), 0, 0
        self.arm, self.arm_pad = types.SimpleNamespace(reach=np.ones(6)), 0.0

    def gaps_at(self, tips, axes):
        n = len(np.atleast_2d(tips))
        return np.full(n, self.m), np.full(n, self.m), np.zeros(n, int)

    def arm_gaps(self, Q, E, refine_below=None):
        n = len(np.atleast_2d(Q))
        return np.full(n, self.m), np.full(n, self.m), [""] * n

    def _table_reach(self):
        return 0.0


@pytest.mark.parametrize("m,hit", [(0.0, True), (-1e-9, True), (float("nan"), True), (1e-9, False)])
def test_stock_guard_touch_at_the_clearance_is_a_hit(m, hit):
    """Touch-is-hit audit (S2): StockGuard read a body exactly at its clearance (margin 0) as clear (>= 0). The pose
    check and the swept arm check now call it a hit (> 0 is clear); not a number stays a hit."""
    g = _Margins(m)
    up = np.array([[0.0, 0.0, 1.0]])
    assert bool(g._hits_at(np.zeros((1, 3)), up)[0]) is hit
    assert g._arm_swept(np.zeros(6), np.zeros(6), 0.0, 0.0) is hit


def test_cell_gaps_reads_the_touching_shank_at_or_under_zero(relief):
    """Touch-is-hit audit (S2): cell_gaps read Bullet's raw distance, +0.0123 mm for the shank touching the relief
    (exact 0). It now subtracts TOUCH_TOL_MM as the cell does: the touch reads at or under 0."""
    d, bl, ob = stock_guard.cell_gaps(relief.cell, np.asarray(Q_TOUCH[0])[None], band_mm=50.0)
    assert ob[0] == "part" and bl[0] == "cutter_body", (d, bl, ob)
    assert d[0] <= 0.0, d
