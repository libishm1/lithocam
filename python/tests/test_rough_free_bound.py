# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The free distance the roughing leaves in the planner's stock (statue.SweptBoxes and rough_setup, planner round 10):
a cleared node carries a lower bound of its distance to stone, so the stone model of studio.stock_guard sees a roughed
pocket as free, and a stone fin the roughing leaves between two rows is still stone. Until 895be92 every cleared node
carried half a cell, under the half cell diagonal that the review of 2026-11-28 counts as stone: the stone present was
the whole blank."""
import math

import numpy as np

from lithocam import statue as S
from lithocam.sdfstock import SdfStock
from lithocam.studio import stock_guard as SG

BLANK = ([-100.0, -100.0, 0.0], [100.0, 100.0, 120.0])
RHO, FLUTE = 10.0, 45.0


def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    F = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                  [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    return V, F


def _rough(part, stepover=16.0, cell=6.0):
    """A flat D20 tool from above on the 200 x 200 x 120 blank: (stock, moves)."""
    V, F = part
    st = SdfStock.from_box(BLANK[0], BLANK[1], cell)
    cutter = S.Cutter("flat", RHO, RHO, FLUTE, RHO, 80.0)
    ax = np.array([0.0, 0.0, 1.0])
    r = S.rough_setup(V, F, S.Setup(0.0, 0.0, ax, S.frame_z(ax)), st, cutter, 25.0, stepover, 3.0, 20.0, cell)
    return st, r.moves


def _pocket_part():
    """A floor with two walls: a pocket 140 mm wide between them, open along y."""
    return S.merge_meshes(_box([-100, -100, 0], [100, 100, 20]), _box([-100, -100, 0], [-70, 100, 120]),
                          _box([70, -100, 0], [100, 100, 120]))


def _swept(X, moves):
    """Points X inside the volume the cutting moves sweep: the flat tool (radius RHO, flutes FLUTE) along every
    feed move at one height. Brute force from the moves; plunges are left out (they sweep inside these)."""
    out = np.zeros(len(X), bool)
    for a, b in zip(moves, moves[1:]):
        p, q = np.asarray(a[1], float), np.asarray(b[1], float)
        if b[0] != "feed" or abs(p[2] - q[2]) > 1e-9:
            continue
        d = q[:2] - p[:2]
        L2 = float(d @ d)
        t = np.clip(((X[:, :2] - p[:2]) @ d) / L2, 0.0, 1.0) if L2 > 0 else np.zeros(len(X))
        r = np.linalg.norm(X[:, :2] - (p[:2] + t[:, None] * d), axis=1)
        out |= (r <= RHO) & (X[:, 2] >= p[2]) & (X[:, 2] <= p[2] + FLUTE)
    return out


def test_a_roughed_pocket_reads_free_at_a_6_mm_cell():
    """The middle of a roughed pocket is far from stone in the stone model and a tool holder stands in it at
    10 mm clearance; the walls and the stone under the last level stay stone (895be92: the pocket read as stone)."""
    st, moves = _rough(_pocket_part())
    assert np.isfinite(st.sdf).all()
    m = SG.StockModel(st.sdf, st.origin, st.cell, st.band)
    lowest = min(float(mv[1][2]) for mv in moves if mv[0] == "feed")
    P = np.array([[0.0, 0.0, 80.0], [-85.0, 0.0, 80.0], [85.0, 0.0, 80.0], [0.0, 0.0, lowest - 8.0]])
    lb = m.lower_bound(P)
    assert lb[0] >= 10.0
    assert np.all(lb[1:] < 0)
    g = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, m, [("holder", "holder", 12.0, 30.0, 150.0)],
                      {"holder": 10.0})
    mm, gap, _ = g.gaps_at(np.array([[0.0, 0.0, lowest + 25.0], [-70.0, 0.0, lowest + 25.0]]),
                           np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]))
    assert mm[0] >= 0 and gap[0] >= 10.0          # in the pocket: clear by the clearance
    assert mm[1] < 0                              # in the wall: refused


def test_cleared_values_are_under_the_distance_to_the_stone_left():
    """A node's value is a lower bound of its distance to stone that is truly there: checked against the stone the
    cutting moves leave in the blank (points outside the swept volume, brute force from the moves)."""
    st, moves = _rough(_pocket_part())
    rng = np.random.default_rng(3)
    X = rng.uniform(BLANK[0], BLANK[1], (60000, 3))
    stone = X[~_swept(X, moves)]
    idx = np.argwhere(st.sdf > 0)
    N = st.origin + idx * st.cell
    val = st.sdf[tuple(idx.T)].astype(float)
    assert (val >= 10.0).sum() > 500              # not vacuous: the pocket holds nodes far from stone
    worst = -math.inf
    for a in range(0, len(N), 400):
        d = np.sqrt(((N[a:a + 400, None, :] - stone[None, :, :]) ** 2).sum(-1)).min(axis=1)
        worst = max(worst, float((val[a:a + 400] - d).max()))
    assert worst <= 1e-6
    # a node the footprint cleared that no swept box holds claims no free distance, and stays air for the planner
    zero = st.sdf == 0
    assert zero.any() and not (st.sdf[zero] < 0).any()


def test_a_fin_the_roughing_leaves_between_two_rows_is_stone():
    """Rows 24 mm apart with a 20 mm tool leave a 4 mm stone fin between them, thinner than the 6 mm cell. The
    footprint carve clears every node there; the values keep the fin: the stone model reads stone on it and a shank
    through it is refused."""
    st, moves = _rough(_box([-100, -100, 0], [100, 100, 20]), stepover=22.0)
    ys = sorted({round(float(mv[1][1]), 6) for mv in moves if mv[0] == "feed"})
    assert len(ys) > 3 and abs((ys[1] - ys[0]) - 24.0) < 1e-6
    z = max(float(mv[1][2]) for mv in moves if mv[0] == "feed") + 10.0
    y_fin = ys[2] + 12.0                                   # the plane midway between two rows
    X = np.array([[x, y_fin, z] for x in np.linspace(-60.0, 60.0, 25)])
    assert not _swept(X, moves).any()                      # stone is truly there
    assert int((st.sdf < 0)[tuple(np.rint((X - st.origin) / st.cell).astype(int).T)].sum()) == 0   # carved by sign
    m = SG.StockModel(st.sdf, st.origin, st.cell, st.band)
    assert np.all(m.lower_bound(X) <= 0.0)
    g = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, m, [("shank", "shank", 5.0, 0.0, 40.0)], {"shank": 0.0})
    mm, _, _ = g.gaps_at(np.array([[0.0, y_fin - 20.0, z]]), np.array([[0.0, 1.0, 0.0]]))
    assert mm[0] < 0


def test_swept_boxes_distance_is_exact_for_their_union():
    """SweptBoxes.depth against a brute-force distance to the outside of the boxes it holds, one level and two runs
    in one row: under the distance to the outside of the true sweep, and positive only inside it."""
    g = S.Grid2(np.array([0.0, 0.0]), 6.0, (30, 12))
    cut = np.zeros(g.shape, bool)
    cut[4:12, 6] = True
    cut[15:26, 6] = True
    bx = S.SweptBoxes(g, 3, [(0.0, cut)], RHO, FLUTE)
    assert bx.ok
    rng = np.random.default_rng(5)
    P = rng.uniform([0.0, 10.0, -5.0], [174.0, 62.0, 50.0], (4000, 3))
    d = bx.depth(P, 50.0)
    moves = [("rapid", np.array([24.0, 36.0, 0.0])), ("feed", np.array([66.0, 36.0, 0.0])),
             ("rapid", np.array([90.0, 36.0, 0.0])), ("feed", np.array([150.0, 36.0, 0.0]))]
    inside = _swept(P, moves)
    assert not (d[~inside] > 0).any() and (d > 5.0).sum() > 100
    Q = rng.uniform([0.0, 10.0, -5.0], [174.0, 62.0, 50.0], (40000, 3))
    out = Q[~_swept(Q, moves)]
    j = np.nonzero(d > 0)[0][:600]
    true = np.sqrt(((P[j, None, :] - out[None, :, :]) ** 2).sum(-1)).min(axis=1)
    assert np.all(d[j] <= true + 1e-6)
    assert bx.depth(np.array([[np.nan, 36.0, 10.0]]), 50.0)[0] == 0.0      # a NaN point has no free distance


# ------------------------------------------------------------------------------------------------ swept boxes beside the grid
def _rough_swept(part, stepover=16.0):
    """As _rough, with the setup's swept boxes for the stone model (RoughResult.swept)."""
    V, F = part
    st = SdfStock.from_box(BLANK[0], BLANK[1], 6.0)
    cutter = S.Cutter("flat", RHO, RHO, FLUTE, RHO, 80.0)
    ax = np.array([0.0, 0.0, 1.0])
    r = S.rough_setup(V, F, S.Setup(0.0, 0.0, ax, S.frame_z(ax)), st, cutter, 25.0, stepover, 3.0, 20.0, 6.0)
    return st, r


def test_a_body_point_in_a_roughed_pocket_reads_its_depth_in_the_posted_sweeps():
    """Beside the grid the stone model takes the depth of the point itself inside the boxes the posted roughing
    cuts sweep: near the pocket's wall the grid refuses (a stone node in the cell), the depth does not; the walls,
    the stone under the last level and the bound itself (against the stone the moves leave) stand."""
    st, r = _rough_swept(_pocket_part())
    grid = SG.StockModel(st.sdf, st.origin, st.cell, st.band)
    m = SG.StockModel(st.sdf, st.origin, st.cell, st.band, swept=[r.swept])
    lowest = min(float(mv[1][2]) for mv in r.moves if mv[0] == "feed")
    P = np.array([[30.0, -8.0, 104.0], [-85.0, 0.0, 80.0], [0.0, 0.0, lowest - 8.0]])
    need = np.full(len(P), 10.0)
    assert grid.lower_bound(P, need)[0] < 10.0 <= m.lower_bound(P, need)[0]
    assert np.all(m.lower_bound(P, need)[1:] < 0)
    assert np.array_equal(m.lower_bound(P), grid.lower_bound(P))        # without a need nothing is asked of the boxes
    rng = np.random.default_rng(11)
    X = rng.uniform(BLANK[0], BLANK[1], (60000, 3))
    stone = X[~_swept(X, r.moves)]
    Q = rng.uniform([-60.0, -90.0, lowest], [60.0, 90.0, 118.0], (500, 3))
    d = np.sqrt(((Q[:, None, :] - stone[None, :, :]) ** 2).sum(-1)).min(axis=1)
    depth = m.swept_depth(Q, 50.0)
    assert (depth > 5.0).sum() > 100 and np.all(depth <= d + 1e-6)


def test_a_fin_between_two_rows_stays_stone_with_the_swept_boxes():
    st, r = _rough_swept(_box([-100, -100, 0], [100, 100, 20]), stepover=22.0)
    ys = sorted({round(float(mv[1][1]), 6) for mv in r.moves if mv[0] == "feed"})
    z = max(float(mv[1][2]) for mv in r.moves if mv[0] == "feed") + 10.0
    y_fin = ys[2] + 12.0
    X = np.array([[x, y_fin, z] for x in np.linspace(-60.0, 60.0, 25)])
    m = SG.StockModel(st.sdf, st.origin, st.cell, st.band, swept=[r.swept])
    assert np.all(m.swept_depth(X, 50.0) == 0.0)
    assert np.all(m.lower_bound(X, np.full(len(X), 5.0)) <= 0.0)
    g = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, m, [("shank", "shank", 5.0, 0.0, 40.0)], {"shank": 0.0})
    mm, _, _ = g.gaps_at(np.array([[0.0, y_fin - 20.0, z]]), np.array([[0.0, 1.0, 0.0]]))
    assert mm[0] < 0


# ------------------------------------------------------------------------------------------------ credit per posted cut
def _as_planned(moves, not_reached=()):
    """The moves of a setup as a plan that reaches every move but `not_reached`: (moves, joints, ok)."""
    return moves, [np.zeros(6)] * len(moves), [k not in not_reached for k in range(len(moves))]


def _piece_moves(pieces):
    """The posted pieces as moves for _swept (a rapid to the start, a feed to the end)."""
    out = []
    for p in pieces:
        out += [("rapid", np.array(p[:3])), ("feed", np.array(p[3:]))]
    return out


def _top_row(r):
    """(index of the feed move, its row's y, the level's z) of a long row of the top level in the pocket's middle."""
    ztop = max(float(mv[1][2]) for mv in r.moves if mv[0] == "feed")
    best = None
    for k in range(1, len(r.moves)):
        a, b = r.moves[k - 1], r.moves[k]
        if b[0] == "feed" and abs(b[1][2] - ztop) < 1e-9 and abs(a[1][1] - b[1][1]) < 1e-9 and \
                abs(a[1][2] - ztop) < 1e-9 and abs(b[1][0] - a[1][0]) > 80.0 and abs(b[1][1]) < 40.0:
            best = (k, float(b[1][1]), ztop)
    assert best is not None
    return best


def test_a_left_out_cut_frees_no_stone_while_its_posted_neighbours_do(monkeypatch):
    """The stone model credits the roughing per posted cut (stock_guard.swept_of, statue_ops.rough_credit). A row of
    the top level whose end is not reached is in no posted piece: no point on its line reads free in the boxes,
    while the rows beside it, which are posted, read free as before. The credit stands on the record's posted
    list alone: a record that is not clean still credits its posted cuts (the roughing-record rule refuses the
    finishing step, as before), and a chain with no record, a record without the list, or a setup without an
    entry is credited nothing. The credit is under the distance to the stone the posted moves leave."""
    from lithocam.studio import program, statue_ops as SO
    st, r = _rough_swept(_pocket_part())
    k, y_row, ztop = _top_row(r)
    full = SO.rough_posted(*_as_planned(r.moves))
    part = SO.rough_posted(*_as_planned(r.moves, not_reached=(k,)))
    assert len(part) >= len(full) - 2 and part != full
    z = ztop + 22.0                                # over the reach of the level below (its flutes end at ztop + 20)
    # the row's line, away from its start: the tool reaches the start (the move before), so its disc there counts
    x_start = float(r.moves[k - 1][1][0])
    on_row = np.array([[x, y_row, z] for x in np.linspace(-40.0, 40.0, 9) if abs(x - x_start) > RHO + 6.0])
    assert len(on_row) >= 7
    beside = on_row + np.array([0.0, 16.0, 0.0])   # the next row's line
    c_full, c_part = SO.rough_credit(r, full), SO.rough_credit(r, part)
    for R_, bx in (c_full, c_part):
        assert np.allclose(R_, r.setup.frame)
    assert np.all(c_full[1].depth(on_row, 18.0) > 3.0) and np.all(c_full[1].depth(beside, 18.0) > 3.0)
    assert np.all(c_part[1].depth(on_row, 18.0) == 0.0)            # the left-out cut frees nothing
    assert np.all(c_part[1].depth(beside, 18.0) > 0.0)             # its posted neighbour does
    # a lower bound of what the posted moves removed: against the stone they leave, brute force
    rng = np.random.default_rng(17)
    X = rng.uniform(BLANK[0], BLANK[1], (60000, 3))
    stone = X[~_swept(X, _piece_moves(part))]
    Q = rng.uniform([-60.0, -90.0, 20.0], [60.0, 90.0, 118.0], (600, 3))
    dep = c_part[1].depth(Q, 50.0)
    d = np.sqrt(((Q[:, None, :] - stone[None, :, :]) ** 2).sum(-1)).min(axis=1)
    assert (dep > 5.0).sum() > 100 and np.all(dep <= d + 1e-6)
    # with every cut posted the credit is that of the cuts as generated, never more
    gen = r.swept[1].depth(Q, 50.0)
    cf = c_full[1].depth(Q, 50.0)
    assert np.all(cf <= gen + 1e-9) and np.mean(np.abs(cf - gen) < 1e-9) > 0.95

    # through the roughing record: the posted list decides, not the counts
    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    rough = {"tool": "R20", "setups": "0,0; 0,50", "stepdown": 25.0, "stepover": 16.0, "allowance": 3.0,
             "stock_cell": 6.0, "spindle": "irb6700_example", "table_radius": 478.0, "table_height": 40.0,
             "clearance": 20.0, "facing_deg": -180.0}
    P1 = program.Program("Rough", [program.Step("statue_rough", dict(rough, index=0)),
                                   program.Step("statue_rough", dict(rough, index=1))])
    P2 = program.Program("Finish", [program.Step("statue_finish5", {"tool": "B16"})])
    stn = program.Station(programs=[P1, P2])
    res = [r, r]

    def credit():
        ref = SG.step_ref(stn, P2, 0, "statue_finish5")
        return ref, SG.swept_of(ref, res)
    assert credit()[1] == []                                                   # no record
    SG.record_rough(P1, stn, unreachable=0, errors=0)
    assert credit()[1] == []                                                   # a record without the posted list
    SG.record_rough(P1, stn, unreachable=0, errors=0, cuts={"1": {"posted": [], "left": [], "drop": []}})
    assert credit()[1] == []                                                   # nothing posted
    for kw in ({"unreachable": 0, "errors": 0, "left_out": 0}, {"unreachable": 3, "errors": 1, "left_out": 7}):
        SG.record_rough(P1, stn, cuts={"0": {"posted": part, "left": [], "drop": []}}, **kw)
        ref, sw = credit()
        assert len(sw) == 1                                                    # setup 0 alone: setup 1 has no entry
        assert np.all(sw[0][1].depth(on_row, 18.0) == 0.0) and np.all(sw[0][1].depth(beside, 18.0) > 0.0)
        assert (SG.rough_refusal(ref) is None) == (kw["left_out"] == 0)        # the rule is asked as before
    m = SG.StockModel(st.sdf, st.origin, st.cell, st.band, swept=sw)
    assert np.all(m.swept_depth(on_row, 18.0) == 0.0)


def test_a_posted_piece_under_a_dropped_run_frees_no_stone(monkeypatch):
    """stock_guard.swept_of leaves out every posted piece a dropped run lies on (rough_cut_report "drop": a run of
    cuts that hangs on a move the plan does not post), as cut_solids does: the credit is that of the other pieces,
    exactly, and under the distance to the stone they leave (brute force). A dropped run that is not a number frees
    nothing of its setup."""
    from lithocam.studio import program, statue_ops as SO
    st, r = _rough_swept(_pocket_part())
    k, y_row, ztop = _top_row(r)
    full = SO.rough_posted(*_as_planned(r.moves))
    on = [p for p in full if abs(p[1] - y_row) < 1e-6 and abs(p[4] - y_row) < 1e-6 and abs(p[2] - ztop) < 1e-6
          and abs(p[5] - ztop) < 1e-6 and abs(p[3] - p[0]) > 1.0]
    assert on
    drop = [list(np.r_[np.add(3 * np.array(p[:3]), p[3:]) / 4, np.add(np.array(p[:3]), 3 * np.array(p[3:])) / 4])
            for p in on]                                     # the middle half of each piece on the row: a sub-run
    rest = [p for p in full if p not in on]
    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    rough = {"tool": "R20", "setups": "0,0", "stepdown": 25.0, "stepover": 16.0, "allowance": 3.0,
             "stock_cell": 6.0, "spindle": "irb6700_example", "table_radius": 478.0, "table_height": 40.0,
             "clearance": 20.0, "facing_deg": -180.0}
    P1 = program.Program("Rough", [program.Step("statue_rough", dict(rough, index=0))])
    P2 = program.Program("Finish", [program.Step("statue_finish5", {"tool": "B16"})])
    stn = program.Station(programs=[P1, P2])
    rng = np.random.default_rng(23)
    Q = rng.uniform([-60.0, -90.0, 20.0], [60.0, 90.0, 118.0], (600, 3))
    z = ztop + 22.0
    x_ends = [float(v) for p in on for v in (p[0], p[3])]
    on_row = np.array([[x, y_row, z] for x in np.linspace(-40.0, 40.0, 9)
                       if min(abs(x - v) for v in x_ends) > RHO + 6.0])
    assert len(on_row) >= 4
    SG.record_rough(P1, stn, unreachable=0, errors=0, cuts={"0": {"posted": full, "left": [], "drop": drop}})
    sw = SG.swept_of(SG.step_ref(stn, P2, 0, "statue_finish5"), [r])
    assert len(sw) == 1
    dep = sw[0][1].depth(Q, 50.0)
    assert np.array_equal(dep, SO.rough_credit(r, rest)[1].depth(Q, 50.0))
    assert np.all(sw[0][1].depth(on_row, 18.0) == 0.0)
    assert np.all(SO.rough_credit(r, full)[1].depth(on_row, 18.0) > 3.0)      # the dropped row did count before
    X = rng.uniform(BLANK[0], BLANK[1], (60000, 3))
    stone = X[~_swept(X, _piece_moves(rest))]
    d = np.sqrt(((Q[:, None, :] - stone[None, :, :]) ** 2).sum(-1)).min(axis=1)
    assert (dep > 5.0).sum() > 100 and np.all(dep <= d + 1e-6)
    bad = [list(drop[0][:5]) + [float("nan")]]
    SG.record_rough(P1, stn, unreachable=0, errors=0, cuts={"0": {"posted": full, "left": [], "drop": bad}})
    assert SG.swept_of(SG.step_ref(stn, P2, 0, "statue_finish5"), [r]) == []


def test_posted_pieces_cover_only_what_one_run_travels():
    """statue_ops.rough_cover: a pixel counts when its centre lies on a posted piece along its row at its level;
    two pixels side by side stay covered together only when one unbroken run holds both; a piece beside the row,
    at another height or not along the row covers nothing; a value that is not a number covers nothing."""
    from lithocam.studio import statue_ops as SO
    g = S.Grid2(np.array([0.0, 0.0]), 6.0, (30, 13))
    rows = 3
    cut = np.zeros((30, 5), bool)
    cut[2:26, 2] = True                                    # the row at y = 36
    rc = (g, rows, [(50.0, cut), (25.0, cut.copy())], RHO, FLUTE, 0.0)
    I = np.eye(3)

    def cov(pieces, level=0):
        return np.nonzero(SO.rough_cover(rc, I, pieces)[level][:, 2])[0].tolist()
    assert cov([[12.0, 36.0, 50.0, 60.0, 36.0, 50.0]]) == list(range(2, 11))
    assert cov([[60.0, 36.0, 50.0, 12.0, 36.0, 50.0]]) == list(range(2, 11))               # either direction
    assert cov([[13.0, 36.0, 50.0, 59.0, 36.0, 50.0]]) == list(range(3, 10))               # centres inside only
    assert cov([[12.0, 36.0, 50.0, 36.0, 36.0, 50.0], [36.0, 36.0, 50.0, 60.0, 36.0, 50.0]]) == list(range(2, 11))
    # two runs that do not meet: the pixel at the second run's start is given up, so no run joins them
    two = cov([[12.0, 36.0, 50.0, 36.0, 36.0, 50.0], [42.0, 36.0, 50.0, 60.0, 36.0, 50.0]])
    assert two == [2, 3, 4, 5, 6, 8, 9, 10]
    assert cov([[48.0, 36.0, 50.0, 48.0, 36.0, 50.0]]) == [8]                              # a reached point
    assert cov([[0.0, 36.0, 50.0, 6.0, 36.0, 50.0]]) == []                                 # not a generated cut pixel
    for bad in ([12.0, 36.5, 50.0, 60.0, 36.5, 50.0], [12.0, 36.0, 50.5, 60.0, 36.0, 50.5],
                [13.0, 36.0, 50.0, 60.0, 37.0, 50.0], [13.0, 36.0, 50.0, 60.0, 36.0, 51.0],
                [12.0, 42.0, 50.0, 60.0, 42.0, 50.0], [np.nan, 36.0, 50.0, 60.0, 36.0, 50.0],
                [12.0, 36.0, np.nan, 60.0, 36.0, 50.0], [12.0, 36.0, 50.0, np.inf, 36.0, 50.0]):
        assert cov([bad]) == [], bad
    # a piece that leaves the row covers the pixel it ends on, and one that crosses the row at a pixel's centre
    # covers that pixel (the tool tip passes it), nothing else
    assert cov([[12.0, 36.0, 50.0, 60.0, 37.0, 50.0]]) == [2]
    assert cov([[12.0, 36.0, 50.0, 12.0, 36.0, 60.0]]) == [2]
    assert cov([[48.0, 18.0, 50.0, 48.0, 54.0, 50.0]]) == [8]
    assert cov([[47.0, 18.0, 50.0, 47.0, 54.0, 50.0]]) == []
    assert cov([[48.0, 18.0, 50.0, 48.0, 54.0, 51.0]]) == []
    # two levels whose flutes meet in height: a pixel pair that neither level travels is parted
    both = SO.rough_cover(rc, I, [[12.0, 36.0, 50.0, 36.0, 36.0, 50.0], [42.0, 36.0, 25.0, 60.0, 36.0, 25.0]])
    a, b = np.nonzero(both[0][:, 2])[0].tolist(), np.nonzero(both[1][:, 2])[0].tolist()
    assert a == [2, 3, 4, 5] and b == [7, 8, 9, 10]
    # a plan whose joints jump over the limit on a cut does not post that cut
    mv = [("rapid", np.array([12.0, 36.0, 60.0])), ("plunge", np.array([12.0, 36.0, 50.0])),
          ("feed", np.array([60.0, 36.0, 50.0])), ("feed", np.array([90.0, 36.0, 50.0]))]
    q = [np.zeros(6), np.zeros(6), np.zeros(6), np.full(6, 0.5)]
    assert SO.rough_posted(mv, q, [True] * 4) == [[12.0, 36.0, 50.0, 60.0, 36.0, 50.0]]
    assert SO.rough_posted(mv, [np.zeros(6)] * 4, [True, True, False, True]) == [
        [12.0, 36.0, 50.0, 12.0, 36.0, 50.0], [90.0, 36.0, 50.0, 90.0, 36.0, 50.0]]
    assert SO.rough_posted(mv, [np.zeros(6)] * 4, [True] * 4) == [[12.0, 36.0, 50.0, 90.0, 36.0, 50.0]]


def test_the_fin_stays_stone_with_the_credit_per_cut_and_nothing_unknown_reads_clear():
    """Rows 24 mm apart with a 20 mm tool leave a 4 mm fin (thinner than the cell). With every cut posted and
    credited per cut the fin still reads stone and a shank through it is refused; a posted list that holds a value
    that is not a number credits nothing, and a point that is not a number never reads clear."""
    from lithocam.studio import statue_ops as SO
    st, r = _rough_swept(_box([-100, -100, 0], [100, 100, 20]), stepover=22.0)
    ys = sorted({round(float(mv[1][1]), 6) for mv in r.moves if mv[0] == "feed"})
    z = max(float(mv[1][2]) for mv in r.moves if mv[0] == "feed") + 10.0
    y_fin = ys[2] + 12.0
    X = np.array([[x, y_fin, z] for x in np.linspace(-60.0, 60.0, 25)])
    pieces = SO.rough_posted(*_as_planned(r.moves))
    sw = SO.rough_credit(r, pieces)
    m = SG.StockModel(st.sdf, st.origin, st.cell, st.band, swept=[sw])
    assert np.all(m.swept_depth(X, 50.0) == 0.0)
    assert np.all(m.lower_bound(X, np.full(len(X), 5.0)) <= 0.0)
    assert m.swept_depth(np.array([[0.0, ys[2], z]]), 50.0)[0] > 3.0            # the row itself is free
    g = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, m, [("shank", "shank", 5.0, 0.0, 40.0)], {"shank": 0.0})
    mm, _, _ = g.gaps_at(np.array([[0.0, y_fin - 20.0, z]]), np.array([[0.0, 1.0, 0.0]]))
    assert mm[0] < 0
    bad = [list(p) for p in pieces]
    for p in bad:
        p[2] = float("nan")
    assert SO.rough_credit(r, bad) is None and SO.rough_credit(r, []) is None
    nanp = np.array([[np.nan, ys[2], z]])
    assert m.swept_depth(nanp, 50.0)[0] == 0.0
    with np.errstate(invalid="ignore"):
        assert not (m.lower_bound(nanp, np.array([5.0]))[0] >= 5.0)
