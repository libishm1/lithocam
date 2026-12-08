# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The stone present before a statue step and the rigid bodies checked against it (studio.stock_guard, planner round
9 block 1): the stock model's lower bound, the tool stack, the guard, the clearance per class, the per-sample gap,
and the regression of the round 8 worst samples (gap report of 2026-11-24)."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lithocam.studio import program, spindles
from lithocam.studio import stock_guard as SG

DATA = Path(__file__).parent / "data" / "round8_worst_samples.npz"


def _balls_distance(P, stone, origin, cell):
    """Brute force: signed distance of points P to the union of balls of radius h about the stone nodes (outside
    only; inside counts as <= 0)."""
    h = cell * math.sqrt(3.0) / 2
    N = origin + np.argwhere(stone) * cell
    d = np.linalg.norm(P[:, None, :] - N[None, :, :], axis=2).min(axis=1) - h
    return d


def _box_stock(cell=6.0):
    from lithocam.sdfstock import SdfStock
    st = SdfStock.from_box([-30, -20, 0], [30, 20, 50], cell)
    return st


def test_lower_bound_is_below_the_voxel_model_distance():
    st = _box_stock()
    m = SG.StockModel(st.sdf, st.origin, st.cell, st.band)
    rng = np.random.default_rng(1)
    P = rng.uniform([-120, -120, -80], [120, 120, 150], (3000, 3))
    lb = m.lower_bound(P)
    exact = _balls_distance(P, m.stone, m.origin, m.cell)
    assert np.all(lb <= exact + 1e-6)
    # not vacuous: far points get most of their distance
    far = exact > 40
    assert far.any() and np.all(lb[far] >= exact[far] - m.cell * math.sqrt(3.0))
    # stone nodes read inside
    assert np.all(m.lower_bound(m.origin + np.argwhere(m.stone)[:50] * m.cell) < 0)


def test_lower_bound_beyond_the_grid_and_the_band():
    st = _box_stock()
    m = SG.StockModel(st.sdf, st.origin, st.cell, st.band)
    P = np.array([[0.0, 0.0, 400.0], [0.0, 300.0, 25.0], [180.0, 0.0, 25.0]])
    exact = _balls_distance(P, m.stone, m.origin, m.cell)
    lb = m.lower_bound(P)
    assert np.all(lb <= exact + 1e-6)
    assert np.all(lb > 100.0)            # the clipped stock values (18 mm) are not the bound


def test_part_split_keeps_the_allowance_band():
    """The stone within the allowance of the part is the part grown by allowance + h (exact mesh distance)."""
    from lithocam import statue as S
    # a part: a box mesh 40 x 30 x 40 mm; the stock: the part grown by 3 mm, as stone nodes
    V = np.array([[x, y, z] for x in (-20, 20) for y in (-15, 15) for z in (0, 40)], float)
    F = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
                  [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
    from lithocam.sdfstock import SdfStock
    st = SdfStock.from_box([-23, -18, 0], [23, 18, 43], 3.0)
    m = SG.StockModel(st.sdf, st.origin, st.cell, st.band, part=(V, F), allowance=3.0)
    assert m.near_mm == pytest.approx(3.0 + m.h)
    P = np.array([[0.0, 0.0, 60.0], [40.0, 0.0, 20.0], [0.0, 0.0, 44.0]])
    lb = m.lower_bound(P, need=np.full(3, 100.0))
    # the part distance less allowance + h is an upper limit of the bound
    assert lb[0] <= 20.0 - m.near_mm + 1e-6 and lb[1] <= 20.0 - m.near_mm + 1e-6
    assert lb[2] < 0                     # 4 mm above the top: inside the grown part


def test_tool_stack_matches_the_spindle_and_tool_data():
    sp = spindles.preset("irb6700_example")
    tool = SimpleNamespace(id="B16", kind="BallEndMill", diameter=16.0, flute_length=40.0, shank_diameter=16.0,
                           stickout=80.0, holder_diameter=0.0, holder_length=0.0)
    bd = spindles.collision_cutter(tool, spindles.stickout(tool), 0.0, [])
    tcp = np.eye(4)
    tcp[2, 3] = (sp.collet_frame()[2, 3] + 80.0) / 1000.0
    st = SG.tool_stack(sp, bd, tcp)
    names = {s[0]: s for s in st}
    assert names["shank"][1] == "shank" and names["shank"][3:] == pytest.approx((40.0, 80.0))
    assert names["shank"][2] == pytest.approx(8.0)
    assert names["body"][1] == "spindle"
    assert max(s[4] for s in st) == pytest.approx(tcp[2, 3] * 1000.0)    # the plate ends at the flange
    off = tcp.copy()
    off[0, 3] = 0.01                     # a TCP off the spindle axis: not coaxial
    assert SG.tool_stack(sp, bd, off) is None


class _Free:
    """A collision backend that says free (what the round 8 cell said for the stone not cut yet)."""
    checks_collision = True
    table_axis = True
    e1 = 0.0

    def in_collision(self, q, e1=None):
        return False

    def in_collision_many(self, Q, e1=None, certify=True):
        return np.zeros(len(Q), bool)

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        return False


def _robot(tcp):
    r = program.load_robot("irb6700")
    r.tcp_offset = np.asarray(tcp, float)
    return r


def _guard_for(fix, prog, clearance=None):
    tools = json.loads(str(fix["tools"]))
    t = tools[str(fix[prog + "_tool"])]
    tool = SimpleNamespace(id=str(fix[prog + "_tool"]), kind=t["kind"], diameter=float(t["diameter"]),
                           flute_length=float(t["flute_length"]), shank_diameter=float(t["shank_diameter"]),
                           stickout=float(t["stickout"]), holder_diameter=0.0, holder_length=0.0)
    from lithocam import statue as S
    ext = str(fix[prog + "_ext"])
    segs = S.parse_extension(ext) if ext.strip() else []
    sp = spindles.preset(str(fix["spindle"]))
    bd = spindles.collision_cutter(tool, spindles.stickout(tool), float(fix[prog + "_ext_mm"]), segs)
    stack = SG.tool_stack(sp, bd, fix[prog + "_tcp"])
    stone = fix[prog + "_stone"]
    sdf = np.where(stone, -1.0, 1.0).astype(np.float32)
    m = SG.StockModel(sdf, fix[prog + "_origin"], float(fix[prog + "_cell"]))
    robot = _robot(fix[prog + "_tcp"])
    return SG.StockGuard(_Free(), robot, fix["work"], np.eye(4), 0.0, m, stack, clearance or {}), robot


@pytest.mark.parametrize("prog", ["Finish", "Detail"])
def test_round8_worst_samples_are_refused(prog):
    """Regression (gap report 2026-11-24): Finish sample 28254 (spindle body 0.35 mm from the finished surface,
    rough stock still there) and Detail sample 241931 (0.09 mm from stone no cut passes over) were posted in round 8:
    the planner's check (the cell, against the finished part) said free. With the stone present they are refused."""
    fix = np.load(DATA, allow_pickle=False)
    g, robot = _guard_for(fix, prog)
    q, e = fix[prog + "_q"], float(fix[prog + "_e1"])
    assert not g.inner.in_collision(q, e)              # what the round 8 cell answered
    assert g.in_collision(q, e)                         # the stone present: refused
    assert g.in_collision_many(np.asarray([q]), np.asarray([e]))[0]
    tips, axes = g._part_poses_many(robot.tcp_many(np.asarray([q])), np.asarray([e]))
    _, gap, body = g.gaps_at(tips, axes)
    assert gap[0] < 0 and g.stack[body[0]][1] in ("spindle", "holder", "shank")


def test_clearance_per_class_refuses_closer_than_set():
    """A body clear of the stone by a few mm passes with no clearance and is refused with a larger one."""
    st = _box_stock(4.0)
    m = SG.StockModel(st.sdf, st.origin, st.cell, st.band)
    stack = [("shank", "shank", 8.0, 40.0, 80.0), ("body", "spindle", 40.0, 80.0, 200.0)]

    class G(SG.StockGuard):
        pass
    g = G(_Free(), SimpleNamespace(dof=6), np.eye(4), np.eye(4), 0.0, m, stack, {})
    # tool axis pointing up (+z), the tip 5 mm under the stock top level: the shank (from 40 mm up) is the nearest body
    tips = np.array([[0.0, 0.0, 50.0 + 20.0 - 40.0 + 15.0]])
    axes = np.array([[0.0, 0.0, 1.0]])
    _, gap, _ = g.gaps_at(tips, axes)
    assert 0 < gap[0] < 40
    # a body under its clearance is read again as its exact cylinder (O72): the gap a large clearance reads
    gap = G(_Free(), SimpleNamespace(dof=6), np.eye(4), np.eye(4), 0.0, m, stack, {"shank": 1000.0}).body_gaps(
        tips, axes)[:, 0]
    assert 0 < gap[0] < 40
    g2 = G(_Free(), SimpleNamespace(dof=6), np.eye(4), np.eye(4), 0.0, m, stack, {"shank": float(gap[0]) + 1.0})
    m2, _, _ = g2.gaps_at(tips, axes)
    assert m2[0] < 0                    # closer than its class clearance: refused
    g3 = G(_Free(), SimpleNamespace(dof=6), np.eye(4), np.eye(4), 0.0, m, stack, {"spindle": 1.0})
    assert g3.gaps_at(tips, axes)[0][0] >= 0     # another class's clearance does not touch the shank


def test_step_ref_finds_the_roughing_chain_before_the_step():
    rough = {"tool": "R20", "setups": "0,50; 180,50", "stepdown": 25.0, "stepover": 16.0, "allowance": 3.0,
             "stock_cell": 6.0, "spindle": "irb6700_example", "table_radius": 478.0, "table_height": 40.0,
             "clearance": 20.0, "facing_deg": -180.0}
    P1 = program.Program("Rough", [program.Step("statue_rough", dict(rough, index=0)),
                                   program.Step("statue_rough", dict(rough, index=1))])
    P2 = program.Program("Finish", [program.Step("statue_finish5", {"tool": "B16"})])
    st = program.Station(programs=[P1, P2])
    ref = SG.step_ref(st, P2, 0, "statue_finish5")
    assert ref["rough"]["allowance"] == 3.0 and ref["setups"] == 2
    assert SG.step_ref(st, P2, 0, "movej") is None
    # a setup of the chain not before the step: not modelled, with the reason
    st2 = program.Station(programs=[program.Program("Rough", [P1.steps[0]]), P2])
    assert "not all before it" in SG.step_ref(st2, P2, 0, "statue_finish5")["why"]
    st3 = program.Station(programs=[P2])
    assert SG.step_ref(st3, P2, 0, "statue_finish5") == {"why": "no roughing step before it"}


def test_body_gaps_reach_the_result_file(tmp_path):
    from lithocam.studio import result
    st = program.Station()
    prog = program.Program("P", [program.Step("comment", {"text": "x"})])
    seg = program.Segment(0, "x", np.zeros((3, 6)), np.zeros(3, bool), np.ones(3, bool), np.zeros((3, 3)))
    gaps = {"stock": np.array([5.0, np.inf, -1.0], np.float32), "part": np.full(3, np.inf, np.float32),
            "table": np.full(3, np.inf, np.float32), "stock_body": np.array([0, -1, 1], np.int16),
            "part_body": np.full(3, -1, np.int16), "table_body": np.full(3, -1, np.int16),
            "need": np.zeros(3, np.float32), "names": ["B16 body", "link_6"], "summary": {"least_stock": {"mm": -1.0}}}
    ex = program.Expansion([seg], [], [], key="k", collisions=True, body_gaps=gaps,
                           cell_warnings=["w"])
    p = result.save(tmp_path / "r.lcr.npz", st, prog, ex)
    z = np.load(p)
    assert z["gap_stock_mm"].tolist()[0] == 5.0 and z["gap_stock_body"].tolist() == [0, -1, 1]
    back = result.load(p)
    assert back.header["body_gaps"]["names"] == ["B16 body", "link_6"]
    assert back.expansion.cell_warnings == ["w"]
    assert back.expansion.body_gaps["stock"][2] == pytest.approx(-1.0)


# ------------------------------------------------------------------------------------------------ review 2026-11-28
def test_a_one_mm_fin_between_nodes_is_stone():
    """Review item 3: a 1 mm oblique stone fin on a 2.5 mm grid has no node with a value of 0 or less; a node value
    is a lower bound, so the nodes under h count as stone and an r5 shank through the fin is refused."""
    cell = 2.5
    n = np.array([1.0, 1.0, 0.0]) / math.sqrt(2)
    X = np.stack(np.meshgrid(*[np.arange(40)] * 3, indexing="ij"), -1).astype(float) * cell
    c0 = 50.0 + 0.37 * cell / math.sqrt(2)
    sdf = np.abs(X @ n - c0) - 0.5
    assert int((sdf <= 0).sum()) == 0                     # no node inside the fin
    m = SG.StockModel(sdf, np.zeros(3), cell, band=3.0)
    p = np.array([45.0, 0.0, 0.0])
    p = p + n * (c0 - p @ n) + np.array([0.0, 0.0, 50.0])
    assert m.lower_bound(p[None])[0] <= 0.0
    g = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, m, [("shank", "shank", 5.0, 40.0, 80.0)], {"shank": 0.0})
    mm, gap, b = g.gaps_at((p - np.array([0.0, 0.0, 60.0]))[None], np.array([[0, 0, 1.0]]))
    assert mm[0] < 0                                       # refused (9163c45: clear)


def _rough_programs():
    rough = {"tool": "R20", "setups": "0,50", "stepdown": 25.0, "stepover": 16.0, "allowance": 3.0,
             "stock_cell": 6.0, "spindle": "irb6700_example", "table_radius": 478.0, "table_height": 40.0,
             "clearance": 20.0, "facing_deg": -180.0}
    P1 = program.Program("Rough", [program.Step("statue_rough", dict(rough, index=0))])
    P2 = program.Program("Finish", [program.Step("statue_finish5", {"tool": "B16"})])
    return P1, P2, program.Station(programs=[P1, P2])


def test_a_finish_step_is_refused_when_its_roughing_left_samples_out(monkeypatch):
    """Review item 2: the stone model carves the roughing as generated; a roughing program planned with samples
    left out leaves more stone, so its finishing steps are refused; one not planned here gets a warning."""
    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    P1, P2, st = _rough_programs()
    assert SG.rough_refusal(SG.step_ref(st, P2, 0, "statue_finish5"))[0] == "rough_not_checked"
    SG.record_rough(P1, st, unreachable=0, errors=0)
    assert SG.rough_refusal(SG.step_ref(st, P2, 0, "statue_finish5")) is None
    SG.record_rough(P1, st, unreachable=12, errors=0)
    flag, kw = SG.rough_refusal(SG.step_ref(st, P2, 0, "statue_finish5"))
    assert flag == "rough_left_out" and kw["samples"] == 12 and "Rough" in kw["programs"]
    assert "not posted" in program._cell_limits.warning_text(flag, step=1, **kw)


def test_measure_marks_skipped_samples_apart_from_far_ones():
    """Review item 6: a sample the measure skips is NaN (not measured); inf stays farther than the band."""
    st = program.Station(programs=[])
    st.spindle_model = lambda: None
    prog = program.Program("P", [program.Step("movej", {})])
    seg = program.Segment(0, "x", np.zeros((3, 6)), np.zeros(3, bool), np.ones(3, bool), np.zeros((3, 3)),
                          np.eye(4), "nope")
    got = SG.measure(st, SimpleNamespace(tcp_offset=np.eye(4)), prog, {}, None,
                     SimpleNamespace(checks_collision=True), [seg])
    assert np.isnan(got["stock"]).all() and np.isnan(got["part"]).all()
    assert got["summary"]["under_clearance"] == 0 and "least_stock" not in got["summary"]


# ------------------------------------------------------------------------------------------------ re-verify 2026-11-28
def test_the_roughing_record_counts_left_out_cuts_and_travels_with_the_result(monkeypatch, tmp_path):
    """Re-verify item 2: dropped points, trimmed moves and empty steps count as left out; the record is saved with
    the result file and registered again when another session loads it."""
    from lithocam.studio import result
    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    P1, P2, st = _rough_programs()
    rec = SG.record_rough(P1, st, unreachable=0, errors=0, left_out=4)
    flag, kw = SG.rough_refusal(SG.step_ref(st, P2, 0, "statue_finish5"))
    assert flag == "rough_left_out" and kw["samples"] == 4
    seg = program.Segment(0, "x", np.zeros((2, 6)), np.zeros(2, bool), np.ones(2, bool), np.zeros((2, 3)))
    ex = program.Expansion([seg], [], [], key="k", collisions=True, rough_record=rec)
    p = result.save(tmp_path / "r.lcr.npz", st, P1, ex)
    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    back = result.load(p)
    assert back.expansion.rough_record["left_out"] == 4 and SG.ROUGH_STATE["Rough"]["left_out"] == 4


def test_without_a_roughing_record_the_finish_step_is_refused_unless_allowed(monkeypatch):
    """Re-verify item 2: no record of the roughing as planned refuses the step; the station flag posts it against
    the roughing as generated, with a warning for the header."""
    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    P1, P2, st = _rough_programs()
    ref = SG.step_ref(st, P2, 0, "statue_finish5")
    flag, kw = SG.rough_refusal(ref)
    assert flag == "rough_not_checked" and "not posted" in program._cell_limits.warning_text(flag, step=1, **kw)
    assert SG.rough_refusal(ref, allow_unchecked=True)[0] == "rough_unchecked_allowed"


def test_nan_reads_as_not_clear():
    """Re-verify item 6: a NaN stock model is refused at build time; a NaN pose is a hit; a NaN gap stays NaN."""
    sdf = np.full((6, 6, 6), 10.0, np.float32)
    sdf[2, 2, 2] = np.nan
    with pytest.raises(SG.StockModelError):
        SG.StockModel(sdf, np.zeros(3), 2.5, band=3.0)
    m = SG.StockModel(np.full((6, 6, 6), 10.0, np.float32), np.zeros(3), 2.5, band=3.0)
    g = SG.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, m, [("shank", "shank", 5.0, 40.0, 80.0)], {"shank": 0.0})
    assert g._hits_at(np.array([[np.nan, 0.0, 0.0]]), np.array([[0, 0, 1.0]]))[0]
    v = SG.in_band(np.array([np.nan, 3.0, 1e6]))
    assert np.isnan(v[0]) and v[1] == 3.0 and np.isinf(v[2])
