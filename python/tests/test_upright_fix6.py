# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Round 6 of the tool-upright fixes (lithocam_office/handoffs/tool_upright_round5_audit.md): the post validator's
live bypasses and surviving mutations M12, M13, M14. Each test fails with its fault planted back
(handoffs/tool_upright_fix6.md)."""
import math

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from cable_example import fixture_cable  # noqa: E402
from lithocam import post  # noqa: E402
from lithocam.studio import link_limits as LL, post_validator as PV, program, upright  # noqa: E402
from lithocam.studio.kinematics import axis_angle  # noqa: E402
from test_link_limits import FIELDS, UNWIND, tools  # noqa: E402,F401
from test_upright_fix4 import _after_cut, _undercut  # noqa: E402
from test_upright_fix5 import HOME, U, WIDE_CABLES, _Clear, _cell, _cut_from, _head, _mj, _ml, _stock_at, _why  # noqa: E402

R = post.Rec
D = np.radians



def _own_key(st):
    """The station key of the station's own program (C9: the post gate refuses a plan whose key is no program's of the
    station now); a station without a program gets Program1, as a new station has."""
    if not st.programs:
        st.programs = [program.Program("Program1")]
    return program.station_key(st, st.programs[0], False)


def _entered(st):
    """st with its cell data entered as a user would (merge audit S3, 2026-12-07: the gate tests below post for the
    machine again, not SIMULATION ONLY on a bare station): the same numbers, the EXAMPLE labels of the cable allowance,
    link-move limits and unwind replaced by the TEST fixture label; missing items filled by fixture_cable."""
    import json
    from cable_example import FIXTURE_NOTE

    def relabel(v):
        if isinstance(v, dict):
            return {k: relabel(x) for k, x in v.items() if not (k == "example" and x is True)}
        if isinstance(v, list):
            return [relabel(x) for x in v]
        if isinstance(v, str) and "example" in v.lower():
            return FIXTURE_NOTE
        return v
    for f in ("cable_allowance", "link_limits", "unwind", "safe_height_mm", "approach_mm"):
        if getattr(st, f, None) is not None:
            setattr(st, f, relabel(json.loads(json.dumps(getattr(st, f)))))
    return fixture_cable(st)

def _tool(st, tools, tid="W7"):  # noqa: F811
    return R("tool", {"id": tid, "tcp": np.asarray(st.tool_tcp(tools[tid])).tolist(), "upright": True})


# ------------------------------------------------------------------ finding 1: a missing TCP fails closed
@pytest.mark.parametrize("case", ["tool_without_tcp", "no_tool_record"])
def test_motions_without_a_tool_tcp_are_refused(tools, case):  # noqa: F811
    """A tool record without "tcp", or motions before any tool record with the spindle on: the upright rule, the
    wrist run and the configuration were skipped; a J5 flip, 255 deg on axis 1 and on axis 6 passed."""
    st, robot = _cell(tools)
    q0 = D([0.0, -80.0, 90.0, -100.0, -0.0005, -270.0])
    flip = q0.copy()
    flip[4] = -q0[4]
    mv, q = [_mj(q0), _mj(flip)], flip
    for d in ([85.0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 85.0]):
        for _ in range(3):
            q = q + D(d)
            mv.append(_mj(q))
    head = ([R("tool", {"id": "W7", "upright": True})] if case == "tool_without_tcp" else []) + \
        [R("spindle", {"rpm": 9000, "on": True})]
    why = _why(st, robot, head + mv)
    assert why is not None and "no tool record with a TCP" in why[0], why
    # a program with no tool, no drive on and no TCP on the robot (a calibration program, round 7 rule): read with
    # the flange, as before
    assert _why(st, program.load_robot("ur10e"), [_mj(q0), _mj(q0 + D([5.0, 0, 0, 0, 0, 0]))]) is None


# ------------------------------------------------------------------ finding 2: the transit end of a turn in place
def test_a_turn_in_place_ends_at_or_below_horizontal_on_its_transit_side(tools):  # noqa: F811
    """After a 110 deg undercut and its 20 mm retract, a turn in place to 150 deg from down passed both gates (the
    bound was the larger end). The transit end must be at or below horizontal; the turn to down posts."""
    st, robot, recs, T = _undercut(tools)
    st.link_limits = {"joint_speed_pct": 25.0, "max_travel_deg": 180.0, "note": "EXAMPLE"}
    st.unwind = FIELDS["unwind"]
    st.cable_allowance = WIDE_CABLES                     # EXAMPLE (round 7: the window on every record)
    p = (np.asarray(recs[5].data["pose"], float)[:3, 3] - np.asarray(st.work_xyz, float)) * 1000.0
    st.stock = {"xmin": p[0] - 80, "xmax": p[0] + 80, "ymin": p[1] - 120, "ymax": p[1] + 120, "zmin": p[2] - 80,
                "zmax": p[2] + 40}
    up = T(-20.0)
    up[:3, :3] = axis_angle([0.0, 1.0, 0.0], math.radians(150.0)) @ np.diag([1.0, -1.0, -1.0])

    def run(ps):
        rr = _after_cut(robot, recs, ps)
        return [rr[0], R("spindle", {"rpm": 9000, "on": True})] + rr[1:]
    bad = run([T(-20.0), up])
    why = _why(st, robot, bad)
    # merged candidate: the validator's turn-in-place rule (enclosure-cone side) names the same end first; the
    # upright gate names it above horizontal. Both refuse, hard (not SIMULATION ONLY), with the 150 deg end
    assert why is not None and not why[1], why
    assert "a turn in place after a retract ends with the tool axis 150.0 deg from straight down" in why[0], why
    g = upright.gate_check(st, bad, robot)
    assert g is not None and "above horizontal" in g and "150.0 deg from straight down" in g, g
    good = run([T(-20.0), T(-20.0, True)])
    assert _why(st, robot, good) is None and upright.gate_check(st, good, robot) is None


# ------------------------------------------------------------------ finding 3: the spindle runs until run down
@pytest.mark.parametrize("case", ["j1_swing", "twist_180"])
def test_a_stopped_spindle_runs_until_its_run_down_is_waited(tools, case):  # noqa: F811
    st, robot = _cell(tools)
    if case == "j1_swing":
        q0 = U + D([-100.0, 0, 0, 0, 0, 0])
        mv = [_mj(q0)] + [_mj(q0 + D([85.0 * j, 0, 0, 0, 0, 0])) for j in (1, 2, 3)]
        text = "turn axis 1"
    else:
        q0 = U + D([20.0, 0, 0, 0, 0, 0])
        mv = [_mj(q0)] + [_mj(q0 + D([0, 0, 0, 0, 0, 60.0 * j])) for j in (1, 2, 3)]
        text = "with the spindle running"
    stop = _head(robot, spindle=False)
    for dwell in ([R("dwell", {"seconds": 0.0})], [R("dwell", {"seconds": UNWIND["spindle_rundown_s"] - 0.5})]):
        why = _why(st, robot, stop + dwell + mv)
        assert why is not None and text in why[0] and not why[1], why
    if case == "j1_swing":
        assert _why(st, robot, _head(robot, spindle=False, run_down=True) + mv) is None


def test_a_spindle_record_that_does_not_say_off_reads_as_running():
    assert PV.spindle_on({"on": None, "rpm": 9000}) and PV.spindle_on({"on": None})
    assert PV.spindle_on({"on": "no"}) and PV.spindle_on({"rpm": "fast"}) and PV.spindle_on({"rpm": float("nan")})
    assert not PV.spindle_on({"on": False, "rpm": 0.0}) and not PV.spindle_on({"rpm": 0.0})
    assert PV.spindle_on({"on": True}) and PV.spindle_on({"rpm": 9000})


# ------------------------------------------------------------------ finding 4: cutting moves and tiny cuts
@pytest.mark.parametrize("case", ["flip", "spin_260", "spin_100"])
def test_a_cutting_move_is_held_to_the_configuration_and_the_twist(tools, case):  # noqa: F811
    """A 13.5 mm cut record in the stock with a J5 flip and a 260 deg J6 spin passed (require_swept=True)."""
    st, robot = _cell(tools)
    q0 = U + D([20.0, 0, 0, 0, 0, 0])
    q0[4] = D(-1.0)
    q1 = q0.copy()
    q1[4] = D(1.0)
    if case == "spin_260":
        q1 = q0 + D([0, 0, 0, 0, -2.0, 260.0])                     # the tip moves (axis 5), no flip
        st.link_limits = dict(st.link_limits, max_travel_deg=360.0)   # EXAMPLE: the per-move twist rule alone
        st.cable_allowance = WIDE_CABLES                              # EXAMPLE: the window is not the rule here
    if case == "spin_100":
        q1 = q0 + D([0, 0, 0, 0, -2.0, 100.0])                    # over the 90 deg link travel (EXAMPLE)
    _stock_at(st, robot, q0)
    recs = _head(robot) + [_mj(q0), _ml(robot, q1, cut=True)]
    rows, _ = PV.walk(st, recs, robot, tools)
    assert rows[-1]["cut"], "the attack's cut is a derived cut"
    why = PV.validate(st, recs, robot, tools=tools, require_swept=True)
    assert why is not None and ("a cutting move" in why[0] or case == "spin_100"), why
    assert {"flip": "configuration", "spin_260": "turns the wrist 260.0 deg", "spin_100": "over the link travel"}[case] in why[0], why


def test_a_cut_shorter_than_the_tool_radius_does_not_end_the_run(tools):  # noqa: F811
    """0.002 mm cuts in the stock between two 89 deg spins reset the run: 534 deg with the spindle on. Rule (stated
    in post_validator.walk): a cut run ends the run only when the tip moves at least one tool radius along it."""
    st, robot = _cell(tools)
    st.cable_allowance = WIDE_CABLES                     # EXAMPLE: the window is not the rule tested
    q0 = U + D([20.0, 0, 0, 0, 0, -270.0])
    _stock_at(st, robot, q0)
    r_mm = tools["W7"].diameter / 2.0
    for dx, ends in ((0.002, False), (0.9 * r_mm, False), (1.1 * r_mm, True)):
        recs, base = _head(robot) + [_mj(q0)], q0
        for j in range(1, 7):
            qq = base + D([0, 0, 0, 0, 0, 89.0 * j])
            recs.append(_mj(qq))
            if j % 2 == 0:
                q2, rc = _cut_from(robot, qq, dx)
                recs.append(rc)
                base = q2 - D([0, 0, 0, 0, 0, 89.0 * j])
        rows, _ = PV.walk(st, recs, robot, tools)
        assert sum(r["cut"] for r in rows) == 3, dx                   # each is a derived cut
        why = PV.validate(st, recs, robot, tools=tools, require_swept=False)
        if ends:
            assert why is None, (dx, why)
        else:
            assert why is not None and "turn the wrist" in why[0], (dx, why)


# ------------------------------------------------------------------ finding 5: the swept key and the cutter
def _swept_records(st, tools):  # noqa: F811
    qa = U + D([20.0, 0, 0, 0, 0, 0])
    return [_tool(st, tools, "W7"), _mj(qa), _mj(qa + D([5.0, 0, 0, 0, 0, 0])), _tool(st, tools, "W2"),
            _mj(qa + D([10.0, 0, 0, 0, 0, 0])), _mj(qa + D([15.0, 0, 0, 0, 0, 0]))]


def test_the_swept_key_holds_the_tool_tcp(tools):  # noqa: F811
    st, robot = _cell(tools)
    recs = _swept_records(st, tools)
    PV.swept_pass(st, recs, robot, _Clear(), tools)
    assert PV.validate(st, recs, robot, tools=tools, require_swept=True) is None
    t_ = np.asarray(recs[3].data["tcp"], float)
    t_[2, 3] += 0.2                                              # the TCP 200 mm longer after the swept pass
    recs[3] = R("tool", dict(recs[3].data, tcp=t_.tolist()))
    why = PV.validate(st, recs, robot, tools=tools, require_swept=True)
    assert why is not None and "no swept collision check" in why[0], why


class _Cutters(_Clear):
    """Records the cutter in the spindle at every swept cast."""
    def __init__(self):
        self.now, self.cast = "none", []

    def set_cutter(self, tool=None, extension_mm=0.0, extension=(), tool_length_override=False):
        self.now = getattr(tool, "id", None)
        return []

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        self.cast.append(self.now)
        return False


def test_the_swept_pass_casts_each_motion_with_its_own_tools_cutter(tools):  # noqa: F811
    st, robot = _cell(tools)
    be = _Cutters()
    out = PV.swept_pass(st, _swept_records(st, tools), robot, be, tools)
    runs = [c for n, c in enumerate(be.cast) if n == 0 or be.cast[n - 1] != c]     # a motion casts in pieces
    assert out["checked"] == 3 and runs == ["W7", "W2"], be.cast


@pytest.mark.parametrize("case", ["mixed_e1", "movec", "nan_table", "trailing_nan_dwell"])
def test_records_the_walk_cannot_read_fail_closed(tools, case):  # noqa: F811
    st, robot = _cell(tools)
    qa = U + D([20.0, 0, 0, 0, 0, 0])
    a, b = _mj(qa), _mj(qa + D([5.0, 0, 0, 0, 0, 0]))
    mid = {"mixed_e1": [R("movej", {"q": (qa + D([2.0, 0, 0, 0, 0, 0])).tolist(), "vj": 0.2, "e1": 0.0})],
           "movec": [R("movec", {"q": (qa + D([0, 0, 0, 0, 0, 170.0])).tolist()})],
           "nan_table": [R("table", {"deg": float("nan")})], "trailing_nan_dwell": []}[case]
    tail = [R("dwell", {"seconds": float("nan")})] if case == "trailing_nan_dwell" else []
    why = _why(st, robot, _head(robot) + [a] + mid + [b] + tail)
    assert why is not None and not why[1] and ("fail closed" in why[0] or "not a finite" in why[0]), why


# ------------------------------------------------------------------ surviving mutations M12, M13, M14
@pytest.mark.parametrize("e1", [120.0, float("nan")])
def test_M12_an_e1_outside_its_limits_is_refused(tools, e1):  # noqa: F811
    st, robot = _cell(tools)
    st.turntable = {"diameter": 0.8, "height": 0.04, "driven": "e1", "e1_limits_deg": [-90.0, 90.0]}
    qa = U + D([20.0, 0, 0, 0, 0, 0])
    ok = [R("movej", {"q": qa.tolist(), "vj": 0.2, "e1": 0.0}),
          R("movej", {"q": (qa + D([5.0, 0, 0, 0, 0, 0])).tolist(), "vj": 0.2, "e1": 80.0})]
    assert _why(st, robot, _head(robot, spindle=False) + ok) is None
    ok[1].data["e1"] = e1
    why = _why(st, robot, _head(robot, spindle=False) + ok)
    assert why is not None and "E1 at" in why[0], why


def _undercut_cell(tools):  # noqa: F811
    st, robot, recs, T = _undercut(tools)
    st.link_limits = {"joint_speed_pct": 25.0, "max_travel_deg": 180.0, "note": "EXAMPLE"}
    st.unwind = FIELDS["unwind"]
    st.cable_allowance = WIDE_CABLES                     # EXAMPLE (round 7: the window on every record)
    p = (np.asarray(recs[5].data["pose"], float)[:3, 3] - np.asarray(st.work_xyz, float)) * 1000.0
    st.stock = {"xmin": p[0] - 80, "xmax": p[0] + 80, "ymin": p[1] - 120, "ymax": p[1] + 120, "zmin": p[2] - 80,
                "zmax": p[2] + 40}

    def run(ps):
        rr = _after_cut(robot, recs, ps)
        return [rr[0], R("spindle", {"rpm": 9000, "on": True})] + rr[1:]
    return st, robot, T, run


def test_M13_a_table_turn_inside_the_retract_ends_its_exemption(tools):  # noqa: F811
    """The 110 deg undercut's 20 mm retract in two halves, the table turned between them: the second half is not
    the cut's retract any more (above horizontal, refused). Without the turn it posts."""
    st, robot, T, run = _undercut_cell(tools)
    rr = run([T(-10.0), T(-20.0), T(-20.0, True)])
    assert _why(st, robot, rr) is None
    k = len(rr) - 2                                          # before the second half
    turned = rr[:k] + [R("table", {"deg": 30.0})] + rr[k:]
    why = _why(st, robot, turned)
    assert why is not None and "horizontal" in why[0], why


def test_M14_a_record_cannot_widen_its_own_approach_distance(tools):  # noqa: F811
    """The whole undercut made at 40 mm (approach, retract, their turns) while the job holds 20 mm, every record saying
    approach_mm 40: refused (a record cannot widen its own exemption); with the job at 40 mm it posts."""
    from test_link_limits import _tilted_cut_records
    st, robot, _, _ = _undercut_cell(tools)
    recs = _tilted_cut_records(robot, approach_mm=40.0)
    end = np.asarray(recs[5].data["pose"], float)
    M = end.copy()
    M[:3, 3] = end[:3, 3] - end[:3, 2] * 0.040
    Md = M.copy()
    Md[:3, :3] = np.diag([1.0, -1.0, -1.0])
    rr = _after_cut(robot, recs, [M, Md])
    rr = [rr[0], R("spindle", {"rpm": 9000, "on": True})] + \
        [R(r.kind, dict(r.data, approach_mm=40.0)) if r.kind in ("movej", "movel") else r for r in rr[1:]]
    why = _why(st, robot, rr)
    assert why is not None and "horizontal" in why[0], why
    st.approach_mm = 40.0                                     # EXAMPLE: the job holds 40 mm
    assert _why(st, robot, rr) is None


# ------------------------------------------------------------------ the planner reads the validator's run
@pytest.mark.parametrize("fake", ["zero_length", "no_feed", "spindle_off"])
def test_the_planners_run_walks_back_to_the_last_derived_cut(tools, fake):  # noqa: F811
    """150 deg of twist, a fake cut, 50 deg more: the planner's run_travel restarted at the fake cut (50 deg, no
    unwind) while the validator refused at 200 deg. Both read 150 deg after the fake cut now."""
    st, robot = _cell(tools)
    q0 = U + D([20.0, 0, 0, 0, 0, 0])
    _stock_at(st, robot, q0)
    q2 = q0 + D([0, 0, 0, 0, 0, 150.0])
    recs = _head(robot) + [_mj(q0), _mj(q0 + D([0, 0, 0, 0, 0, 75.0])), _mj(q2)]
    if fake == "zero_length":
        recs.append(_ml(robot, q2, cut=True))
    else:
        _, rc = _cut_from(robot, q2, 5.0)
        if fake == "no_feed":
            rc.data["v"] = 0.0
        else:
            recs.append(R("spindle", {"rpm": 0.0, "on": False}))
        recs.append(rc)
    run = PV.run_travel(st, recs, robot, tools)
    assert float(np.max(run)) == pytest.approx(150.0, abs=0.5), run          # the fake cut's own twist is summed
    q3 = np.asarray(recs[-1].data["q"], float) + D([0, 0, 0, 0, 0, 50.0])
    planned = float(np.max(run + PV.wrist_step(np.asarray(recs[-1].data["q"], float), q3)))
    assert planned >= 180.0 and PV.validate(st, recs + [_mj(q3)], robot, tools=tools, require_swept=False) is not None


def test_a_real_cut_ends_the_planners_run_too(tools):  # noqa: F811
    st, robot = _cell(tools)
    q0 = U + D([20.0, 0, 0, 0, 0, 0])
    _stock_at(st, robot, q0)
    q2 = q0 + D([0, 0, 0, 0, 0, 150.0])
    _, rc = _cut_from(robot, q2, tools["W7"].diameter)
    recs = _head(robot) + [_mj(q0), _mj(q2), rc]
    assert float(np.max(PV.run_travel(st, recs, robot, tools))) == 0.0


# ------------------------------------------------------------------ 3: station file, homes
def test_the_station_file_keeps_split_at_config_change():
    st = program.Station(robot="ur10e")
    st.programs = [program.Program("S", [program.Step("set_tool", {"tool": "W7"})], split_at_config_change=True),
                   program.Program("T", [])]
    back = program.Station.from_json(st.to_json())
    assert [p.split_at_config_change for p in back.programs] == [True, False]


@pytest.mark.parametrize("v", [[True, False, True, False, True, False], ["0", "-90", "90", "-90", "-90", "0"],
                               [[0.0, -90.0, 90.0], [-90.0, -90.0, 0.0]], [999.0, -90.0, 90.0, -90.0, -90.0, 0.0],
                               [0.0, -90.0, 90.0, -90.0, -90.0], None, "0,-90,90,-90,-90,0"])
def test_a_home_that_does_not_read_as_joints_inside_the_limits_is_none(v):
    robot = program.load_robot("ur10e")
    good = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]
    st = program.Station(robot="ur10e", home={"joints_deg": good})
    assert st.home_joints(6) is not None
    code = int(__import__("lithocam.studio.posture", fromlist=["x"]).classify_code(robot, D(good)[None])[0])
    st = program.Station(robot="ur10e", home={"joints_deg": v}, homes={str(code): {"joints_deg": v}})
    assert st.home_joints(6) is None and st.home_joints(6, robot) is None
    assert st.home_for(robot, code) is None
    assert np.allclose(program.Station(robot="ur10e", homes={str(code): {"joints_deg": good}}).home_for(robot, code),
                       D(good))


# ------------------------------------------------------------------ 3: the link gate refuses the arm move too
def test_the_link_gate_refuses_an_arm_move_and_the_dead_code_is_gone(tools):  # noqa: F811
    import test_arm_config as TA
    st, robot = TA._station(tools)
    why = LL.gate_check(st, TA._arm_records(robot.tcp_offset.tolist()), robot)
    assert why is not None and "one arm configuration" in why[0], why
    assert not hasattr(LL, "arm_move")


# ------------------------------------------------------------------ spin-fix audit (tool_upright_spin_fix_audit.md)
def _ur_window(sum_deg=180.0, **kw):
    from lithocam.studio import posture
    cfg = posture.wrist_settings(dict({"axis46_sum_deg": sum_deg}, **kw))
    return posture.limited_robot(program.load_robot("ur10e"), cfg)


def _q(j4, j6, j5=-90.0):
    return D([0.0, -90.0, 90.0, j4, j5, j6])


def test_M3b_the_window_is_exact_at_its_edge():
    """axis 4 + axis 6 at 180.0 deg is inside a 180 deg combined limit, 180.05 deg is not (no slack)."""
    rw = _ur_window()
    q = _q(-90.0, 0.0)
    assert program._pick_spin(rw, q, 0.0, [(_q(90.0, 90.0), 0.1)]) is not None
    assert program._pick_spin(rw, q, 0.0, [(_q(90.0, 90.05), 0.1)]) is None
    assert bool(program._window_bad(rw, _q(90.0, 90.05)[None])[0]) and not program._window_bad(rw, _q(90.0, 90.0)[None])[0]


def test_M4_the_spin_nearest_the_last_wraps_across_half_a_turn():
    """Equal twist: the spin nearest the last one across +-180 deg (175 deg is 5 deg from 170, -170 deg is 20)."""
    rw = _ur_window()
    q = _q(-90.0, 0.0)
    same = _q(-90.0, 10.0)
    got = program._pick_spin(rw, q, D(170.0), [(same, D(-170.0)), (same.copy(), D(175.0))])
    assert got is not None and got[1] == pytest.approx(D(175.0))


def test_M5_the_least_twist_beats_the_nearer_spin():
    rw = _ur_window()
    q = _q(-90.0, 0.0)
    near, far = _q(-90.0, 60.0), _q(-90.0, 5.0)              # spin 1 deg away twists 60 deg, 90 deg away twists 5
    got = program._pick_spin(rw, q, 0.0, [(near, D(1.0)), (far, D(90.0))])
    assert got is not None and got[1] == pytest.approx(D(90.0))


def test_the_spin_pick_never_flips_the_wrist_on_the_way_into_a_cut():
    """A rapid into a feed (free) took a 172 deg axis 5 jump with a wrist flip (least twist only)."""
    rw = _ur_window()
    q = _q(-90.0, 0.0, j5=-5.0)
    flip = _q(-90.0, 0.0, j5=167.4)                          # no twist, the wrist on its other side
    keep = _q(-90.0, 20.0, j5=-5.0)
    got = program._pick_spin(rw, q, 0.0, [(flip, 0.0), (keep, D(20.0))])
    assert got is not None and np.allclose(got[0], keep)
    assert program._pick_spin(rw, q, 0.0, [(flip, 0.0)]) is None


def test_the_pose_bank_takes_the_wind_inside_the_combined_limit():
    """PoseBank.solve took the nearest wind only and never read wrist_sum: axis 6 at +293 deg (sum +212) was taken
    over the wind at -67 deg (sum -148) inside a 180 deg combined limit with axis 6 at +-300 deg."""
    from lithocam.studio import analytic_ik
    from lithocam.studio import posture
    qt = D([10.0, -100.0, 80.0, -81.0, -70.0, -67.0])
    code = int(posture.classify_code(program.load_robot("ur10e"), qt[None])[0])
    rw = posture.limited_robot(program.load_robot("ur10e"), posture.wrist_settings(
        {"axis46_sum_deg": 180.0, "axis6_deg": 300.0}), branches=[code])       # one branch: only its winds differ
    rw.tcp_offset = np.eye(4)
    assert not program._window_bad(rw, qt[None])[0]
    T = np.asarray(rw.tcp(qt), float)
    bank = analytic_ik.PoseBank(rw, 1, lambda k0, k1: T[None, None])
    seed = qt + D([0, 0, 0, 0, 0, 320.0])                    # nearest wind of axis 6: +253 deg, sum out
    q, ok = bank.solve(0, 0, seed)
    assert ok and not program._window_bad(rw, np.asarray(q)[None])[0], np.degrees(q)
    assert np.allclose(q, qt, atol=1e-6), np.degrees(q)                 # the same branch, on its other wind
    assert np.allclose(np.asarray(rw.tcp(q))[:3, :], T[:3, :], atol=1e-6)


def test_a_cutting_record_outside_the_stations_wrist_window_is_refused(tools):  # noqa: F811
    """Not-reached samples outside the window posted under allow_unreachable and passed the validator. It checks the
    station's window (link_planning wrist_turn_limit, the cable allowance) on every cutting record itself."""
    st, robot = _cell(tools)
    st.link_planning = {"wrist_turn_limit": {"axis46_sum_deg": 180.0}}
    q0 = U + D([20.0, 0, 0, 0, 0, 0])
    _stock_at(st, robot, q0)
    for s46, out in ((-10.0, False), (185.0, True)):        # q4 + q6 inside, then outside
        q1 = q0.copy()
        q1[5] = D(s46) - q0[3]
        q2, rc = _cut_from(robot, q1, 5.0)
        why = _why(st, robot, _head(robot) + [_mj(q1), rc])
        if out:
            assert why is not None and "outside the wrist turn limit" in why[0], why
        else:
            assert why is None or "outside the wrist" not in why[0], why


def test_not_reached_samples_are_typed_issues_and_on_the_setup_sheet():
    from lithocam.studio import sheet
    from test_upright_fix4 import _Wall
    from test_upright_fix5 import _joint_program
    st, prog = _joint_program()
    robot = program.load_robot("ur10e")
    st.link_planning = {"enabled": False}
    ex = program.expand(st, robot, prog, {}, q0=HOME, backend=_Wall(0, float(HOME[0] + math.radians(31.0))))
    assert ex.unreachable > 0
    nr = [i for i in ex.typed_issues if i.code == "NOT_REACHED"]
    assert nr and sum(int(i.value) for i in nr) == ex.unreachable, [i.code for i in ex.typed_issues]
    assert "Samples not reached or colliding" in sheet.setup_sheet(st, ex, prog, {})


# ================================================================== round 7 (handoffs/tool_upright_round6_audit.md)
def test_r7_the_calibration_exemption_is_narrow(tools):  # noqa: F811
    """Rule: a stream is exempt from the tool rules only with no tool record, no drive turned on, no io_set and no
    call record, and no TCP on the robot. io_set or call (they can start a spindle), a mounted TCP, or an unknown tool
    id (whatever its "upright" says) make it tooled/covered: a J5 flip and 255 deg spins are refused."""
    st, robot = _cell(tools)
    q0 = D([0.0, -80.0, 90.0, -100.0, -0.0005, -150.0])
    flip = q0.copy()
    flip[4] = -q0[4]
    mv, q = [_mj(q0), _mj(flip)], flip
    for _ in range(3):
        q = q + D([0, 0, 0, 0, 0, 85.0])
        mv.append(_mj(q))
    fresh = program.load_robot("ur10e")                       # no TCP mounted
    for head in ([R("io_set", {"port": 0, "value": True})], [R("call", {"name": "SPINDLE_ON"})]):
        why = _why(st, fresh, head + mv)
        assert why is not None and "no tool record with a TCP" in why[0], (head, why)
    why = _why(st, robot, mv)                                 # a mounted 270 mm TCP, no record at all
    assert why is not None and "no tool record with a TCP" in why[0], why
    unknown = [R("tool", {"id": "NOT_IN_LIBRARY", "tcp": np.asarray(robot.tcp_offset).tolist(), "upright": False}),
               R("spindle", {"rpm": 9000, "on": True})]
    why = _why(st, robot, unknown + mv)
    assert why is not None and ("configuration" in why[0] or "the wrist" in why[0]), why
    # the exempt case: nothing mounted, nothing started
    assert _why(st, fresh, [_mj(q0), _mj(q0 + D([5.0, 0, 0, 0, 0, 0]))]) is None


@pytest.mark.parametrize("case", ["movej", "movel_not_cut", "step_limit"])
def test_r7_every_motion_record_is_held_to_the_narrowest_window(tools, case):  # noqa: F811
    st, robot = _cell(tools)
    st.link_planning = {"wrist_turn_limit": {"axis46_sum_deg": 180.0}}
    qa = U + D([20.0, 0, 0, 0, 0, 0])
    s46 = -150.0 if case == "step_limit" else -220.0
    qb = qa.copy()
    qb[5] = D(s46) - qa[3]
    if case == "step_limit":                                  # inside the station's 180, outside a step's 120
        st.programs = [program.Program("P", [program.Step("raster", {"tool": "W7", "wrist_turn_limit":
                                                                     {"axis46_sum_deg": 120.0}})])]
        _stock_at(st, robot, qb)
        _, rec = _cut_from(robot, qb, 5.0)
        recs = _head(robot) + [_mj(qb), rec]
    else:
        recs = _head(robot, spindle=False, run_down=True) + [_mj(qa), _mj(qb) if case == "movej" else _ml(robot, qb)]
    why = _why(st, robot, recs, allow_contact=True)
    assert why is not None and "outside the wrist turn limit" in why[0], why


def test_r7_a_chain_of_short_real_cuts_cannot_wind_the_wrist(tools):  # noqa: F811
    """4 cuts of 0.3 tool radius, each turning axis 6 by 89 deg (a cut run of 1.2 radius ends the run): refused by the
    window on every record."""
    st, robot = _cell(tools)
    st.link_planning = {"wrist_turn_limit": {"axis46_sum_deg": 180.0}}           # EXAMPLE cell value
    q0 = U + D([20.0, 0, 0, 0, 0, 0])
    _stock_at(st, robot, q0)
    r_mm = tools["W7"].diameter / 2.0
    recs, q = _head(robot) + [_mj(q0)], q0
    for _ in range(4):
        q, rc = _cut_from(robot, q + D([0, 0, 0, 0, 0, 89.0]), 0.3 * r_mm)
        recs.append(rc)
    rows, _ = PV.walk(st, recs, robot, tools)
    assert sum(r["cut"] for r in rows) == 4
    why = PV.validate(st, recs, robot, tools=tools, require_swept=False)
    assert why is not None and "outside the wrist turn limit" in why[0], why


def test_r7_a_cut_run_ends_at_a_tool_change(tools):  # noqa: F811
    """A 0.05 mm cut of W2 (r 3.2 mm) then a 3.2 mm cut of S2 (r 25.4 mm) after a tool change were one run measured
    with W2's radius: it ended the twist run, and 356 deg of spindle-on spin passed."""
    st, robot = _cell(tools)
    st.cable_allowance = WIDE_CABLES                     # EXAMPLE: the window is not the rule tested
    q0 = U + D([20.0, 0, 0, 0, 0, -178.0])
    _stock_at(st, robot, q0, half_mm=200.0)
    robot.tcp_offset = st.tool_tcp(tools["W2"])
    recs = [_tool(st, tools, "W2"), R("spindle", {"rpm": 9000, "on": True}), _mj(q0)]
    q = q0 + D([0, 0, 0, 0, 0, 89.0])
    recs.append(_mj(q))
    q = q + D([0, 0, 0, 0, 0, 89.0])
    recs.append(_mj(q))
    q, rc = _cut_from(robot, q, 0.05)
    recs.append(rc)
    robot.tcp_offset = st.tool_tcp(tools["S2"])
    recs.append(_tool(st, tools, "S2"))
    q, rc = _cut_from(robot, q, 3.2)
    recs.append(rc)
    for _ in range(2):
        q = q + D([0, 0, 0, 0, 0, 89.0])
        recs.append(_mj(q))
    rows, _ = PV.walk(st, recs, robot, tools)
    cuts = [r for r in rows if r["cut"]]
    assert len(cuts) == 2 and not any(r["reset"] for r in cuts), [(r["tool"], r["L"]) for r in cuts]
    why = PV.validate(st, recs, robot, tools=tools, require_swept=False)
    assert why is not None and "turn the wrist" in why[0], why


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), True])
def test_r7_the_run_down_time_is_a_time_over_zero(tools, bad):  # noqa: F811
    st, robot = _cell(tools)
    st.unwind = dict(UNWIND, spindle_rundown_s=bad)
    q0 = U + D([20.0, 0, 0, 0, 0, 0])
    why = _why(st, robot, _head(robot, spindle=False, run_down=True) + [_mj(q0), _mj(q0 + D([5.0, 0, 0, 0, 0, 0]))])
    assert why is not None and "spindle_rundown_s" in why[0] and not why[1], why
    assert LL.unwind_settings(st)["rundown_s"] is None


def test_r7_a_stop_with_no_start_before_it_still_waits_the_run_down(tools):  # noqa: F811
    """Rule: every stop record starts the run-down wait; the spindle counts as running until it is waited."""
    st, robot = _cell(tools)
    q0 = U + D([-100.0, 0, 0, 0, 0, 0])
    mv = [_mj(q0)] + [_mj(q0 + D([85.0 * j, 0, 0, 0, 0, 0])) for j in (1, 2, 3)]
    tool = R("tool", {"id": "W7", "tcp": np.asarray(robot.tcp_offset).tolist(), "upright": True})
    why = _why(st, robot, [tool, R("spindle", {"rpm": 0.0, "on": False}), R("dwell", {"seconds": 0.0})] + mv)
    assert why is not None and "turn axis 1" in why[0], why
    assert _why(st, robot, [tool, R("spindle", {"rpm": 0.0, "on": False}),
                            R("dwell", {"seconds": UNWIND["spindle_rundown_s"]})] + mv) is None


@pytest.mark.parametrize("deg, refused", [(179.85, False), (180.0, True)])
def test_r7_the_stopped_180_deg_edge(tools, deg, refused):  # noqa: F811
    """The hard edge: 180.0 deg of summed twist reached is refused, spindle stopped and run down; 179.85 posts."""
    st, robot = _cell(tools)
    q0 = U + D([20.0, 0, 0, 0, 0, 0])
    mv = [_mj(q0)] + [_mj(q0 + D([0, 0, 0, 0, 0, deg * j / 3.0])) for j in (1, 2, 3)]
    why = _why(st, robot, _head(robot, spindle=False, run_down=True) + mv)
    assert (why is not None and "at or over 180 deg" in why[0]) if refused else why is None, why


# ------------------------------------------------------------------ round 7: the planner
def _bank_robot(j6_turns=None, **cfg):
    from lithocam.studio import posture
    rw = posture.limited_robot(program.load_robot("ur10e"), posture.wrist_settings(cfg))
    if j6_turns is not None:                                  # a multi-turn axis 6 (EXAMPLE limits)
        ik = __import__("lithocam.studio.analytic_ik", fromlist=["x"]).for_robot(rw)
        ik.lower, ik.upper = ik.lower.copy(), ik.upper.copy()
        ik.lower[5], ik.upper[5] = -2 * math.pi * j6_turns, 2 * math.pi * j6_turns
    rw.tcp_offset = np.eye(4)
    return rw


def test_r7_the_pose_bank_tries_every_wind_and_keeps_the_configuration():
    from lithocam.studio import analytic_ik, posture
    rw = _bank_robot(j6_turns=2, axis46_sum_deg=180.0)
    qt = D([10.0, -100.0, 80.0, -81.0, -70.0, -67.0])
    T = np.asarray(rw.tcp(qt), float)
    bank = analytic_ik.PoseBank(rw, 1, lambda k0, k1: T[None, None])
    code = int(posture.classify_code(rw, qt[None])[0])
    q, ok = bank.solve(0, 0, qt + D([0, 0, 0, 0, 0, 717.0]), code=code)     # axis 6 two turns away
    assert ok and np.allclose(q, qt, atol=1e-6), np.degrees(q)
    # seeded at the other wrist configuration: the nearest branch is that one, the code keeps qt's
    other = None
    Q, V = analytic_ik.for_robot(rw).solve((T @ np.linalg.inv(rw.tcp_offset))[None])
    for b in range(8):
        if V[0, b] and b != code:
            other = np.asarray(Q[0, b], float)
            break
    assert other is not None
    q, ok = bank.solve(0, 0, other, code=code)
    assert ok and int(posture.classify_code(rw, np.asarray(q)[None])[0]) == code


def _fake_solver(monkeypatch, robot, table, start):
    """_move_bank off; robot.solve_pose answers from `table` by the target's x (mm, rounded), solve_start with
    `start` (the joints a spin-0 start solves to)."""
    monkeypatch.setattr(program, "_move_bank", lambda *a, **k: None)
    monkeypatch.setattr(program, "solve_start", lambda rb, T, q, tries=24, seed=7: (np.asarray(start, float), True))
    robot.solve_pose = lambda T, q: table.get(_tkey(T), (q, False))


def _tkey(T):
    return tuple(np.round(np.asarray(T, float)[:3, 3] * 1e6).astype(int).tolist())


def _key(m):
    return _tkey(program.tool_pose(np.eye(4), m[1], m[2], 0.0))


def _moves(*xs):
    return [("feed", np.array([x, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])) for x in xs]


def test_r7_U6_13_a_missed_sample_keeps_the_joints(monkeypatch):
    rw = _bank_robot(axis46_sum_deg=180.0)
    qa = D([0.0, -90.0, 90.0, -90.0, -90.0, 10.0])
    far = qa + D([0.0, 0.0, 0.0, 0.0, 0.0, 60.0])              # a 60 deg jump inside a cut: not taken
    mv = _moves(0.0, 100.0)
    _fake_solver(monkeypatch, rw, {_key(mv[0]): (qa, True), _key(mv[1]): (far, True)}, qa)
    qs, oks, _ = program._solve_five_axis(rw, None, np.eye(4), mv, qa, [0.0])
    assert oks == [True, False] and np.allclose(qs[1], qa), np.degrees(qs[1])


def test_r7_U6_14_an_out_of_window_start_is_not_taken(monkeypatch):
    rw = _bank_robot(axis46_sum_deg=180.0)
    q_in = D([0.0, -90.0, 90.0, -90.0, -90.0, 10.0])
    q_out = D([0.0, -90.0, 90.0, -90.0, -90.0, -100.0])       # q4 + q6 = -190 deg
    _fake_solver(monkeypatch, rw, {}, q_out)                   # the sample has no solution of its own
    qs, oks, _ = program._solve_five_axis(rw, None, np.eye(4), [("rapid",) + _moves(0.0)[0][1:]], q_in, [0.0])
    assert oks == [False] and np.allclose(qs[0], q_in), np.degrees(qs[0])


@pytest.mark.parametrize("case", ["U6_15_window", "wrist_flip"])
def test_r7_the_track_solver_holds_the_window_and_the_wrist(monkeypatch, case):
    rw = _bank_robot(axis46_sum_deg=180.0)
    qa = D([0.0, -90.0, 90.0, -90.0, -4.0, -85.0])            # q4 + q6 = -175
    qb = qa + (D([0, 0, 0, 0, 0, -10.0]) if case == "U6_15_window" else D([0, 0, 0, 0, 8.0, 0]))
    mv = _moves(0.0, 100.0)
    _fake_solver(monkeypatch, rw, {_key(mv[0]): (qa, True), _key(mv[1]): (qb, True)}, qa)
    monkeypatch.setattr(program, "_centre_winds", lambda r, q: np.asarray(q, float))
    qs, oks, _ = program._solve_tracks_dls(rw, np.eye(4), mv, qa, [[0.0], [0.0]])
    assert oks == [True, False], (oks, np.degrees(qs[1]))


def test_r7_U6_16_the_swept_key_holds_the_cutter(tools):  # noqa: F811
    st, robot = _cell(tools)
    recs = _swept_records(st, tools)
    for k in (0, 3):
        recs[k] = R("tool", dict(recs[k].data, cutter={"extension_mm": 0.0, "extension": [], "length_override": False}))
    PV.swept_pass(st, recs, robot, _Clear(), tools)
    assert PV.validate(st, recs, robot, tools=tools, require_swept=True) is None
    recs[3] = R("tool", dict(recs[3].data, cutter={"extension_mm": 40.0, "extension": [], "length_override": False}))
    why = PV.validate(st, recs, robot, tools=tools, require_swept=True)
    assert why is not None and "no swept collision check" in why[0], why


# ================================================================== round 8 (handoffs/tool_upright_round7_audit.md)
@pytest.mark.parametrize("rec", [R("gripper", {"width": 10.0, "force": 5.0}), R("table", {"deg": 0.0, "driven": "io"}),
                                 R("water", {"on": True}), R("air", {"on": True}), R("extruder", {"on": True}),
                                 R("tool_change", {"id": "W7", "mode": "manual"}), R("io_map", {}),
                                 R("spindle", {"rpm": 0.0, "on": False}), R("wire", {"rpm": 0.0, "on": False}),
                                 R("dwell", {"seconds": True}), R("pause", {"seconds": float("nan")}),
                                 R("dwell", {"seconds": -1.0}), R("pause", {"seconds": None})])
def test_r8_the_calibration_exemption_is_an_allowlist(tools, rec):  # noqa: F811
    """Rule: exempt only a stream of movej, movel, comment, start, end and speed records (and, orchestrator round 8,
    pause and dwell records with a valid time), with no tool length override, no end effector, no TCP on the robot and
    the robot model given. Any other record kind, or a pause or dwell without a valid time, makes it tooled."""
    st, _ = _cell(tools)
    fresh = program.load_robot("ur10e")
    q0 = D([0.0, -80.0, 90.0, -100.0, -0.0005, -150.0])
    flip = q0.copy()
    flip[4] = -q0[4]
    mv = [_mj(q0), _mj(flip), _mj(flip + D([0, 0, 0, 0, 0, 85.0]))]
    assert PV.tooled_stream([rec] + mv, fresh, st, True), rec.kind
    why = _why(st, fresh, [rec] + mv)
    # round 9: a pause or dwell without a number is refused for its time first (the stream is tooled all the same)
    assert why is not None and ("no tool record with a TCP" in why[0] or "not a finite time" in why[0] or
                                "is not a time" in why[0]), (rec.kind, why)


def test_r8_the_exempt_stream_needs_the_robot_model_and_no_tool_length(tools):  # noqa: F811
    st, _ = _cell(tools)
    fresh = program.load_robot("ur10e")
    q0 = D([0.0, -80.0, 90.0, -100.0, -90.0, -150.0])
    mv = [R("start", {"name": "Cal"}), R("comment", {"text": "x"}), _mj(q0), _mj(q0 + D([5.0, 0, 0, 0, 0, 0])),
          R("end", {})]
    assert _why(st, fresh, mv) is None
    why = _why(st, None, mv)                                  # the robot loaded by the validator: never exempt
    assert why is not None and "no tool record with a TCP" in why[0], why
    st.tool_length = 270.0
    why = _why(st, fresh, mv)
    assert why is not None and "no tool record with a TCP" in why[0], why


@pytest.mark.parametrize("kind", ["dwell", "pause"])
def test_r8_a_bool_is_not_a_time(tools, kind):  # noqa: F811
    st, robot = _cell(tools)
    q0 = U + D([-100.0, 0, 0, 0, 0, 0])
    mv = [_mj(q0)] + [_mj(q0 + D([85.0 * j, 0, 0, 0, 0, 0])) for j in (1, 2, 3)]
    st.unwind = dict(UNWIND, spindle_rundown_s=1.0)          # EXAMPLE: one second, which True must not stand for
    recs = _head(robot, spindle=False) + [R(kind, {"seconds": True})] + mv
    why = _why(st, robot, recs)
    assert why is not None and ("not a finite time" in why[0] or "is not a time" in why[0]), why


def test_r8_M08_a_changed_tcp_ends_the_cut_run(tools):  # noqa: F811
    """The same tool id with another TCP (a longer extension) between a 0.2 mm and a 3.0 mm cut (each under the 3.175 mm radius, 3.2 mm together): two runs."""
    st, robot = _cell(tools)
    q0 = U + D([20.0, 0, 0, 0, 0, -178.0])
    _stock_at(st, robot, q0, half_mm=200.0)
    robot.tcp_offset = st.tool_tcp(tools["W2"])
    recs = [_tool(st, tools, "W2"), R("spindle", {"rpm": 9000, "on": True}), _mj(q0)]
    q = q0
    for _ in range(2):
        q = q + D([0, 0, 0, 0, 0, 89.0])
        recs.append(_mj(q))
    q, rc = _cut_from(robot, q, 0.2)
    recs.append(rc)
    T2 = np.asarray(st.tool_tcp(tools["W2"]), float).copy()
    T2[2, 3] += 0.010                                         # EXAMPLE: 10 mm more stickout, same id
    robot.tcp_offset = T2
    recs.append(R("tool", {"id": "W2", "tcp": T2.tolist(), "upright": True}))
    q, rc = _cut_from(robot, q, 3.0)
    recs.append(rc)
    for _ in range(2):
        q = q + D([0, 0, 0, 0, 0, 89.0])
        recs.append(_mj(q))
    rows, _ = PV.walk(st, recs, robot, tools)
    assert [r["reset"] for r in rows if r["cut"]] == [False, False]
    why = PV.validate(st, recs, robot, tools=tools, require_swept=False)
    assert why is not None and "turn the wrist" in why[0], why


class _CodeBank:
    """A pose bank that answers the configuration asked for with a small step, and without one with the wrist flipped
    (the nearest branch of the other configuration)."""
    def __init__(self, robot):
        self.robot = robot

    def solve(self, k, c, q, code=None):
        from lithocam.studio import posture
        q = np.asarray(q, float)
        if code is not None and code == int(posture.classify_code(self.robot, q[None])[0]):
            return q + D([0, 0, 0, 0, 0, 2.0]), True
        f = q.copy()
        f[4] = -q[4]
        return f, True


@pytest.mark.parametrize("solver", ["five_axis", "tracks"])
def test_r8_M14_the_planner_asks_the_bank_for_the_configuration_it_stands_in(monkeypatch, solver):
    rw = _bank_robot(axis46_sum_deg=180.0)
    qa = D([0.0, -90.0, 90.0, -90.0, -3.0, 10.0])
    monkeypatch.setattr(program, "_move_bank", lambda *a, **k: _CodeBank(rw))
    monkeypatch.setattr(program, "solve_start", lambda rb, T, q, tries=24, seed=7: (np.asarray(qa, float), True))
    monkeypatch.setattr(program, "_centre_winds", lambda r, q: np.asarray(q, float))
    mv = [("rapid",) + _moves(0.0)[0][1:], ("feed",) + _moves(100.0)[0][1:], ("feed",) + _moves(200.0)[0][1:]]
    if solver == "five_axis":
        qs, oks, _ = program._solve_five_axis(rw, None, np.eye(4), mv, qa, [0.0])
    else:
        qs, oks, _ = program._solve_tracks_dls(rw, np.eye(4), mv, qa, [[0.0]] * 3)
    assert all(oks[1:]), (oks, [np.degrees(q_).round(1).tolist() for q_ in qs])


def test_r8_the_track_solver_never_emits_an_out_of_window_start(monkeypatch):
    rw = _bank_robot(axis46_sum_deg=180.0)
    q_in = D([0.0, -90.0, 90.0, -90.0, -90.0, 10.0])
    q_out = D([0.0, -90.0, 90.0, -90.0, -90.0, -100.0])      # q4 + q6 = -190 deg
    _fake_solver(monkeypatch, rw, {}, q_out)
    monkeypatch.setattr(program, "_centre_winds", lambda r, q: np.asarray(q, float))
    qs, oks, _ = program._solve_tracks_dls(rw, np.eye(4), _moves(0.0), q_in, [[0.0]])
    assert oks == [False] and np.allclose(qs[0], q_in), np.degrees(qs[0])


def test_r8_window_per_program(tools):  # noqa: F811
    """A narrow step in program B no longer refuses program A (its start record names it); a stream that names no
    program is held to every program's steps (fail closed)."""
    st, robot = _cell(tools)
    st.programs = [program.Program("A", [program.Step("raster", {"tool": "W7"})]),
                   program.Program("B", [program.Step("raster", {"tool": "W7", "wrist_turn_limit":
                                                                 {"axis46_sum_deg": 80.0}})])]
    qa = U + D([20.0, 0, 0, 0, 0, 0])
    qb = qa.copy()
    qb[5] = D(-90.0) - qa[3]                                  # q4 + q6 = -90 deg
    body = _head(robot, spindle=False, run_down=True) + [_mj(qa), _mj(qb)]
    assert _why(st, robot, [R("start", {"name": "A"})] + body) is None
    for name in ("B", None):
        recs = ([R("start", {"name": name})] if name else []) + body
        why = _why(st, robot, recs)
        assert why is not None and "outside the wrist turn limit" in why[0], (name, why)


def _cut_chain(st, robot, tools, per_deg, n):  # noqa: F811
    q0 = U + D([20.0, 0, 0, 0, 0, 0])
    q0[3], q0[5] = 0.0, D(-355.0)                             # axis 4 at 0, the tool upright (audit probe)
    _stock_at(st, robot, q0, half_mm=200.0)
    r_mm = tools["W7"].diameter / 2.0
    recs, q = _head(robot) + [_mj(q0)], q0
    for _ in range(n):
        q, rc = _cut_from(robot, q + D([0, 0, 0, 0, 0, per_deg]), 1.05 * r_mm)
        recs.append(rc)
    return recs


@pytest.mark.parametrize("per_deg, n, warned", [(89.0, 8, True), (89.75, 4, False)])
def test_r8_a_cutting_run_over_360_deg_posts_with_a_warning(tools, per_deg, n, warned):  # noqa: F811
    """Owner 2026-12-06 ("window + warning"): 8 real cuts of +89 deg (712 deg) inside a measured +-360 deg window post,
    with a typed warning, a setup sheet line and a header comment; 4 x 89.75 deg (359 deg) has none."""
    from types import SimpleNamespace
    from lithocam.studio import sheet
    st, robot = _cell(tools)
    st.cable_allowance = {"wrist": {"measured_deg": 360.0, "date": "EXAMPLE, not a measurement"},
                          "table": {"no_cable": True, "turned_by": "operator"}}
    st.link_planning = {"wrist_turn_limit": {"axis46_sum_deg": 360.0}}            # EXAMPLE cell value
    recs = _cut_chain(st, robot, tools, per_deg, n)
    assert PV.validate(st, recs, robot, tools=tools, require_swept=False) is None
    runs = PV.cut_run_twists(st, recs, robot, tools)
    iss = program.cut_run_issues(st, recs, robot, tools)
    sh = sheet.setup_sheet(st, SimpleNamespace(segments=[], records=recs, errors=[], typed_issues=iss), None, tools)
    if warned:
        assert len(runs) == 1 and runs[0]["deg"] == pytest.approx(712.0, abs=1.0), runs
        assert [i.code for i in iss] == ["CUT_RUN_TWIST"] and iss[0].severity == "warning"
        assert "turns the wrist 712" in sh and "records" in sh
    else:
        assert runs == [] and iss == [] and "Cutting runs that turn" not in sh
    # the post goes out (machine post, no collision claim) with the header comment only when warned
    full = [R("start", {"name": "Main"})] + recs + [R("end", {})]
    ex = program.Expansion([], full, [], key=_own_key(_entered(st)), collisions=False, typed_issues=iss)
    # a machine post: the cell data entered as a user would (merge audit S3: it was SIMULATION ONLY on a bare station)
    out = program.gate_records(st, ex, allow_no_collisions=True, tools=tools)
    head = [r.data.get("text", "") for r in out if r.kind == "comment"]
    assert any(h.startswith("WARNING: the cutting run of records") for h in head) == warned, head


def test_r8_a_timed_pause_or_dwell_keeps_a_calibration_stream_exempt_a_spindle_or_tool_does_not(tools):  # noqa: F811
    """Orchestrator round 8: a pause or a dwell with a valid time adds no tool and turns nothing on (a negative pause is
    the operator's stop). A spindle record (any state) or a tool record in the same stream makes it tooled."""
    st, _ = _cell(tools)
    fresh = program.load_robot("ur10e")
    q0 = D([0.0, -80.0, 90.0, -100.0, -90.0, -150.0])
    cal = [R("start", {"name": "Cal"}), _mj(q0), R("pause", {"seconds": -1.0}), R("dwell", {"seconds": 0.5}),
           _mj(q0 + D([5.0, 0, 0, 0, 0, 0])), R("pause", {"seconds": 2.0}), R("end", {})]
    assert _why(st, fresh, cal) is None
    for extra in (R("spindle", {"rpm": 0.0, "on": False}), R("tool", {"id": "B8", "upright": False})):
        why = _why(st, fresh, [extra] + cal)
        assert why is not None and "no tool record with a TCP" in why[0], (extra.kind, why)


def test_r8_the_singular_fallback_keeps_the_configuration_asked_for(monkeypatch):
    """PoseBank.solve at a wrist singularity takes the free-angle solution (ik.nearest) only in the configuration
    asked for; one of another configuration falls back to the branch's own solution."""
    from lithocam.studio import analytic_ik, posture
    rw = _bank_robot(axis46_sum_deg=180.0)
    qt = D([10.0, -100.0, 80.0, -81.0, -70.0, -67.0])
    T = np.asarray(rw.tcp(qt), float)
    bank = analytic_ik.PoseBank(rw, 1, lambda k0, k1: T[None, None])
    code = int(posture.classify_code(rw, qt[None])[0])
    other = qt.copy()
    other[4] = -qt[4]                                         # another wrist configuration
    ik = bank.ik
    monkeypatch.setattr(ik, "_singular_row", lambda row: True)
    monkeypatch.setattr(ik, "nearest", lambda TT, QQ: (other[None], np.array([True])))
    q, ok = bank.solve(0, 0, qt, code=code)
    assert ok and int(posture.classify_code(rw, np.asarray(q)[None])[0]) == code, np.degrees(q)
    q, ok = bank.solve(0, 0, qt)                               # no configuration asked: the free-angle one
    assert ok and np.allclose(q, other)


def test_r8_the_expansion_carries_the_cutting_run_warning(monkeypatch):
    """The hook in program._expand: each run from post_validator.cut_run_twists is a CUT_RUN_TWIST typed warning."""
    from test_upright_fix5 import _joint_program
    st, prog = _joint_program()
    robot = program.load_robot("ur10e")
    st.link_planning = {"enabled": False}
    monkeypatch.setattr(PV, "cut_run_twists", lambda *a, **k: [{"first": 1, "last": 2, "deg": 400.0}])
    ex = program.expand(st, robot, prog, {}, q0=HOME)
    iss = [i for i in ex.typed_issues if i.code == "CUT_RUN_TWIST"]
    assert len(iss) == 1 and iss[0].severity == "warning" and "400.0 deg" in iss[0].message
    assert not ex.errors or all("CUT_RUN" not in e for e in ex.errors)


# ================================================================== round 9 (handoffs/tool_upright_round8_audit.md)
@pytest.mark.parametrize("rec", [R("dwell", {"seconds": None}), R("dwell", {"seconds": ""}), R("dwell", {"seconds": []}),
                                 R("dwell", {}), R("pause", {"seconds": float("nan")}), R("pause", {"seconds": "bad"}),
                                 R("pause", {"seconds": None}), R("table", {"deg": True})])
def test_r9_a_time_or_angle_that_is_not_a_number_is_refused(tools, rec):  # noqa: F811
    st, robot = _cell(tools)
    q0 = U + D([20.0, 0, 0, 0, 0, 0])
    for where in ("before", "after"):                         # before a motion, and after the last one
        mv = [_mj(q0), _mj(q0 + D([5.0, 0, 0, 0, 0, 0]))]
        recs = _head(robot) + ([rec] + mv if where == "before" else mv + [rec])
        why = _why(st, robot, recs)
        assert why is not None and ("not a finite" in why[0] or "is not a time" in why[0]), (rec.data, where, why)


def test_r9_M03_the_walk_reads_a_bool_dwell_as_no_time(tools):  # noqa: F811
    st, robot = _cell(tools)
    q0 = U + D([20.0, 0, 0, 0, 0, 0])
    rows, _ = PV.walk(st, _head(robot, spindle=False) + [R("dwell", {"seconds": True}), _mj(q0)], robot, tools)
    assert rows[0]["events"] and math.isnan(rows[0]["events"][-1][1]) and math.isnan(rows[0]["waited"])


@pytest.mark.parametrize("case", ["spindle_preset", "tool_extensions", "wire_load", "cell_io", "end_effector",
                                  "cut_flag", "io_in_post"])
def test_r9_more_that_makes_a_stream_tooled(tools, case):  # noqa: F811
    st, _ = _cell(tools)
    fresh = program.load_robot("ur10e")
    q0 = D([0.0, -80.0, 90.0, -100.0, -90.0, -150.0])
    mv = [_mj(q0), _mj(q0 + D([5.0, 0, 0, 0, 0, 0]))]
    assert not PV.tooled_stream(mv, fresh, st, True)
    kw = {}
    if case == "spindle_preset":
        st.spindle = "kr120_saw_head"
    elif case == "tool_extensions":
        st.tool_extensions = {"W7": 30.0}
    elif case == "wire_load":
        st.wire_load = {"S17": {"mass_kg": 5.0}}
    elif case == "cell_io":
        st.cell_io = "cell_io.json"
    elif case == "end_effector":
        st.end_effector = "ee.json"
    elif case == "cut_flag":
        mv[1] = R("movel", {"q": mv[1].data["q"], "v": 10.0, "cut": True})
    else:
        kw["io_in_post"] = True
    assert PV.tooled_stream(mv, fresh, st, True, kw.get("io_in_post", False))
    why = _why(st, fresh, mv, **kw)
    assert why is not None and "no tool record with a TCP" in why[0], (case, why)


def test_r9_session_post_hands_its_io_option_to_the_gate(monkeypatch):
    """Session.post(options={"io": ...}) writes cell I/O; the gate must know (io_in_post), or a calibration stream
    stayed exempt and posted live I/O."""
    from lithocam.studio import api
    seen = {}

    def gate(*a, **k):
        seen.update(k)
        raise program.PostRefused("stop here")
    monkeypatch.setattr(program, "gate_records", gate)
    s = api.Session("ur10e")
    s.program("Main").add("comment", text="x")
    with pytest.raises(api.ApiError):
        s.post("Main", "urscript", collisions=False, allow_no_collisions=True, options={"io": {"outputs": {}}})
    assert seen.get("io_in_post") is True, seen


@pytest.mark.parametrize("names, refused", [(("A", "B"), True), (("A",), False)])
def test_r9_two_start_records_hold_the_stream_to_every_program(tools, names, refused):  # noqa: F811
    st, robot = _cell(tools)
    st.programs = [program.Program("A", [program.Step("raster", {"tool": "W7"})]),
                   program.Program("B", [program.Step("raster", {"tool": "W7", "wrist_turn_limit":
                                                                 {"axis46_sum_deg": 80.0}})])]
    qa = U + D([20.0, 0, 0, 0, 0, 0])
    qb = qa.copy()
    qb[5] = D(-90.0) - qa[3]
    recs = [R("start", {"name": n}) for n in names] + _head(robot, spindle=False, run_down=True) + [_mj(qa), _mj(qb)]
    why = _why(st, robot, recs)
    assert (why is not None and "outside the wrist turn limit" in why[0]) if refused else why is None, why


def test_r9_M04_a_duplicate_program_name_holds_the_stream_to_every_program(tools):  # noqa: F811
    st, robot = _cell(tools)
    st.programs = [program.Program("A", [program.Step("raster", {"tool": "W7"})]),
                   program.Program("A", [program.Step("raster", {"tool": "W7"})]),
                   program.Program("B", [program.Step("raster", {"tool": "W7", "wrist_turn_limit":
                                                                 {"axis46_sum_deg": 80.0}})])]
    qa = U + D([20.0, 0, 0, 0, 0, 0])
    qb = qa.copy()
    qb[5] = D(-90.0) - qa[3]
    recs = [R("start", {"name": "A"})] + _head(robot, spindle=False, run_down=True) + [_mj(qa), _mj(qb)]
    why = _why(st, robot, recs)
    assert why is not None and "outside the wrist turn limit" in why[0], why


def _spindle_period(st, robot, tools, parts):  # noqa: F811
    """Spindle on, axis 4 at 0, axis 6 from -355 deg; `parts`: ("air", deg) joint moves, ("cut", deg) real cuts,
    ("zero",) a 0 deg joint move, ("tcp",) a tool record with a longer TCP (EXAMPLE), each turning axis 6."""
    q0 = U + D([20.0, 0, 0, 0, 0, 0])
    q0[3], q0[5] = 0.0, D(-355.0)
    _stock_at(st, robot, q0, half_mm=300.0)
    r_mm = tools["W7"].diameter / 2.0
    recs, q = _head(robot) + [_mj(q0)], q0
    for p in parts:
        if p[0] == "air":
            q = q + D([0, 0, 0, 0, 0, p[1]])
            recs.append(_mj(q))
        elif p[0] == "cut":
            q, rc = _cut_from(robot, q + D([0, 0, 0, 0, 0, p[1]]), 1.05 * r_mm)
            recs.append(rc)
        elif p[0] == "zero":
            recs.append(_mj(q))
        elif p[0] == "coast":                                   # stop, 0 s wait, a 0 deg move, start again
            recs += [R("spindle", {"rpm": 0.0, "on": False}), R("dwell", {"seconds": 0.0}), _mj(q),
                     R("spindle", {"rpm": 9000, "on": True})]
        elif p[0] == "tool_id":                                 # another tool id, the same TCP
            recs.append(R("tool", {"id": "W1", "tcp": np.asarray(robot.tcp_offset).tolist(), "upright": True}))
        else:
            T2 = np.asarray(robot.tcp_offset, float).copy()
            T2[2, 3] += 0.010
            robot.tcp_offset = T2
            recs.append(R("tool", {"id": "W7", "tcp": T2.tolist(), "upright": True}))
    return recs


@pytest.mark.parametrize("parts, warn", [
    ([("air", 89.0)] * 2 + [("cut", 89.0)] * 4 + [("air", 89.0)] * 2, 712.0),          # air + cuts + air
    ([("cut", 66.7)] * 3 + [("zero",)] + [("cut", 66.7)] * 3, 400.2),                  # a 0 deg move between
    ([("cut", 66.7)] * 3 + [("tcp",)] + [("cut", 66.7)] * 3, None),                    # a TCP change ends it
    ([("cut", 66.7)] * 3 + [("tool_id",)] + [("cut", 66.7)] * 3, None),                # round 10 (U4): a tool id
    ([("cut", 66.7)] * 3 + [("coast",)] + [("cut", 66.7)] * 3, 400.2)])                # round 10: still coasting
def test_r9_the_warning_covers_the_whole_spindle_on_period(tools, parts, warn):  # noqa: F811
    st, robot = _cell(tools)
    recs = _spindle_period(st, robot, tools, parts)
    runs = PV.cut_run_twists(st, recs, robot, tools)
    if warn is None:
        assert runs == [], runs
    else:
        assert len(runs) == 1 and runs[0]["deg"] == pytest.approx(warn, abs=1.0), runs


def test_r9_the_warning_is_in_the_programs_header_block(tools):  # noqa: F811
    """The CUT_RUN_TWIST line is a header comment: before the first motion of the gated records and of the posted
    program (URScript, one file)."""
    from lithocam import post as _post
    st, robot = _cell(tools)
    st.cable_allowance = {"wrist": {"measured_deg": 360.0, "date": "EXAMPLE, not a measurement"},
                          "table": {"no_cable": True, "turned_by": "operator"}}
    st.link_planning = {"wrist_turn_limit": {"axis46_sum_deg": 360.0}}
    recs = [R("start", {"name": "Main"})] + _cut_chain(st, robot, tools, 89.0, 8) + [R("end", {})]
    ex = program.Expansion([], recs, [], key=_own_key(_entered(st)), collisions=False)
    out = program.gate_records(st, ex, allow_no_collisions=True, tools=tools)   # machine post, cell data entered
    first = next(k for k, r in enumerate(out) if r.kind in ("movej", "movel"))
    k_w = next(k for k, r in enumerate(out) if r.kind == "comment" and
               str(r.data.get("text", "")).startswith("WARNING: the cutting run of records"))
    assert k_w < first
    text = _post.write(out, "urscript")
    lines = text.splitlines()
    i_w = next(i for i, ln in enumerate(lines) if "WARNING: the cutting run of records" in ln)
    i_m = next(i for i, ln in enumerate(lines) if ln.strip().startswith(("movej(", "movel(", "movep(")))
    assert i_w < i_m


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_r9_every_file_of_a_paged_post_carries_the_warning(tools, dialect):  # noqa: F811
    from lithocam import post as _post
    st, robot = _cell(tools)
    st.cable_allowance = {"wrist": {"measured_deg": 360.0, "date": "EXAMPLE, not a measurement"},
                          "table": {"no_cable": True, "turned_by": "operator"}}
    st.link_planning = {"wrist_turn_limit": {"axis46_sum_deg": 360.0}}
    # the plan is the station's own program (the post gate's station key, C9) and the EXAMPLE cable data posts it
    # SIMULATION ONLY (EXAMPLE values never satisfy a machine post); the header lines are the same on that path
    prog = program.Program("Program1")
    st.programs = [prog]
    # the same 712 deg run as 32 cuts of 22.25 deg: enough motions to split after every page takes the whole header
    # block (paged posts round 9), which the 8-cut chain could not
    recs = [R("start", {"name": "Program1"})] + _cut_chain(st, robot, tools, 22.25, 32) + [R("end", {})]
    ex = program.Expansion([], recs, [], key=program.station_key(st, prog, False), collisions=False)
    out = program.gate_records(st, ex, allow_no_collisions=True, tools=tools, cable_sim_only=True)
    n_hdr = next(k for k, r in enumerate(out) if r.kind in ("movej", "movel"))
    files = _post.write_files(out, dialect, max_lines=n_hdr + 40, allow_unknown_payload=True)   # + page lines
    assert len(files) > 2
    assert all("WARNING: the cutting run of records" in f for f in files), [i for i, f in enumerate(files)
                                                                           if "WARNING: the cutting" not in f]


def test_r9_M02_the_singular_fallback_keeps_configuration_0(monkeypatch):
    from lithocam.studio import analytic_ik, posture
    rw = _bank_robot(axis46_sum_deg=360.0)
    qt = D([-140.0, -84.2, -143.7, -42.2, 90.0, -50.0])
    code = int(posture.classify_code(rw, qt[None])[0])
    assert code == 0
    T = np.asarray(rw.tcp(qt), float)
    bank = analytic_ik.PoseBank(rw, 1, lambda k0, k1: T[None, None])
    other = qt.copy()
    other[4] = -qt[4]
    monkeypatch.setattr(bank.ik, "_singular_row", lambda row: True)
    monkeypatch.setattr(bank.ik, "nearest", lambda TT, QQ: (other[None], np.array([True])))
    q, ok = bank.solve(0, 0, qt, code=0)
    assert ok and int(posture.classify_code(rw, np.asarray(q)[None])[0]) == 0, np.degrees(q)


@pytest.mark.parametrize("post_name", ["fanuc_r30ia", "fanuc_rj3"])
def test_r9_a_fanuc_comment_wraps_at_word_boundaries(post_name):
    """The FANUC TP post cut a comment every 20 characters, inside words and numbers; lithocam now wraps the text at
    word boundaries, every piece within 20 characters, nothing lost."""
    from lithocam.posts_compat import adapter
    got = []

    class _Rb:
        def RunMessage(self, text, iscomment=False):
            got.append(text)
    d = adapter._Driver.__new__(adapter._Driver)
    d.robot, d.info = _Rb(), type("I", (), {"name": post_name})()
    text = PV.cut_run_text({"first": 4, "last": 11, "deg": 712.0})
    d.comment(text)
    assert all(len(g) <= 20 for g in got) and " ".join(got) == text, got
    assert any(g.endswith("712.0") or "712.0" in g.split() for g in got)


# ================================================================== round 10 (handoffs/tool_upright_round9_audit.md)
@pytest.mark.parametrize("rec", [R("dwell", {"seconds": 10 ** 400}), R("pause", {"seconds": 10 ** 400}),
                                 R("table", {"deg": 10 ** 400})])
def test_r10_a_number_too_large_for_a_float_refuses_cleanly(tools, rec):  # noqa: F811
    st, robot = _cell(tools)
    q0 = U + D([20.0, 0, 0, 0, 0, 0])
    why = _why(st, robot, _head(robot) + [rec, _mj(q0)])
    assert why is not None and ("not a finite" in why[0] or "is not a time" in why[0]), why
    assert math.isnan(PV.strict_num(10 ** 400))
    if rec.kind != "table":
        assert PV.tooled_stream([rec, _mj(q0)], program.load_robot("ur10e"), program.Station(robot="ur10e"), True)


def test_r10_an_empty_spindle_field_is_no_spindle_preset():
    st = program.Station(robot="ur10e")
    st.spindle = ""
    q0 = D([0.0, -80.0, 90.0, -100.0, -90.0, -150.0])
    assert not PV.tooled_stream([_mj(q0)], program.load_robot("ur10e"), st, True)


def test_r10_U15_the_gate_hands_io_in_post_to_the_validator(tools):  # noqa: F811
    """An exempt stream posts through the gate; with the post's own cell I/O (io_in_post) it is refused for its
    missing tool record (end to end through gate_records and PV.validate, nothing patched)."""
    st, _ = _cell(tools)
    q0 = D([0.0, -80.0, 90.0, -100.0, -90.0, -150.0])
    recs = [R("start", {"name": "Cal"}), _mj(q0), _mj(q0 + D([5.0, 0, 0, 0, 0, 0])), R("end", {})]
    ex = program.Expansion([], recs, [], key=_own_key(st), collisions=False)
    # SIMULATION ONLY (the bare station): the calibration stream without a tool record passes, with io_in_post it
    # is refused (the gate hands io_in_post to the validator)
    program.gate_records(st, ex, allow_no_collisions=True, tools=tools, cable_sim_only=True)
    with pytest.raises(program.PostRefused, match="no tool record with a TCP"):
        program.gate_records(st, ex, allow_no_collisions=True, tools=tools, io_in_post=True, cable_sim_only=True)
    # a machine post on the entered cell data (merge audit S3): refused either way, the stricter machine rule
    ex.key = _own_key(_entered(st))
    for kw in ({}, {"io_in_post": True}):
        with pytest.raises(program.PostRefused, match="no tool record with a TCP"):
            program.gate_records(st, ex, allow_no_collisions=True, tools=tools, **kw)
