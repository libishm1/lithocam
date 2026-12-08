# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Round 5 of the tool-upright fixes (lithocam_office/handoffs/tool_upright_fix4_audit.md, task 029): the post gate's
one producer-independent validator (studio.post_validator) is the authority. Every record-level attack of the audits
015, 019, 022, 025 and 029 runs here against it; the fixes of the 029 findings and the six surviving mutations each
have a test that fails with the fault planted back (handoffs/tool_upright_fix5.md)."""
import math

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post  # noqa: E402
from lithocam.studio import cell_limits as CL, link_limits as LL, post_validator as PV, program, upright  # noqa: E402
from test_link_limits import FIELDS, HOME_UR, UNWIND, tools  # noqa: E402,F401
from test_upright_fix4 import _Sampled, _Wall, _after_cut, _undercut  # noqa: E402

R = post.Rec
HOME = np.radians(HOME_UR)
WIDE_CABLES = {"wrist": {"measured_deg": 720.0, "date": "EXAMPLE, not a measurement"},
               "table": {"no_cable": True, "turned_by": "operator"}}
U = np.radians(UNWIND["pose_deg"])


def _cell(tools, key="ur10e"):  # noqa: F811
    st = program.Station(robot=key, **FIELDS)
    # round 7: the validator holds every motion record to the wrist window (no cable data: the placeholder's 180 deg
    # on axis 4 + axis 6); EXAMPLE cable data (not a measurement) widens it so each test reaches the rule it tests.
    # The window has its own tests (test_upright_fix6)
    st.cable_allowance = WIDE_CABLES
    robot = program.load_robot(key)
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    return st, robot


def _stock_at(st, robot, q, half_mm=60.0):
    """A stock box around the tool tip at q (work frame, mm)."""
    p = (np.asarray(robot.tcp(q), float)[:3, 3] - np.asarray(st.work_xyz, float)) * 1000.0
    st.stock = {"xmin": p[0] - half_mm, "xmax": p[0] + half_mm, "ymin": p[1] - half_mm, "ymax": p[1] + half_mm,
                "zmin": p[2] - half_mm, "zmax": p[2] + half_mm}


def _head(robot, spindle=True, run_down=False):
    out = [R("tool", {"id": "W7", "tcp": np.asarray(robot.tcp_offset).tolist(), "upright": True}),
           R("spindle", {"rpm": 9000, "on": True})]
    if not spindle:
        out += [R("spindle", {"rpm": 0.0, "on": False})] + \
            ([R("dwell", {"seconds": UNWIND["spindle_rundown_s"]})] if run_down else [])
    return out


def _mj(q):
    return R("movej", {"q": np.asarray(q, float).tolist(), "vj": 0.2})


def _ml(robot, q, cut=False, v=10.0):
    d = {"q": np.asarray(q, float).tolist(), "pose": np.asarray(robot.tcp(q), float).tolist(), "v": v}
    if cut:
        d["cut"] = True
    return R("movel", d)


def _cut_from(robot, q, dx_mm):
    """A straight cut of dx_mm along world x from q (tool orientation kept)."""
    T = np.asarray(robot.tcp(q), float)
    T2 = T.copy()
    T2[0, 3] += dx_mm / 1000.0
    q2, ok = program.solve_start(robot, T2, q)
    assert ok
    return q2, R("movel", {"q": np.asarray(q2).tolist(), "pose": T2.tolist(), "v": 10.0, "cut": True})


def _why(st, robot, recs, **kw):
    kw.setdefault("require_swept", False)
    return PV.validate(st, recs, robot, **kw)


# ------------------------------------------------------------------ the audits' record attacks, at the validator
def test_015_a_240_deg_unwind_interleaved_with_0_mm_linear_moves_is_refused(tools):  # noqa: F811
    st, robot = _cell(tools)
    q0 = U + np.radians([20.0, 0, 0, 0, 0, 0])
    recs = _head(robot) + [_mj(q0)]
    for j in range(1, 5):
        q = q0 + np.radians([0, 0, 0, 0, 0, 60.0 * j])
        recs += [_mj(q), _ml(robot, q)]
    why = _why(st, robot, recs)
    assert why is not None and "turn the wrist 180.0 deg" in why[0] and not why[1], why


@pytest.mark.parametrize("fake", ["zero_length", "outside_the_stock", "no_feed", "spindle_off"])
def test_029_fake_cuts_never_reset_the_wrist_travel(tools, fake):  # noqa: F811
    """029 focus 1: a 0 mm cut after every two 89 deg free moves reset the run: a 534 deg spindle-on unwind passed
    every gate. A cut counts only with a feed, tip travel, the spindle on and a tip path in the stock."""
    st, robot = _cell(tools)
    # since round 6 the validator holds cutting records to the wrist window (no cable data: the placeholder's 180 deg
    # on axis 4 + axis 6); EXAMPLE cable data (not a measurement) widens it so the run rule is the one tested
    st.cable_allowance = WIDE_CABLES
    q0 = U + np.radians([20.0, 0, 0, 0, 0, -270.0])
    _stock_at(st, robot, q0)
    if fake == "outside_the_stock":
        st.stock = {k: v + (500.0 if k.startswith("x") else 0.0) for k, v in st.stock.items()}
    recs = _head(robot) + [_mj(q0)]
    q = q0
    for j in range(1, 7):
        q = q0 + np.radians([0, 0, 0, 0, 0, 89.0 * j])
        recs.append(_mj(q))
        if j % 2 == 0:
            if fake == "zero_length":
                recs.append(_ml(robot, q, cut=True))
            else:
                q, rc = _cut_from(robot, q, 5.0)
                if fake == "no_feed":
                    rc.data["v"] = 0.0
                if fake == "spindle_off":
                    recs.append(R("spindle", {"rpm": 0.0, "on": False}))
                recs.append(rc)
                if fake == "spindle_off":
                    recs.append(R("spindle", {"rpm": 9000, "on": True}))
                q0 = q - np.radians([0, 0, 0, 0, 0, 89.0 * j])
    why = _why(st, robot, recs)
    assert why is not None and "the wrist" in why[0] and "since the last cut" in why[0], why


def test_029_a_real_cut_in_the_stock_ends_the_run(tools):  # noqa: F811
    """The reference: 2 x 89 deg, a 5 mm cut in the stock with the spindle on, 2 x 89 deg: posted."""
    st, robot = _cell(tools)
    q0 = U + np.radians([20.0, 0, 0, 0, 0, 0])
    _stock_at(st, robot, q0)
    recs = _head(robot) + [_mj(q0)]
    q = q0
    for j in (1, 2):
        q = q0 + np.radians([0, 0, 0, 0, 0, 89.0 * j])
        recs.append(_mj(q))
    q, rc = _cut_from(robot, q, 5.0)
    recs.append(rc)
    for j in (1, 2):
        recs.append(_mj(q + np.radians([0, 0, 0, 0, 0, 89.0 * j])))
    assert _why(st, robot, recs) is None


@pytest.mark.parametrize("key", ["kr120", "ur10e"])
def test_025_a_spindle_on_wrist_flip_alone_is_refused(tools, key):  # noqa: F811
    """025/029: an axis 5 sign flip of 0.0008 deg with the tool horizontal (proven upright, no wrist travel): only the
    configuration rule can refuse it, with the spindle running. Tightened 2026-12-06 (home in the work
    configuration): stopped and run down it is refused too (no configuration change in any transit); a move that
    keeps the configuration posts."""
    st, robot = _cell(tools, key)
    a = np.radians([20.0, -90.0, 90.0, -180.0, -0.0004, 0.0])
    b = a.copy()
    b[4] = -a[4]
    assert not upright.joint_moves(robot, a[None], b[None])[0][0]
    why = _why(st, robot, _head(robot) + [_mj(a), _mj(b)])
    assert why is not None and "changes the arm or wrist configuration" in why[0], why
    why = _why(st, robot, _head(robot, spindle=False, run_down=True) + [_mj(a), _mj(b)])
    assert why is not None and "split the job into two programs" in why[0], why
    c = a + np.radians([5.0, 0, 0, 0, 0, 5.0])
    assert _why(st, robot, _head(robot, spindle=False, run_down=True) + [_mj(a), _mj(c)]) is None


@pytest.mark.parametrize("key", ["kr120", "ur10e"])
def test_025_a_wrist_spin_after_an_axis_5_flip_is_refused(tools, key):  # noqa: F811
    st, robot = _cell(tools, key)
    if key == "kr120":
        q0 = np.radians([30.0, -90.0, 90.0, -170.0, -0.5, -170.0])
        moves = [[0, 0, 0, 0, 1.0, 0]] + [[0, 0, 0, 68.0 * j, 1.0, 68.0 * j] for j in range(1, 6)]
    else:
        q0 = np.radians([0.0, -80.0, 90.0, -100.0, -0.0005, -270.0])
        moves = [[0, 0, 0, 0, 0.001, 0]] + [[0, 0, 0, 0, 0.001, 540.0 * j / 7] for j in range(1, 8)]
    recs = _head(robot) + [_mj(q0)] + [_mj(q0 + np.radians(m)) for m in moves]
    why = _why(st, robot, recs)
    assert why is not None and not why[1] and ("configuration" in why[0] or "the wrist" in why[0] or
                                                "horizontal" in why[0]), why


@pytest.mark.parametrize("cut", [False, True])
def test_025_029_every_motion_is_held_to_the_axis_limits(tools, cut):  # noqa: F811
    """025: axis 4 +350 -> +380 deg with the spindle on passed; 029: a cutting move was never held to the limits."""
    st, robot = _cell(tools)
    q0 = U + np.radians([20.0, 0, 0, 0, 0, 0])
    q0[3] = math.radians(350.0)
    q1 = q0 + np.radians([0, 0, 0, 30.0, 0, 0])
    recs = _head(robot) + [_mj(q0), _ml(robot, q1, cut=True) if cut else _mj(q1)]
    why = _why(st, robot, recs)
    assert why is not None and "axis 4 at 380.0 deg, outside its limits" in why[0], why


def test_025_a_180_deg_spin_with_the_spindle_on_is_refused_and_stopped_it_is_not(tools):  # noqa: F811
    """Tightened 2026-12-06 (round 6): 180 deg reached is refused with the spindle stopped too, as the planner reads
    it (program.unwind_route unwinds at UNWIND_DEG); just under it, stopped, posts."""
    st, robot = _cell(tools)
    q0 = U + np.radians([20.0, 0, 0, 0, 0, 0])
    moves = [_mj(q0 + np.radians([0, 0, 0, 0, 0, 60.0 * j])) for j in (1, 2, 3)]
    why = _why(st, robot, _head(robot) + [_mj(q0)] + moves)
    assert why is not None and "180.0 deg (at or over 180 deg)" in why[0] and not why[1], why
    why = _why(st, robot, _head(robot, spindle=False, run_down=True) + [_mj(q0)] + moves)
    assert why is not None and "180.0 deg (at or over 180 deg)" in why[0] and not why[1], why
    under = [_mj(q0 + np.radians([0, 0, 0, 0, 0, 59.9 * j])) for j in (1, 2, 3)]
    assert _why(st, robot, _head(robot, spindle=False, run_down=True) + [_mj(q0)] + under) is None


def test_025_a_dwell_that_is_not_a_finite_time_is_refused(tools):  # noqa: F811
    st, robot = _cell(tools)
    for bad in (float("nan"), float("inf"), -1.0):
        recs = _head(robot, spindle=False) + [R("dwell", {"seconds": bad}), _mj(U), _mj(U + np.radians([0] * 5 + [90]))]
        why = _why(st, robot, recs)
        assert why is not None and "not a finite time" in why[0], (bad, why)


def test_025_a_joint_move_from_past_horizontal_is_refused(tools):  # noqa: F811
    from lithocam.studio.kinematics import axis_angle
    st, robot = _cell(tools)
    q0 = U + np.radians([20.0, 0, 0, 0, 0, 0])
    P = np.asarray(robot.tcp(q0), float)
    P[:3, :3] = axis_angle([0.0, 1.0, 0.0], math.radians(100.0)) @ P[:3, :3]
    q1, ok = program.solve_start(robot, P, q0)
    assert ok
    why = _why(st, robot, _head(robot) + [_mj(q0), _mj(q1), _mj(q1 + np.radians([0, 10.0, 0, -10.0, 0, 0]))])
    assert why is not None and "horizontal" in why[0], why


@pytest.mark.parametrize("moves", [[[85.0, 0, 0, 0, 0, 0]] * 3, [[85.0, 5.0, 0, -5.01, 0, 0]] * 2,
                                   [[90.0, 50.0, -50.0, 0, 0, 0]] * 2])
def test_019_029_a_spindle_on_axis_1_swing_over_the_link_travel_is_refused(tools, moves):  # noqa: F811
    """029: J1 alone 3 x 85 deg and J1 + J2 + J4 0.01 deg off ARM_TOL passed with the spindle on; 019: a 180 deg arm
    swing away from the unwind pose (axis 1 180, axes 2, 3 +-50) in two pieces. Stopped and run down: posted."""
    st, robot = _cell(tools)
    q = U + np.radians([-100.0, 0, 0, 0, 0, 0])
    recs = [_mj(q)]
    for m in moves:
        q = q + np.radians(m)
        recs.append(_mj(q))
    why = _why(st, robot, _head(robot) + recs)
    assert why is not None and ("turn axis 1" in why[0] or "configuration" in why[0]), why
    if moves[0][1] == 0:
        assert _why(st, robot, _head(robot, spindle=False, run_down=True) + recs) is None


def test_019_an_arm_run_away_from_the_unwind_pose_is_not_an_unwind(tools):  # noqa: F811
    """019: a 200 deg held axis 3 / axis 4 run away from the unwind pose (spindle stopped and run down) passed when a
    spindle-on move closed it at the pose. The validator reads the run from the joints: away from the pose it is a
    free wrist travel of 200 deg; where the run changes the arm configuration, that is refused first (2026-12-06)."""
    st, robot = _cell(tools)
    q0 = U + np.radians([30.0, 0, 0, 0, 0, 0])
    recs = _head(robot, spindle=False, run_down=True) + [_mj(q0)]
    for j in (1, 2, 3):
        recs.append(_mj(q0 + np.radians([0, 200.0 / 3 * j, 0, -200.0 / 3 * j, 0, 0])))
    why = _why(st, robot, recs)
    assert why is not None and ("unwind the wrist" in why[0] or "split the job" in why[0]), why


@pytest.mark.parametrize("case", ["retract_then_plunge_back", "plunge_past_the_cut", "turn_at_the_stone",
                                  "half_retract", "over_retract"])
def test_015_022_the_undercut_exemption_at_the_validator(tools, case):  # noqa: F811
    """015: a 0 mm retract turned in place at the stone; 022: a retract then a plunge back, and a plunge past the cut,
    took the cut's exemption. The full retract and its turn pass."""
    st, robot, recs, T = _undercut(tools)
    # the synthetic undercut turns axis 4 by 94 deg in place (not split here): a travel that holds it, EXAMPLE
    st.link_limits = {"joint_speed_pct": 25.0, "max_travel_deg": 180.0, "note": "EXAMPLE"}
    st.unwind = FIELDS["unwind"]
    st.cable_allowance = WIDE_CABLES                     # EXAMPLE (round 7: the window on every record)
    p = (np.asarray(recs[5].data["pose"], float)[:3, 3] - np.asarray(st.work_xyz, float)) * 1000.0
    st.stock = {"xmin": p[0] - 80, "xmax": p[0] + 80, "ymin": p[1] - 120, "ymax": p[1] + 120, "zmin": p[2] - 80,
                "zmax": p[2] + 40}
    poses = {"retract_then_plunge_back": [T(-10.0), T(0.0), T(0.0, True)],
             "plunge_past_the_cut": [T(20.0), T(20.0, True)], "turn_at_the_stone": [T(0.0, True)],
             "half_retract": [T(-10.0), T(-10.0, True)], "over_retract": [T(-40.0), T(-40.0, True)]}[case]

    def run(ps):
        rr = _after_cut(robot, recs, ps)
        return [rr[0], R("spindle", {"rpm": 9000, "on": True})] + rr[1:]
    why = _why(st, robot, run(poses))
    assert why is not None and "horizontal" in why[0], why
    assert _why(st, robot, run([T(-20.0), T(-20.0, True)])) is None


def test_029_an_inverted_tool_tcp_is_read_from_the_tool_record(tools):  # noqa: F811
    """029: the arm move's upright proof (link_limits.py:424) used the robot's own TCP, not the tool record's: an
    arm move with the tool pointing straight up passed LL.gate_check on a fresh robot. Both gates refuse it now."""
    st, _ = _cell(tools)
    fresh = program.load_robot("ur10e")
    flip = np.diag([1.0, -1.0, -1.0, 1.0])               # the tool turned half a turn about flange x: points up
    qa = U.copy()
    qb = qa + np.radians([0, -10.0, 20.0, -10.0, 0, 0])   # holds the tool to the arm (axes 2 + 3 + 4)
    assert LL.held_arm_move(fresh, qa, qb)
    recs = [R("tool", {"id": "W7", "tcp": flip.tolist(), "upright": True}), R("spindle", {"rpm": 0.0, "on": False}),
            R("dwell", {"seconds": UNWIND["spindle_rundown_s"]}), _mj(qa), R("movej", {"q": qb.tolist(), "vj": 0.2,
                                                                                      "arm_move": True})]
    why = LL.gate_check(st, recs, fresh)
    assert why is not None and "not proven to keep the tool" in why[0], why
    why = _why(st, fresh, recs)
    assert why is not None and "from straight down" in why[0], why


@pytest.mark.parametrize("key", ["kr120", "ur10e"])
def test_029_a_configuration_change_without_a_closed_form_is_refused(tools, monkeypatch, key):  # noqa: F811
    """029 focus 5 (f3_flip_config): without a closed form arm_change said no change. With analytic_ik.for_robot
    gone, a spindle-on axis 5 flip is refused by both gates; on the KR120 (spherical wrist, the geometry reads the
    configuration) a small move that keeps it is not a change and an elbow change is. The validator refuses the flip
    too (its first rule to fire may be the upright proof of the same move)."""
    from lithocam.studio import analytic_ik
    st, robot = _cell(tools, key)
    q0 = (np.radians([30.0, -90.0, 90.0, -170.0, -0.5, -170.0]) if key == "kr120" else
          np.radians([0.0, -80.0, 90.0, -100.0, -0.0005, -270.0]))
    flip = q0.copy()
    flip[4] = -q0[4]
    monkeypatch.setattr(analytic_ik, "for_robot", lambda r: None)
    assert PV.config_change(robot, q0, flip)
    recs = _head(robot) + [_mj(q0), _mj(flip)]
    assert _why(st, robot, recs) is not None
    why = LL.gate_check(st, recs, robot)
    assert why is not None and "configuration" in why[0], why
    if key == "ur10e":                       # no closed form and no spherical wrist: not proven kept (fail closed)
        assert PV.geo_config(robot, q0) is None
        assert PV.config_change(robot, q0, q0 + np.radians([5.0, 0, 0, 0, 0, 0]))
    if key == "kr120":
        assert PV.geo_config(robot, q0) is not None
        assert not PV.config_change(robot, q0, q0 + np.radians([5.0, 0, 0, 0, 0, 5.0]))
        q1 = q0.copy()
        q1[2] = -q0[2]                                          # the elbow on the other side
        assert PV.config_change(robot, q0, q1)


# ------------------------------------------------------------------ 029 focus 2: the statue steps cast the swept check
class _SweptOnly(_Sampled):
    """No contact at a sample, a contact on every motion between two (what only a swept check sees)."""
    name = "fake swept contact"

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        return True


class _NoGuard:
    def pose_moves_hit(self, PA, PB, EA, EB):
        return np.zeros(len(PA), bool)

    def joint_moves_hit(self, QA, QB, EA, EB):
        return np.zeros(len(QA), bool)


@pytest.mark.parametrize("cell", [_SweptOnly, _Sampled])
def test_the_statue_move_checks_cast_the_swept_check_and_fail_closed(cell):
    """029 focus 2: the tilted and E1 statue steps (statue_ops.check_link_moves, check_plain_moves) checked discrete
    samples only: a contact between the samples, or a backend without a continuous check, passed (seg_bad 0)."""
    from lithocam.studio import statue_ops
    kinds = ["feed", "rapid", "rapid", "rapid", "feed"]
    qs = [HOME + np.radians([0.5 * j, 0, 0, 0, 0, 0]) for j in range(5)]          # under the 2 deg sampling step
    e = np.zeros(5)
    oks = [True] * 5
    marks, exits = statue_ops.check_plain_moves(cell(), kinds, qs, oks, e)
    assert marks >= 1 and exits == [1] and not oks[2], (marks, exits, oks)
    oks = [True] * 5
    poses = [np.eye(4)] * 5
    rep, refuse = statue_ops.check_link_moves(_NoGuard(), kinds, qs, oks, e, poses, cell=cell(), table_e1=True)
    assert rep["cell"] >= 1 and refuse, (rep, refuse)


# ------------------------------------------------------------------ (d) the swept result of every non-cutting motion
class _Clear(_Sampled):
    name = "fake clear"

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        return False


def _joint_program():
    st = program.Station(robot="ur10e")
    j = [(np.degrees(HOME) + [d, 0, 0, 0, 0, 0]).tolist() for d in (20.0, 40.0)]
    return st, program.Program("J", [program.Step("movej", {"joints": x}) for x in j])


def test_every_non_cutting_motion_carries_its_swept_result_and_a_stale_one_refuses():
    st, prog = _joint_program()
    robot = program.load_robot("ur10e")
    st.link_planning = {"enabled": False}
    ex = program.expand(st, robot, prog, {}, q0=HOME, backend=_Clear())
    mv = [r for r in ex.records if r.kind in ("movej", "movel")]
    assert len(mv) >= 2 and all(r.data.get("swept") for r in mv[1:]), [r.data.get("swept") for r in mv]
    assert PV.validate(st, ex.records, robot, require_swept=True) is None
    # a posted joint changed after the check: its result no longer matches (fail closed)
    bad = [R(r.kind, dict(r.data)) for r in ex.records]
    k = max(i for i, r in enumerate(bad) if r.kind == "movej")
    bad[k].data["q"] = (np.asarray(bad[k].data["q"]) + 1e-4).tolist()
    why = PV.validate(st, bad, robot, require_swept=True)
    assert why is not None and "no swept collision check" in why[0], why
    # the result taken off: refused
    bad = [R(r.kind, {kk: v for kk, v in r.data.items() if kk != "swept"}) for r in ex.records]
    assert "no swept collision check" in PV.validate(st, bad, robot, require_swept=True)[0]


def test_a_backend_without_a_continuous_check_gives_no_swept_result():
    st, prog = _joint_program()
    robot = program.load_robot("ur10e")
    st.link_planning = {"enabled": False}
    ex = program.expand(st, robot, prog, {}, q0=HOME, backend=_Sampled())
    assert any(i.code == "SWEPT_NOT_PROVEN" for i in ex.typed_issues)
    why = PV.validate(st, ex.records, robot, require_swept=True)
    assert why is not None and "no swept collision check" in why[0], why


def test_a_swept_contact_refuses_unless_colliding_samples_are_allowed():
    st, prog = _joint_program()
    robot = program.load_robot("ur10e")
    st.link_planning = {"enabled": False}
    ex = program.expand(st, robot, prog, {}, q0=HOME, backend=_Wall(0, float(HOME[0] + math.radians(31.0))))
    assert any(i.code == "SWEPT_CONTACT" for i in ex.typed_issues)
    why = PV.validate(st, ex.records, robot, require_swept=True)
    assert why is not None and "found a contact" in why[0], why
    assert PV.validate(st, ex.records, robot, require_swept=True, allow_contact=True) is None


# ------------------------------------------------------------------ 029 focus 6: the cable report names what the gate refuses
def _seg(q_deg, feed):
    from types import SimpleNamespace
    q = np.radians(np.asarray(q_deg, float))
    return SimpleNamespace(q=q, feed=np.asarray(feed, bool), ok=np.ones(len(q), bool), e1=None, yaw=0.0)


@pytest.mark.parametrize("case", ["out_and_back", "axis5_200", "exact_180", "before_the_first_cut"])
def test_the_cable_report_names_the_four_unwinds_the_gate_refuses(case):
    cab = CL.cable_settings({"wrist": {"measured_deg": 720.0, "date": "EXAMPLE"},
                             "table": {"no_cable": True, "turned_by": "operator"}})
    w = {"out_and_back": [0, 150, 0, 150], "exact_180": [0, 60, 120, 180]}.get(case)
    if case == "axis5_200":
        q = [[0, -90, 90, -90, 10 + a, 0] for a in (0, 100, 200)]
        feed = [1, 0, 1]
    elif case == "before_the_first_cut":
        q = [[0, -90, 90, -90, -90, a] for a in (0, 120, 240)] + [[0, -90, 90, -90, -90, 240]]
        feed = [0, 0, 0, 1]
    else:
        q = [[0, -90, 90, -90, -90, a] for a in w]
        feed = [1] + [0] * (len(w) - 2) + [1]
    rep = CL.cable_report([_seg(q, feed)], cab)
    assert [m["kind"] for m in rep["named_moves"]] == ["unwind"], rep["named_moves"]


# ------------------------------------------------------------------ the six surviving mutations of the 029 audit
def test_F4_S1_the_run_sums_the_twist_not_axis_5(tools):  # noqa: F811
    """F4_S1 (link_limits: axis 5 in the run sum) is decided by the owner (2026-12-06): the run limit counts the
    twist only, axes 4, 6 and 4 + 6, in the one rule of the planner and both gates (post_validator.wrist_step). An
    axis 5 back-and-forth summing 240 deg (net 0, every move inside the link travel) posts with the spindle on; a
    twist of 80 deg on axis 4 and 100 deg on axis 6 (180 deg on their sum, the spindle on) is refused by both
    gates, on the sum alone."""
    st, robot = _cell(tools)
    q0 = U + np.radians([20.0, 0, 0, 0, 0, 0])
    bend = _head(robot) + [_mj(q0)] + [_mj(q0 + np.radians([0, 0, 0, 0, a, 0])) for a in (60.0, 0.0, 60.0, 0.0)]
    assert LL.gate_check(st, bend, robot) is None
    assert _why(st, robot, bend) is None
    twist = _head(robot) + [_mj(q0)] + [_mj(q0 + np.radians([0, 0, 0, 40.0 * j, 0, 50.0 * j])) for j in (1, 2)]
    for why in (LL.gate_check(st, twist, robot), _why(st, robot, twist)):
        assert why is not None and "180.0 deg" in why[0], why


def test_F4_S2_the_link_gate_proves_a_spindle_on_move_under_the_tool_record_tcp(tools):  # noqa: F811
    st, _ = _cell(tools)
    fresh = program.load_robot("ur10e")                        # tcp_offset: the flange, the tool down at U
    tilt = np.eye(4)
    from lithocam.studio.kinematics import axis_angle
    tilt[:3, :3] = axis_angle([1.0, 0.0, 0.0], math.radians(100.0))
    q0 = U + np.radians([20.0, 0, 0, 0, 0, 0])
    recs = [R("tool", {"id": "W7", "tcp": tilt.tolist(), "upright": True}), R("spindle", {"rpm": 9000, "on": True}),
            _mj(q0), _mj(q0 + np.radians([0, 0, 0, 0, 0, 10.0]))]
    why = LL.gate_check(st, recs, fresh)
    assert why is not None and "not proven to keep the tool" in why[0], why


def test_F4_S4_an_approach_in_the_wrong_sense_takes_no_exemption(tools):  # noqa: F811
    """upright.py:301: the approach's sense (towards the stone) had no test. An approach that comes out of the stone
    (from 20 mm inside along the tool axis back to the cut start) is not the cut's approach: its turn is refused."""
    from lithocam.studio.analytic_ik import solve_path
    from lithocam.studio.kinematics import axis_angle
    robot = program.load_robot("ur10e")
    robot.tcp_offset = program.Station(robot="ur10e").tool_tcp(tools["W7"])
    st = program.Station(robot="ur10e", approach_mm=20.0, safe_height_mm=150.0)
    Rt = axis_angle([0.0, 1.0, 0.0], math.radians(110.0)) @ np.diag([1.0, -1.0, -1.0])
    D = np.diag([1.0, -1.0, -1.0])
    z = Rt[:, 2]
    p0 = np.array([0.60, 0.0, 0.30])

    def T(Rm, p):
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = Rm, p
        return M
    p_in = p0 + z * 0.020                                       # 20 mm on the stone side of the cut start

    def recs_for(p_from):
        poses = [T(D, p_from + [0, 0, 0.15]), T(D, p_from), T(Rt, p_from), T(Rt, p0), T(Rt, p0 + [0, 0.06, 0])]
        q0, ok = program.solve_start(robot, poses[0], HOME)
        assert ok
        out = [R("tool", {"id": "W7", "tcp": robot.tcp_offset.tolist(), "upright": True}),
               R("movej", {"q": q0.tolist()})]
        q = q0
        for k, P in enumerate(poses[1:], start=1):
            Q, oks = solve_path(robot, [program.interp_pose(poses[k - 1], P, t) for t in np.linspace(0, 1, 40)[1:]], q)
            assert all(oks)
            q = np.asarray(Q[-1])
            out.append(R("movel", {"q": q.tolist(), "pose": P.tolist(), "v": 50.0, "cut": k == 4}))
        return out
    assert upright.gate_check(st, recs_for(p0 - z * 0.020), robot) is None          # the right sense: posted
    why = upright.gate_check(st, recs_for(p_in), robot)
    assert why is not None and "above horizontal" in why, why


def test_F4_S5_a_wire_break_through_a_wall_between_its_samples_is_replanned(tmp_path, monkeypatch):
    """program.py:1262: the break's swept check decides whether the link planner plans a wire break; a contact on the
    motion between the break's samples (none at a sample) must send it to the planner."""
    from test_upright_fix4 import _wire_station
    from lithocam.studio.planner import NumpyBackend
    st = _wire_station(tmp_path)
    robot = program.load_robot("ur10e")
    calls = []

    def plan(self, qa, qb, ea=0.0, eb=0.0, *a, **k):
        calls.append((np.asarray(qa, float), np.asarray(qb, float)))
        raise RuntimeError("planned")
    monkeypatch.setattr(program._Links, "plan", plan)
    from lithocam.studio import planner
    real = planner.ladder

    def ladder(*a, **k):                     # a break in the middle of the face (the rulings do not join there)
        r = real(*a, **k)
        if len(r.rungs) > 4:
            r.breaks = type(r.breaks)(list(r.breaks) + [r.rungs[len(r.rungs) // 2]])
        return r
    monkeypatch.setattr(planner, "ladder", ladder)
    st.programs[0].steps[0].params["feed"] = 120.0

    class Be(NumpyBackend):
        name, checks_collision = "fake wire swept", True

        def in_collision(self, q, e1=None):
            return False

        def in_collision_swept(self, qa, qb, ea=None, eb=None):
            return True
    try:
        program.expand(st, robot, st.programs[0], {}, backend=Be(robot, [program.HOME["ur10e"]]))
    except RuntimeError:
        pass
    assert calls, "no wire break was sent to the link planner"


def test_F4_S6_plan_unwind_rejects_a_linear_move_that_unwinds_the_wrist(tools, monkeypatch):  # noqa: F811
    """link_limits.py:934: a candidate whose linear move into the unwind pose unwinds the wrist itself is not taken.
    With every candidate's move named an unwind, no plan is made."""
    st, robot = _cell(tools)
    qa = U + np.radians([60.0, 0, 0, 0, 0, 0])
    qb = qa + np.radians([0, 0, 0, 0, 0, 200.0])
    real = LL.named_move
    monkeypatch.setattr(LL, "named_move", lambda a, b: ("unwind", 999.0, 0.0) if np.array_equal(np.asarray(a), qa)
                        else real(a, b))
    plan, why = LL.plan_unwind(robot, qa, qb, st.work_frame(), upright.fields(st), LL.unwind_settings(st),
                               LL.limits(st), 100.0, "ur10e")
    assert plan is None and "no continuous solution" in why, why
    monkeypatch.setattr(LL, "named_move", real)
    plan, why = LL.plan_unwind(robot, qa, qb, st.work_frame(), upright.fields(st), LL.unwind_settings(st),
                               LL.limits(st), 100.0, "ur10e")
    assert plan is not None, why


def test_F4_06_apply_refuses_a_split_whose_pieces_the_travel_rule_refuses(monkeypatch):
    """link_limits.py:254: apply's own check that every piece passes the gate's travel rule (travel_over). Under a
    rule that refuses the pieces too, the move is refused, never posted split."""
    robot = program.load_robot("ur10e")
    st = program.Station(robot="ur10e", **FIELDS)
    recs = [R("movej", {"q": HOME.tolist(), "vj": 0.25}),
            R("movej", {"q": (HOME + np.radians([150.0, 0, 0, 0, 0, 0])).tolist(), "vj": 0.25})]
    assert not LL.apply([R(r.kind, dict(r.data)) for r in recs], robot, LL.limits(st), 100.0)["refused"]
    monkeypatch.setattr(LL, "travel_over", lambda a, b, tr: 0)
    out = LL.apply([R(r.kind, dict(r.data)) for r in recs], robot, LL.limits(st), 100.0)
    assert out["refused"] and "a piece turns an axis over the travel" in out["refused"][0][1], out["refused"]


def test_the_print_fallback_without_the_motion_check_fails_closed(tmp_path, monkeypatch):
    """029 focus 5 (m_print_fallback): the fallback dropped the table angle E1 and the guards (34 contacts on an E1
    probe became 0). Without the expansion's motion check every print sample is now marked not proven; with it (the
    expansion's path) a clear cell marks none. Taking the fallback in place of motion_hits fails this test."""
    import re
    from lithocam.studio import planner
    from test_upright_fix4 import _print_session
    s, r = _print_session(tmp_path)
    assert r.ok, r.errors
    monkeypatch.setattr(planner, "deferred_backend", lambda st, cells: _Clear())
    r2 = s.simulate("P", collisions=True)
    assert not any("no motion check was given" in m for m in r2.messages)
    hit = [m for m in r2.messages if "collision check (fake clear)" in m and "samples in contact" in m]
    assert hit and all(re.search(r": 0 of \d+ samples in contact", m) for m in hit), hit
