# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The independent audit of the tool-upright fix round 2 (lithocam_office/handoffs/tool_upright_fix2_audit.md, made at
df45f94), on 9548290: every move producer runs the swept check (fail closed without one), the undercut retract and
approach exemption reads the sense of the move, the surviving mutations of the audit are killed, and a large axis 1
unwind turns axis 6 no more than its single-axis turns need, split within the travel by the gate's own rule. Each
test fails with its fix taken out (planted faults, handoffs/tool_upright_fix4.md)."""
import json
import math
import re

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post  # noqa: E402
from lithocam.studio import cam, link_limits as LL, program, upright  # noqa: E402
from lithocam.studio.planner import NumpyBackend  # noqa: E402
from test_link_limits import FIELDS, HOME_UR, UNWIND, _tilted_cut_records, tools  # noqa: E402,F401
from test_tool_upright import KR_A, KR_B, part  # noqa: E402,F401

R = post.Rec
HOME = np.radians(HOME_UR)


# ------------------------------------------------------------------ fake collision backends (no Tesseract)
class _Wall:
    """A wall at axis j = w (rad), thinner than the samples: only a swept check across it collides."""
    name = "fake wall"
    checks_collision = True

    def __init__(self, j, w):
        self.j, self.w = int(j), float(w)

    def in_collision(self, q, e1=None):
        return False

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        a, b = float(qa[self.j]), float(qb[self.j])
        return min(a, b) < self.w < max(a, b)


class _Sampled:
    """A collision backend with a discrete check only (no continuous one): nothing collides at a sample."""
    name = "fake discrete only"
    checks_collision = True

    def in_collision(self, q, e1=None):
        return False


class _AllSwept(_Sampled):
    """Every motion between two samples collides (the samples do not): what a swept check alone sees."""
    name = "fake swept contact"

    def __init__(self):
        self.casts = []

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        self.casts.append((np.asarray(qa, float).copy(), np.asarray(qb, float).copy(), ea, eb))
        return True


# ------------------------------------------------------------------ 1. every move producer: swept, fail closed
def _wire_station(tmp_path):
    rs = [{"p0": [float(x), -90.0, 60.0], "p1": [float(x), 90.0, 60.0], "normal": [0.0, 0.0, 1.0]}
          for x in range(-120, 121, 20)]
    path = tmp_path / "cut.json"
    path.write_text(json.dumps({"faces": [{"index": 0, "label": "wire", "rulings": rs}], "rules": {}, "scale": 1.0}))
    stock = {"xmin": -100.0, "xmax": 100.0, "ymin": -50.0, "ymax": 50.0, "zmin": 0.0, "zmax": 100.0}
    return program.Station(robot="ur10e", work_xyz=[0.6, -0.2, -0.1], stock=stock, ruled_path=str(path),
                           material="marble", programs=[program.Program("Wire", [program.Step(
                               "wire_ruled", {"faces": "all", "feed": 120.0})])])


@pytest.mark.parametrize("swept", [True, False])
def test_the_wire_step_runs_the_swept_check_on_every_pair(tmp_path, swept):
    """Finding 1: _wire_step ran no swept check (rulings, the cuts between them, breaks) and none at all on a pair with
    no sample between its ends. A contact between every two samples marks every sample after the first; a backend
    without a continuous check marks them too (not proven: fail closed). On 9548290 every sample passed."""
    st = _wire_station(tmp_path)
    robot = program.load_robot("ur10e")
    seeds = [program.HOME["ur10e"]]
    if swept:
        class Be(NumpyBackend):
            name, checks_collision = "fake wire swept", True

            def in_collision(self, q, e1=None):
                return False

            def in_collision_swept(self, qa, qb, ea=None, eb=None):
                return True
    else:
        class Be(NumpyBackend):
            name, checks_collision = "fake wire discrete", True

            def in_collision(self, q, e1=None):
                return False
    ex = program.expand(st, robot, st.programs[0], {}, backend=Be(robot, seeds))
    seg = [s for s in ex.segments if s.step == 0 and not s.label.startswith("transition")]
    assert seg and len(seg[0].q) > 10
    assert not np.asarray(seg[0].ok, bool)[1:].any(), np.asarray(seg[0].ok, bool)
    clean = program.expand(st, robot, st.programs[0], {}, backend=None)
    assert all(np.asarray(s.ok, bool).all() for s in clean.segments if s.step == 0)


class _Casts:
    """Records every swept cast and collides on the casts that `hit(qa, qb)` names."""
    checks_collision = True

    def __init__(self, hit=lambda a, b: False):
        self.hit, self.casts = hit, []

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        self.casts.append((np.asarray(qa, float), np.asarray(qb, float), ea, eb))
        return bool(self.hit(qa, qb))


def test_the_swept_check_of_a_path_covers_cuts_pieces_and_table_angles(monkeypatch):
    """Finding 1: _swept_links (raster, disc and 5-axis paths) skipped every "feed" move (the approach into a cut and
    the cut itself), cast a pair whole (no 2 deg pieces) without the table angle, returned 0 under LITHOCAM_LINKS=mm,
    and passed a backend without a continuous check."""
    q = np.zeros(6)
    qs = [q, q + 0.01, q + 0.02, q + np.radians([30.0, 0, 0, 0, 0, 0])]
    moves = [("rapid", 0), ("feed", 0), ("feed", 0), ("rapid", 0)]
    # a contact on the feed move into sample 2 only
    be = _Casts(lambda a, b: abs(float(b[1]) - 0.02) < 1e-12 and abs(float(a[1]) - 0.01) < 1e-12)
    oks = [True] * 4
    assert program._swept_links(be, qs, moves, oks) == 1 and oks == [True, True, False, True]
    # the 30 deg pair in pieces of at most 2 deg, each with its table angles
    be = _Casts()
    E = np.radians([10.0, 10.0, 10.0, 40.0])
    program._swept_links(be, qs, moves, [True] * 4, E)
    big = [c for c in be.casts if float(c[1][0]) > 0.02 + 1e-12 or float(c[0][0]) > 0.02 + 1e-12]
    assert len(big) == 15 and all(c[2] is not None and c[3] is not None for c in be.casts)
    assert max(abs(float(c[1][0] - c[0][0])) for c in big) <= math.radians(2.0) + 1e-12
    assert all(abs(float(c[3]) - float(c[2])) <= math.radians(2.0) + 1e-12 for c in big)
    # the old 5 mm link sampling checks too
    monkeypatch.setenv("LITHOCAM_LINKS", "mm")
    oks = [True] * 4
    assert program._swept_links(_Casts(lambda a, b: True), qs, moves, oks) == 2 and oks == [True, False, True, False]
    monkeypatch.delenv("LITHOCAM_LINKS")
    # no continuous check: not proven, marked
    oks = [True] * 4
    assert program._swept_links(_Sampled(), qs, moves, oks) == 2 and oks == [True, False, True, False]


def test_the_first_joint_move_is_planned_or_refused_and_a_colliding_start_counts(tools):  # noqa: F811
    """Finding 1: the first movej of a program (no segment before it) with link planning on was neither planned nor
    refused when it collided (marked only, errors=[]); with link planning off a colliding start (the move's first
    sample) was not counted."""
    st = program.Station(robot="ur10e")
    robot = program.load_robot("ur10e")
    tgt = HOME + np.radians([20.0, 0, 0, 0, 0, 0])
    prog = program.Program("F", [program.Step("movej", {"joints": np.degrees(tgt).tolist()})])
    ex = program.expand(st, robot, prog, {}, q0=HOME, backend=_Wall(0, float(HOME[0] + math.radians(9.0))))
    assert any("link refused" in e for e in ex.errors), (ex.errors, ex.unreachable)

    class Start(_Sampled):
        def in_collision(self, q, e1=None):
            return bool(np.allclose(q, HOME))

        def in_collision_swept(self, qa, qb, ea=None, eb=None):
            return False
    st.link_planning = {"enabled": False}
    ex = program.expand(st, robot, prog, {}, q0=HOME, backend=Start())
    assert [i.step for i in ex.typed_issues if i.code == "MOVEJ_COLLISION"] == [0], ex.errors


def test_a_backend_without_a_continuous_check_fails_closed():
    """Finding 1: without in_collision_swept the link planner passed a link on its discrete checks, and the joint move,
    the tool change's move and the print moves passed with unproven=False. Now: refused."""
    st = program.Station(robot="ur10e")
    robot = program.load_robot("ur10e")
    links = program._Links(st, robot, _Sampled(), None, [], [], [], "operator")
    res = links.plan(HOME, HOME + np.radians([20.0, 0, 0, 0, 0, 0]), 0.0, 0.0)
    assert not res.ok and "not proven" in res.reason, res.reason
    st.link_planning = {"enabled": False}
    j20 = (np.degrees(HOME) + [20.0, 0, 0, 0, 0, 0]).tolist()
    prog = program.Program("J", [program.Step("movej", {"joints": j20})])
    ex = program.expand(st, robot, prog, {}, q0=HOME, backend=_Sampled())
    assert [i.code for i in ex.typed_issues if i.code == "MOVEJ_COLLISION"] == ["MOVEJ_COLLISION"], ex.errors


def test_the_tool_changes_move_with_link_planning_off_is_checked():
    """Surviving mutation (program.py:3801): dropping the tool change's MOVEJ_COLLISION passed every test. A wall
    across axis 1 on the move to the change pose (link planning off) is refused by name."""
    from test_tool_change import _expand, _program, _station
    st = _station("ur10e")
    st.link_planning = {"enabled": False}
    prog = _program("ur10e")
    ex0, robot = _expand(st, prog)
    assert not [e for e in ex0.errors if "the move to the change pose collides" in e]
    real = program.expand

    def with_wall(*a, **k):
        k["backend"] = _Wall(0, float(program.HOME["ur10e"][0] + math.radians(5.37)))
        return real(*a, **k)
    mp = pytest.MonkeyPatch()
    mp.setattr(program, "expand", with_wall)
    try:
        ex, _ = _expand(st, prog)
    finally:
        mp.undo()
    assert any("tool change" in e and "the move to the change pose collides" in e for e in ex.errors), ex.errors


def test_a_turn_in_place_movel_is_sampled_by_its_turn():
    """Surviving mutation (program.py:3924): the movel sample count without the tool's turn (rot_) passed. A 40 deg
    turn of a 200 mm tool about its tip (0 mm of travel) is solved every 2 deg on its Cartesian path: the tip stays
    put at every sample; as two samples (its travel alone) the joint steps between them swing the tip away."""
    from lithocam.studio.kinematics import axis_angle
    st = program.Station(robot="ur10e")
    robot = program.load_robot("ur10e")
    robot.tcp_offset = np.eye(4)
    robot.tcp_offset[2, 3] = 0.2
    P = np.asarray(robot.tcp(HOME), float)
    P2 = P.copy()
    P2[:3, :3] = axis_angle([0.0, 1.0, 0.0], math.radians(40.0)) @ P[:3, :3]
    prog = program.Program("T", [program.Step("movel", {"pose": P2.tolist()})])
    ex = program.expand(st, robot, prog, {}, q0=HOME)
    seg = [s for s in ex.segments if s.step == 0 and not s.label.startswith("transition")]
    assert len(seg[0].q) >= 21, len(seg[0].q)
    off = np.linalg.norm(np.asarray(seg[0].tcp, float) - P[:3, 3], axis=1) * 1000.0
    assert float(off.max()) < 1.0, float(off.max())


def test_a_linear_move_under_the_stock_bottom_is_refused():
    """Surviving mutation (program.py:3938): MOVEL_UNDER_FLOOR had no test. A movel 150 mm down from 100 mm above the
    stock bottom ends 50 mm under it: refused by name."""
    robot = program.load_robot("ur10e")
    P = np.asarray(robot.tcp(HOME), float)
    st = program.Station(robot="ur10e", work_xyz=[float(P[0, 3]), float(P[1, 3]), float(P[2, 3]) - 0.1])
    st.stock = {"xmin": -50.0, "xmax": 50.0, "ymin": -50.0, "ymax": 50.0, "zmin": 0.0, "zmax": 40.0}
    P2 = P.copy()
    P2[2, 3] -= 0.15
    prog = program.Program("D", [program.Step("movel", {"pose": P2.tolist()})])
    ex = program.expand(st, robot, prog, {}, q0=HOME)
    assert [i.code for i in ex.typed_issues if i.code == "MOVEL_UNDER_FLOOR"] == ["MOVEL_UNDER_FLOOR"], ex.errors
    P3 = P.copy()
    P3[2, 3] -= 0.05                                         # 50 mm above the stock bottom: no refusal
    ex = program.expand(st, robot, program.Program("U", [program.Step("movel", {"pose": P3.tolist()})]), {}, q0=HOME)
    assert not [i for i in ex.typed_issues if i.code == "MOVEL_UNDER_FLOOR"]


def test_a_colliding_tool_upright_route_is_refused(part, tools):  # noqa: F811
    """Surviving mutation (program.py:3270): the upright route's collision check (motion_hits) was untested. The KR120
    flip of test_tool_upright is replaced by linear moves; with a contact on every motion the route is refused."""
    st = program.Station(robot="kr120", work_xyz=[1.6, 0.0, 0.3], stock=cam.stock_box(part[0], 3.0),
                         safe_height_mm=300.0, approach_mm=30.0)
    robot = program.load_robot("kr120")
    prog = program.Program("Flip", [program.Step("set_tool", {"tool": "W7"}), program.Step("movej", {"joints": KR_A}),
                                    program.Step("movej", {"joints": KR_B})])
    ex = program.expand(st, robot, prog, tools, part, backend=_AllSwept())
    text = " ".join(ex.errors + ex.messages + [i.message for i in ex.typed_issues])
    assert "the linear route collides" in text, ex.errors[:5]


def test_a_statue_cutter_guard_is_checked_on_a_linear_move(monkeypatch, tools):  # noqa: F811
    """Surviving mutation (program.py:3245): motion_hits without guard_moves (the statue cutter and the stone present
    on the moves after a statue step) passed. A guarded step, then a movel whose motion the guard finds: refused."""
    from lithocam.studio import statue_ops
    from test_link_limits import demo_five_axis

    class Guard:
        """The statue cutter's guard of the step: every joint motion puts the cutter in the part."""
        body = False

        def joint_moves_hit(self, QA, QB, EA, EB):
            return np.ones(len(np.asarray(QA, float).reshape(-1, 6)), bool)

    class Guarded(program.ClPlan):            # the raster's plan taken as a guarded (statue) step's
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.guarded = True
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")          # the plan made here, not in a worker
    monkeypatch.setattr(program, "ClPlan", Guarded)
    monkeypatch.setattr(statue_ops, "link_guard", lambda *a, **k: Guard())
    st, prog, prt = demo_five_axis(tools, **FIELDS)
    robot = program.load_robot("ur10e")
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    P = np.asarray(robot.tcp(HOME), float)
    prog = program.Program("G", [prog.steps[0], prog.steps[1], prog.steps[3],
                                 program.Step("movel", {"pose": P.tolist()})])
    ex = program.expand(st, program.load_robot("ur10e"), prog, tools, prt, q0=HOME)
    assert [i.step for i in ex.typed_issues if i.code == "MOVEL_COLLISION"] == [3], ex.errors[:5]


def _print_session(tmp_path):
    from test_trimming import _print_and_trim
    return _print_and_trim(tmp_path, tool="wire", cure_min=0.1, wire_tension=500.0)


def test_the_print_moves_run_the_swept_check(tmp_path, monkeypatch):
    """Surviving mutation (print_ops.py:445): the print step's collision check (motion_hits) could be bypassed. With a
    contact on every motion between samples (none at a sample) the print moves are marked."""
    from lithocam.studio import planner
    s, r = _print_session(tmp_path)
    assert r.ok, r.errors
    monkeypatch.setattr(planner, "deferred_backend", lambda st, cells: _AllSwept())
    r2 = s.simulate("P", collisions=True)
    hit = [m for m in r2.messages if re.search(r"print_\w+.*collision check|collision check \(fake swept contact\)", m)]
    assert hit and any(re.search(r": ([1-9]\d*) of \d+ samples in contact", m) for m in hit), hit or r2.messages[-10:]


def test_the_calibration_joint_moves_run_the_swept_check(monkeypatch):
    """Surviving mutation (calib_ops.py:183): the calibration's joint moves without their swept check passed. A wall on
    axis 4 thinner than the 2 deg samples, on the way between the pin poses: the samples after it are marked."""
    from test_studio_calib import _expand, _session
    s = _session()
    s.program("Main").add("cal_tcp", poses=4, tilt=20.0)

    class Band(_Wall):
        pass
    ex0 = _expand(s, Band(3, -10.0))                           # out of the way: clean
    assert ex0.unreachable == 0 and not ex0.errors, ex0.errors
    ex = _expand(s, Band(3, math.radians(-100.37)))
    assert ex.unreachable >= 1


# ------------------------------------------------------------------ 2. the undercut exemption reads the sense
def _after_cut(robot, recs, poses):
    from lithocam.studio.analytic_ik import solve_path
    out, q = [], np.asarray(recs[5].data["q"], float)
    prev = np.asarray(recs[5].data["pose"], float)
    for P in poses:
        Q, ok = solve_path(robot, [program.interp_pose(prev, P, t) for t in np.linspace(0, 1, 40)[1:]], q)
        assert all(ok)
        q, prev = np.asarray(Q[-1]), P
        out.append(R("movel", {"q": q.tolist(), "pose": P.tolist(), "v": 50.0}))
    return recs[:6] + out


def _undercut(tools):  # noqa: F811
    robot = program.load_robot("ur10e")
    robot.tcp_offset = program.Station(robot="ur10e").tool_tcp(tools["W7"])
    st = program.Station(robot="ur10e", approach_mm=20.0, safe_height_mm=150.0)
    recs = _tilted_cut_records(robot)
    end = np.asarray(recs[5].data["pose"], float)

    def T(dz_mm, down=False):
        M = end.copy()
        M[:3, 3] = end[:3, 3] + end[:3, 2] * dz_mm / 1000.0     # + into the stone along the tool axis
        if down:
            M[:3, :3] = np.diag([1.0, -1.0, -1.0])
        return M
    return st, robot, recs, T


@pytest.mark.parametrize("case", ["retract_then_plunge_back", "plunge_past_the_cut", "half_retract",
                                  "over_retract"])
def test_the_undercut_retract_exemption_reads_the_sense(tools, case):  # noqa: F811
    """Finding 2: _classify read the line of a retract, never its sense. A retract of 10 mm then a plunge of 10 mm
    back to the cut (20 mm = approach_mm) took the turn in place at the stone; a plunge 20 mm past the cut did too.
    A half retract (R2_11) and an over-long retract (record 6 named) are refused as before."""
    st, robot, recs, T = _undercut(tools)
    poses = {"retract_then_plunge_back": [T(-10.0), T(0.0), T(0.0, True)],
             "plunge_past_the_cut": [T(20.0), T(20.0, True)],
             "half_retract": [T(-10.0), T(-10.0, True)],
             "over_retract": [T(-40.0), T(-40.0, True)]}[case]
    why = upright.gate_check(st, _after_cut(robot, recs, poses), robot)
    want = {"retract_then_plunge_back": "record 7", "plunge_past_the_cut": "record 6", "half_retract": "record 7",
            "over_retract": "record 6"}[case]
    assert why is not None and "first: {}:".format(want) in why, why
    # the full retract and its turn pass (the reference)
    assert upright.gate_check(st, _after_cut(robot, recs, [T(-20.0), T(-20.0, True)]), robot) is None


def test_a_turn_at_the_approach_distance_that_passes_straight_up_is_refused(tools):  # noqa: F811
    """Surviving mutation (upright.py:398): the turn in place at the approach distance may start above horizontal but
    never turns further from straight down than its ends. A turn from 110 deg about y to 110 deg about -y passes
    straight up (180 deg): refused."""
    from lithocam.studio.kinematics import axis_angle
    st, robot, recs, T = _undercut(tools)
    M = T(-20.0)
    M2 = M.copy()
    M2[:3, :3] = axis_angle([0.0, 1.0, 0.0], math.radians(-110.0)) @ np.diag([1.0, -1.0, -1.0])
    assert upright.linear_move_max(M[:3, :3], M2[:3, :3]) > 170.0
    from lithocam.studio.analytic_ik import solve_path
    rr = _after_cut(robot, recs, [M])
    Q, ok = solve_path(robot, [M2], np.asarray(rr[-1].data["q"], float))
    assert all(ok)
    rr.append(R("movel", {"q": np.asarray(Q[-1]).tolist(), "pose": M2.tolist(), "v": 50.0}))
    sc = upright.scan_records(robot, rr, 20.0)
    assert sc["reoriented"] >= 2 and [b["index"] for b in sc["bad"] if not b["cut"]] == [7], sc


def test_a_steps_own_approach_distance_goes_on_its_records(tools):  # noqa: F811
    """Surviving mutation (program.py:4187): dropping the step's approach_mm on its motion records passed."""
    st = program.Station(robot="ur10e", **FIELDS)
    robot = program.load_robot("ur10e")
    prog = program.Program("A", [program.Step("movej", {"joints": HOME_UR, "approach_mm": 12.0}),
                                 program.Step("movej", {"joints": (np.degrees(HOME) + [5.0, 0, 0, 0, 0, 0]).tolist()})])
    ex = program.expand(st, robot, prog, tools, q0=HOME)
    got = [r.data.get("approach_mm") for r in ex.records if r.kind == "movej"]
    assert got[0] == 12.0 and got[-1] is None, got


# ------------------------------------------------------------------ 3. link speeds: the surviving mutations
def test_urscript_posts_the_movej_link_speed_at_10_percent():
    """Surviving mutation (post.py:662): URScript movej ignoring d["vj"] passed at 25 % (the writer's default 0.5 rad/s
    lies under 25 % of 2.09 rad/s). At 10 % the posted v is 0.1 x the top speed and reads back."""
    q = HOME.tolist()
    recs = [R("start", {"name": "t"}), R("movej", {"q": q, "vj": 0.1}),
            R("movej", {"q": (HOME + 0.2).tolist(), "vj": 0.1}), R("end", {})]
    opts = program.post_options("ur10e", "urscript")
    text = post.write(recs, "urscript", **opts)
    vs = [float(v) for v in re.findall(r"^\s*movej\(\[[^\]]*\], a=[0-9.]+, v=([0-9.]+)", text, re.M)]
    top = 2.0944
    assert len(vs) == 2 and all(v <= 0.1 * top + 1e-4 for v in vs), vs
    assert LL.readback_link_speed(recs, text, "urscript", [top] * 6) is None


def test_a_link_speed_in_deg_per_s_takes_the_slowest_axis_ratio():
    """Surviving mutation (link_limits.py:76): joint_speed_deg_s had no test. 30 deg/s on every axis of the UR10e is
    the least ratio of 30 to an axis top speed (URDF): that vj, posted on every link."""
    from lithocam import ratecheck
    st = program.Station(robot="ur10e", link_limits={"joint_speed_deg_s": 30.0, "max_travel_deg": 90.0,
                                                     "note": "EXAMPLE"})
    vmax = np.degrees(np.asarray(ratecheck.robot_limits("ur10e").velocity, float))
    lim = LL.limits(st, 6)
    assert lim["vj"] == pytest.approx(float(np.min(30.0 / vmax))) and "deg/s" in lim["speed_how"]
    assert not lim["missing"]
    out = LL.apply([R("movej", {"q": HOME.tolist()}), R("movej", {"q": (HOME + 0.1).tolist()})],
                   program.load_robot("ur10e"), lim, 100.0)
    assert all(r.data["vj"] == pytest.approx(lim["vj"]) for r in out["records"])


def test_a_long_linear_link_is_split_on_its_own_path(tools):  # noqa: F811
    """Surviving mutation (link_limits.py:213): the pieces of a linear move over the travel were not tested to lie on
    its straight line. A 0.6 m linear link that turns axis 1 by over 90 deg: every piece's joints reach its pose, the
    poses lie on the line, and every piece passes the gate's travel rule."""
    st = program.Station(robot="ur10e", **FIELDS)
    robot = program.load_robot("ur10e")
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    from lithocam.studio.analytic_ik import solve_path
    from lithocam.studio.kinematics import axis_angle
    A = np.asarray(robot.tcp(HOME), float)
    B = A.copy()
    B[:3, 3] = axis_angle([0.0, 0.0, 1.0], math.radians(100.0)) @ A[:3, 3]     # a chord of a 100 deg arc
    Q, ok = solve_path(robot, [program.interp_pose(A, B, t) for t in np.linspace(0, 1, 200)[1:]], HOME)
    assert all(ok)
    qb = np.asarray(Q[-1])
    assert LL.travel_over(HOME, qb, LL.limits(st)["travel"]) is not None
    recs = [R("tool", {"id": "W7", "tcp": robot.tcp_offset.tolist(), "upright": True}),
            R("movej", {"q": HOME.tolist(), "vj": 0.25}),
            R("movel", {"q": qb.tolist(), "pose": B.tolist(), "v": 100.0})]
    out = LL.apply(recs, robot, LL.limits(st), 100.0)
    assert not out["refused"] and out["split"] == 1
    mv = [r for r in out["records"] if r.kind == "movel"]
    assert len(mv) >= 2
    d = B[:3, 3] - A[:3, 3]
    for r in mv:
        P = np.asarray(r.data["pose"], float)
        assert np.allclose(np.asarray(robot.tcp(np.asarray(r.data["q"], float)), float), P, atol=1e-6)
        assert np.linalg.norm(np.cross(P[:3, 3] - A[:3, 3], d)) / np.linalg.norm(d) < 1e-6
    chain = [HOME] + [np.asarray(r.data["q"], float) for r in mv]
    assert all(LL.travel_over(a, b, LL.limits(st)["travel"]) is None for a, b in zip(chain, chain[1:]))
    assert LL.gate_check(st, out["records"], robot) is None


# ------------------------------------------------------------------ 5. a large axis 1 unwind
def _unwind_records(robot, qa, plan):
    recs = [R("tool", {"id": "W7", "tcp": np.asarray(robot.tcp_offset).tolist(), "upright": True}),
            R("movej", {"q": qa.tolist(), "vj": 0.25}), R("spindle", {"rpm": 0.0, "on": False}),
            R("dwell", {"seconds": UNWIND["spindle_rundown_s"]})]
    prev = qa
    for kind, q, P in plan["recs"]:
        d = {"q": np.asarray(q, float).tolist()}
        if kind == "movel":
            d.update(pose=np.asarray(P, float).tolist(), v=100.0)
        elif int((np.abs(np.asarray(q) - prev) > 1e-6).sum()) == 1:
            d["unwind"] = True
        prev = np.asarray(q, float)
        recs.append(R(kind, d))
    return recs


@pytest.mark.parametrize("d1, w6", [(150.0, 270.0), (150.0, -270.0), (120.0, 270.0)])
def test_a_large_axis_1_unwind_turns_axis_6_only_as_its_turns_need(tools, d1, w6):  # noqa: F811
    """Finding 6 (large J1 unwinds): holding the tool's world orientation in the linear move into the unwind pose
    turned axis 6 by about the swing in that free move (150 deg), against the unwind (420 deg of single-axis turns for
    a 270 deg unwind), and apply split that move at equal Cartesian shares: a piece turned axis 1 by 131.5 deg,
    passed by apply and refused by the gate. Now axis 6 stays within the travel of its start in the linear move, the
    single-axis turns unwind by the net turn, and every piece passes the gate's travel rule."""
    st = program.Station(robot="ur10e", **FIELDS)
    robot = program.load_robot("ur10e")
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    U = np.radians(UNWIND["pose_deg"])
    qa = U + np.radians([d1, 0, 0, 0, 0, 0])
    qb = qa + np.radians([0, 0, 0, 0, 0, w6])
    plan, why = LL.plan_unwind(robot, qa, qb, st.work_frame(), upright.fields(st), LL.unwind_settings(st),
                               LL.limits(st), 100.0, "ur10e")
    assert plan is not None, why
    Q = plan["Q"]
    tr = LL.limits(st)["travel"]
    # the linear move into the pose: the samples before axis 1 reaches the pose's
    assert (np.abs(Q[:, 0] - U[0]) < 1e-6).any()
    k_in = int(np.argmax(np.abs(Q[:, 0] - U[0]) < 1e-6))
    off6 = float(np.max(np.abs(Q[:k_in + 1, 5] - qa[5])))
    assert off6 <= float(tr[5]) and off6 < math.radians(d1) - math.radians(30.0), math.degrees(off6)
    # the single-axis turns at the pose unwind the wrist by the net turn, never against it
    assert abs(plan["turns"]["J6"]) <= abs(w6) + 1.0, plan["turns"]
    assert robot.lower[5] - 1e-9 <= float(Q[:, 5].min()) and float(Q[:, 5].max()) <= robot.upper[5] + 1e-9
    out = LL.apply(_unwind_records(robot, qa, plan), robot, LL.limits(st), 100.0)
    assert not out["refused"], out["refused"]
    mv =[r for r in out["records"] if r.kind in ("movej", "movel")]
    assert all(LL.travel_over(a.data["q"], b.data["q"], tr) is None for a, b in zip(mv, mv[1:]))
    assert LL.gate_check(st, out["records"], robot) is None


# ------------------------------------------------------------------ the fix3 audit (handoffs/tool_upright_fix3_audit.md)
def _spin_records(tcp, q0, moves, spindle_on=True):
    """Tool, spindle (on or stopped with its run-down), a joint move to q0, then joint moves to q0 + each of `moves`
    (deg, cumulative targets)."""
    recs = [R("tool", {"id": "W7", "tcp": np.asarray(tcp).tolist(), "upright": True}),
            R("spindle", {"rpm": 9000, "on": True}), R("movej", {"q": np.asarray(q0).tolist(), "vj": 0.2})]
    if not spindle_on:
        recs += [R("spindle", {"rpm": 0.0, "on": False}), R("dwell", {"seconds": UNWIND["spindle_rundown_s"]})]
    return recs + [R("movej", {"q": (np.asarray(q0) + np.radians(m)).tolist(), "vj": 0.2}) for m in moves]


@pytest.mark.parametrize("key", ["kr120", "ur10e"])
def test_a_wrist_spin_after_an_axis_5_flip_is_refused_with_the_spindle_on(tools, key):  # noqa: F811
    """fix3 audit 1: named_move zeroed the wrist turn on an axis 5 sign flip, so a free run that flipped axis 5 first
    passed any spin after it: KR120 axes 4 and 6 -170 -> +170 (680 deg), UR10e axis 6 -270 -> +270 (540 deg), spindle
    on, tool within 0.5 deg of straight down. The wrist travel is the joints' own travel; the flip itself is a
    configuration change with the spindle running."""
    st = program.Station(robot=key, **FIELDS)
    robot = program.load_robot(key)
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    if key == "kr120":
        q0 = np.radians([30.0, -90.0, 90.0, -170.0, -0.5, -170.0])     # away from the unwind pose
        moves = [[0, 0, 0, 0, 1.0, 0]] + [[0, 0, 0, 68.0 * j, 1.0, 68.0 * j] for j in range(1, 6)]
    else:
        q0 = np.radians([0.0, -80.0, 90.0, -100.0, -0.0005, -270.0])
        moves = [[0, 0, 0, 0, 0.001, 0]] + [[0, 0, 0, 0, 0.001, 540.0 * j / 7] for j in range(1, 8)]
    why = LL.gate_check(st, _spin_records(robot.tcp_offset, q0, moves), robot)
    assert why is not None and "configuration with the spindle running" in why[0] and not why[1], why
    # without the flip record: the wrist's own travel refuses the spin (spindle on: never soft)
    why = LL.gate_check(st, _spin_records(robot.tcp_offset, q0 + np.radians(moves[0]),
                                          [np.subtract(m, moves[0]).tolist() for m in moves[1:]]), robot)
    assert why is not None and not why[1] and any(s in why[0] for s in (
        "turns the wrist", "unwinds the wrist", "not proven to keep the tool")), why       # KR120: J5 near 0
    kind, turn, _ = program._cell_limits.named_move(q0, q0 + np.radians(moves[-1]))
    assert kind == "unwind" and turn > 180.0                   # a flip no longer zeroes the turn


def test_every_non_cutting_move_is_held_to_the_axis_limits(tools):  # noqa: F811
    """fix3 audit 2: the axis limits were checked on arm moves only: UR10e axis 4 +350 -> +380 deg with the spindle
    on (a held move, axis 1 still, the configuration kept) passed."""
    st = program.Station(robot="ur10e", **FIELDS)
    robot = program.load_robot("ur10e")
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    q0 = np.radians(UNWIND["pose_deg"]) + np.radians([20.0, 0, 0, 0, 0, 0])
    q0[3] = math.radians(350.0)
    why = LL.gate_check(st, _spin_records(robot.tcp_offset, q0, [[0, 0, 0, 30.0, 0, 0]]), robot)
    assert why is not None and "takes axis 4 to 380.0 deg, outside its limits" in why[0], why


def test_a_180_deg_wrist_spin_with_the_spindle_on_is_refused(tools):  # noqa: F811
    """fix3 audit 3: with the spindle on, a wrist spin of exactly 180 deg (3 pieces of 60 deg within the travel)
    passed (turn > 180 is strict). Each move is held to the link travel, the run to under UNWIND_DEG with the spindle on; the
    same spin with the spindle stopped and run down stays a free move under the unwind limit."""
    st = program.Station(robot="ur10e", **FIELDS)
    robot = program.load_robot("ur10e")
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    q0 = np.radians(UNWIND["pose_deg"]) + np.radians([20.0, 0, 0, 0, 0, 0])
    moves = [[0, 0, 0, 0, 0, 60.0 * j] for j in (1, 2, 3)]                 # axis 6: the tool stays down
    why = LL.gate_check(st, _spin_records(robot.tcp_offset, q0, moves), robot)
    assert why is not None and "turns the wrist 180.0 deg since the last cut" in why[0] and not why[1], why
    assert LL.gate_check(st, _spin_records(robot.tcp_offset, q0, moves, spindle_on=False), robot) is None


def test_a_joint_move_with_the_spindle_on_is_proven_upright_in_the_link_gate(tools):  # noqa: F811
    """fix3 audit 3: a held move starting past horizontal (100 deg) passed LL.gate_check (left to upright.gate_check
    alone). The link gate proves every spindle-on joint move itself."""
    from lithocam.studio.kinematics import axis_angle
    st = program.Station(robot="ur10e", **FIELDS)
    robot = program.load_robot("ur10e")
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    q0 = np.radians(UNWIND["pose_deg"]) + np.radians([20.0, 0, 0, 0, 0, 0])
    P = np.asarray(robot.tcp(q0), float)
    P[:3, :3] = axis_angle([0.0, 1.0, 0.0], math.radians(100.0)) @ P[:3, :3]
    q1, ok = program.solve_start(robot, P, q0)
    assert ok and upright.over(upright.angles_deg(np.asarray(robot.tcp(q1), float)[:3, :3]))
    recs = _spin_records(robot.tcp_offset, q1, [[0, 10.0, 0, -10.0, 0, 0]])
    why = LL.gate_check(st, recs, robot)
    assert why is not None and "not proven to keep the tool at or below horizontal" in why[0], why


def test_a_dwell_that_is_not_a_finite_time_is_refused(tools):  # noqa: F811
    """fix3 audit 5: the run-down test read `waited < rundown_s`, which a NaN dwell passed. A non-finite dwell is
    refused, and the run-down reads `not (waited >= rundown_s)`."""
    st = program.Station(robot="ur10e", **FIELDS)
    robot = program.load_robot("ur10e")
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    U = np.radians(UNWIND["pose_deg"])
    recs = _spin_records(robot.tcp_offset, U, [[0, 0, 0, 0, 0, 90.0]], spindle_on=False)
    assert LL.gate_check(st, recs, robot) is None
    for bad in (float("nan"), float("inf"), -1.0):
        rr = [R(r.kind, dict(r.data)) for r in recs]
        next(r for r in rr if r.kind == "dwell").data["seconds"] = bad
        why = LL.gate_check(st, rr, robot)
        assert why is not None and "not a finite time" in why[0], (bad, why)


def test_the_absorption_never_keeps_a_given_angle_outside_the_window(tools):  # noqa: F811
    """fix3 audit 4: table_absorb kept the given angle (200 deg) when nothing better was found, outside the cable
    window -180 to 180 deg; now the given angle is a candidate only inside the window."""
    from test_link_limits import demo_five_axis
    s, prog, prt = demo_five_axis(tools, **FIELDS)
    s.turntable = {"driven": "operator"}
    s.cable_allowance = {"wrist": {"measured_deg": 720.0, "date": "EXAMPLE, not a measurement"},
                         "table": {"measured_deg": 180.0, "date": "EXAMPLE, not a measurement"}}
    p = program.Program("T", [program.Step("set_tool", {"tool": "W7"}), program.Step("movej", {"joints": HOME_UR}),
                              program.Step("setup", {"yaw": 200.0, "table_absorb_deg": 60.0}), prog.steps[3],
                              program.Step("movej", {"joints": HOME_UR})])
    ex = program.expand(s, program.load_robot("ur10e"), p, tools, prt)
    ab = ex.stats["table_absorb"]
    assert len(ab) == 1 and -180.0 - 1e-9 <= ab[0]["deg"] <= 180.0 + 1e-9, ab

def test_the_wrist_travel_of_a_free_run_is_summed_not_netted(tools):  # noqa: F811
    """fix3 audit 1: the free run's wrist turn was the net turn from its start. Axis 6 +150, -150, +150 deg (net 150,
    450 deg of travel) with the spindle stopped: refused as an unwind away from the pose."""
    st = program.Station(robot="ur10e", **FIELDS)
    robot = program.load_robot("ur10e")
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    q0 = np.radians(UNWIND["pose_deg"]) + np.radians([20.0, 0, 0, 0, 0, 0])
    moves = [[0, 0, 0, 0, 0, a] for a in (75.0, 150.0, 75.0, 0.0, 75.0, 150.0)]
    why = LL.gate_check(st, _spin_records(robot.tcp_offset, q0, moves, spindle_on=False), robot)
    assert why is not None and "unwinds the wrist 225.0 deg" in why[0], why


def test_a_spindle_on_unwind_is_never_soft(tools):  # noqa: F811
    """fix3 audit 3: a free unwind passed as soft (SIMULATION ONLY) while the unwind fields were missing, also with
    the spindle running. With the spindle on it is a hard refusal."""
    lim = {"joint_speed_pct": 25.0, "max_travel_deg": 270.0, "note": "EXAMPLE"}
    st = program.Station(robot="ur10e", safe_height_mm=150.0, approach_mm=20.0, link_limits=lim)
    robot = program.load_robot("ur10e")
    robot.tcp_offset = st.tool_tcp(tools["W7"])
    q0 = np.radians(HOME_UR) + np.radians([20.0, 0, 0, 0, 0, 0])
    moves = [[0, 0, 0, 0, 0, 100.0 * j] for j in (1, 2)]
    why = LL.gate_check(st, _spin_records(robot.tcp_offset, q0, moves), robot)
    assert why is not None and "unwinds the wrist 200.0 deg" in why[0] and why[1] is False, why
    recs = _spin_records(robot.tcp_offset, q0, moves)
    recs.insert(3, R("spindle", {"rpm": 0.0, "on": False}))
    why = LL.gate_check(st, recs, robot)
    assert why is not None and why[1] is True, why          # spindle stopped, no unwind data: soft as before