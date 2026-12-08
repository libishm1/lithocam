# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The independent audit of the tool-upright branch (lithocam_office/handoffs/tool_upright_audit.md, 2026-12-05):
findings 1 to 5, each reproduced here. Every test failed on 0ad142a and passes with the fix."""
import dataclasses
import math
import re

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post  # noqa: E402
from lithocam.studio import link_limits as LL, program, upright  # noqa: E402
from cable_example import fixture_robot  # noqa: E402
from test_link_limits import FIELDS, HOME_UR, _tilted_cut_records, demo, tools  # noqa: E402,F401


# ------------------------------------------------------------------ 1. swept checks carry the table angles
class _SweptTable:
    """No Tesseract: a fixture on the turntable (E1) meets the arm only while the table passes 75 deg, thinner than
    the 2 deg samples: no sample collides, and only a swept check that carries the table angles finds it."""
    name = "fake swept table"
    checks_collision = True
    table_axis = True

    def __init__(self):
        self.e1 = 0.0

    def place_part(self, work, yaw):
        self.e1 = float(yaw)

    def in_collision(self, q, e1=None):
        return False

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        a = self.e1 if ea is None else float(ea)
        b = a if eb is None else float(eb)
        return min(a, b) < math.radians(75.0) < max(a, b)


def test_a_linear_move_while_the_e1_table_turns_is_swept_with_the_table_angles():
    """Finding 1: motion_hits cast every swept check at a frozen table angle. A movel that holds the arm while the
    table turns 30 -> 120 deg sweeps the fixture through the arm at 75 deg: on 0ad142a no error."""
    st = program.Station(robot="kr120", work_xyz=[1.4, 0.0, 0.3], tool_length=300.0,
                         turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"})
    st.stock = {"xmin": -200, "xmax": 200, "ymin": -200, "ymax": 200, "zmin": 0, "zmax": 300}
    robot = program.load_robot("kr120")
    robot.tcp_offset = np.eye(4)
    robot.tcp_offset[2, 3] = st.tool_length / 1000.0
    q0 = np.radians([0.0, -80.0, 100.0, 0.0, 70.0, 0.0])
    P = np.asarray(robot.tcp(q0)).tolist()
    prog = program.Program("T", [program.Step("setup", {"yaw": 30.0}), program.Step("movel", {"pose": P}),
                                 program.Step("setup", {"yaw": 120.0}), program.Step("movel", {"pose": P})])
    ex = program.expand(st, robot, prog, {}, q0=q0, backend=_SweptTable())
    hit = [i for i in ex.typed_issues if i.code == "MOVEL_COLLISION"]
    assert [i.step for i in hit] == [3], ex.errors           # the 30 -> 120 deg move only, not the 0 -> 30 one
    # a joint move holding the arm while the table turns, link planning off: it ran no check at all before
    st.link_planning = {"enabled": False}
    prog = program.Program("J", [program.Step("setup", {"yaw": 30.0}),
                                 program.Step("movej", {"joints": np.degrees(q0).tolist()}),
                                 program.Step("setup", {"yaw": 120.0}),
                                 program.Step("movej", {"joints": np.degrees(q0).tolist()})])
    ex = program.expand(st, robot, prog, {}, q0=q0, backend=_SweptTable())
    assert [i.step for i in ex.typed_issues if i.code == "MOVEJ_COLLISION"] == [3], ex.errors


def _pin_stl(path, c, s):
    """An ASCII STL box (mm) centred at c with sides s."""
    lo, hi = np.asarray(c, float) - np.asarray(s, float) / 2, np.asarray(c, float) + np.asarray(s, float) / 2
    v = [(x, y, z) for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])]
    f = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4), (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6),
         (1, 3, 5), (3, 7, 5)]
    with open(path, "w") as fh:
        fh.write("solid pin\n")
        for a, b, c_ in f:
            fh.write("facet normal 0 0 0\nouter loop\n" + "".join("vertex {} {} {}\n".format(*v[k]) for k in (a, b, c_))
                     + "endloop\nendfacet\n")
        fh.write("endsolid pin\n")


def test_a_table_turn_is_cut_into_short_casts(tmp_path):
    """Finding 1: a swept cast is linear between its two poses. A pin on the E1 table meets the spindle at 0 deg
    only; one cast from -45 to +45 deg misses it (Tesseract), the 2 deg pieces of _swept_hits find it."""
    pytest.importorskip("tesseract_robotics", reason="the cell's collision check needs Tesseract")
    from lithocam.studio.planner import make_backend
    path = str(tmp_path / "pin.stl")
    _pin_stl(path, [250.0, 0.0, 150.0], [40.0, 40.0, 300.0])
    st = program.Station(robot="ur10e", work_xyz=[0.0, -0.75, 0.0], part_path=path,
                         turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"})
    be = make_backend(st, program.CELLS)
    be.set_tool_mode("spindle")
    robot = program.load_robot("ur10e")
    robot.tcp_offset = st.tool_tcp(next(t for t in lc.wood_tool_library().tools if t.id == "W7"))
    q, ok = program.solve_start(robot, program.down_pose(st.work_frame(), [250.0, 0.0, 200.0]),
                                np.asarray(program.HOME["ur10e"]))
    a, b = math.radians(-45.0), math.radians(45.0)
    assert ok and be.in_collision(q, 0.0) and not be.in_collision(q, a) and not be.in_collision(q, b)
    # a single raw Bullet cast from -45 to +45 deg misses the pin; Cell.in_collision_swept now proves external-axis
    # turns by growing margins and halving (_swept_ext, 7d967e8), and _swept_hits still cuts the turn into short casts
    assert not be.cell._swept_cast(q, q, 0.0, [a], [b], math.radians(0.5))
    assert be.in_collision_swept(q, q, a, b)
    spans = []
    real_swept = be.in_collision_swept

    def spy_swept(qa, qb, ea=None, eb=None):
        spans.append(abs(float(eb) - float(ea)))
        return real_swept(qa, qb, ea, eb)
    be.in_collision_swept = spy_swept
    assert program._swept_hits(be, [q, q], [a, b]).tolist() == [True]
    assert spans and max(spans) <= math.radians(program.SWEPT_STEP_DEG) + 1e-9


class _Ceiling:
    """No Tesseract: a body above world z `z` (m): the TCP above it collides (counts the swept checks)."""
    name = "fake ceiling"
    checks_collision = True

    def __init__(self, robot, z):
        self.robot, self.z, self.swept = robot, float(z), 0

    def in_collision(self, q, e1=None):
        return float(np.asarray(self.robot.tcp(np.asarray(q, float)))[2, 3]) > self.z

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        self.swept += 1
        return self.in_collision(qa) or self.in_collision(qb)


def test_the_trim_moves_run_the_cell_collision_check(tmp_path, monkeypatch):
    """Finding 1: print_trim posted its cutting and travel moves with no collision check. A body 5 mm over the
    print's top meets the trim's travel moves: refused now; on 0ad142a nothing was found."""
    from test_trimming import _print_and_trim
    from lithocam.studio import planner, trim_ops
    box = {}

    def fake(station, cells):
        box["be"] = _Ceiling(box["robot"], box["z"])
        return box["be"]
    monkeypatch.setattr(planner, "deferred_backend", fake)
    s, r = _print_and_trim(tmp_path, tool="wire", cure_min=0.1, wire_tension=500.0)
    assert r.ok, r.errors                                     # without collisions: the reference
    tip = np.asarray(trim_ops.results(s._last)[0].trace["tip"])
    W = s.station.work_frame()
    box["robot"], box["z"] = s.robot, float((W @ np.r_[0, 0, tip[:, 2].max() / 1000.0 - 0.005, 1])[2])
    r2 = s.simulate("P", collisions=True)
    assert any("print_trim: the trim moves collide with the cell" in e for e in r2.errors), r2.errors
    assert box["be"].swept > 0


class _JointWall:
    """No Tesseract: a wall thinner than the 2 deg samples at joint j = w (rad): no sample touches it, a swept check
    between two samples on either side of it does."""
    name = "fake joint wall"
    checks_collision = True

    def __init__(self, j, w):
        self.j, self.w = int(j), float(w)

    def in_collision(self, q, e1=None):
        return False

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        a, b = float(qa[self.j]), float(qb[self.j])
        return min(a, b) < self.w < max(a, b)


def test_the_joint_move_into_a_step_is_swept(tmp_path, monkeypatch):
    """Other finding: the joint move between two steps (the transition) was checked at its samples only. A wall
    between two of its samples is found now (link planning off: named in the messages)."""
    from test_trimming import _print_and_trim
    from lithocam.studio import planner
    s, r = _print_and_trim(tmp_path, tool="wire", cure_min=0.1, wire_tension=500.0)
    segs = s._last.segments
    k = next(n for n, g in enumerate(segs) if g.label.startswith("transition to") and g.step == 1)
    prev = np.asarray(segs[k - 1].q[-1])
    nxt = np.asarray(segs[k + 1].q[0])
    j = int(np.argmax(np.abs(nxt - prev)))
    tq = np.asarray(segs[k].q)[:, j]
    path = np.concatenate([[prev[j]], tq, [nxt[j]]])
    w = float((path[0] + path[1]) / 2.0)                    # between the first two samples of the move
    assert abs(path[1] - path[0]) > 1e-3
    monkeypatch.setattr(planner, "deferred_backend", lambda st, cells: _JointWall(j, w))
    s.station.link_planning = {"enabled": False}
    r2 = s.simulate("P", collisions=True)
    assert any("the joint move into" in m and "collides" in m for m in r2.messages), r2.messages[-20:]


def test_a_joint_move_under_2_deg_into_a_step_is_checked(tmp_path, monkeypatch):
    """Coordinator 2026-12-05: a joint move of 2 deg or less into a step had no sample between its ends and ran no
    check. A 1 deg move into the trim that clips a wall half way is found now (link planning off: named)."""
    from pathlib import Path
    from cable_example import example_cable
    from lithocam.printing import geom
    from lithocam.studio import api, planner

    def session(joints=None):
        stl = tmp_path / "c.stl"
        geom.write_stl(stl, geom.cylinder_mesh(100 + 27.5, 80, 32))
        s = api.Session("ur10e")
        example_cable(s, wide=True)
        s.station.spindle = "ur10e_concrete_nozzle"
        s.station.cell_io = str(Path(__file__).resolve().parents[2] / "examples" / "data" /
                                "print_ur10e_concrete_io.json")
        s.set_work_frame([0.55, 0.0, -0.35])
        s.load_part(str(stl))
        s.program("P").add("print_spiral", material="concrete", mix="default", nozzle=50.0, width=55.0, height=20.0,
                           bead_shape="rectangle", speed=40.0, check_samples=3)
        if joints is not None:
            s.program("P").add("movej", joints=joints)
        s.program("P").add("print_trim", tcp_z=250.0, tool="wire", cure_min=0.1, wire_tension=500.0)
        return s
    s = session()
    s.simulate("P")
    q_t = np.asarray(next(g for g in s._last.segments if g.step == 1 and not g.label.startswith("transition")).q[0])
    near = q_t + np.radians([1.0, 0, 0, 0, 0, 0])               # 1 deg from the trim's first sample (axis 1)
    s2 = session(np.degrees(near).tolist())
    s2.simulate("P")
    seg = [g for g in s2._last.segments if g.step == 2]
    assert not seg[0].label.startswith("transition") and np.allclose(seg[0].q[0], q_t, atol=1e-6)   # no samples
    monkeypatch.setattr(planner, "deferred_backend", lambda st, cells: _JointWall(0, float(q_t[0] + math.radians(0.5))))
    s2.station.link_planning = {"enabled": False}
    r = s2.simulate("P", collisions=True)
    assert any("1.00 deg, no sample between its ends) collides" in m for m in r.messages), r.messages[-20:]


# ------------------------------------------------------------------ 2. a 0 mm linear move does not hide an unwind
def test_a_zero_length_linear_move_between_joint_moves_does_not_hide_a_free_unwind(tools):  # noqa: F811
    """Finding 2: gate_check reset its free-unwind run on any linear move. Three 80 deg wrist turns with the spindle
    on, away from the unwind pose, each followed by a 0 mm movel: a 240 deg free unwind, passed on 0ad142a."""
    robot = program.load_robot("ur10e")
    st = program.Station(robot="ur10e", **FIELDS)
    tcp = np.asarray(st.tool_tcp(tools["W7"]))
    robot.tcp_offset = tcp
    q = np.radians(HOME_UR) + np.radians([30.0, 0, 0, 0, 0, 0])          # away from the unwind pose (axis 1)
    recs = [post.Rec("tool", {"id": "W7", "tcp": tcp.tolist(), "upright": True}),
            post.Rec("spindle", {"rpm": 9000, "on": True}), post.Rec("movej", {"q": q.tolist(), "vj": 0.2})]
    for _ in range(3):
        q = q + np.radians([0, 0, 0, 0, 0, 80.0])
        recs.append(post.Rec("movej", {"q": q.tolist(), "vj": 0.2}))
        recs.append(post.Rec("movel", {"q": q.tolist(), "pose": np.asarray(robot.tcp(q)).tolist(), "v": 50.0}))
    why = LL.gate_check(st, recs, robot)
    assert why is not None and "unwinds the wrist 240.0 deg" in why[0], why


# ------------------------------------------------------------------ 3. a turn in place at the stone
def test_a_turn_in_place_at_the_stone_breaks_the_rule(tools):  # noqa: F811
    """Finding 3: a turn in place with no retract (0 mm, at the stone) took the re-orientation exemption: a 110 deg
    undercut followed by a turn to straight down right at the cut passed the gate on 0ad142a."""
    from lithocam.studio.analytic_ik import solve_path
    robot = program.load_robot("ur10e")
    robot.tcp_offset = program.Station(robot="ur10e").tool_tcp(tools["W7"])
    st = program.Station(robot="ur10e", approach_mm=20.0, safe_height_mm=150.0)
    recs = _tilted_cut_records(robot)
    assert upright.gate_check(st, recs, robot) is None       # the reference: the turn 20 mm out passes
    end = np.asarray(recs[5].data["pose"])                   # the cut's end, tool 110 deg from down
    D = end.copy()
    D[:3, :3] = np.diag([1.0, -1.0, -1.0])
    Q, ok = solve_path(robot, [program.interp_pose(end, D, t) for t in np.linspace(0, 1, 40)[1:]],
                       np.asarray(recs[5].data["q"]))
    assert all(ok)
    bad = recs[:6] + [post.Rec("movel", {"q": np.asarray(Q[-1]).tolist(), "pose": D.tolist(), "v": 50.0})]
    why = upright.gate_check(st, bad, robot)
    assert why is not None and "record 6" in why, why


def test_the_smallest_turn_takes_a_tool_straight_up_to_straight_down():
    """Finding 3: _rmin(up, down) returned no turn (the cross product is zero) and left the tool straight up."""
    R = upright._rmin([0.0, 0.0, 1.0], [0.0, 0.0, -1.0])
    assert np.allclose(R @ [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]) and abs(np.linalg.det(R) - 1.0) < 1e-12
    R2 = upright._rmin([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], about=[1.0, 0.0, 0.0])
    assert np.allclose(R2 @ [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])           # the half turn about the given axis


# ------------------------------------------------------------------ 4. link speed: the first move, KRL, splits
def test_the_first_joint_move_obeys_the_link_speed(tools):  # noqa: F811
    """Finding 4: the first movej kept the controller's default speed and the gate skipped it."""
    robot = program.load_robot("ur10e")
    st = program.Station(robot="ur10e", **FIELDS)
    h = np.radians(HOME_UR)
    recs = [post.Rec("movej", {"q": h.tolist(), "vj": None}), post.Rec("movej", {"q": (h + 0.1).tolist()})]
    out = LL.apply([post.Rec(r.kind, dict(r.data)) for r in recs], robot, LL.limits(st, 6), 100.0)
    assert out["records"][0].data["vj"] == pytest.approx(0.25)
    why = LL.gate_check(st, recs, robot)
    assert why is not None and "the first motion" in why[0], why


def test_krl_link_speed_rounds_down_and_refuses_below_one_percent():
    """Finding 4: $VEL_AXIS was rounded to nearest (25.6 % posted 26) and raised to 1 % (0.4 % posted 1)."""
    q = np.radians(HOME_UR).tolist()

    def krl(vj):
        return post.write([post.Rec("start", {"name": "t"}), post.Rec("movej", {"q": q, "vj": vj}),
                           post.Rec("end", {})], "krl")
    t = krl(0.256)
    assert "$VEL_AXIS[1] = 25" in t and "$VEL_AXIS[1] = 26" not in t
    with pytest.raises(ValueError, match="below 1 %"):
        krl(0.004)


def test_a_split_link_turns_e2_with_its_pieces():
    """Finding 4: a link split over the travel limit jumped E2 to its end value on the first piece."""
    robot = program.load_robot("ur10e")
    st = program.Station(robot="ur10e", **FIELDS)
    h = np.radians(HOME_UR)
    far = h + np.radians([150.0, 0, 0, 0, 0, 0])
    recs = [post.Rec("movej", {"q": h.tolist(), "e2": 0.0}), post.Rec("movej", {"q": far.tolist(), "e2": 30.0})]
    out = LL.apply(recs, robot, LL.limits(st, 6), 100.0)["records"]
    e2 = [r.data["e2"] for r in out]
    assert e2 == pytest.approx([0.0, 15.0, 30.0]), e2


# ------------------------------------------------------------------ 4 and 5. write_checked reads every post back
def _irb_records(tools):  # noqa: F811
    """A short IRB 6700 program (ABB, the robot whose RAPID confdata rule is known): joint links at the link speed
    and linear moves, axis 5 negative (cfx odd)."""
    robot = program.load_robot("irb6700")
    st = program.Station(robot="irb6700", **FIELDS)
    tcp = np.asarray(st.tool_tcp(tools["W7"]))
    robot.tcp_offset = tcp
    q0 = np.radians([10.0, 5.0, 10.0, 20.0, -40.0, 30.0])
    recs = [post.Rec("start", {"name": "t"}), post.Rec("tool", {"id": "W7", "tcp": tcp.tolist(), "upright": True}),
            post.Rec("movej", {"q": q0.tolist(), "vj": 0.25})]
    q = q0
    for k, dq in enumerate(([3.0, 2.0, -2.0, 4.0, -3.0, 5.0], [1.0, 1.0, 1.0, 2.0, 1.0, -2.0],
                            [-2.0, 1.0, 2.0, -3.0, -2.0, 4.0])):
        q = q + np.radians(dq)
        if k == 1:
            recs.append(post.Rec("movej", {"q": q.tolist(), "vj": 0.25}))
        else:
            recs.append(post.Rec("movel", {"q": q.tolist(), "pose": np.asarray(robot.tcp(q)).tolist(), "v": 50.0}))
    recs.append(post.Rec("end", {}))
    return st, robot, recs


def _posted(src, dialect, monkeypatch, edit=None):
    """write_checked of src = (station, robot, records) (the demo's records: the gate is tested elsewhere, this demo
    has no cable allowance); `edit(text)` corrupts the written program first (a planted fault in the writer)."""
    st, robot, recs = src
    st = fixture_robot(dataclasses.replace(st))      # TEST fixture joint/linear acceleration for URScript write_checked
    if edit is not None:
        real = post.write_files

        def bad(records, d, **opts):
            files = real(records, d, **opts)
            return [edit(files[0])] + list(files[1:])
        monkeypatch.setattr(post, "write_files", bad)
    return program.write_checked(st, robot, list(recs), dialect, allow_unknown_payload=True, allow_unsplit=True,
                                 production=False)


def _src(demo, tools, dialect):  # noqa: F811
    return _irb_records(tools) if dialect == "rapid" else (demo[0], demo[1], demo[2].records)


@pytest.mark.parametrize("dialect", ["urscript", "krl", "rapid"])
def test_posted_link_speeds_read_back(demo, tools, dialect, monkeypatch):  # noqa: F811
    """Finding 4: the posted link speed was read back for RAPID only. Each dialect posts at or below the link speed
    (the first move too), and a raised speed in the written program is refused."""
    src = _src(demo, tools, dialect)
    text = _posted(src, dialect, monkeypatch).text
    if dialect == "urscript":
        m = re.search(r"^\s*movej\(\[[^\]]*\], a=[0-9.]+, v=([0-9.]+)", text, re.M)
        assert float(m.group(1)) <= 0.25 * 2.0944 + 1e-4             # the first movej too: at the link speed
        edit = lambda t: re.sub(r"(movej\(\[[^\]]*\], a=[0-9.]+, v=)([0-9.]+)", r"\g<1>3.0000", t, count=3)  # noqa
    elif dialect == "krl":
        assert re.search(r"\$VEL_AXIS\[1\] = 25\b", text)
        edit = lambda t: t.replace("$VEL_AXIS[1] = 25", "$VEL_AXIS[1] = 30")   # noqa: E731
    else:
        first = re.search(r"^\s*MoveAbsJ [^\n]*", text, re.M).group(0)
        assert "\\T:=" in first                                    # the first move: timed from the farthest start
        edit = lambda t: re.sub(r"\\T:=[0-9.]+", r"\\T:=0.001", t, count=1)    # noqa: E731
    with pytest.raises(program.PostRefused, match="link speed does not read back"):
        _posted(src, dialect, monkeypatch, edit)


@pytest.mark.parametrize("case", ["ur_link_as_movep", "ur_linear_as_joint", "krl_ptp_pose", "rapid_cfx",
                                  "rapid_cfx_zero", "rapid_confl"])
def test_write_checked_refuses_a_corrupted_post(demo, tools, case, monkeypatch):  # noqa: F811
    """Finding 5: the read-backs inside write_checked were not tested through it (disabling any survived). Each
    corruption is refused by its own read-back, named in the refusal."""
    dialect = "urscript" if case.startswith("ur_") else case.split("_")[0]

    def ur_movep(t):            # a non-cutting link posted as a Cartesian pose target (movep), its joints noted
        m = re.search(r"^  movel\(\[([^\]]*)\], (a=[^)]*)\)$", t, re.M)
        return t[:m.start()] + ("  movep(p[0.500000, 0.100000, 0.300000, 0.000000, 3.140000, 0.000000], {})  "
                                "# q [{}]").format(m.group(2), m.group(1)) + t[m.end():]

    def rapid_cfx(value):       # the first MoveL's cfx replaced (0: the old writer's constant)
        def f(t):
            m = re.search(r"(MoveL \[\[[^\]]*\], \[[^\]]*\], \[[^\]]*), (-?\d+)\]", t)
            assert m.group(2) != str(value)
            return t[:m.start()] + m.group(1) + ", {}]".format(value) + t[m.end():]
        return f
    edits = {"ur_link_as_movep": (ur_movep, "arm configuration"),
             "ur_linear_as_joint": (lambda t: t.replace("  movel([", "  movej([", 1), "motion types"),
             "krl_ptp_pose": (lambda t: re.sub(r"  PTP \{AXIS: [^}]*\}", "  PTP {X 500.0, Y 100.0, Z 300.0, A 0.0, "
                                                                        "B 90.0, C 0.0}", t, count=1),
                              "arm configuration|joint targets|not in its line grammar"),
             "rapid_cfx": (rapid_cfx(6), "arm configuration"),
             "rapid_cfx_zero": (rapid_cfx(0), "arm configuration"),
             "rapid_confl": (lambda t: t.replace("    ConfL \\On;\n", "    ConfL \\Off;\n"), "arm configuration")}
    edit, what = edits[case]
    src = _src(demo, tools, dialect)
    clean = _posted(src, dialect, monkeypatch)
    assert clean is not None
    with pytest.raises(program.PostRefused, match=what):
        _posted(src, dialect, monkeypatch, edit)
    if case == "krl_ptp_pose":
        # strict KRL line grammar now refuses Cartesian PTP first in write_checked; readback_branch still catches it too
        assert LL.readback_branch(list(src[2]), edit(clean.text), "krl", src[1])


def test_rapid_posts_the_confdata_of_the_planned_joints(tools):  # noqa: F811
    """Coordinator 2026-12-05: every RAPID robtarget carries the ABB confdata (cf1, cf4, cf6, cfx) of its planned
    joints and runs with ConfL \\On. The rule: [0, 0, 0, 0] at all axes 0, and the 8 arm and wrist configurations of
    one pose give 8 different cfx. A robot whose rule is not known (not ABB) has its linear moves refused."""
    from lithocam.studio import analytic_ik
    st, robot, recs = _irb_records(tools)
    conf, why = program.rapid_confdata(robot, "irb6700")
    assert conf is not None and conf(np.zeros(6)) == [0, 0, 0, 0], why
    ik = analytic_ik.for_robot(robot)
    qt = np.radians([10.0, -20.0, 30.0, 40.0, 50.0, 60.0])
    S, V = ik.solve(ik.fk(qt[None]), qt[None])
    assert V[0].all() and sorted(conf(S[0, c])[3] for c in range(8)) == list(range(8))
    assert conf(qt)[3] == 0 and conf(qt * [1, 1, 1, 1, -1, 1])[3] == 1
    text = _posted((st, robot, recs), "rapid", None).text
    assert "ConfL \\On;" in text and "ConfL \\Off" not in text
    got = [[int(x) for x in m.split(",")] for m in re.findall(r"MoveL \[\[[^\]]*\], \[[^\]]*\], \[([^\]]*)\]", text)]
    want = [conf(np.asarray(r.data["q"])) for r in recs if r.kind == "movel"]
    assert got == want and all(w[3] % 2 == 1 for w in want)                 # axis 5 negative: cfx odd
    for key in ("ur10e", "kr120"):
        assert program.rapid_confdata(program.load_robot(key), key)[0] is None
    st_ur = program.Station(robot="ur10e", **FIELDS)
    ur = program.load_robot("ur10e")
    q = np.radians(HOME_UR)
    lin = [post.Rec("movej", {"q": q.tolist(), "vj": 0.25}),
           post.Rec("movel", {"q": q.tolist(), "pose": np.asarray(ur.tcp(q)).tolist(), "v": 50.0})]
    with pytest.raises(program.PostRefused, match="confdata"):
        program.write_checked(st_ur, ur, lin, "rapid", production=False)


def test_a_linear_move_that_changes_the_configuration_is_refused_by_the_read_back():
    """Finding 5: a KRL LIN or RAPID MoveL keeps the configuration of its start; a plan whose linear move ends on
    another configuration (here the other wrist) is refused by the read-back, whatever S/T or cfx are posted."""
    robot = program.load_robot("ur10e")
    q = np.radians(HOME_UR)
    twin = q.copy()
    twin[3], twin[4], twin[5] = q[3] + math.pi, -q[4], q[5] + math.pi            # the same pose, the other wrist
    assert LL._linear_keeps_configuration(robot, [("PTP", q), ("LIN", q)], "LIN") is None
    assert "keeps the start's" in LL._linear_keeps_configuration(robot, [("PTP", q), ("LIN", twin)], "LIN")
