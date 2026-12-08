# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Enclosure check speed, round 2 (handoffs/enclosure_speed_audit.md): a BodyCheck built before the cell changed
(a body added, a longer cutter) checks the cell as it is; the swept pass and the body report use each tool's own
cutter; the broad phase's bounds (rotated boxes, the slack gap + max(band, dev_mm) + 5 mm, the ball cover
r + L/(2k), the running maximum of the joint offsets, a prismatic joint) and the zone memos' keys (two TCPs, two
primitives on one frame, two reaches). Every enclosure value is EXAMPLE data."""
import math
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import cellscene, post  # noqa: E402
from lithocam.studio import enclosure, program  # noqa: E402
from lithocam.studio import post_validator as PV  # noqa: E402

HOME = np.asarray(program.HOME["ur10e"], float)
W = "EXAMPLE"


def _backend(st):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    be = planner.make_backend(st, program.CELLS)
    if be is None:
        pytest.skip("collision checks need tesseract-robotics")
    be.set_tool_mode("spindle")
    errs, _ = cellscene.prepare(be, st)
    assert errs == [], errs
    return be


def _box(name, typ, centre_mm, size_mm, clearance=0.0, rpy=(0, 0, 0)):
    return {"name": name, "type": typ, "shape": "box", "size_mm": list(size_mm),
            "origin": {"xyz": list(centre_mm), "rpy": list(rpy)}, "clearance_mm": clearance, "source": W}


def _tool0(q=HOME):
    return program.load_robot("ur10e").link_transforms(q)["tool0"][:3, 3] * 1000.0


def _tools():
    from lithocam.studio import api
    tm = api.Session("ur10e")._tool_map()
    return tm["S1"], tm["S2"]


def _checks(be, st):
    keep = enclosure.BodyCheck.broad
    try:
        enclosure.BodyCheck.broad = True
        on = enclosure.BodyCheck(be, enclosure.settings(st))
        enclosure.BodyCheck.broad = False
        off = enclosure.BodyCheck(be, enclosure.settings(st))
    finally:
        enclosure.BodyCheck.broad = keep
    return on, off


def _hits(rows):
    return [x for x in rows if x[5] != "sampled" or x[3] < x[4]]


# ------------------------------------------------------------------ staleness: the cell changed after the build
def test_a_body_added_after_the_build_is_checked():
    """A checker built while the cell had only the far wall, the bench under the tool added after: before, the
    bench of the settings is missing from the cell and the checker refuses (round 3); after, its path finds the
    bench (as a checker built after the change), with and without the broad phase."""
    p = _tool0()
    far = _box("far", "wall", [-3500, 0, 1000], [20, 6000, 3000], 50.0)
    bench = _box("bench", "load_station", [p[0], p[1], p[2] - 400.0], [400, 400, 200], 150.0)
    st1 = program.Station(robot="ur10e", enclosure={"bodies": [far]})
    st2 = program.Station(robot="ur10e", enclosure={"bodies": [far, bench]})
    be = _backend(st1)
    s2 = enclosure.settings(st2)
    old_on, old_off = _checks(be, st2)
    assert not old_on.ok and "not in the collision cell" in old_on.why
    Q = np.linspace(HOME + [0, -0.15, 0, 0, 0, 0], HOME, 30)
    for c in (old_on, old_off):
        with pytest.raises(RuntimeError):
            c.path(Q)
    ob = next(o for o in s2["obstacles"] if o["name"].endswith("bench"))
    cellscene._add(be.cell, ob, "world", np.eye(4))
    fresh = enclosure.BodyCheck(be, s2)
    want = fresh.path(Q)
    assert _hits(want)
    assert old_on.path(Q) == want and old_off.path(Q) == want


def test_a_longer_cutter_after_the_build_is_checked():
    """A checker built with a short cutter (S1), the cutter then lengthened by a 150 mm extension: the bench the long
    cutter reaches is found (as a checker built after the change)."""
    short, _ = _tools()
    p = _tool0()
    bench = _box("bench", "load_station", [p[0], p[1], p[2] - 500.0], [400, 400, 200], 10.0)
    st = program.Station(robot="ur10e", enclosure={"bodies": [bench]})
    be = _backend(st)
    be.set_cutter(short)
    s = enclosure.settings(st)
    on, off = _checks(be, st)
    Q = HOME[None]
    assert _hits(on.path(Q)) == [] == _hits(off.path(Q))
    be.set_cutter(short, 150.0, [(30.0, 150.0)])
    want = enclosure.BodyCheck(be, s).path(Q)
    assert _hits(want)
    assert on.path(Q) == want and off.path(Q) == want


def _scene_backend():
    """A bench the long tool (S2 with a 150 mm extension) reaches at HOME and the short tool (S1) does not; the
    expansion's scenes noted for both, the short tool mounted last."""
    short, long_ = _tools()
    p = _tool0()
    bench = _box("bench", "load_station", [p[0], p[1], p[2] - 500.0], [400, 400, 200], 10.0)
    st = program.Station(robot="ur10e", enclosure={"bodies": [bench]})
    be = _backend(st)
    for t, ext in ((long_, [(30.0, 150.0)]), (short, [])):
        be.note_tool_mode(t.id, "spindle")
        be.set_cutter(t, 150.0 if ext else 0.0, ext)
    return st, be, short, long_


def test_the_swept_pass_casts_each_tool_with_its_own_cutter():
    """Short tool rows then long tool rows through HOME, the short tool mounted last: the long rows are hits, the
    short rows are not; the cell keeps the short cutter after."""
    st, be, short, long_ = _scene_backend()
    qa = HOME.copy()
    qa[0] -= 0.3
    # each tool record states the cutter it was planned with, as a plan writes it (merge audit S2, be7bca5: a record
    # whose cutter differs from the planned scene gets no result, never a cast with either)
    recs = [post.Rec("tool", {"id": short.id, "tcp": st.tool_tcp(short).tolist(),
                              "cutter": {"extension_mm": 0.0, "extension": [], "length_override": False}}),
            post.Rec("movej", {"q": qa.tolist()}), post.Rec("movej", {"q": HOME.tolist()}),
            post.Rec("tool", {"id": long_.id, "tcp": st.tool_tcp(long_).tolist(),
                              "cutter": {"extension_mm": 150.0, "extension": [[30.0, 150.0]],
                                         "length_override": False}}),
            post.Rec("movej", {"q": qa.tolist()}), post.Rec("movej", {"q": HOME.tolist()})]
    before = be.cutter_state()
    out = PV.swept_pass(st, recs, program.load_robot("ur10e"), be, {short.id: short, long_.id: long_})
    assert out["encl_hits"] and set(out["encl_hits"]) <= {4, 5}, out
    assert 5 in out["encl_hits"]
    assert be.cutter_state() == before


def test_the_body_report_checks_each_step_with_its_tool():
    """Two segments at HOME, one per tool: only the long tool's step is a violation."""
    st, be, short, long_ = _scene_backend()

    def seg(step, tid):
        Q = np.asarray([HOME, HOME])
        return program.Segment(step, "t", Q, np.zeros(2, bool), np.ones(2, bool), np.zeros((2, 3)), tool=tid)
    recs = enclosure.body_report(be, [seg(0, short.id), seg(1, long_.id)], enclosure.settings(st))
    assert {r["step"] for r in recs if r["state"] == "violation"} == {1}, recs


# ------------------------------------------------------------------ the broad phase's bounds
def _approach(box_fn, work_rpy=(0.0, 0.0, 0.0)):
    """A box from box_fn(tool0 position), a shoulder move lowering the tool toward it, the clearance set 5 mm beyond
    the least distance at the end: (with broad phase, without, path, samples skipped)."""
    p = _tool0()
    box = box_fn(p)
    kw = dict(robot="ur10e", work_xyz=[0.5, 0.2, 0.1], work_rpy=list(work_rpy))
    probe = program.Station(enclosure={"bodies": [dict(box)], "near_miss_mm": 400.0}, **kw)
    be = _backend(probe)
    _, off = _checks(be, probe)

    def least(Q):
        d = np.full(len(Q), np.inf)
        for i, o, lk, dist, g, cert in off.path(Q):
            if cert == "sampled":
                d[i] = min(d[i], dist)
        return d
    up = max((HOME + s * np.array([0, math.radians(10.0), 0, 0, 0, 0]) for s in (1.0, -1.0)),
             key=lambda q: least(q[None])[0])
    Q = np.linspace(up, HOME, 101)
    d = least(Q)
    assert np.isfinite(d[-1]) and d[0] > d[-1] + 60.0, d[[0, -1]]
    st = program.Station(enclosure={"bodies": [dict(box, clearance_mm=math.floor((d[-1] + 5.0) * 10) / 10)]}, **kw)
    on, off = _checks(_backend(st), st)
    s0 = enclosure.BROAD_COUNTS["skipped"]
    a = on.path(Q)
    return a, off.path(Q), Q, enclosure.BROAD_COUNTS["skipped"] - s0


def test_a_turned_plate_just_inside_its_clearance_is_found():
    """A plate 600 x 600 x 20 mm turned (rpy 25, 20, 40 deg) under the tool, its centre 250 mm beside it, the
    station's work frame turned: the broad phase uses the plate's own axes (a transposed or dropped rotation moves
    the plate's face under the tool by about 100 mm) and its records are Tesseract's, the last samples inside the
    clearance included."""
    def plate(p):
        return _box("plate", "load_station", (p + np.array([250.0, 0.0, -420.0])).tolist(), [600, 600, 20], 0.0,
                    rpy=(25, 20, 40))
    a, b, Q, k = _approach(plate, work_rpy=(0.0, 15.0, 30.0))
    assert a == b and k > 0
    assert any(x[0] == len(Q) - 1 and x[3] < x[4] for x in a)


def test_a_swing_and_return_past_a_post_is_found():
    """J1 out to +30 deg and back in 7 samples past a post at +20 deg on the outer arc, then on: the records with
    the broad phase are Tesseract's (the hits on the way out and back included)."""
    r = program.load_robot("ur10e")
    q0 = HOME.copy()
    q0[0] = math.radians(20)
    p = r.link_transforms(q0)["tool0"][:3, 3] * 1000.0
    st = program.Station(robot="ur10e", enclosure={"bodies": [_box("post", "load_station",
                                                                    [p[0] * 1.08, p[1] * 1.08, 1000], [40, 40, 2000])]})
    on, off = _checks(_backend(st), st)
    Q = np.tile(HOME, (13, 1))
    Q[:, 0] = np.radians([0, 10, 30, 10, 0, -10, -20, -30, -40, -50, -60, -70, -80])
    a, b = on.path(Q), off.path(Q)
    assert a == b and {x[0] for x in _hits(a)} >= {2, 3}


def _fake_lt(T):
    return {"L": SimpleNamespace(matrix=lambda: np.asarray(T, float))}


def _rot(axis, deg):
    from lithocam.studio.kinematics import axis_angle
    return np.asarray(axis_angle(list(axis), math.radians(deg)), float)


def test_the_slack_is_the_box_distance_less_the_ball_and_the_threshold():
    """_slack on one ball and one turned box against an independent distance: (box distance - radius - thr), the
    box's local coordinates taken with its rotation's transpose."""
    R = _rot([1.0, 2.0, 3.0], 70.0)
    bc = enclosure.BodyCheck.__new__(enclosure.BodyCheck)
    bc._bp = {"links": ["L"], "c": np.array([[0.1, -0.2, 0.05]]), "r": np.array([0.04]), "li": np.array([0]),
              "oc": np.array([[0.9, 0.3, -0.2]]), "or": R[None], "oh": np.array([[0.05, 0.3, 0.1]]),
              "thr": np.array([[0.017]])}
    T = np.eye(4)
    T[:3, :3] = _rot([0.0, 0.0, 1.0], 30.0)
    T[:3, 3] = [0.2, 0.1, 0.0]
    P = T[:3, :3] @ np.array([0.1, -0.2, 0.05]) + T[:3, 3]
    loc = R.T @ (P - np.array([0.9, 0.3, -0.2]))
    want = math.sqrt(sum(max(abs(loc[i]) - h, 0.0) ** 2 for i, h in enumerate((0.05, 0.3, 0.1)))) - 0.04 - 0.017
    got = bc._slack(_fake_lt(T))
    assert got.shape == (1,) and abs(float(got[0]) - want) < 1e-12


def test_the_threshold_is_gap_plus_the_larger_margin_plus_5_mm():
    """thr per pair = (gap + max(near-miss band, dev_mm) + BROAD_SLACK_MM) / 1000 with BROAD_SLACK_MM 5 mm: the band
    when it is the larger, dev_mm when there is no band."""
    assert enclosure.BROAD_SLACK_MM == 5.0
    # every margin carries the touch tolerance too (robot.TOUCH_TOL_MM, touch is a hit, dev/touch-is-hit 2026-12-07)
    from lithocam.robot import TOUCH_TOL_MM
    for band in (30.0, None):
        enc = {"bodies": [_box("far", "wall", [-3500, 0, 1000], [20, 6000, 3000], 50.0)]}
        if band is not None:
            enc["near_miss_mm"] = band
        st = program.Station(robot="ur10e", enclosure=enc)
        on, _ = _checks(_backend(st), st)
        extra = band if band is not None else on.dev_mm
        assert 0.5 < on.dev_mm < 5.0
        assert np.allclose(on._bp["thr"], (50.0 + extra + TOUCH_TOL_MM + 5.0) / 1000.0)


def test_the_ball_cover_holds_the_capsule():
    """_cover_balls of a 300 mm capsule of radius 40 mm: every point of its surface lies in a ball (each ball r +
    piece / 2), and no ball is larger than that."""
    pytest.importorskip("tesseract_robotics")
    from tesseract_robotics.tesseract_geometry import Capsule
    O = np.eye(4)
    O[:3, :3] = _rot([1.0, 0.0, 0.0], 90.0)
    O[:3, 3] = [0.1, 0.0, 0.2]
    balls = enclosure._cover_balls(Capsule(0.04, 0.3), O)
    C = np.array([c for c, _ in balls])
    rr = np.array([r for _, r in balls])
    k = len(balls)
    assert k >= 2 and np.allclose(rr, 0.04 + 0.3 / (2 * k))
    rng = np.random.default_rng(5)
    for _ in range(4000):
        z = rng.uniform(-0.15, 0.15)
        a = rng.uniform(0, 2 * math.pi)
        x = (O @ np.array([0.04 * math.cos(a), 0.04 * math.sin(a), z, 1.0]))[:3]
        assert np.any(np.linalg.norm(C - x, axis=1) <= rr + 1e-12)


def test_clear_until_takes_the_running_maximum_of_each_joint():
    """One link with factors 1 m/rad on J1 and J2, slack 0.1 m: J1 out 0.08 rad and back, then J2 out 0.08 rad.
    Each sample alone is within 0.1, the running maxima sum to 0.16: the run ends at the third sample; a run past
    the slack ends where the bound first reaches it."""
    bc = enclosure.BodyCheck.__new__(enclosure.BodyCheck)
    bc._bp = {"R": np.array([[1.0, 1.0, 0, 0, 0, 0]]), "nx": 0}
    bc._st = lambda q, e: [None]
    bc._slack = lambda lt: np.array([0.1])
    Q = np.zeros((6, 6))
    Q[1, 0] = 0.08
    Q[2, 1] = 0.08
    assert bc._clear_until(Q, None, 0) == 2
    Q2 = np.zeros((6, 6))
    Q2[:, 0] = [0.0, 0.05, 0.09, 0.11, 0.0, 0.0]
    assert bc._clear_until(Q2, None, 0) == 3
    assert bc._clear_until(Q2, None, 1) == 3
    bc._slack = lambda lt: np.array([0.0])
    assert bc._clear_until(Q2, None, 1) == 1


def test_a_prismatic_driven_joint_turns_the_broad_phase_off():
    """A driven joint that is not revolute (a rail): no displacement bound in m per rad, so no broad phase."""
    st = program.Station(robot="ur10e", enclosure={"bodies": [_box("far", "wall", [-3500, 0, 1000],
                                                                    [20, 6000, 3000], 50.0)]})
    on, _ = _checks(_backend(st), st)
    cell = on.cell
    first = cell.joint_names[0]

    class Env:
        def __getattr__(self, k):
            return getattr(cell.env, k)

        def getJoint(self, n):
            return SimpleNamespace(type=3) if n == first else cell.env.getJoint(n)
    fake = SimpleNamespace(env=Env(), joint_names=cell.joint_names, ext_joints=cell.ext_joints)
    assert on._broad_setup(cell) is not None
    assert on._broad_setup(fake) is None


# ------------------------------------------------------------------ the zone memos' keys
def test_the_zone_memos_hold_the_tcp_the_primitive_and_the_reach(monkeypatch):
    """Two tools with different TCPs at the same joints, two spheres of different radii on the TCP and two on the
    forearm at different reaches, a 2 m near-miss band (every motion recorded with its measured value): the records
    with the memos equal the ones computed afresh."""
    r = program.load_robot("ur10e")
    tool = _tool0()
    zones = [{"name": "near", "kind": "keep_out", "shape": "box", "size_mm": [300, 300, 300],
              "origin": {"xyz": [tool[0] + 250, tool[1], tool[2] - 100], "rpy": [0, 0, 0]}, "source": W}]
    tm = {"spheres": [{"frame": "tcp", "xyz_mm": [0, 0, 0], "radius_mm": 30},
                      {"frame": "tcp", "xyz_mm": [0, 0, 0], "radius_mm": 90},
                      {"frame": "forearm_link", "xyz_mm": [0, 0, 0], "radius_mm": 60, "name": "elbow"},
                      {"frame": "forearm_link", "xyz_mm": [0, 0, 450], "radius_mm": 60, "name": "mid"}],
          "source": W}
    s = enclosure.settings(program.Station(robot="ur10e", enclosure={"zones": zones, "tool_model": tm,
                                                                      "near_miss_mm": 2000.0}))
    t1, t2 = np.eye(4), np.eye(4)
    t1[2, 3], t2[2, 3] = 0.15, 0.32
    q1, q2 = HOME.copy(), HOME.copy()
    q2[0] += 0.6
    q2[2] -= 0.3
    recs = [post.Rec("tool", {"id": "A", "tcp": t1.tolist()}), post.Rec("movej", {"q": q1.tolist()}),
            post.Rec("movej", {"q": q2.tolist()}),
            post.Rec("tool", {"id": "B", "tcp": t2.tolist()}), post.Rec("movej", {"q": q2.tolist()}),
            post.Rec("movej", {"q": q1.tolist()})]
    got = enclosure.check_zones(r, recs, s)
    assert len({x["pair"][0] for x in got}) == 4 and len(got) >= 12

    class Fresh(dict):
        def get(self, key, default=None):
            return default
    monkeypatch.setattr(enclosure, "_MEMO", Fresh)
    assert enclosure.check_zones(r, recs, s) == got


def test_the_zone_memos_hold_each_points_reach(monkeypatch):
    """An elbow sphere at the forearm's origin and a sphere 300 mm along the forearm, J3 swung 0.8 rad past a box
    beyond that point: the far sphere's joint-sum bound uses its own reach (the box is nearest in the middle of the
    swing, found by the halving); the records with the memos equal the ones computed afresh."""
    r = program.load_robot("ur10e")
    F = r.link_transforms(HOME)["forearm_link"]
    mid = (F @ np.array([-0.3, 0.0, 0.0, 1.0]))[:3]
    out = (mid - F[:3, 3]) / np.linalg.norm(mid - F[:3, 3])
    zones = [{"name": "z", "kind": "keep_out", "shape": "box", "size_mm": [200, 200, 200],
              "origin": {"xyz": ((mid + 0.14 * out) * 1000.0).tolist(), "rpy": [0, 0, 0]}, "source": W}]
    tm = {"spheres": [{"frame": "forearm_link", "xyz_mm": [0, 0, 0], "radius_mm": 60, "name": "elbow"},
                      {"frame": "forearm_link", "xyz_mm": [-300, 0, 0], "radius_mm": 30, "name": "mid"}],
          "source": W}
    s = enclosure.settings(program.Station(robot="ur10e", enclosure={"zones": zones, "tool_model": tm,
                                                                      "near_miss_mm": 2000.0}))
    qa, qb = HOME.copy(), HOME.copy()
    qa[2] -= 0.4
    qb[2] += 0.4
    recs = [post.Rec("tool", {"id": "A", "tcp": np.eye(4).tolist()}), post.Rec("movej", {"q": qa.tolist()}),
            post.Rec("movej", {"q": qb.tolist()})]
    got = enclosure.check_zones(r, recs, s)
    swing = [x for x in got if x["pair"][0] == "mid" and x["move_index"] == 2]
    assert swing and abs(swing[0]["measured"] - 10.0) < 1e-6           # 140 mm - 100 mm half box - 30 mm radius

    class Fresh(dict):
        def get(self, key, default=None):
            return default
    monkeypatch.setattr(enclosure, "_MEMO", Fresh)
    assert enclosure.check_zones(r, recs, s) == got
