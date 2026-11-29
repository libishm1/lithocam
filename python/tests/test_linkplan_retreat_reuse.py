# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.linkplan, 2026-11-22: the continuous check keeps every posted waypoint; the retreat link (tier 5); the
reuse link (tier 6); the split of an arm-to-arm cast contact (off by default); the wiring in studio.program._Links.

Synthetic cells as in test_linkplan.py (UR10e, a fin between two down-pointing poses). Every accepted link is
verified again independently; a proposal that fails the verification is refused."""
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("tesseract_robotics", reason="tesseract-robotics not installed")
from lithocam import linkplan  # noqa: E402
from lithocam.studio import planner, program  # noqa: E402
from test_linkplan import W, _cell, _fin, _independent_check, _q, _robot  # noqa: E402


class _Recorder:
    """A backend that is always free and records the segments the continuous check asks for."""
    checks_collision = True

    def __init__(self):
        self.segs = []

    def in_collision(self, q):
        return False

    def in_collision_swept(self, qa, qb):
        self.segs.append((np.asarray(qa, float).copy(), np.asarray(qb, float).copy()))
        return False


def _corner():
    """Three waypoints with a corner: 2.5 deg on joint 1, then 2.5 deg on joint 2 (the check step is 2 deg)."""
    a = np.zeros(6)
    b = a + np.radians([2.5, 0, 0, 0, 0, 0])
    c = b + np.radians([0, 2.5, 0, 0, 0, 0])
    return np.array([a, b, c])


def test_waypoint_indices_of_the_samples():
    robot = _robot()
    chk = linkplan._Checker(robot, None, linkplan.LinkScene(work=W, floor_mm=None, top_mm=0.0), linkplan.LinkOptions())
    Wp = _corner()
    Q, E, at = chk.densify_at(Wp, np.zeros(3))
    assert at == [0, 2, 4] and len(Q) == 5 and at == chk.at_of(Wp, np.zeros(3))
    assert np.allclose(Q[at], Wp)
    keep = chk.decimate(Q, E, at)
    assert set(at) <= set(keep)                                   # every waypoint is kept
    assert 2 not in chk.decimate(Q, E)                            # without `must` the corner is cut across


def test_the_continuous_check_never_cuts_across_a_posted_waypoint():
    robot = _robot()
    be = _Recorder()
    chk = linkplan._Checker(robot, be, linkplan.LinkScene(work=W, floor_mm=None, top_mm=0.0), linkplan.LinkOptions())
    Wp = _corner()
    Q, E, at = chk.densify_at(Wp, np.zeros(3))
    assert chk.verify(Q, E, must=at)["ok"]
    ends = [b for _, b in be.segs]
    assert any(np.allclose(b, Wp[1]) for b in ends)               # a checked segment ends on the corner waypoint
    for a, b in be.segs:                                          # and every segment lies on one leg
        d = np.abs(b - a)
        assert (d[0] < 1e-12) or (d[1] < 1e-12)


def test_tier_3_and_tier_2_hand_their_waypoints_to_the_verification(monkeypatch):
    robot, be, qa, qb, scene = _fin()
    seen = []
    orig = linkplan._Checker.verify

    def verify(self, Q, E, must=None):
        c = orig(self, Q, E, must)
        seen.append((np.asarray(Q, float).copy(), None if must is None else sorted(int(i) for i in must), c["ok"]))
        return c
    monkeypatch.setattr(linkplan._Checker, "verify", verify)
    for tiers in ((3,), (2,)):
        seen.clear()
        res = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=tiers, seed=1))
        assert res.ok, res.reason
        Q, must, ok = seen[-1]
        assert ok and must is not None
        for w in res.waypoints:                                   # every posted waypoint is a kept sample
            assert any(np.allclose(Q[i], w, atol=1e-9) for i in must)
        _independent_check(robot, be, res, scene)


def test_retreat_link_backs_away_along_the_tool_axis_at_both_ends():
    robot, be, qa, qb, scene = _fin()
    opt = linkplan.LinkOptions(tiers=(linkplan.TIER_RETREAT,), seed=2, retreat_mm=(40.0, 80.0))
    res = linkplan.plan_link(robot, be, qa, qb, scene, options=opt)
    assert res.ok and res.tier == linkplan.TIER_RETREAT and res.engine.startswith("retreat+"), res.reason
    assert res.kinds[1] == "movel" and res.kinds[-1] == "movel"
    info = res.checks["retreat"]
    Ts, T1 = robot.tcp(res.waypoints[0]), robot.tcp(res.waypoints[1])
    d = (T1[:3, 3] - Ts[:3, 3]) * 1000.0
    assert np.allclose(d, -Ts[:3, 2] * info["start_mm"], atol=1e-3)          # along the tool axis, away from the tip
    assert np.allclose(T1[:3, :3], Ts[:3, :3], atol=1e-6)                    # the orientation kept
    Tg, T2 = robot.tcp(res.waypoints[-1]), robot.tcp(res.waypoints[-2])
    assert np.allclose((T2[:3, 3] - Tg[:3, 3]) * 1000.0, -Tg[:3, 2] * info["goal_mm"], atol=1e-3)
    assert np.allclose(res.waypoints[0], qa) and np.allclose(res.waypoints[-1], qb)
    _independent_check(robot, be, res, scene)
    recs = res.records(robot, 100.0)
    assert recs[0].kind == "movel" and recs[-1].kind == "movel" and np.allclose(recs[-1].data["q"], qb)


def test_retreat_link_is_refused_when_its_middle_does_not_verify():
    """Both ends back away 40 mm, but the joint move between the backed-away poses still goes through the fin and
    the search is not among the retreat's tiers here. Nothing is accepted, the reason says which part failed."""
    robot, be, qa, qb, scene = _fin()
    opt = linkplan.LinkOptions(tiers=(linkplan.TIER_RETREAT,), retreat_mm=(40.0,), retreat_tiers=(1,))
    res = linkplan.plan_link(robot, be, qa, qb, scene, options=opt)
    assert not res.ok and res.tier == 0 and "40/40 mm, tier 1" in res.reason and "contact" in res.reason
    with pytest.raises(ValueError):
        res.records(robot)                                         # a refused link is never posted


def test_reuse_link_proposes_a_remembered_link_and_the_verification_decides():
    robot, be, qa, qb, scene = _fin()
    mem = []
    first = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(3,), seed=1, memory=mem))
    assert first.ok and len(first.waypoints) > 2 and len(mem) == 1
    qa2 = _q(robot, [-30, -300, 80], qa)
    qb2 = _q(robot, [-30, 300, 80], qb)
    opt = linkplan.LinkOptions(tiers=(linkplan.TIER_REUSE,), memory=mem)
    res = linkplan.plan_link(robot, be, qa2, qb2, scene, options=opt)
    assert res.ok and res.tier == linkplan.TIER_REUSE and res.engine == "reuse", res.reason
    assert np.allclose(res.waypoints[1:-1], first.waypoints[1:-1])
    assert np.allclose(res.waypoints[0], qa2) and np.allclose(res.waypoints[-1], qb2)
    assert len(mem) == 1                                           # a reused link is not remembered again
    _independent_check(robot, be, res, scene)
    back = linkplan.plan_link(robot, be, qb2, qa2, scene, options=opt)       # the remembered link reversed
    assert back.ok and back.checks["reuse"]["reversed"]
    assert np.allclose(back.waypoints[1:-1], first.waypoints[1:-1][::-1])
    _independent_check(robot, be, back, scene)
    # ends too far from any remembered link: no proposal
    far = linkplan.plan_link(robot, be, qa2, qb2, scene,
                             options=linkplan.LinkOptions(tiers=(linkplan.TIER_REUSE,), memory=mem, reuse_max_deg=0.01))
    assert not far.ok and "no remembered link within" in far.reason
    # no memory: the tier does nothing
    none = linkplan.plan_link(robot, be, qa2, qb2, scene, options=linkplan.LinkOptions(tiers=(linkplan.TIER_REUSE,)))
    assert not none.ok and "no remembered link" in none.reason


def test_reuse_link_is_refused_when_the_scene_no_longer_allows_it():
    robot, be, qa, qb, scene = _fin()
    mem = []
    first = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(3,), seed=1, memory=mem))
    assert first.ok and len(first.waypoints) > 2
    mid = first.waypoints[len(first.waypoints) // 2]
    be.cell.add_box_obstacle("block", (0.2, 0.2, 0.2), tuple(robot.tcp(mid)[:3, 3]))
    be2 = planner.TesseractBackend(be.cell, wraps=False)
    res = linkplan.plan_link(robot, be2, qa, qb, scene, options=linkplan.LinkOptions(tiers=(linkplan.TIER_REUSE,),
                                                                                    memory=mem))
    assert not res.ok and "contact" in res.reason                  # the remembered motion is a proposal only


def test_split_of_an_arm_cast_contact_is_off_by_default_and_never_frees_a_fixed_obstacle():
    """With the option on, a cast contact with something the arm does not move (the fin on the table) is a contact
    at once, and free segments stay free: on this cell (no arm-to-arm cast contact) the answers are the same."""
    assert linkplan.LinkOptions().arm_cast_split == 0
    cell = _cell()
    link = cell.add_rotary_table("turntable_e1", tuple(W[:3, 3]), -2 * math.pi, 2 * math.pi, 1.0, disc=(0.6, 0.04))
    cell.add_box_obstacle("fin", (0.5, 0.04, 0.35), (0.0, 0.0, 0.175), parent=link)
    cell.allow_collision("fin", link, "stands on the table")
    be = planner.TesseractBackend(cell, wraps=False)
    be.table_axis = True
    robot = _robot()
    qa = _q(robot, [-50, -300, 80])
    qb = _q(robot, [-50, 300, 80], qa)
    scene = linkplan.LinkScene(work=W, floor_mm=None, top_mm=350.0, e1_driven=True)
    off = linkplan._Checker(robot, be, scene, linkplan.LinkOptions())
    on = linkplan._Checker(robot, be, scene, linkplan.LinkOptions(arm_cast_split=4))
    Q, _ = off.densify([qa, qb], [0.0, 0.0])
    hits = 0
    for k in range(1, len(Q)):
        a, b = off._arm_swept(Q[k - 1], Q[k], 0.0), on._arm_swept(Q[k - 1], Q[k], 0.0)
        assert a is not None and a == b
        hits += a
    assert hits > 0


def test_links_of_a_statue_step_get_the_reuse_and_retreat_tiers_and_other_steps_do_not():
    tris = np.array([[[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 50.0]]])
    st = program.Station(robot="ur10e")

    class Guard:                                   # what marks statue links: the cutter guard is the backend
        checks_collision = True

        def extra_swept(self, qa, qb, ea=None, eb=None):
            return False
    robot = program.load_robot("ur10e")
    plain = program._Links(st, robot, None, (tris, None), [], [], [], "e1")
    assert plain.options().tiers == (1, 2, 3) and plain.options().memory is None
    assert program._Links(st, robot, Guard(), (tris, None), [], [], [], "e1").options().tiers == \
        (1, 2, linkplan.TIER_REUSE, 3, linkplan.TIER_RETREAT)                  # on by default since 2026-11-22
    st.link_planning = {"reuse_links": True, "retreat_links": True}
    statue = program._Links(st, robot, Guard(), (tris, None), [], [], [], "e1")
    assert statue.options().tiers == (1, 2, linkplan.TIER_REUSE, 3, linkplan.TIER_RETREAT)
    assert program._Links(st, robot, None, (tris, None), [], [], [], "e1").options().tiers == (1, 2, 3)
    assert program.TIER_RETREAT_ID == linkplan.TIER_RETREAT and program.TIER_REUSE_ID == linkplan.TIER_REUSE
    statue.guard = [[0.0, 0.0, 0.1]]               # a wire step keeps the station's tiers
    assert statue.options().tiers == (1, 2, 3)
    st.link_planning = {"reuse_links": False, "retreat_links": False}
    off = program._Links(st, robot, Guard(), (tris, None), [], [], [], "e1")
    assert off.options().tiers == (1, 2, 3)
    st.link_planning = {"reuse_links": True, "retreat_mm": [10, 20], "reuse_tries": 2, "arm_cast_split": 3}
    o = program._Links(st, robot, Guard(), (tris, None), [], [], [], "e1").options()
    assert o.retreat_mm == (10.0, 20.0) and o.reuse_tries == 2 and o.arm_cast_split == 3
