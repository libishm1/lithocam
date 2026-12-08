# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""statue_ops.tilt_step_ends and trim_step_ends, program._end_tilt_trim (owner decision 2026-12-02): where no spin or
posture clears a roughing step's end, the tool axis tilts about the tool tip up to the station's end_tilt_max_deg and
walks back into the step; else the fewest end samples are trimmed, their cuts left out as trimmed_near_miss.
Synthetic: a straight cut on a UR10e (as test_rough_end_clear); the link check is a stand-in that a spin does not
pass (it reads the tool axis and the tip), so only a tilt or a trim clears the end."""
import math
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
from lithocam.studio import causes, program, statue_ops  # noqa: E402

W = program.transform([0.8, 0.0, 0.0], [0, 0, 0])
LIM = math.radians(statue_ops.ROUGH_CUT_JUMP_DEG)


def _step():
    robot = program.load_robot("ur10e")
    robot.tcp_offset = np.eye(4)
    moves = [("feed", [float(x), 0.0, 50.0], [0.0, 0.0, 1.0]) for x in range(-100, 101, 5)]
    moves.append(("rapid", [100.0, 0.0, 100.0], [0.0, 0.0, 1.0]))
    n = len(moves)
    Fr, wk = statue_ops._frames(W, np.eye(4), 0.0)
    qs, q = [], np.asarray(program.HOME["ur10e"], float)
    for m in moves:
        q, ok = robot.solve_pose(statue_ops._pose_of(m, 0.0, 0.0, Fr, wk, 0.0), q)
        assert ok
        qs.append(np.asarray(q, float))
    return robot, moves, qs, [True] * n, [0.0] * n, np.zeros(n), Fr, wk


def _tilt_of(robot, q, a0):
    a = robot.tcp(q)[:3, 2]
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ a0)))))


def _x_of(robot, q):
    return float(robot.tcp(q)[0, 3])


def test_tilt_clears_the_end_and_walks_back_into_the_step():
    robot, moves, qs, oks, chosen, e_deg, Fr, wk = _step()
    a0 = robot.tcp(qs[-1])[:3, 2].copy()
    tip0 = robot.tcp(qs[-1])[:3, 3].copy()
    before = [q.copy() for q in qs]
    tips0 = [list(m[1]) for m in moves]

    def end_bad(q, e):                       # the body clears the stone only with the axis tilted 3 deg or more
        return _tilt_of(robot, q, a0) < 3.0 - 1e-6
    cut_calls = []

    def cut_bad(q, e, k):
        cut_calls.append(k)
        return False
    assert end_bad(qs[-1], 0.0)
    rep = statue_ops.tilt_step_ends(robot, moves, qs, oks, chosen, e_deg, 0.0, W, np.eye(4), LIM, ["last"],
                                    end_bad, None, lambda q, e, k: False, 5.0, cut_bad)
    assert rep["last"] == "tilted" and 3.0 <= rep["last_tilt_deg"] <= 5.0
    assert not end_bad(qs[-1], 0.0)          # the end now passes the link check
    assert np.allclose(robot.tcp(qs[-1])[:3, 3], tip0, atol=1e-6)        # the same tip: tilted about it
    ch = rep["changed"]
    assert ch == list(range(len(qs) - len(ch), len(qs))) and rep["last_tilt_samples"] == len(ch)
    assert cut_calls and all(moves[k][0] == "feed" for k in cut_calls)     # the tilted cuts were checked
    for k in range(len(qs)):
        T = robot.tcp(qs[k])
        T0 = statue_ops._pose_of(moves[k], 0.0, 0.0, Fr, wk, chosen[k])   # the move as it now stands (tilted axis)
        assert np.allclose(T[:3, 3], T0[:3, 3], atol=1e-6) and np.allclose(T[:3, 2], T0[:3, 2], atol=1e-6)
        assert list(moves[k][1]) == list(tips0[k])                     # the tip of every sample stays
        if k:
            assert float(np.max(np.abs(qs[k] - qs[k - 1]))) <= LIM + 1e-9
        if k < ch[0]:
            assert np.array_equal(qs[k], before[k])
    tilts = [_tilt_of(robot, qs[k], a0) for k in ch]
    assert all(b <= a + statue_ops.END_TILT_STEP_DEG + 1e-6 for a, b in zip(tilts[1:], tilts[:-1]))


def _near_miss(robot, qs, a0, need_tilt):
    x_lim = _x_of(robot, qs[-6]) + 1e-6       # the last five samples stand too near the stone

    def end_bad(q, e):
        return _x_of(robot, q) > x_lim and _tilt_of(robot, q, a0) < need_tilt
    return end_bad


def test_tilt_fails_then_the_fewest_end_samples_are_trimmed():
    robot, moves, qs, oks, chosen, e_deg, Fr, wk = _step()
    a0 = robot.tcp(qs[-1])[:3, 2].copy()
    end_bad = _near_miss(robot, qs, a0, 20.0)                # no tilt up to 5 deg clears it
    before = [q.copy() for q in qs]
    rep = statue_ops.tilt_step_ends(robot, moves, qs, oks, chosen, e_deg, 0.0, W, np.eye(4), LIM, ["last"],
                                    end_bad, None, lambda q, e, k: False, 5.0)
    assert rep["last"] == "not found" and rep["last_tilt_tried"] > 0 and not rep["changed"]
    assert all(np.array_equal(a, b) for a, b in zip(qs, before))      # nothing changed by a failed tilt
    tr = statue_ops.trim_step_ends(qs, oks, e_deg, ["last"], end_bad, None)
    n = len(qs)
    assert tr["last"] == "trimmed" and tr["last_samples"] == 5 and tr["hi"] == n - 5 and tr["lo"] == 0
    assert not end_bad(qs[tr["hi"] - 1], 0.0)
    assert all(end_bad(qs[k], 0.0) for k in range(tr["hi"], n))       # the fewest: every dropped one fails


def test_tilt_off_then_trim_and_the_first_end_too():
    robot, moves, qs, oks, chosen, e_deg, Fr, wk = _step()
    rep = statue_ops.tilt_step_ends(robot, moves, qs, oks, chosen, e_deg, 0.0, W, np.eye(4), LIM, ["last", "first"],
                                    lambda q, e: True, lambda q, e: True, lambda q, e, k: False, None)
    assert rep["last"] == "off" and rep["first"] == "off" and not rep["changed"]
    x_first = _x_of(robot, qs[2]) - 1e-6

    def first_bad(q, e):                      # the first two samples are too near the stone before the setup
        return _x_of(robot, q) < x_first
    a0 = robot.tcp(qs[-1])[:3, 2].copy()
    tr = statue_ops.trim_step_ends(qs, oks, e_deg, ["last", "first"], _near_miss(robot, qs, a0, 1.0), first_bad)
    assert tr["first"] == "trimmed" and tr["first_samples"] == 2 and tr["lo"] == 2
    assert tr["last"] == "trimmed" and tr["hi"] == len(qs) - 5
    assert statue_ops.end_tilt_max(SimpleNamespace()) is None
    assert statue_ops.end_tilt_max(SimpleNamespace(end_tilt_max_deg=6)) == 6.0
    for v in (-1.0, 90.0, "5", True):
        with pytest.raises(ValueError):
            statue_ops.end_tilt_max(SimpleNamespace(end_tilt_max_deg=v))


class _Guard:
    """A stand-in for the roughing stone guard: in_collision is the link check; the bodies and links pass."""

    def __init__(self, robot, bad):
        self.robot, self._bad = robot, bad
        self.stack = [("spindle", "spindle", 40.0, 100.0, 200.0)]

    def in_collision(self, q, e1=None):
        return bool(self._bad(np.asarray(q, float), e1))

    def _part_poses_many(self, T, E):
        T = np.asarray(T, float)
        return T[:, :3, 3], T[:, :3, 2]

    def gaps_at(self, tips, axes):
        n = len(np.atleast_2d(tips))
        return np.ones(n), np.ones(n), np.zeros(n, int)

    def body_margins(self, tips, axes):
        n = len(np.atleast_2d(tips))
        return np.full(n, -5.5), np.zeros(n, int)

    def _body_need(self):
        return np.array([10.0])

    def arm_gaps(self, Q, E, refine_below=None):
        return (np.ones(len(np.atleast_2d(Q))),)


@pytest.mark.parametrize("tilt_max", [None, 5.0])
def test_nothing_is_posted_inside_the_clearance(tilt_max):
    robot, moves, qs, oks, chosen, e_deg, Fr, wk = _step()
    a0 = robot.tcp(qs[-1])[:3, 2].copy()
    end_bad = _near_miss(robot, qs, a0, 20.0)
    ga, gb = _Guard(robot, end_bad), _Guard(robot, lambda q, e: False)
    links = SimpleNamespace(station=SimpleNamespace(end_tilt_max_deg=tilt_max))
    n = len(moves)
    poses = [statue_ops._pose_of(m, 0.0, 0.0, Fr, wk, 0.0) for m in moves]
    msgs = []
    out = program._end_tilt_trim(0, robot, W, np.eye(4), 0.0, links, gb, ga, None, ["last"], moves, list(qs),
                                 list(oks), poses, list(chosen), np.zeros(n), None, {n - 1: 1.0}, qs[-1], 0, None, [],
                                 [], msgs, None)
    qs2, oks2, rm2, poses2, ch2, e2, e1m2, dw2, q2, left_out, led, left_at, trim = out
    assert len(rm2) == n - 5 and len(qs2) == len(oks2) == len(poses2) == len(ch2) == len(e2) == n - 5
    assert not ga.in_collision(q2) and np.array_equal(q2, qs2[-1])    # the link starts clear
    assert dw2 == {}                                                    # the trimmed sample's dwell went with it
    cuts = [k for k in range(n - 5, n) if moves[k][0] == "feed"]
    assert left_out == len(cuts) == 4 and led == {"total": 4, "causes": {"trimmed_near_miss": 4}}
    assert "trimmed_near_miss" in causes.CAUSES and causes.lines(led)
    assert [a[3] for a in left_at] == ["trimmed_near_miss"] * 4
    assert trim[0]["cause"] == "trimmed_near_miss" and trim[0]["samples"] == 5 and trim[0]["cut_samples"] == 4
    posted = statue_ops.rough_posted(rm2, qs2, oks2)
    tips = {tuple(round(float(v), 6) for v in a[:3]) for a in left_at}
    for row in posted:                                                  # no trimmed cut is posted
        assert tuple(row[:3]) not in tips and tuple(row[3:]) not in tips
    for k in range(len(qs2)):                                           # every posted end clears where it is checked
        assert not (k == len(qs2) - 1 and ga.in_collision(qs2[k]))
    text = " ".join(msgs)
    assert "last end trimmed: 5 samples (4 cuts, cause trimmed_near_miss" in text
    assert "spindle 4.5 mm from the stone against its 10 mm clearance" in text
    assert ("end_tilt_max_deg not set" in text) == (tilt_max is None)


def test_stone_left_is_the_stone_the_trimmed_cuts_would_remove():
    shape = (21, 21, 21)
    before = np.ones(shape, bool)
    after = before.copy()
    after[:, :, 15:] = False                                            # the setup removes the top
    mb = SimpleNamespace(stone=before, origin=np.zeros(3), cell=1.0, shape=np.array(shape))
    ma = SimpleNamespace(stone=after, origin=np.zeros(3), cell=1.0, shape=np.array(shape))
    v = statue_ops.stone_left_mm3(SimpleNamespace(model=mb), SimpleNamespace(model=ma), [[10.0, 10.0, 15.0]],
                                  [[0.0, 0.0, 1.0]], 2.0, 5.0)
    assert 13 * 5 <= v <= 13 * 6                                        # a disc of radius 2 (13 nodes) over z 15..20
    assert statue_ops.stone_left_mm3(SimpleNamespace(model=mb), SimpleNamespace(model=ma), [], [], 2.0, 5.0) == 0.0
