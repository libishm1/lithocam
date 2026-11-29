# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""studio.wrist_poses: the joints of discrete poses (calibration pin poses, probe points, scan views) chosen inside
the cell's cable allowance. Every cable value here is a labelled EXAMPLE, not a measurement of any cell."""
import math
from pathlib import Path

import numpy as np
import pytest

from lithocam import scanpose
from lithocam.studio import cell_limits, posture
from lithocam.studio import kinematics as K
from lithocam.studio import wrist_poses as WP

ROOT = Path(__file__).resolve().parents[2]
HOME = np.array([0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
EXAMPLE = "EXAMPLE, not a measurement"
SPINS = (0, 90, 180, 270, 45, 135, 225, 315)


def _robot():
    return K.load_urdf(ROOT / "cells" / "ur10e.urdf")


def _choice(robot, cable):
    """The choice of a cell with the EXAMPLE cable data `cable` (no turntable)."""
    cab = cell_limits.cable_settings(cable, has_table=False)
    cfg = posture.wrist_settings(cell_limits.wrist_limit_from_cables(cab, None))
    return WP.WristChoice(robot, cfg, seeds=[HOME], source=cab["wrist"]["source"])


def _flat(deg):
    return {"wrist": {"measured_deg": float(deg), "date": EXAMPLE}}


def _pin_targets(n=6, tilt_deg=30.0, pin=(0.85, 0.075, 0.12), standoff=0.01):
    """The pin poses of the cal_tcp step: tilted about a pin, every spin about the tool axis an alternative."""
    pin, tilt, out = np.asarray(pin, float), math.radians(tilt_deg), []
    for k in range(n):
        el = 0.0 if k == 0 else (tilt if k % 2 else 0.6 * tilt)
        az = 2 * math.pi * (k - 1) / max(1, n - 1)
        up = np.array([math.sin(el) * math.cos(az), math.sin(el) * math.sin(az), math.cos(el)])
        T = scanpose.look_at(pin + up * standoff, pin)
        out.append([T @ scanpose._rot_z(math.radians(s)) for s in SPINS])
    return out


def _turn_deg(Q):
    Q = np.degrees(np.asarray(Q, float).reshape(-1, 6))
    return np.maximum(np.maximum(np.abs(Q[:, 3]), np.abs(Q[:, 5])), np.abs(Q[:, 3] + Q[:, 5]))


def _travel(choice, q0, plan):
    q, total = np.asarray(q0, float), 0.0
    for k in plan.order:
        total += float(choice.cost(q, plan.joints[k])[0, 0])
        q = plan.joints[k]
    return total


# ---------------------------------------------------------------- candidates
def test_candidates_are_every_branch_and_wrist_turn_and_only_those_inside_the_allowance():
    rob = _robot()
    ch = _choice(rob, _flat(270.0))
    T = rob.tcp(np.radians([-6.0, -55.0, 105.0, -140.0, -90.0, 20.0]))
    inside, reach = ch.candidates(rob, T, HOME)
    assert len(inside) and len(reach) > len(inside)
    for q in reach:                                       # every row is the pose, inside the robot's joint limits
        assert np.allclose(rob.tcp(q), T, atol=1e-7)
        assert np.all(q >= rob.lower - 1e-9) and np.all(q <= rob.upper + 1e-9)
    assert np.all(_turn_deg(inside) <= 270.0 + 1e-6) and np.any(_turn_deg(reach) > 270.0)
    # whole turns of axis 4 and of axis 6 are candidates of their own; axis 5 keeps the turn nearest zero
    a6 = np.round(np.degrees(reach[:, 5]), 3)
    assert any(abs(abs(x - y) - 360.0) < 1e-3 for x in a6 for y in a6)
    a4 = np.round(np.degrees(reach[:, 3]), 3)
    assert any(abs(abs(x - y) - 360.0) < 1e-3 for x in a4 for y in a4)
    assert np.all(np.abs(reach[:, 4]) <= math.pi + 1e-9)
    # more than one arm configuration and both wrist branches
    assert len({(round(float(q[0]), 2), q[4] > 0) for q in reach}) >= 4


def test_candidates_of_an_arm_without_a_closed_form_come_from_the_seeded_solver(monkeypatch):
    monkeypatch.setenv("LITHOCAM_IK", "dls")              # the damped least-squares path (a calibrated chain's)
    rob = _robot()
    ch = _choice(rob, _flat(270.0))
    T = rob.tcp(np.radians([-6.0, -55.0, 105.0, -140.0, -90.0, 250.0]))
    inside, reach = ch.candidates(rob, T, HOME)
    assert len(inside) and np.all(_turn_deg(inside) <= 270.0 + 1e-6)
    for q in inside:
        assert np.linalg.norm(rob.tcp(q)[:3, 3] - T[:3, 3]) < 1e-4
    assert {bool(q[4] > 0) for q in reach} == {True, False}        # the wrist flip was found too
    plan = WP.plan(ch, rob, _pin_targets(4, 20.0), HOME, order_free=True)
    assert plan.reached == 4 and np.all(_turn_deg([plan.joints[k] for k in plan.order]) <= 270.0 + 1e-6)


# ---------------------------------------------------------------- the plan
def test_plan_keeps_every_pose_and_every_move_inside_the_allowance():
    rob = _robot()
    targets = _pin_targets(6, 30.0)
    for deg in (270.0, 160.0):
        ch = _choice(rob, _flat(deg))
        plan = WP.plan(ch, rob, targets, HOME, order_free=True)
        assert plan.status == ["ok"] * 6 and sorted(plan.order) == list(range(6)) and not plan.start_outside
        q = HOME
        for k in plan.order:
            qt = plan.joints[k]
            assert np.allclose(rob.tcp(qt), targets[k][plan.alt[k]], atol=1e-7)       # the pose, at the spin taken
            path = q + (qt - q) * np.linspace(0, 1, 200)[:, None]
            assert np.all(_turn_deg(path) <= deg + 1e-6)                              # the joint move into it
            q = qt
        rng = plan.wrist_range_deg()
        assert rng["axis6"][1] - rng["axis6"][0] < 90.0   # the spin is used: axis 6 stays near one angle


def test_first_solution_of_a_seeded_solver_leaves_the_allowance_the_plan_does_not():
    """What 895be92 did (the first spin a solver seeded with the joints before reaches) against the plan."""
    rob = _robot()
    targets = _pin_targets(4, 20.0, pin=(0.85, 0.075, 0.12))
    q, old = HOME, []
    for alts in targets:
        for T in alts:
            qt, ok = rob.solve_pose(T, q)
            if ok:
                q = qt
                old.append(qt)
                break
    assert len(old) == 4 and _turn_deg(old).max() > 270.0
    plan = WP.plan(_choice(rob, _flat(270.0)), rob, targets, HOME, order_free=True)
    assert plan.reached == 4 and _turn_deg([plan.joints[k] for k in plan.order]).max() <= 270.0


def test_free_order_never_travels_more_than_the_given_order():
    rob = _robot()
    ch = _choice(rob, _flat(270.0))
    targets = _pin_targets(6, 30.0)
    given = WP.plan(ch, rob, targets, HOME, order_free=False)
    free = WP.plan(ch, rob, targets, HOME, order_free=True)
    assert given.order == list(range(6)) and sorted(free.order) == list(range(6))
    assert _travel(ch, HOME, free) <= _travel(ch, HOME, given) + 1e-9
    many = WP.plan(ch, rob, _pin_targets(10, 25.0), HOME, order_free=True)        # above ORDER_EXACT: nearest neighbour
    assert sorted(many.order) == list(range(10)) and len(many.order) > WP.ORDER_EXACT


def test_pose_with_no_solution_inside_the_allowance_is_refused_with_the_reason():
    rob = _robot()
    ch = _choice(rob, _flat(10.0))                        # EXAMPLE of a dressing no pin pose here fits
    plan = WP.plan(ch, rob, _pin_targets(4, 20.0), HOME, order_free=True)
    assert plan.status[0] == "cable" and plan.joints[0] is None and 0 not in plan.order
    assert "axis 4" in plan.why[0] and "axis 5" in plan.why[0] and "10.0 deg allowed" in plan.why[0]
    assert plan.limit[0] == pytest.approx(10.0) and plan.value[0] > 10.0
    assert plan.start_outside                             # HOME turns axis 4 by 90 deg itself
    # a pose out of reach is not a cable refusal
    far = np.eye(4)
    far[:3, 3] = [5.0, 0.0, 0.5]
    out = WP.plan(ch, rob, [[far]], HOME)
    assert out.status == ["unreachable"] and out.why == [""]


def test_measured_axis_limits_are_kept_and_named():
    rob = _robot()
    cable = {"wrist": {"measured_deg": 270.0, "date": EXAMPLE}, "axis6": {"measured_deg": 15.0, "date": EXAMPLE}}
    ch = _choice(rob, cable)
    plan = WP.plan(ch, rob, _pin_targets(4, 20.0), HOME, order_free=True)
    assert plan.reached == 4
    assert np.all(np.abs(np.degrees([plan.joints[k][5] for k in plan.order])) <= 15.0 + 1e-6)
    one = [[alts[0]] for alts in _pin_targets(4, 20.0)]   # no spin allowed: axis 6 is what the pose asks
    fixed = WP.plan(ch, rob, one, HOME)
    k = fixed.status.index("cable")
    assert "passes axis 6 (15.0 deg allowed)" in fixed.why[k] and fixed.limit[k] == pytest.approx(15.0)


class _Listed(WP.WristChoice):
    """A choice whose candidates are listed per target (the target's [0, 0] entry is its key)."""

    rows = {}

    def candidates(self, robot, T, ref):
        R = np.radians(np.asarray(self.rows[int(T[0, 0])], float)).reshape(-1, 6)
        return R[~self.outside(R)], R


def _key(k):
    return [np.full((4, 4), float(k))]


def test_joint_move_that_leaves_an_axis5_rule_is_not_used():
    rob = _robot()
    # EXAMPLE of a limit measured against axis 5 that is narrow at a bend of -60 deg
    cable = {"wrist": {"by_axis5": [[-100.0, 200.0], [-60.0, 5.0], [-20.0, 200.0]], "date": EXAMPLE}}
    cab = cell_limits.cable_settings(cable, has_table=False)
    ch = _Listed(rob, posture.wrist_settings(cell_limits.wrist_limit_from_cables(cab, None)), source="measured limit")
    q0 = np.radians([0.0, -90.0, 90.0, -50.0, -95.0, 0.0])
    near = [0.0, -90.0, 90.0, -50.0, -25.0, 0.0]          # inside, cheaper, but the move bends axis 5 through -60
    round_ = [0.0, -90.0, 90.0, -50.0, -99.0, 40.0]       # inside, the move stays where the allowance is wide
    assert not ch.outside(np.radians([near, round_])).any()
    assert not ch.move_inside(q0, np.radians(near)) and ch.move_inside(q0, np.radians(round_))
    assert ch.cost(q0, np.radians(near))[0, 0] < ch.cost(q0, np.radians(round_))[0, 0]
    ch.rows = {0: [near, round_]}
    plan = WP.plan(ch, rob, [_key(0)], q0)
    assert plan.status == ["ok"] and np.allclose(np.degrees(plan.joints[0]), round_)
    ch.rows = {0: [near]}
    plan = WP.plan(ch, rob, [_key(0)], q0)
    assert plan.status == ["cable"] and "no joint move into it stays inside" in plan.why[0] and plan.joints[0] is None
    # between two poses too: the second pose is entered from the first by a move that stays inside
    a = [0.0, -90.0, 90.0, -50.0, -99.0, 0.0]
    ch.rows = {0: [a], 1: [near, round_]}
    plan = WP.plan(ch, rob, [_key(0), _key(1)], q0)
    assert plan.order == [0, 1] and np.allclose(np.degrees(plan.joints[1]), round_)


def test_a_candidate_that_collides_at_the_pose_is_never_used_and_a_pose_with_no_free_one_is_refused():
    rob = _robot()
    ch = _choice(rob, _flat(270.0))
    targets = _pin_targets(4, 20.0)
    free = WP.plan(ch, rob, targets, HOME, order_free=True)
    first = free.joints[free.order[0]]
    plan = WP.plan(ch, rob, targets, HOME, order_free=True, collides=lambda q: bool(np.allclose(q, first)))
    assert plan.reached == 4 and plan.status == ["ok"] * 4
    assert not any(np.allclose(plan.joints[k], first) for k in plan.order)
    # every candidate of pose 2 collides at the pose itself (the contact is nowhere else): the pose is refused
    C2 = np.vstack([ch.candidates(rob, T, HOME)[0] for T in targets[2]])
    at2 = WP.plan(ch, rob, targets, HOME, order_free=True,
                  collides=lambda q: bool(np.any(np.max(np.abs(C2 - q), axis=1) < 1e-9)))
    assert at2.status[2] == "collision" and at2.joints[2] is None and 2 not in at2.order
    assert [s for k, s in enumerate(at2.status) if k != 2] == ["ok"] * 3 and len(at2.order) == 3
    # the free candidates beyond the KEEP nearest are found: only the last candidate of each pose is free
    last = [np.vstack([ch.candidates(rob, T, HOME)[0] for T in alts]) for alts in targets]
    far = [c[np.argsort(ch.cost(HOME, c)[0], kind="stable")[-1]] for c in last]
    assert all(len(c) > WP.KEEP for c in last)
    only = WP.plan(ch, rob, targets, HOME, order_free=True,
                   collides=lambda q: not any(np.allclose(q, f, atol=1e-12) for f in far))
    assert only.status == ["ok"] * 4 and all(np.allclose(only.joints[k], far[k]) for k in range(4))
    hit = WP.plan(ch, rob, targets, HOME, order_free=True, collides=lambda q: True)
    assert hit.status == ["collision"] * 4 and hit.reached == 0 and hit.joints == [None] * 4


def test_every_pose_ends_chosen_or_refused_whatever_the_number_of_blocked_moves():
    """b51d45f stopped after 16n + 16 retries and left the poses "unreachable" (a message, the program posted)."""
    rob = _robot()
    # EXAMPLE of a limit measured against axis 5 with a narrow bend where almost nothing is allowed
    cable = {"wrist": {"by_axis5": [[-100.0, 200.0], [-62.0, 200.0], [-60.0, 1.0], [-58.0, 200.0], [-20.0, 200.0]],
                       "date": EXAMPLE}}
    cab = cell_limits.cable_settings(cable, has_table=False)
    ch = _Listed(rob, posture.wrist_settings(cell_limits.wrist_limit_from_cables(cab, None)), source="measured limit")
    q0 = np.radians([0.0, -90.0, 90.0, -50.0, -95.0, 0.0])
    for n in (1, 3):
        for m in (10, 40, 80):                            # 80 candidates: more than KEEP and than any retry cap
            ch.rows = {t: [[0.0, -90.0, 90.0, -50.0 + 0.3 * j, -25.0, 0.2 * t] for j in range(m)] for t in range(n)}
            assert not ch.outside(np.radians(ch.rows[0])).any()               # every candidate is inside
            plan = WP.plan(ch, rob, [_key(t) for t in range(n)], q0)
            assert plan.status == ["cable"] * n and plan.order == [] and plan.joints == [None] * n, (n, m)
            assert plan.why == ["no joint move into it stays inside the allowance"] * n
    # one pose on the near side of the bend among blocked ones: it is chosen, the others are refused, in either order
    ch.rows = {0: [[0.0, -90.0, 90.0, -50.0 + 0.3 * j, -25.0, 0.0] for j in range(80)],
               1: [[0.0, -90.0, 90.0, -55.0, -99.0, 5.0]],
               2: [[0.0, -90.0, 90.0, -50.0 + 0.3 * j, -25.0, 0.4] for j in range(80)]}
    for free in (False, True):
        plan = WP.plan(ch, rob, [_key(0), _key(1), _key(2)], q0, order_free=free)
        assert plan.status == ["cable", "ok", "cable"] and plan.order == [1]


def test_a_dip_of_the_rule_narrower_than_the_move_sampling_is_not_missed():
    rob = _robot()
    # EXAMPLE table with a 4 deg wide dip at a straight wrist; the 2 deg samples of a move can step over its bottom
    cable = {"wrist": {"by_axis5": [[-180.0, 270.0], [-2.0, 270.0], [0.0, 1.0], [2.0, 270.0], [180.0, 270.0]],
                       "date": EXAMPLE}}
    ch = _choice(rob, cable)
    qa, qb = np.radians([0.0, -90.0, 90.0, -50.0, -1.0, 0.0]), np.radians([0.0, -90.0, 90.0, -50.0, 1.0, 0.0])
    assert not ch.outside(np.vstack([qa, qb])).any()      # both ends inside (135.5 deg allowed, 50 deg turned)
    assert ch.outside((qa + qb) / 2)[0]                   # the bottom of the dip between them: 1 deg allowed
    assert not ch.move_inside(qa, qb)
    assert np.allclose(np.degrees(ch.breaks), [-180.0, -2.0, 0.0, 2.0, 180.0])
    assert not ch.moves_inside(qa[None], qb[None], grid=False)[0, 0]
    # a long move whose 2 deg samples fall at -1.01 and +0.99 deg of axis 5
    qa, qb = np.radians([0.0, -90.0, 90.0, -50.0, -41.01, 0.0]), np.radians([0.0, -90.0, 90.0, -50.0, 38.99, 0.0])
    grid = qa + (qb - qa) * np.linspace(0, 1, 41)[:, None]
    assert not ch.outside(grid).any() and not ch.move_inside(qa, qb)
    # and the plan does not take such a move: the pose behind the dip is refused, by name of the cause
    lst = _Listed(rob, ch.cfg, source="measured limit")
    lst.rows = {0: [np.degrees(qb)]}
    plan = WP.plan(lst, rob, [_key(0)], qa)
    assert plan.status == ["cable"] and plan.why == [WP.NO_MOVE]


def _dense_inside(ch, qa, qb, step_deg=0.02):
    n = int(math.ceil(np.max(np.abs(qb - qa)) / math.radians(step_deg))) + 2
    return not ch.outside(qa + (qb - qa) * np.linspace(0, 1, n)[:, None]).any()


def test_the_corner_check_of_a_move_agrees_with_a_dense_sampling_for_every_kind_of_rule():
    """The moves are checked at the corners the rule states (cell_limits CableRule.breaks_rad), not on a grid: that is
    exact when the rule is linear or concave between its corners. Compared here with a 0.02 deg sampling."""
    rob = _robot()
    geo = {"free_length_m": 0.9, "clamp_distance_m": 0.5, "forearm_radius_m": 0.06, "pack_radius_m": 0.03,
           "bend_height_m": 0.25, "torsion_deg_per_m": 400.0, "date": EXAMPLE}
    tab = {"by_axis5": [[-120.0, 60.0], [-90.0, 200.0], [-61.0, 180.0], [-60.0, 30.0], [-59.0, 180.0], [-0.5, 220.0],
                        [0.0, 40.0], [0.5, 220.0], [70.0, 90.0], [120.0, 200.0]], "date": EXAMPLE}
    cables = {"table": {"wrist": tab}, "geometry, sign not stated": {"geometry": dict(geo)},
              "geometry, pack outside when positive": {"geometry": dict(geo, outside_bend_sign=1)},
              "geometry, pack outside when negative": {"geometry": dict(geo, outside_bend_sign=-1)},
              "table and geometry": {"wrist": tab, "geometry": dict(geo, outside_bend_sign=1)},
              "flat with a sum limit": {"wrist": {"measured_deg": 150.0, "date": EXAMPLE},
                                        "axis46_sum": {"measured_deg": 120.0, "date": EXAMPLE}}}
    rng = np.random.default_rng(5)
    for name, cable in cables.items():
        ch = _choice(rob, cable)
        assert ch.breaks is not None
        Q = np.zeros((6000, 6))
        Q[:, 3], Q[:, 5] = rng.uniform(-3.5, 3.5, 6000), rng.uniform(-3.5, 3.5, 6000)
        Q[:, 4] = rng.uniform(-2.2, 2.2, 6000)
        Q = Q[~ch.outside(Q)][:44]
        assert len(Q) >= 30, name
        A, B = Q[:len(Q) // 2], Q[len(Q) // 2:]
        fast, full = ch.moves_inside(A, B, grid=False), ch.moves_inside(A, B)
        dense = np.array([[_dense_inside(ch, a, b) for b in B] for a in A])
        assert np.array_equal(fast, full), name
        assert not (fast & ~dense).any(), name            # never looser than the dense sampling
        assert (fast == dense).mean() > 0.995, name       # and the same but for a move that grazes the limit
        assert dense.any(), name
        if "table" in name:                               # a table with dips: moves of both kinds (the others are
            assert (~dense).any() and (~fast).any(), name  # concave rules, where every move between inside rows is)


def test_a_rule_that_states_no_corners_is_sampled_finely():
    rob = _robot()

    class Opaque:                                         # a rule with a 0.4 deg wide dip and no breaks_rad
        n4 = n6 = 0.0

        def bad(self, W):
            W = np.asarray(W, float)
            return (np.abs(np.degrees(W[..., 4])) < 0.2) & (np.abs(W[..., 3]) > 0.5)

    ch = WP.WristChoice(rob, {"neutral4_deg": 0.0, "neutral6_deg": 0.0, "cable_rule": Opaque()})
    qa, qb = np.radians([0.0, -90.0, 90.0, -50.0, -1.0, 0.0]), np.radians([0.0, -90.0, 90.0, -50.0, 1.0, 0.0])
    assert not ch.outside(np.vstack([qa, qb])).any() and not ch.move_inside(qa, qb)
    assert ch.breaks is None and not ch.moves_inside(qa[None], qb[None], grid=False)[0, 0]


def test_the_turn_is_counted_from_the_neutral_angles():
    rob = _robot()
    ch = _choice(rob, dict(_flat(60.0), neutral4_deg=-120.0, neutral6_deg=30.0))
    q = np.radians([[0.0, -90.0, 90.0, -120.0, -90.0, 30.0], [0.0, -90.0, 90.0, -100.0, -90.0, 50.0],
                    [0.0, -90.0, 90.0, -170.0, -90.0, 30.0], [0.0, -90.0, 90.0, 0.0, -90.0, 0.0]])
    assert np.allclose(np.degrees(ch.turn(q)), [0.0, 40.0, 50.0, 120.0])
    assert ch.outside(q).tolist() == [False, False, False, True]
    # the choice prefers the candidate nearer the neutral angles when the travel is the same
    a, b = np.radians([0.0, -90.0, 90.0, -130.0, -90.0, 30.0]), np.radians([0.0, -90.0, 90.0, -110.0, -90.0, 30.0])
    start = np.radians([0.0, -90.0, 90.0, -120.0, -90.0, 30.0])
    far = np.radians([0.0, -90.0, 90.0, -160.0, -90.0, 30.0])
    assert ch.cost(start, a)[0, 0] == pytest.approx(ch.cost(start, b)[0, 0])
    assert ch.cost(a, far)[0, 0] > ch.cost(a, b)[0, 0] and ch.cost(start, far)[0, 0] > ch.cost(start, a)[0, 0]
    zero = _choice(rob, _flat(60.0))                      # the same joints about a neutral of 0: a larger turn
    assert zero.cost(start, a)[0, 0] > ch.cost(start, a)[0, 0]
    # pin poses planned about these neutral angles stay inside about them (not about 0)
    wide = _choice(rob, dict(_flat(100.0), neutral4_deg=-120.0, neutral6_deg=30.0))
    plan = WP.plan(wide, rob, _pin_targets(4, 20.0), HOME, order_free=True)
    assert plan.reached == 4
    for k in plan.order:
        d4, d6 = np.degrees(plan.joints[k][3]) + 120.0, np.degrees(plan.joints[k][5]) - 30.0
        assert max(abs(d4), abs(d6), abs(d4 + d6)) <= 100.0 + 1e-6


def test_a_joint_on_the_limit_is_inside_and_the_typed_home_pose_is_beyond_a_90_deg_limit():
    """The decision on the UR10e home pose (typed -1.5708 rad, -90.0002 deg) under a 90 deg EXAMPLE limit: a true
    refusal. The limit carries no margin; the amount is said."""
    rob = _robot()
    ch = _choice(rob, _flat(90.0))
    exact = np.radians([0.0, -90.0, 90.0, -90.0, -90.0, 0.0])
    assert math.degrees(HOME[3]) < -90.0 and abs(math.degrees(HOME[3]) + 90.0) < 3e-4
    assert not ch.outside(exact)[0] and ch.outside(HOME)[0]
    assert ch.outside(exact + np.array([0, 0, 0, -1e-6, 0, 0]))[0]           # 0.00006 deg beyond: outside
    text, value, limit = ch.why(HOME[None])
    assert text.endswith("(90.0 deg allowed) by 0.0002 deg") and limit == 90.0      # not "by 0.0 deg"
    assert value == pytest.approx(90.00021, abs=1e-5)
    assert ch.why(HOME[None], "the start")[0].startswith("the start (axis 4 -90.0")
    targets = _pin_targets(4, 20.0)
    assert WP.plan(ch, rob, targets, HOME, order_free=True).start_outside
    plan = WP.plan(ch, rob, targets, exact, order_free=True)
    assert not plan.start_outside and plan.reached == 4
    assert _turn_deg([plan.joints[k] for k in plan.order]).max() <= 90.0 + 1e-7


@pytest.mark.parametrize("name,pin", [("kr120", (1.7, 0.1, 0.6)), ("irb6700", (1.9, 0.1, 0.8))])
def test_pin_poses_on_a_spherical_wrist_arm_stay_inside_the_allowance(name, pin):
    from lithocam.studio import program
    rob = K.load_urdf(program.CELLS / program.ROBOTS[name][1])
    home = np.asarray(program.HOME[name], float)
    targets = _pin_targets(5, 20.0, pin=pin)
    for deg in (270.0, 60.0):
        cab = cell_limits.cable_settings(_flat(deg), has_table=False)
        ch = WP.WristChoice(rob, posture.wrist_settings(cell_limits.wrist_limit_from_cables(cab, None)), seeds=[home])
        plan = WP.plan(ch, rob, targets, home, order_free=True)
        assert plan.status == ["ok"] * 5, (name, deg, plan.status, plan.why)
        q = home
        for k in plan.order:
            assert np.allclose(rob.tcp(plan.joints[k]), targets[k][plan.alt[k]], atol=1e-7)
            assert np.all(_turn_deg(q + (plan.joints[k] - q) * np.linspace(0, 1, 100)[:, None]) <= deg + 1e-6)
            q = plan.joints[k]


def test_wrist_turn_limit_entries_are_finite_numbers_in_range():
    nan, inf = float("nan"), float("inf")
    for bad in ({"axis4_deg": nan}, {"axis6_deg": inf}, {"axis4_deg": True}, {"axis6_deg": "180"},
                {"axis4_deg": 200.0, "neutral4_deg": nan}, {"axis6_deg": 200.0, "neutral6_deg": inf},
                {"axis4_deg": 200.0, "neutral4_deg": True}, {"axis46_sum_deg": nan}, {"axis46_sum_deg": inf},
                {"axis5_deg": [nan, 10.0]}, {"axis5_deg": [-inf, inf]}, {"axis5_deg": 5.0}, {"axis4_deg": 0.0},
                {"axis4_deg": -5.0}, {"axis4_deg": 721.0}, {"axis6_deg": 100.0, "neutral6_deg": 400.0}):
        with pytest.raises(cell_limits.CableInputError):
            posture.wrist_settings(bad)
    ok = posture.wrist_settings({"axis6_deg": 180, "neutral6_deg": np.float64(10.0), "axis5_deg": [-100, 100]})
    assert ok == {"axis6_deg": 180.0, "neutral4_deg": 0.0, "neutral6_deg": 10.0, "axis5_deg": [-100.0, 100.0]}
    assert posture.wrist_settings(None) is None and posture.wrist_settings({"neutral4_deg": 5.0}) is None


# ---------------------------------------------------------------- scan views
def test_plan_scan_with_the_wrist_limits_keeps_views_and_moves_inside():
    rob = _robot()
    c, box = np.array([0.75, 0.0, 0.1]), (np.array([0.65, -0.1, 0.0]), np.array([0.85, 0.1, 0.2]))
    V = scanpose.ring_viewpoints(c, 0.17, 0.3, (25, 55), 6, 180.0, 360.0)
    sensor = np.eye(4)
    sensor[2, 3] = 0.1
    ch = _choice(rob, _flat(160.0))
    plan = scanpose.plan_scan(rob, V, sensor, HOME, [HOME], part_box=box, clearance=0.03, wrist=ch)
    assert plan.reached >= 6 and plan.summary()["cable"] == 0 and len(plan.why) == len(V)
    r = K.load_urdf(ROOT / "cells" / "ur10e.urdf")
    r.tcp_offset = sensor
    q = HOME
    for qt, W, s in zip(plan.joints, plan.poses, plan.status):
        if s != "ok":
            continue
        assert np.allclose(r.tcp(qt), W, atol=1e-7) and not scanpose.simple_collision(r, qt, box, 0.03, 0.0)
        assert np.all(_turn_deg(q + (qt - q) * np.linspace(0, 1, 200)[:, None]) <= 160.0 + 1e-6)
        q = qt
    # without the limits the same views leave that allowance (what the step posted before)
    old = scanpose.plan_scan(rob, V, sensor, HOME, [HOME], part_box=box, clearance=0.03)
    assert _turn_deg([x for x, s in zip(old.joints, old.status) if s == "ok"]).max() > 160.0
    assert old.why == [None] * len(V) and old.summary()["cable"] == 0
    # an EXAMPLE of a dressing some views do not fit: they are "cable" with the reason, the others stay inside
    tight = scanpose.plan_scan(rob, V, sensor, HOME, [HOME], part_box=box, clearance=0.03,
                               wrist=_choice(rob, _flat(20.0)))
    assert tight.summary()["cable"] >= 1
    for s, why, qt in zip(tight.status, tight.why, tight.joints):
        if s == "cable":
            assert qt is None and "20.0 deg allowed" in why[0] and why[2] == pytest.approx(20.0)
        elif s == "ok":
            assert _turn_deg(qt)[0] <= 20.0 + 1e-6


def test_scan_view_is_entered_only_by_a_joint_move_that_stays_inside():
    rob = _robot()
    # EXAMPLE of a limit measured against axis 5 that is narrow at a bend of -60 deg
    cable = {"wrist": {"by_axis5": [[-100.0, 200.0], [-60.0, 5.0], [-20.0, 200.0]], "date": EXAMPLE}}
    cab = cell_limits.cable_settings(cable, has_table=False)
    ch = _Listed(rob, posture.wrist_settings(cell_limits.wrist_limit_from_cables(cab, None)), source="measured limit")
    q0 = np.radians([0.0, -90.0, 90.0, -50.0, -95.0, 0.0])
    near = [0.0, -90.0, 90.0, -50.0, -25.0, 0.0]          # inside and nearer, but the move bends axis 5 through -60
    round_ = [0.0, -90.0, 90.0, -50.0, -99.0, 40.0]       # inside, the move stays where the allowance is wide
    ch.rows = {0: [near, round_], 1: [near]}
    views = [np.full((4, 4), 0.0), np.full((4, 4), 1.0)]
    plan = scanpose.plan_scan(rob, views, None, q0, [], rolls_deg=(0,), floor_z=None, wrist=ch)
    assert plan.status == ["ok", "cable"] and np.allclose(np.degrees(plan.joints[0]), round_)
    assert plan.joints[1] is None and plan.why[0] is None
    assert plan.why[1] == ("no joint move into it stays inside the allowance", None, None)
    assert plan.summary()["cable"] == 1 and plan.summary()["reached"] == 1


def test_the_cost_of_the_plan_does_not_grow_with_the_rows_of_a_by_axis5_table():
    """re-verify of b74a7c7, finding D: 8 pin poses under a by_axis5 table took 56 s at 1,441 rows and over 176 s at
    3,601 (every corner of the table was evaluated for every move). Now only the corners a move passes, and only for
    the moves a choice wants. The bounds are generous (about 20 times the time measured on the author's machine)."""
    import time
    rob = _robot()
    targets = _pin_targets(8, 35.0)
    flat = WP.plan(_choice(rob, _flat(270.0)), rob, targets, HOME, order_free=True)
    took = {}
    for rows in (37, 3601):
        b = np.linspace(-180.0, 180.0, rows)
        ch = _choice(rob, {"wrist": {"by_axis5": [[float(x), 270.0] for x in b], "date": EXAMPLE}})
        assert len(ch.breaks) == rows
        t0 = time.perf_counter()
        plan = WP.plan(ch, rob, targets, HOME, order_free=True)
        took[rows] = time.perf_counter() - t0
        # a table that says 270 deg at every row is the flat 270 deg limit: the same plan
        assert plan.order == flat.order and all(np.allclose(plan.joints[k], flat.joints[k]) for k in flat.order)
    assert took[3601] < 10.0, took
    # a saw-tooth table (270 and 120 deg in turn every 0.1 deg): moves fail, whole blocks of moves are checked
    b = np.linspace(-180.0, 180.0, 3601)
    saw = [[float(x), 270.0 - 150.0 * (k % 2)] for k, x in enumerate(b)]
    ch = _choice(rob, {"wrist": {"by_axis5": saw, "date": EXAMPLE}})
    t0 = time.perf_counter()
    plan = WP.plan(ch, rob, targets, HOME, order_free=True)
    assert time.perf_counter() - t0 < 120.0
    assert plan.reached == 8
    q = HOME
    for k in plan.order:                                  # exact all the same: every move inside at 0.01 deg
        assert _dense_inside(ch, q, plan.joints[k], 0.01)
        q = plan.joints[k]
    # a single move over the whole table: as many samples as corners between its ends, no more
    calls = []
    real = ch.outside
    ch.outside = lambda Q: (calls.append(len(np.asarray(Q).reshape(-1, 6))), real(Q))[1]
    qa, qb = np.radians([0.0, -90.0, 90.0, -50.0, -10.0, 0.0]), np.radians([0.0, -90.0, 90.0, -50.0, -8.0, 0.0])
    ch.moves_inside(qa[None], qb[None], grid=False)
    assert sum(calls) <= 2 + 21                           # the two ends and the 19 or 20 rows between -10 and -8 deg
