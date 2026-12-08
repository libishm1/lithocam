# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Closed-form IK (studio.analytic_ik): every branch, verified, against the URDF forward kinematics, the damped
least-squares solver and the Tesseract cell solvers."""
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
from lithocam.studio import analytic_ik, program  # noqa: E402
from lithocam.studio.kinematics import load_urdf  # noqa: E402

ROBOTS = list(program.ROBOTS)
CLASS = {"ur10e": "ur", "kr120": "opw", "kr480_r3330_mt": "opw", "kr500_r2830_mt": "opw", "irb6700": "opw",
         "ur20": "ur", "ur30": "ur"}


def _random_q(robot, n, seed):
    rng = np.random.default_rng(seed)
    lo, hi = np.maximum(robot.lower, -math.pi), np.minimum(robot.upper, math.pi)
    return rng.uniform(lo, hi, (n, 6))


@pytest.mark.parametrize("name", ROBOTS)
def test_round_trip_10k_poses_all_branches(name):
    """10 000 random joint vectors per robot: every branch returned reaches the pose within 1e-6 mm and 1e-9 rad
    (forward kinematics of the URDF chain, not of the solver's own model), and one branch is the joint vector
    the pose came from."""
    robot = program.load_robot(name)
    ik = analytic_ik.AnalyticIK(robot)
    assert ik.kind == CLASS[name]
    Q = _random_q(robot, 10000, 11)
    T = ik.fk(Q)
    # the solver's FK is the URDF FK
    for q, t in zip(Q[:200], T[:200]):
        assert np.max(np.abs(robot.link_transforms(q)[robot.tcp_link] - t)) < 1e-12
    S, ok = ik.solve(T)
    assert ok.sum(axis=1).min() >= 2
    F = ik.fk(np.where(ok[..., None], S, 0.0).reshape(-1, 6)).reshape(len(T), 8, 4, 4)
    dp = np.linalg.norm(F[..., :3, 3] - T[:, None, :3, 3], axis=-1)[ok]
    dr = np.linalg.norm(F[..., :3, :3] - T[:, None, :3, :3], axis=(-2, -1))[ok]
    assert dp.max() * 1000 < 1e-6 and dr.max() < 1e-9
    d = np.abs(np.remainder(S - Q[:, None, :] + math.pi, 2 * math.pi) - math.pi).max(axis=2)
    assert np.all(np.where(ok, d, np.inf).min(axis=1) < 1e-7)
    # the branches of one pose are distinct
    for k in range(50):
        sol = ik.branches(T[k])
        for i in range(len(sol)):
            for j in range(i):
                assert np.max(np.abs(sol[i] - sol[j])) > 1e-6


@pytest.mark.parametrize("name", ROBOTS)
def test_agrees_with_the_damped_least_squares_solver(name):
    """Where the iterative solver converges from a nearby seed (as the planner seeds it), its solution lies on one
    of the closed-form branches, and the closed form's nearest branch to the seed is that branch.

    The iterative solver accepts 1e-5 m and 1e-5 rad (10 x its tolerance after 200 iterations); near a wrist or
    elbow singularity that leaves its joints up to a few hundredths of a radian from the exact branch (seen: 0.016
    rad on the UR10e), so the branch is identified as the nearest exact solution within 0.05 rad, while the closed
    form itself closes to 1e-9 m."""
    robot = program.load_robot(name)
    ik = analytic_ik.AnalyticIK(robot)
    rng = np.random.default_rng(5)
    Q = _random_q(robot, 300, 12)
    same = conv = 0
    for q in Q:
        T = robot.tcp(q)
        seed = q + rng.normal(0, 0.035, 6)                # about 2 degrees: the step between path samples
        qd, ok = robot.solve_pose_dls(T, seed)
        if not ok:
            continue
        conv += 1
        W, inside = ik.wrap_near(np.array(ik.branches(T)), qd)
        d = np.abs(W - qd).max(axis=1)
        assert d.min() < 0.05
        branch = W[int(np.argmin(d))]
        qa, found = ik.nearest(T[None], seed[None])
        same += bool(found[0]) and np.max(np.abs(qa[0] - branch)) < 1e-9
    print("{}: {} of 300 converged, the nearest closed-form branch is the iterative one for {}".format(
        name, conv, same))
    assert conv > 250 and same >= conv - 3


@pytest.mark.parametrize("name", ROBOTS)
def test_solve_pose_uses_the_closed_form_and_respects_the_tcp_offset_and_limits(name):
    robot = program.load_robot(name)
    robot.tcp_offset = np.eye(4)
    robot.tcp_offset[:3, 3] = [0.01, -0.02, 0.25]
    Q = _random_q(robot, 200, 3)
    for q in Q:
        T = robot.tcp(q)
        seed = q + 0.05
        qs, ok = robot.solve_pose(T, seed)
        assert ok
        assert np.all(qs >= robot.lower - 1e-9) and np.all(qs <= robot.upper + 1e-9)
        assert np.linalg.norm(robot.tcp(qs)[:3, 3] - T[:3, 3]) < 1e-9
        # the nearest branch: the one we came from, or one even nearer the seed (near the elbow singularity two
        # elbow branches lie close together)
        assert np.linalg.norm(qs - seed) <= np.linalg.norm(q - seed) + 1e-9


@pytest.mark.parametrize("name", ROBOTS)
def test_chain_equals_the_pose_by_pose_loop(name):
    """chain() (branches in one batch, same-branch runs taken in one go) gives what solving the path pose by pose
    from the joints before gives: a smooth path that winds the wrist past +-180 degrees, crosses near a wrist
    singularity and passes an unreachable pose."""
    robot = program.load_robot(name)
    ik = analytic_ik.for_robot(robot)
    t = np.linspace(0, 1, 3000)
    q0 = np.asarray(program.HOME[name], float) + 0.2
    Q = q0 + np.stack([0.6 * np.sin(2 * t), 0.3 * np.sin(3 * t), 0.3 * np.cos(2 * t), 4.0 * t,
                       0.4 * np.cos(5 * t) * 0.9, -5.0 * t], axis=1)
    T = ik.fk(Q)
    T[1500, :3, 3] = [9.0, 9.0, 9.0]                       # out of reach
    got, found = ik.chain(T, Q[0])
    prev = Q[0]
    for k in range(len(T)):
        q1, f1 = ik.nearest(T[k:k + 1], prev[None])
        assert bool(f1[0]) == bool(found[k])
        if f1[0]:
            assert np.max(np.abs(got[k] - q1[0])) < 1e-9, k
            prev = q1[0]
    assert not found[1500] and found.sum() == len(T) - 1


def test_out_of_reach_is_known_at_once():
    robot = program.load_robot("kr120")
    T = np.eye(4)
    T[:3, 3] = [9.0, 0.0, 1.0]
    q, ok = program.solve_start(robot, T, program.HOME["kr120"])
    assert not ok and np.allclose(q, program.HOME["kr120"])
    assert analytic_ik.for_robot(robot).branches(T) == []


@pytest.mark.parametrize("name", ["kr120", "ur10e"])
def test_wrist_singularity_keeps_the_previous_split(name):
    """At q5 = 0 only q4 + q6 (or the parallel-axis sum on the UR) is fixed: the nearest solution keeps the seed's
    q4 (OPW) or q6 (UR) and still reaches the pose."""
    robot = program.load_robot(name)
    ik = analytic_ik.for_robot(robot)
    q = np.array([0.3, -1.2, 1.1, 0.4, 0.0, -0.2]) if name == "kr120" else np.array([0.3, -1.2, 1.1, -1.4, 0.0, 0.5])
    T = ik.fk(q[None])
    seed = q + np.array([0.0, 0.0, 0.0, 0.05, 0.0, -0.05])
    qa, ok = ik.nearest(T, seed[None])
    assert ok[0]
    assert np.linalg.norm(ik.fk(qa)[0] - T[0]) < 1e-9
    k = 3 if name == "kr120" else 5
    assert abs(qa[0, k] - seed[k]) < 1e-9


def test_dls_switch_and_non_closed_form_chains(monkeypatch):
    robot = program.load_robot("ur10e")
    monkeypatch.setenv("LITHOCAM_IK", "dls")
    assert analytic_ik.for_robot(robot) is None
    monkeypatch.delenv("LITHOCAM_IK")
    assert analytic_ik.for_robot(robot) is not None
    # a chain with a joint axis tilted off parallel has no closed form: the caller keeps the iterative solver
    bent = program.load_robot("ur10e")
    bent.active[2].axis = np.array([0.0, 0.002, 1.0])
    assert analytic_ik.for_robot(bent) is None
    q = np.array([0.2, -1.3, 1.4, -1.6, -1.5, 0.1])
    qs, ok = bent.solve_pose(bent.tcp(q), q + 0.02)
    assert ok and np.linalg.norm(bent.tcp(qs)[:3, 3] - bent.tcp(q)[:3, 3]) < 1e-5


def test_calibrated_ur_chain_round_trips():
    """A UR on a calibrated chain (synthetic calibration file): whatever solver it gets, poses round-trip."""
    urcal = pytest.importorskip("lithocam.urcal")
    conf = Path(__file__).resolve().parents[2] / "examples" / "data" / "ur10e_calibration_synthetic.conf"
    if not conf.exists():
        pytest.skip("no synthetic calibration")
    robot = urcal.read_calibration(conf).apply_to_robot(program.load_robot("ur10e"))
    for q in _random_q(robot, 50, 9):
        T = robot.tcp(q)
        qs, ok = robot.solve_pose(T, q + 0.03)
        assert ok and np.linalg.norm(robot.tcp(qs)[:3, 3] - T[:3, 3]) < 1e-5


robot_mod = pytest.importorskip("lithocam.robot", reason="tesseract-robotics not installed", exc_type=ImportError)


@pytest.mark.parametrize("name", ROBOTS)
def test_every_verified_tesseract_solution_is_a_closed_form_branch(name):
    """The cell's Tesseract solvers (its OPW / UR plugin, before the closed form replaced them in Cell.ik): every
    solution they return that passes the FK check is one of the closed-form branches."""
    cell = robot_mod.Cell(name)
    ik = analytic_ik.AnalyticIK(load_urdf(robot_mod.CELLS / (name + ".urdf")))
    rng = np.random.default_rng(4)
    found = 0
    for _ in range(100):
        q = cell.limits[:, 0] + rng.random(6) * (cell.limits[:, 1] - cell.limits[:, 0])
        T = cell.fk(q)
        old = [s for s in cell._raw_ik(cell.kin, T, q) if np.linalg.norm(cell.fk(s) - T) < 1e-6
               and cell.within_limits(s)]
        Q, ok = ik.solve(T)
        for s in old:
            d = np.abs(np.remainder(Q[0][ok[0]] - s + math.pi, 2 * math.pi) - math.pi).max(axis=1)
            assert d.min() < 1e-6
            found += 1
        for s in cell.ik(T, q):                                  # Cell.ik now returns the closed-form branches
            assert np.linalg.norm(cell.fk(s) - T) < 1e-9 and cell.within_limits(s)
    assert found > 50
