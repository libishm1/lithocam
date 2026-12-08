# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The GPU swept clear (lithocam.gpu.swept, robot.Cell.in_collision_swept_many).

Bullet decides every contact; the GPU only clears whole motion segments, by conservative advancement on the GJK lower
bound plus a bound on how far the bodies move. The tests state: the motion bound (a displacement bound per link) holds on
densely sampled motions, a segment certified clear is clear under dense discrete Bullet sampling and under Bullet's own
cast, a corrupted (too small) bound is caught by the dense check and by the spot check, and the switches. Tests named
test_gpu_* need a CUDA device and Warp and skip without them; the arithmetic and switch tests run anywhere."""
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

from needs_core import needs_core  # noqa: E402

from lithocam.gpu import clear as GC  # noqa: E402
from lithocam.gpu import swept as SW  # noqa: E402
from test_gpu_clear import _bs, _poses, _need_gpu  # noqa: E402


@pytest.fixture(autouse=True)
def _slot():
    yield
    GC.release_slot()


@pytest.fixture(scope="module")
def bs():
    return _bs()


def _on(monkeypatch, spot=0.0):
    monkeypatch.setenv(GC.ENV_SWITCH, "1")
    monkeypatch.setenv(SW.ENV_SWITCH, "1")
    monkeypatch.delenv("LITHOCAM_FORCE_CPU", raising=False)
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_MIN_BATCH", "1")
    monkeypatch.setenv("LITHOCAM_GPU_SWEPT_MIN_BATCH", "1")
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_SPOT", str(spot))
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_RESERVE_MB", "0")


@pytest.fixture(scope="module")
def e1cell(bs, tmp_path_factory):
    """A ur10e cell with a block and a table turning as E1 (the part hangs on the table axis), poses around the block."""
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner, program
    tmp = tmp_path_factory.mktemp("gpuswept_fx")
    be0, work, sp, inv, P = bs.build_fixture(tmp)
    be = planner.CellBackend("ur10e", program.CELLS, sp, str(tmp / "block.obj"), work,
                             {"diameter": 0.5, "height": 0.04, "driven": "e1"}, part_convex=True)
    be.set_tool_mode("spindle")
    assert be.table_axis
    return be, be0, work, sp, inv, P


def _segments(bs, fx, n=240, seed=4):
    be, be0, work, sp, inv, P = fx
    rng = np.random.default_rng(seed)
    Q = _poses(be0, work, sp, inv, P, bs, n=n // 4 + 2, sigmas=(0.0, 0.05, 0.1, 0.2))
    i = rng.integers(0, len(Q) - 1, n)
    frac = rng.choice([0.02, 0.05, 0.1, 0.2], n)
    QA = Q[i] + rng.normal(0, 0.03, (n, 6))
    QB = QA + (Q[i + 1] - Q[i]) * frac[:, None]
    EA = rng.uniform(-math.pi, math.pi, (n, 1))
    EB = EA + rng.normal(0, 0.05, (n, 1)) * rng.choice([0, 1, 4], (n, 1))
    return QA, QB, EA, EB


# ------------------------------------------------------------------------------------------ arithmetic, switches
class _Tree:
    """A two-link planar arm with a prismatic slider: slider (prismatic, x) -> link A (revolute z, origin 1 m on x)
    -> link B (revolute z, origin 0.5 m on x)."""
    def __init__(self):
        I = np.eye(4)
        Oa, Ob, Os = I.copy(), I.copy(), I.copy()
        Oa[0, 3], Ob[0, 3] = 1.0, 0.5
        z, x = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
        self.parent = {"root": None, "S": ("root", Os, x, 2, 0), "A": ("S", Oa, z, 1, 1), "B": ("A", Ob, z, 1, 2)}


def test_link_rate_is_the_stated_sum_over_the_joints_above():
    tr = _Tree()
    DQ = np.array([[0.1, 0.2, -0.3]])
    QMAX = np.array([[2.0, 0.5, 0.5]])
    B, dev = SW.link_rate(tr, "B", 0.25, DQ, QMAX)
    # B: joint 2 (axis through B's origin): |dq2| * 0.25; joint 1 (through A's origin): e_A = 0.25 + 0.5;
    # the slider moves it |dq0|
    assert np.isclose(B[0], 0.3 * 0.25 + 0.2 * 0.75 + 0.1)
    assert np.isclose(dev[0], (0.3 + 0.2) ** 2 * 0.75)
    B0, _ = SW.link_rate(tr, "root", 0.4, DQ, QMAX)
    assert B0[0] == 0.0                                   # a link with no moving joint above it does not move
    # a prismatic joint below a revolute one lengthens the lever by the larger end value of its travel
    tr.parent["T"] = ("B", np.eye(4), np.array([1.0, 0, 0]), 2, 3)
    DQ4, QM4 = np.array([[0.1, 0.2, -0.3, 0.05]]), np.array([[2.0, 0.5, 0.5, 0.4]])
    B4, _ = SW.link_rate(tr, "T", 0.25, DQ4, QM4)
    assert np.isclose(B4[0], 0.05 + 0.3 * (0.25 + 0.4) + 0.2 * (0.25 + 0.4 + 0.5) + 0.1)


def _two_link_mirror():
    """A mirror stand-in for motion_rates: body B on the arm (revolute 0 at 1 m, revolute 1 at 0.5 m on x, B's points
    0.1 m from its origin) and world link W on a revolute table axis (joint 2), its piece a 0.1 m cube about W's
    origin."""
    from lithocam.gpu import convexdist as CD
    I = np.eye(4)
    Oa, Ob = I.copy(), I.copy()
    Oa[0, 3], Ob[0, 3] = 1.0, 0.5
    z = np.array([0.0, 0.0, 1.0])
    body = SimpleNamespace(kind=CD.KIND_MESH, verts=np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]]))
    piece = SimpleNamespace(lo=np.full(3, -0.05), hi=np.full(3, 0.05))
    return SimpleNamespace(nb=1, nw=1, body_link=["B"], world_links=["W"], body_L=[I],
                           problem=SimpleNamespace(bodies=[body], world=[[piece]]),
                           parent={"root": None, "A": ("root", Oa, z, 1, 0), "B": ("A", Ob, z, 1, 1),
                                   "W": ("root", I, z, 1, 2)})


def test_deviation_allowance_is_the_stated_sum_for_body_and_world_link():
    """off = DEV_FACTOR * (S_b^2 rho_b + S_w^2 rho_w) by hand (S the sum of |dq| of the revolute joints above the link,
    rho the largest of their levers): positive for an arm move (the body's part) and for a table move (the world
    link's part), and the rate is B_b + B_w."""
    m = _two_link_mirror()
    ew = math.sqrt(3) * 0.05
    for dq in ([0.1, -0.2, 0.0], [0.0, 0.0, 0.3], [0.05, 0.1, -0.2]):
        FA = np.zeros((1, 3))
        FB = np.array([dq])
        rate, off = SW.motion_rates(m, FA, FB, SW.DEV_FACTOR)
        a0, a1, a2 = (abs(v) for v in dq)
        Bb, Bw = a1 * 0.1 + a0 * 0.6, a2 * ew
        Db, Dw = (a0 + a1) ** 2 * 0.6, a2 ** 2 * ew
        assert np.isclose(rate[0, 0, 0], Bb + Bw)
        assert np.isclose(off[0, 0, 0], SW.DEV_FACTOR * (Db + Dw)) and off[0, 0, 0] > 0, (dq, off, Db, Dw)


class _LineMirror:
    """One joint, t along the segment = the joint value (QA = 0, QB = 1): poses() hands the kernel stand-in the time."""
    nq, ne, problem = 1, 0, None

    def full_q(self, Q, E):
        return np.asarray(Q, float)

    def poses(self, Q, E):
        return Q.copy(), Q.copy()


def test_advance_never_steps_past_the_proven_span(monkeypatch):
    """The advancement loop with a kernel that proves exactly the span to a thin wall at t in [0.5, 0.52] on the first
    segment (the second is clear): the first is never certified (each step is the proven span times ADVANCE_SAFETY
    < 1, so the times stall before the wall), the second is. A step past the proven span (a safety factor above 1)
    would jump the wall and certify the first."""
    def kernel(problem, R, t, rate, off, tau):
        tt = R[:, 0]
        out = np.empty(len(tt), np.float32)
        for k, (x, ta) in enumerate(zip(tt, tau)):
            if k % 2 == 1 or x > 0.52:
                out[k] = ta
            elif x >= 0.5:
                out[k] = -1.0
            else:
                out[k] = min(ta, 0.5 - x)
        return out
    monkeypatch.setattr(SW, "advance_gpu", lambda problem, R, t, rate, off, tau: kernel(problem, R, t, rate, off, tau))
    monkeypatch.setattr(SW, "motion_rates", lambda m, FA, FB, dev, scale=1.0: (np.ones((len(FA), 1, 1)),
                                                                              np.zeros((len(FA), 1, 1))))
    gs = SW.GpuSwept(SimpleNamespace())
    QA, QB = np.zeros((4, 1)), np.ones((4, 1))
    got = gs._advance(_LineMirror(), QA, QB, None, None)
    assert list(got) == [False, True, False, True], got


@needs_core
def test_gpu_swept_margin_is_kept(bs, e1cell, monkeypatch):
    """certify_many with a contact margin m = 20 mm keeps m: no segment that Bullet's cast finds within m is certified,
    although the batch has segments clear at 0 and within m, and the same batch at m = 0 certifies some of those. With
    body clearances (20 mm against the stock and the table) at m = 0, no segment Bullet finds within a gap is
    certified."""
    _need_gpu()
    be = e1cell[0]
    cell = be.cell
    QA, QB, EA, EB = _segments(bs, e1cell, n=240, seed=5)
    monkeypatch.delenv(SW.ENV_SWITCH, raising=False)

    def bullet(margin):
        cell._mgr = None                        # the managers take the margin they are built with
        cell.in_collision(QA[0], margin, EA[0])
        return np.array([cell.in_collision_swept(QA[i], QB[i], margin, EA[i], EB[i]) for i in range(len(QA))])

    def certify(margin):
        _on(monkeypatch)
        cell.gpu_clear = None
        cell.gpu_swept = None
        gs = cell._gpu_swept()
        cell.in_collision(QA[0], margin, EA[0])
        out = gs.certify_many(QA, QB, margin, EA, EB)
        monkeypatch.delenv(SW.ENV_SWITCH, raising=False)
        return out
    try:
        ref0, ref20 = bullet(0.0), bullet(0.02)
        band = ref20 & ~ref0
        assert band.sum() >= 5, band.sum()
        cert20 = certify(0.02)
        assert cert20 is not None and cert20.any()
        assert not (cert20 & ref20).any()
        cert0 = certify(0.0)
        assert (cert0 & band).any()
        cell.set_body_clearance({("spindle", "stock"): 20.0, ("arm", "stock"): 20.0, ("spindle", "table"): 20.0,
                                 ("arm", "table"): 20.0})
        refc = bullet(0.0)
        assert (refc & ~ref0).sum() >= 5
        certc = certify(0.0)
        assert certc is not None and certc.any() and not (certc & refc).any()
    finally:
        cell.set_body_clearance({})
        cell._mgr = None
        cell.gpu_clear = None
        cell.gpu_swept = None


def test_switch_needs_both_switches_and_force_cpu_wins(monkeypatch):
    for k in (SW.ENV_SWITCH, GC.ENV_SWITCH, "LITHOCAM_FORCE_CPU"):
        monkeypatch.delenv(k, raising=False)
    assert not SW.enabled()
    monkeypatch.setenv(SW.ENV_SWITCH, "1")
    assert not SW.enabled()                               # needs LITHOCAM_GPU_CLEAR as well
    monkeypatch.setenv(GC.ENV_SWITCH, "1")
    assert SW.enabled()
    monkeypatch.setenv("LITHOCAM_FORCE_CPU", "1")
    assert not SW.enabled()


def test_spot_share_is_deterministic():
    gs = SW.GpuSwept(SimpleNamespace())
    gs.spot_share = 0.05
    rng = np.random.default_rng(1)
    segs = [(rng.normal(size=6), rng.normal(size=6)) for _ in range(4000)]
    a = [gs.spot(*s) for s in segs]
    assert a == [gs.spot(*s) for s in segs] and 100 < sum(a) < 300
    gs.spot_share = 0.0
    assert not any(gs.spot(*s) for s in segs[:50])


# ------------------------------------------------------------------------------------------- the displacement bound
@needs_core
def test_gpu_displacement_bound_holds_on_dense_motions(bs, e1cell, monkeypatch):
    """No point of a body or of a world link moves, between two times of a segment, farther than |dt| * B (B from
    motion_rates), for arm joints and for the E1 table, on 200 dense samples of 60 random segments."""
    _need_gpu()
    _on(monkeypatch)
    be = e1cell[0]
    cell = be.cell
    QA, QB, EA, EB = _segments(bs, e1cell, n=60)
    cell.gpu_clear = None
    gc = cell._gpu_clear()
    cell.in_collision(QA[0], 0.0, EA[0])
    m = gc._mirror(0.0)
    assert m is not None and m.ne == 1
    FA, FB = m.full_q(QA, EA), m.full_q(QB, EB)
    rate, _ = SW.motion_rates(m, FA, FB, 0.0)
    ts = np.linspace(0.0, 1.0, 120)
    rng = np.random.default_rng(0)
    ii, jj = np.triu_indices(len(ts), 1)
    pick = rng.choice(len(ii), 500, replace=False)
    ii, jj = ii[pick], jj[pick]
    dt = ts[jj] - ts[ii]
    worst, any_world_moves = 0.0, False
    eb, ew = SW.link_extents(m)
    names = sorted(set(m.body_link) | set(m.world_links))

    def moved(Tl, P):                                          # largest point move between the sampled time pairs
        X = np.einsum("tij,pj->tpi", Tl[:, :3, :3], P) + Tl[:, None, :3, 3]
        return np.linalg.norm(X[ii] - X[jj], axis=2).max(axis=1)
    for s in range(len(QA)):
        DQs, QMs = FB[s:s + 1] - FA[s:s + 1], np.maximum(np.abs(FA[s:s + 1]), np.abs(FB[s:s + 1]))
        T = m.frames(FA[s][None] + ts[:, None] * (FB[s] - FA[s])[None], names)
        Bw = [SW.link_rate(m, wl, ew[w], DQs, QMs)[0][0] for w, wl in enumerate(m.world_links)]
        for b in range(m.nb):                          # points of the body: its hull vertices, or a cylinder's two rims
            S = m.problem.bodies[b]
            P = S.verts if len(S.verts) else _rims(S)
            P = P[rng.choice(len(P), min(len(P), 40), replace=False)]
            Pl = (np.c_[P, np.ones(len(P))] @ m.body_L[b].T)[:, :3]                  # link frame
            Bb = SW.link_rate(m, m.body_link[b], eb[b], DQs, QMs)[0][0]
            for w2 in range(len(m.world_links)):
                assert np.isclose(rate[s, w2, b], Bb + Bw[w2])
            d = moved(T[m.body_link[b]], Pl)
            worst = max(worst, float(np.max(d / np.maximum(dt * Bb, 1e-12))))
            assert (d <= dt * Bb + 1e-9).all(), "body {} segment {}: moved {} with bound {}".format(b, s, d.max(), Bb)
        for w, wl in enumerate(m.world_links):                       # world link points: its piece box corners
            C = np.array([[x, y, z] for p in m.problem.world[w][:3] for x in (p.lo[0], p.hi[0])
                          for y in (p.lo[1], p.hi[1]) for z in (p.lo[2], p.hi[2])])
            d = moved(T[wl], C)
            assert (d <= dt * Bw[w] + 1e-9).all()
            any_world_moves |= bool(d.max() > 1e-3)
    assert any_world_moves                                           # the E1 table does move the part in this test
    assert worst > 0.01                                              # not vacuous: the bound is not far above the motion
    # the extent itself: no point of a body lies farther from its link origin than e_body, and a cylinder's extent is
    # its bounding sphere about its centre (|centre| + hypot(radius, half length), the link_extents doc)
    ncyl = 0
    for b in range(m.nb):
        S, L = m.problem.bodies[b], m.body_L[b]
        P = S.verts if len(S.verts) else _rims(S)
        far = np.linalg.norm((np.c_[P, np.ones(len(P))] @ L.T)[:, :3], axis=1).max()
        assert far <= eb[b] + 1e-12, "body {}: a point {} m from the link origin, extent {}".format(b, far, eb[b])
        if not len(S.verts):
            ncyl += 1
            assert eb[b] >= np.linalg.norm(L[:3, 3]) + math.hypot(S.radius, S.half_length) - 1e-12
    assert ncyl >= 1                                                 # the cylinder branch is exercised


def _rims(S, k=64):
    """Points on both rims of a cylinder shape (axis z, radius, half length): its farthest points from the centre."""
    a = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
    ring = np.c_[S.radius * np.cos(a), S.radius * np.sin(a)]
    return np.r_[np.c_[ring, np.full(k, S.half_length)], np.c_[ring, np.full(k, -S.half_length)]]


# ------------------------------------------------------------------------------- certified clear is clear (dense)
def _dense_hit(cell, qa, qb, ea, eb, k=40):
    for t in np.linspace(0.0, 1.0, k + 1):
        if cell.in_collision(qa + (qb - qa) * t, 0.0, ea + (eb - ea) * t):
            return True
    return False


@needs_core
def test_gpu_certified_clear_segments_are_clear_under_dense_bullet_sampling_and_the_cast(bs, e1cell, monkeypatch):
    _need_gpu()
    pytest.importorskip("tesseract_robotics")
    be = e1cell[0]
    cell = be.cell
    QA, QB, EA, EB = _segments(bs, e1cell, n=240)
    monkeypatch.delenv(SW.ENV_SWITCH, raising=False)
    ref = np.array([cell.in_collision_swept(QA[i], QB[i], 0.0, EA[i], EB[i]) for i in range(len(QA))])
    assert 0.05 < ref.mean() < 0.8
    _on(monkeypatch)
    cell.gpu_clear = None
    cell.gpu_swept = None
    SW.COUNTS.clear()
    gs = cell._gpu_swept()
    cell.in_collision(QA[0], 0.0, EA[0])
    cert = gs.certify_many(QA, QB, 0.0, EA, EB)
    assert cert is not None and 0.2 < cert.mean() < 1.0                    # some certified, some left to Bullet
    assert not (cert & ref).any()                                          # 0 false clears against Bullet's cast
    for i in np.flatnonzero(cert)[:60]:
        assert not _dense_hit(cell, QA[i], QB[i], EA[i], EB[i])           # and clear under dense discrete sampling
    got = cell.in_collision_swept_many(QA, QB, 0.0, EA, EB)
    assert np.array_equal(got, ref)                                        # the whole batch: Bullet's verdicts
    c = SW.COUNTS
    assert c["certified"] == int(cert.sum()) and c["certified"] + c["to_bullet"] == len(QA)
    # world-clear segments on which the arm folds onto itself (elbow near +-pi): the GPU sees only the world and
    # certifies them, so the self cast (robot._swept_self_contact) is what must report the contact
    rng = np.random.default_rng(0)
    FA = QA[:24].copy()
    FA[:, 1] = rng.uniform(-2.5, -0.6, 24)
    FA[:, 2] = rng.choice([-1.0, 1.0], 24) * rng.uniform(2.6, 3.1, 24)
    FA[:, 3] = rng.uniform(-math.pi, math.pi, 24)
    fold = np.array([cell.in_collision(FA[i], 0.0, EA[i]) for i in range(24)])
    assert fold.sum() >= 4
    FA, FE = FA[fold], EA[:24][fold]
    FB = FA + 0.01
    fcert = gs.certify_many(FA, FB, 0.0, FE, FE)
    assert fcert.sum() >= 2                                                # world-clear: the GPU certifies them
    SW.COUNTS.clear()
    fgot = cell.in_collision_swept_many(FA, FB, 0.0, FE, FE)
    assert fgot.all()                                                      # every folded segment is a hit
    assert SW.COUNTS["self_contact"] == SW.COUNTS["certified"] == int(fcert.sum())


@needs_core
def test_gpu_corrupted_bound_is_caught_by_dense_sampling_and_by_the_spot_check(bs, e1cell, monkeypatch):
    _need_gpu()
    be = e1cell[0]
    cell = be.cell
    QA, QB, EA, EB = _segments(bs, e1cell, n=240, seed=9)
    _on(monkeypatch)
    cell.gpu_clear = None
    cell.gpu_swept = None
    gs = cell._gpu_swept()
    cell.in_collision(QA[0], 0.0, EA[0])
    honest = gs.certify_many(QA, QB, 0.0, EA, EB)
    gs.rate_scale, gs.dev_factor = 0.0, 0.0                               # a bound that says nothing moves
    bad = gs.certify_many(QA, QB, 0.0, EA, EB)
    assert bad.sum() > honest.sum()
    extra = np.flatnonzero(bad & ~honest)
    hit = np.array([_dense_hit(cell, QA[i], QB[i], EA[i], EB[i], k=80) for i in extra])
    assert hit.sum() >= 1                                                  # dense Bullet sampling sees the false clears
    ok_hit = [i for i in np.flatnonzero(honest) if _dense_hit(cell, QA[i], QB[i], EA[i], EB[i], k=20)]
    assert not ok_hit                                                      # the honest bound has none
    # the spot check (every cleared segment also cast in full) switches the filter off on the first disagreement
    gs.spot_share = 1.0
    SW.ISSUES.clear()
    out = cell.in_collision_swept_many(QA[extra], QB[extra], 0.0, EA[extra], EB[extra])
    assert gs.off and SW.ISSUES and SW.ISSUES[0]["code"] == "GPU_CLEAR_DISAGREE"
    assert out.sum() >= 1


@needs_core
def test_gpu_switch_off_gives_bullet_and_small_batches_go_to_bullet(bs, e1cell, monkeypatch):
    be = e1cell[0]
    cell = be.cell
    QA, QB, EA, EB = _segments(bs, e1cell, n=40, seed=2)
    for k in (SW.ENV_SWITCH,):
        monkeypatch.delenv(k, raising=False)
    cell.gpu_swept = None
    SW.COUNTS.clear()
    ref = np.array([cell.in_collision_swept(QA[i], QB[i], 0.0, EA[i], EB[i]) for i in range(len(QA))])
    got = cell.in_collision_swept_many(QA, QB, 0.0, EA, EB)
    assert np.array_equal(got, ref) and not SW.COUNTS.get("certified")
    monkeypatch.delenv(GC.ENV_SWITCH, raising=False)
    assert not hasattr(be, "in_collision_swept_many")             # the backend's batch hook exists only with the switch


@needs_core
def test_gpu_small_batches_go_to_bullet_and_the_backend_hook_exists_with_the_switch(bs, e1cell, monkeypatch):
    """The GPU half of the switch test, on its own so that a missing GPU is a skip, not a silent pass."""
    _need_gpu()
    be = e1cell[0]
    cell = be.cell
    QA, QB, EA, EB = _segments(bs, e1cell, n=40, seed=2)
    monkeypatch.delenv(SW.ENV_SWITCH, raising=False)
    ref = np.array([cell.in_collision_swept(QA[i], QB[i], 0.0, EA[i], EB[i]) for i in range(len(QA))])
    _on(monkeypatch)
    monkeypatch.setenv("LITHOCAM_GPU_SWEPT_MIN_BATCH", "1000")
    cell.gpu_clear = None
    cell.gpu_swept = None
    SW.COUNTS.clear()
    assert np.array_equal(cell.in_collision_swept_many(QA, QB, 0.0, EA, EB), ref)
    assert SW.COUNTS["small_batches"] == 1 and not SW.COUNTS.get("certified")
    monkeypatch.setenv("LITHOCAM_GPU_SWEPT_MIN_BATCH", "1")
    cell.gpu_clear = None
    cell.gpu_swept = None
    assert hasattr(be, "in_collision_swept_many")
    assert np.array_equal(be.in_collision_swept_many(QA, QB, EA[:, 0], EB[:, 0]), ref)
    assert SW.COUNTS["certified"] > 0


@needs_core
def test_gpu_non_finite_rows_are_refused_never_certified(bs, e1cell, monkeypatch):
    """Positioner fix 4: a row with a NaN or inf joint or E1 value is refused (True) by the batched calls before the GPU
    certifies anything; on the serial path each row reaches the guarded single call, here the GPU would answer first."""
    _need_gpu()
    be = e1cell[0]
    cell = be.cell
    QA, QB, EA, EB = _segments(bs, e1cell, n=96, seed=5)
    _on(monkeypatch)
    cell.gpu_clear = None
    cell.gpu_swept = None
    gs = cell._gpu_swept()
    cell.in_collision(QA[0], 0.0, EA[0])
    cert = gs.certify_many(QA, QB, 0.0, EA, EB)
    rows = np.flatnonzero(cert)[:4]                     # rows the GPU clears while finite
    assert len(rows) == 4
    QA2, QB2, EB2 = QA.copy(), QB.copy(), EB.copy()
    EB2[rows[0]] = float("nan")
    QB2[rows[1], 2] = float("nan")
    EB2[rows[2]] = float("inf")
    QA2[rows[3], 0] = float("nan")
    got = cell.in_collision_swept_many(QA2, QB2, 0.0, EA, EB2)
    rest = np.setdiff1d(np.arange(len(QA)), rows)
    assert got[rows].all() and np.array_equal(got[rest], cell.in_collision_swept_many(QA[rest], QB[rest], 0.0, EA[rest],
                                                                                      EB[rest]))    # the GPU's own certify leaves non-finite rows to Bullet today (measured 2026-12-05); a certify that cleared every
    # row must still not clear them: the batch guard answers before any certificate is read
    monkeypatch.setattr(gs, "certify_many", lambda A, B_, m, ea=None, eb=None, force=False: np.ones(len(A), bool))
    assert cell.in_collision_swept_many(QA2, QB2, 0.0, EA, EB2)[rows].all()
    Q, E = QA.copy(), EA.copy()
    E[rows[0]] = float("nan")
    Q[rows[1], 3] = float("inf")
    got = cell.in_collision_many(Q, 0.0, E, certify=False)
    assert got[rows[:2]].all() and np.array_equal(got[rest], cell.in_collision_many(QA[rest], 0.0, EA[rest], certify=False))


@needs_core
def test_gpu_batches_never_use_stored_axis_values_that_are_not_finite(bs, e1cell, monkeypatch):
    """Positioner fix 5 (audit fix 4, item 2): with ext=None the batched calls use the cell's stored E1; a NaN or inf there
    is refused for every row before the GPU answers (a certify that clears every row included)."""
    _need_gpu()
    cell = e1cell[0].cell
    QA, QB, EA, EB = _segments(bs, e1cell, n=32, seed=7)
    _on(monkeypatch)
    cell.gpu_clear = None
    cell.gpu_swept = None
    gs = cell._gpu_swept()
    cell.in_collision(QA[0], 0.0, EA[0])
    monkeypatch.setattr(gs, "certify_many", lambda A, B_, m, ea=None, eb=None, force=False: np.ones(len(A), bool))
    for bad in (float("nan"), float("inf")):
        cell.ext_values = np.array([bad])
        assert cell.in_collision_swept_many(QA, QB, 0.0).all(), bad
        assert cell.in_collision_many(QA, 0.0, certify=False).all(), bad
    # positioner fix 6 (fix 5 audit, item 3 note): a store of the wrong length or shape on this one-axis cell, on GPU too
    for bad in (np.zeros(0), np.zeros(2), np.zeros((1, 2)), np.array(["0.0"]), np.array([True])):
        cell.ext_values = bad
        assert cell.in_collision_swept_many(QA, QB, 0.0).all(), bad
        assert cell.in_collision_many(QA, 0.0, certify=False).all(), bad
        assert cell.in_collision_many(QA, 0.0, certify=True).all(), bad
    cell.in_collision(QA[0], 0.0, EA[0])                              # a finite value stored again
