# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Bullet-free steps 1 and 2 of the GPU path: robot-robot pairs cleared on the GPU (LITHOCAM_GPU_SELF=1) and GPU
contact verdicts from the GJK upper bound and the EPA depth lower bound (LITHOCAM_GPU_CONTACT=1).

The tests state the rules: the EPA depth bracket holds (float64 twin against the float32 kernel, and exactly on aligned
boxes), the self pairs are the cell's checked pairs (allowed-collision matrix, pair margins), the verdicts of
Cell.in_collision_many equal Bullet's alone on station fixtures, and a corrupted kernel is caught by the spot check
that now covers GPU contact verdicts too. Tests named test_gpu_* need a CUDA device and Warp and skip without them."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from needs_core import needs_core  # noqa: E402

from lithocam.gpu import available, convexdist as CD  # noqa: E402
from lithocam.gpu import clear as GC  # noqa: E402

from test_gpu_clear import _bullet_only, _need_gpu, _poses, _rot, _shape, _slot, _with_gpu, bs, fx  # noqa: E402,F401


def _env_on(monkeypatch, spot=0.05, self_=True, contact=True):
    monkeypatch.setenv(GC.ENV_SWITCH, "1")
    monkeypatch.delenv("LITHOCAM_FORCE_CPU", raising=False)
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_MIN_BATCH", "1")
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_SPOT", str(spot))
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_RESERVE_MB", "0")
    for name, on in ((GC.ENV_SELF, self_), (GC.ENV_CONTACT, contact)):
        if on:
            monkeypatch.setenv(name, "1")
        else:
            monkeypatch.delenv(name, raising=False)


def _cube(h):
    return CD.mesh_shape(np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)], float))[0]


# ------------------------------------------------------------------------------------------------ switches, twin
def test_self_and_contact_switches_need_the_clear_switch(monkeypatch):
    for k in (GC.ENV_SWITCH, GC.ENV_SELF, GC.ENV_CONTACT, "LITHOCAM_FORCE_CPU"):
        monkeypatch.delenv(k, raising=False)
    assert not GC.self_enabled() and not GC.contact_enabled()
    monkeypatch.setenv(GC.ENV_SELF, "1")
    monkeypatch.setenv(GC.ENV_CONTACT, "1")
    assert not GC.self_enabled() and not GC.contact_enabled()          # no LITHOCAM_GPU_CLEAR: both stay off
    monkeypatch.setenv(GC.ENV_SWITCH, "1")
    assert GC.self_enabled() and GC.contact_enabled()
    monkeypatch.setenv("LITHOCAM_FORCE_CPU", "1")
    assert not GC.self_enabled() and not GC.contact_enabled()


def test_cpu_epa_twin_is_exact_on_aligned_boxes():
    rng = np.random.default_rng(7)
    I, z = np.eye(3), np.zeros(3)
    for _ in range(40):
        ha, hb = rng.uniform(0.05, 0.2), rng.uniform(0.02, 0.1)
        t = rng.uniform(-0.8, 0.8, 3) * (ha + hb)
        exact = float(np.min(ha + hb - np.abs(t)))
        lb, ub, it, code = CD.depth_cpu(_cube(ha), I, z, _cube(hb), I, t)
        if exact > 1e-4:
            assert code in (1, 0)
        if code == 1:
            assert lb <= exact + 1e-12 and ub >= exact - 1e-12          # the bracket holds
            assert ub - lb <= 3 * CD.EPA_SLACK_M                         # and is tight
    lb, ub, _, code = CD.depth_cpu(_cube(0.1), I, z, _cube(0.05), I, np.array([0.3, 0.0, 0.0]))
    assert code == -1 and lb <= 0.15 <= ub + 1e-9                       # separated: a distance bracket


def test_cpu_epa_claims_only_over_its_target():
    I, z = np.eye(3), np.zeros(3)
    A, B, t = _cube(0.1), _cube(0.05), np.array([0.12, 0.01, 0.0])      # depth 0.03
    lb, ub, it, code = CD.depth_cpu(A, I, z, B, I, t, target=0.02)
    assert code == 2 and lb > 0.02
    lb, ub, it, code = CD.depth_cpu(A, I, z, B, I, t, target=0.04)
    assert code == 1 and lb <= 0.03 <= ub + 1e-12


def test_gpu_epa_float32_bracket_holds_against_the_float64_twin_on_random_overlapping_pairs():
    _need_gpu()
    rng = np.random.default_rng(11)
    N = 500
    A = [_shape(rng) for _ in range(N)]
    B = [_shape(rng) for _ in range(N)]
    RA = np.array([_rot(rng) for _ in range(N)])
    RB = np.array([_rot(rng) for _ in range(N)])
    tA, tB = rng.normal(size=(N, 3)) * 0.04, rng.normal(size=(N, 3)) * 0.04
    g = CD.pair_depth_gpu(A, RA, tA, B, RB, tB)
    c = np.array([CD.depth_cpu(A[i], RA[i], tA[i], B[i], RB[i], tB[i]) for i in range(N)])
    assert (c[:, 3] == 1).sum() > 300                                    # many overlapping pairs
    both = (g[:, 3] == 1) & (c[:, 3] == 1)
    assert both.sum() > 0.9 * (c[:, 3] == 1).sum()                       # the kernel builds a bracket on over 90 %
    assert (g[both, 0] - c[both, 1]).max() <= 1e-6                      # LB32 <= depth64 (UB64) up to rounding
    assert (c[both, 0] - g[both, 1]).max() <= 1e-6                      # UB32 >= depth64 (LB64) up to rounding
    assert (g[both, 1] - g[both, 0]).max() <= 4 * CD.EPA_SLACK_M        # tight
    assert np.abs(g[both, 0] - c[both, 0]).max() <= 2e-6                # the float32 bracket is the twin's
    # pairs the kernel could not bracket are the ones it reports as 0 (never a made-up bracket)
    assert not np.any((g[:, 3] == 0) & (g[:, 0] > 0))
    # separated pairs agree on the class
    assert np.array_equal(g[:, 3] == -1, c[:, 3] == -1)


def test_gpu_epa_depth_is_exact_on_aligned_boxes():
    _need_gpu()
    rng = np.random.default_rng(8)
    N = 60
    ha, hb = rng.uniform(0.05, 0.2, N), rng.uniform(0.02, 0.1, N)
    t = rng.uniform(-0.8, 0.8, (N, 3)) * (ha + hb)[:, None]
    exact = np.min((ha + hb)[:, None] - np.abs(t), axis=1)
    I = np.broadcast_to(np.eye(3), (N, 3, 3))
    g = CD.pair_depth_gpu([_cube(h) for h in ha], I, np.zeros((N, 3)), [_cube(h) for h in hb], I, t)
    ok = g[:, 3] == 1
    assert ok.sum() > 0.8 * N
    assert np.all(g[ok, 0] <= exact[ok] + 1e-6) and np.all(g[ok, 1] >= exact[ok] - 1e-6)


def _pen_problem(rng, nw=2, nb=4, pieces=6):
    bodies = [_shape(rng, 0.05) for _ in range(nb)]
    world = []
    for _ in range(nw):
        ps = []
        for _ in range(pieces):
            V = rng.normal(size=(rng.integers(4, 12), 3)) * 0.04 + rng.uniform(-0.1, 0.1, 3)
            ps.append(CD.vertex_piece(V))
        world.append(ps)
    clr = rng.uniform(0.0, 0.02, (nw, nb))
    clr[rng.random((nw, nb)) < 0.4] = 0.0                                # the tip-against-table kind: zero clearance
    thr = clr + CD.PREFILTER_MARGIN_MM / 1000.0
    thr[0, 0] = -1.0
    clr[0, 0] = -1.0
    return CD.ClearProblem(bodies, world, thr, clr)


def test_gpu_contact_claims_are_certain_in_the_float64_twin():
    """A GPU contact is a contact of the twin with 20 um to spare (UB - clearance < -m - 20 um), a GPU clear is a clear
    of the twin, and neither claim is made for a sample the other calls the opposite."""
    _need_gpu()
    rng = np.random.default_rng(5)
    P = _pen_problem(rng)
    n = 150
    R = np.array([[[_rot(rng) for _ in range(P.nb)] for _ in range(P.nw)] for _ in range(n)])
    t = rng.uniform(-0.3, 0.3, (n, P.nw, P.nb, 3))
    nc, ct = P.verdicts(R, t)
    assert ct.sum() > 15 and (~nc).sum() > 5                             # both claims occur
    assert not np.any(ct & ~nc)
    P2 = CD.ClearProblem(P.bodies, P.world, np.where(P.thr >= 0, P.thr, P.thr), np.where(P.clr >= 0, P.clr - 2e-5, P.clr))
    _, ct64 = P2.verdicts_cpu(R, t)
    assert not np.any(ct & ~ct64)                                        # no GPU contact the twin does not have
    nc64, _ = P.verdicts_cpu(R, t, contact=False)
    assert not np.any(~nc & nc64)                                        # no GPU clear the twin cannot make
    assert P.stats["overlaps"] > 0                                       # EPA ran


# ---------------------------------------------------------------------------------------------- station fixtures
def _wide_poses(cell, n, seed):
    """Joint configurations spread over the limits: many robot-robot contacts."""
    rng = np.random.default_rng(seed)
    lim = np.asarray(cell.limits, float)
    return lim[:, 0] + rng.random((n, len(lim))) * (lim[:, 1] - lim[:, 0])


@needs_core
def test_gpu_self_clears_equal_bullet_and_save_the_self_check(bs, fx, monkeypatch):
    """Step 1: with LITHOCAM_GPU_SELF the verdicts equal Bullet alone on posed and on wide joint configurations (robot
    against itself occurs), no cleared sample goes through Bullet's self manager, and no false clear exists."""
    _need_gpu()
    be, work, sp, inv, P = fx
    cell = be.cell
    Q = np.vstack([_poses(be, work, sp, inv, P, bs, n=100, sigmas=(0.0, 0.1, 0.3)), _wide_poses(cell, 300, 2)])
    ref = _bullet_only(cell, Q)
    assert 0.05 < ref.mean() < 0.95
    _env_on(monkeypatch, spot=0.05, self_=True, contact=False)
    cell.gpu_clear = None
    GC.COUNTS.clear()
    got = _with_gpu(cell, Q)
    assert np.array_equal(got, ref)                                      # 0 false clears, 0 false contacts
    c = GC.COUNTS
    assert c["self_gpu"] > 0 and c["self_checks"] < c["cleared"]          # the GPU cleared self pairs itself
    assert c["cleared"] + c["to_bullet"] == len(Q) and not c["disagree"] and c["gpu_contacts"] == 0
    assert not cell.gpu_clear.off
    # the same with the self switch off: every cleared sample has a Bullet self check
    _env_on(monkeypatch, spot=0.05, self_=False, contact=False)
    cell.gpu_clear = None
    GC.COUNTS.clear()
    assert np.array_equal(_with_gpu(cell, Q), ref)
    assert GC.COUNTS["self_gpu"] == 0 and GC.COUNTS["self_checks"] == GC.COUNTS["cleared"]


@needs_core
def test_gpu_contact_verdicts_equal_bullet_on_the_fixture(bs, fx, monkeypatch):
    """Step 2: a GPU contact is a Bullet contact (no false contact), everything else equals Bullet's verdict (no false
    clear), with and without body clearances, on posed and wide configurations."""
    _need_gpu()
    be, work, sp, inv, P = fx
    cell = be.cell
    Q = np.vstack([_poses(be, work, sp, inv, P, bs, n=100, sigmas=(0.0, 0.1, 0.3, 0.6)), _wide_poses(cell, 200, 3)])
    try:
        for clr in ({}, {("spindle", "stock"): 25.0, ("arm", "stock"): 12.0}):
            cell.set_body_clearance(clr)
            ref = _bullet_only(cell, Q)
            _env_on(monkeypatch, spot=0.05)
            cell.gpu_clear = None
            GC.COUNTS.clear()
            got = _with_gpu(cell, Q)
            assert np.array_equal(got, ref), clr
            c = GC.COUNTS
            assert c["gpu_contacts"] > 0 and c["contact_spot_checked"] > 0 and not c["disagree"]
            assert c["gpu_contacts"] + c["cleared"] + c["to_bullet"] == len(Q)
            # the GPU decided most contacts: Bullet saw only the band, the stalls and the spot checks
            assert c["gpu_contacts"] > 0.5 * ref.sum()
            assert not cell.gpu_clear.off
    finally:
        cell.set_body_clearance({})


@needs_core
def test_gpu_contact_verdicts_never_a_false_contact_at_every_sample(bs, fx, monkeypatch):
    """The verdict codes themselves (no spot check, no Bullet in the loop): a code V_CONTACT sample is a Bullet contact,
    a V_CLEAR sample is not."""
    _need_gpu()
    be, work, sp, inv, P = fx
    cell = be.cell
    Q = np.vstack([_poses(be, work, sp, inv, P, bs, n=120, sigmas=(0.0, 0.05, 0.2, 0.5)), _wide_poses(cell, 200, 4)])
    ref = _bullet_only(cell, Q)
    _env_on(monkeypatch, spot=0.0)
    cell.gpu_clear = None
    cell.in_collision(Q[0])
    gc = cell._gpu_clear()
    v = gc.verdicts(Q, None, 0.0)
    assert v is not None
    assert not np.any((v == GC.V_CONTACT) & ~ref)                        # 0 false contacts
    assert not np.any((v == GC.V_CLEAR) & ref)                           # 0 false clears
    assert (v == GC.V_CONTACT).sum() > 0.5 * ref.sum() and (v == GC.V_CLEAR).sum() > 0


@needs_core
def test_gpu_corrupted_contact_kernel_is_caught_by_the_spot_check(bs, fx, monkeypatch):
    """A kernel that reports a contact on every sample: the spot check (share 1) finds a sample Bullet calls free, every
    GPU verdict goes off for the run, the typed record is written, and the verdicts equal Bullet's."""
    _need_gpu()
    be, work, sp, inv, P = fx
    cell = be.cell
    Q = _poses(be, work, sp, inv, P, bs, n=100)
    ref = _bullet_only(cell, Q)
    assert (~ref).sum() > 20
    _env_on(monkeypatch, spot=1.0)
    cell.gpu_clear = None
    GC.COUNTS.clear()
    GC.ISSUES.clear()
    cell.part_field.cache.clear()
    gc = cell._gpu_clear()
    gc.contact_corrupt = lambda ct: np.ones_like(ct)
    got = cell.in_collision_many(Q, certify=False)
    assert np.array_equal(got, ref)                                      # Bullet decided the disagreeing sample
    assert gc.off and GC.COUNTS["disagree"] == 1 and GC.COUNTS["disagree_contact"] == 1
    rec = GC.ISSUES[0]
    assert rec["code"] == "GPU_CLEAR_DISAGREE" and rec["severity"] == "error"
    assert "reported a contact that Bullet does not find" in rec["message"]
    contacts = GC.COUNTS["gpu_contacts"]
    assert np.array_equal(_with_gpu(cell, Q), ref)                        # all GPU verdicts are off for the run
    assert GC.COUNTS["gpu_contacts"] == contacts and cell._gpu_clear() is None


@needs_core
def test_gpu_corrupted_self_clear_is_caught_by_the_spot_check(bs, fx, monkeypatch):
    """A kernel that clears every world pair and every self pair: the spot check finds the contact, GPU verdicts off."""
    _need_gpu()
    be, work, sp, inv, P = fx
    cell = be.cell
    Q = _poses(be, work, sp, inv, P, bs, n=100)
    ref = _bullet_only(cell, Q)
    _env_on(monkeypatch, spot=1.0, contact=False)
    cell.gpu_clear = None
    GC.COUNTS.clear()
    cell.part_field.cache.clear()
    gc = cell._gpu_clear()
    gc.spot_corrupt = lambda cleared: np.ones_like(cleared)
    got = cell.in_collision_many(Q, certify=False)
    assert np.array_equal(got, ref) and gc.off and GC.COUNTS["disagree"] == 1


@needs_core
def test_gpu_inconsistent_kernel_verdicts_switch_the_gpu_off(bs, fx, monkeypatch):
    """A pair both proven clear and proven in contact cannot be: the batch goes to Bullet and the GPU is off."""
    _need_gpu()
    be, work, sp, inv, P = fx
    cell = be.cell
    Q = _poses(be, work, sp, inv, P, bs, n=40)
    ref = _bullet_only(cell, Q)
    _env_on(monkeypatch)
    cell.gpu_clear = None
    gc = cell._gpu_clear()
    cell.in_collision(Q[0])
    m = gc._mirror(0.0)
    real = m.problem.verdicts
    GC.ISSUES.clear()
    m.problem.verdicts = lambda R, t, chunk=CD.CHUNK, contact=True: (np.zeros(len(R), bool), np.ones(len(R), bool))
    cell.part_field.cache.clear()
    try:
        got = cell.in_collision_many(Q, certify=False)
    finally:
        m.problem.verdicts = real
    assert np.array_equal(got, ref) and gc.off and "inconsistent" in gc.off_reason
    assert GC.ISSUES and GC.ISSUES[-1]["code"] == "GPU_VERDICT_INCONSISTENT"


@needs_core
def test_gpu_harness_function_returns_contacts_and_the_gate_catches_a_false_contact(bs, tmp_path, monkeypatch):
    """tools/bench_stages.py GPU_FUNCS["contact"] with LITHOCAM_GPU_SELF and LITHOCAM_GPU_CONTACT: code 1 where the GPU
    proves a contact; no false clear and no false contact on a replay; a kernel that calls every sample a contact fails
    the gate with false contacts."""
    _need_gpu()
    pytest.importorskip("tesseract_robotics")
    d = tmp_path / "cap"
    bs.run_fixture(d, n_ladders=2, n_contact=150, n_swept=8, tmp=tmp_path / "files")
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_RESERVE_MB", "0")
    monkeypatch.setenv(GC.ENV_SELF, "1")
    monkeypatch.setenv(GC.ENV_CONTACT, "1")
    rows = bs.replay(d, repeat=1)
    r = [x for x in rows if x["case"] == "contact"][0]
    assert r["valid"] and r["gpu_s"] is not None and r["gpu_s"] > 0
    assert r["false_clears"] == 0 and r["false_contacts"] == 0 and r["true_clears"] > 0 and r["true_contacts"] > 0
    assert r["true_clears"] + r["true_contacts"] + r["borderline"] == r["sampled"]
    assert bs.gate(rows)["ok"] and "False contacts: 0" in bs.stages_md(rows)
    real = CD.ClearProblem.verdicts
    monkeypatch.setattr(CD.ClearProblem, "verdicts", lambda self, R, t, chunk=CD.CHUNK, contact=True: (
        np.ones(len(R), bool), np.ones(len(R), bool)))
    bad = bs.replay(d, repeat=1)
    b = [x for x in bad if x["case"] == "contact"][0]
    assert b["false_contacts"] > 0 and not bs.gate(bad)["ok"] and "false contacts" in bs.gate(bad)["reasons"][0]
    monkeypatch.setattr(CD.ClearProblem, "verdicts", real)


@needs_core
def test_gpu_self_pairs_are_the_cells_checked_pairs(bs, fx, monkeypatch):
    """The mirrored robot-robot pairs are exactly Bullet's checked ones: not allowed by the ACM, one link active, the
    pair's margin from the cell's margin data. Allowing a pair removes it."""
    _need_gpu()
    be, work, sp, inv, P = fx
    cell = be.cell
    _env_on(monkeypatch)
    cell.gpu_clear = None
    gc = cell._gpu_clear()
    m = gc._mirror(0.0)
    assert m is not None and m.self_problem is not None and not m.self_why
    env = cell.env
    acm = env.getAllowedCollisionMatrix()
    active = {str(x) for x in env.getActiveLinkNames()}
    md = cell.margin_data(0.0)
    mirrored = {tuple(sorted(p)) for p in m.self_links}
    assert mirrored
    robot = [l for l in m.sbody_link]
    for a, b in m.self_links:
        assert not acm.isCollisionAllowed(a, b) and (a in active or b in active)
    # every pair the cell's ACM does not allow between two mirrored robot links is mirrored
    names = sorted(set(m.sbody_link) | set(m.robot_links))
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if a in m.sbody_link and b in m.sbody_link and (a in active or b in active):
                assert (tuple(sorted((a, b))) in mirrored) == (not acm.isCollisionAllowed(a, b)), (a, b)
    # per-pair margins are Bullet's
    pr = m.self_problem
    for k, (ia, ib) in enumerate(pr.pairs):
        a, b = m.sbody_link[ia], m.sbody_link[ib]
        assert pr.clr[k] == pytest.approx(float(md.getCollisionMargin(a, b)))
        assert pr.thr[k] == pytest.approx(pr.clr[k] + CD.PREFILTER_MARGIN_MM / 1000.0)
    # a pair allowed in the cell leaves the mirror
    a, b = m.self_links[0]
    cell.allow_collision(a, b, "test")
    gc2 = cell._gpu_clear()
    m2 = gc2._mirror(0.0)
    assert m2 is not m and tuple(sorted((a, b))) not in {tuple(sorted(p)) for p in m2.self_links}
    assert len(m2.self_links) == len(m.self_links) - 1
    _ = robot
