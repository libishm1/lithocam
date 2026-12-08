# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The GPU service (lithocam.gpu.service, LITHOCAM_GPU_SERVICE=1): one process runs the GPU clear kernels for every
worker. The tests state the rules: the service's verdicts equal the in-process GPU path's (random problems with world
and self pairs, and the verdict codes of station fixtures), two client processes at once get their own answers and
share one device copy of a scene, concurrent requests merge into one launch, a service killed mid-run sends the
batch to Bullet with Bullet's answers and switches the filter off, and a service without a GPU path (or none at all)
is a fallback, never a clear. Tests named test_gpu_* need a CUDA device and Warp and skip without them."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from needs_core import needs_core  # noqa: E402

from lithocam.gpu import clear as GC  # noqa: E402
from lithocam.gpu import convexdist as CD  # noqa: E402
from lithocam.gpu import service as S  # noqa: E402

from test_gpu_clear import _bullet_only, _need_gpu, _poses, _random_problem, _rot, _shape, bs, fx  # noqa: E402,F401

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    S.stop()
    monkeypatch.delenv(S.ENV_ADDR, raising=False)
    monkeypatch.delenv(S.ENV_KEY, raising=False)
    yield
    S.stop()
    GC.release_slot()


def _env_on(monkeypatch, service=True, self_=False, contact=False, spot=0.05):
    monkeypatch.setenv(GC.ENV_SWITCH, "1")
    monkeypatch.delenv("LITHOCAM_FORCE_CPU", raising=False)
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_MIN_BATCH", "1")
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_SPOT", str(spot))
    monkeypatch.setenv("LITHOCAM_GPU_CLEAR_RESERVE_MB", "0")
    for name, on in ((S.ENV_SWITCH, service), (GC.ENV_SELF, self_), (GC.ENV_CONTACT, contact)):
        if on:
            monkeypatch.setenv(name, "1")
        else:
            monkeypatch.delenv(name, raising=False)


class _M:
    def __init__(self, P, SP=None):
        self.problem, self.self_problem = P, SP


def _self_problem(rng, nb=3):
    bodies = [_shape(rng, 0.05) for _ in range(nb)]
    pairs = np.array([(i, j) for i in range(nb) for j in range(i + 1, nb)])
    clr = rng.uniform(0.0, 0.02, len(pairs))
    return CD.SelfProblem(bodies, pairs, clr + CD.PREFILTER_MARGIN_MM / 1000.0, clr)


def _batch(rng, P, SP, n):
    R = np.array([[[_rot(rng) for _ in range(P.nb)] for _ in range(P.nw)] for _ in range(n)])
    t = rng.uniform(-0.5, 0.5, (n, P.nw, P.nb, 3))
    Rs = np.array([[_rot(rng) for _ in range(SP.npair)] for _ in range(n)])
    ts = rng.uniform(-0.35, 0.35, (n, SP.npair, 3))
    return R, t, Rs, ts


# ------------------------------------------------------------------------------------------------ switches, no GPU
def test_service_switch_is_off_by_default_and_needs_the_clear_switch(monkeypatch):
    for k in (S.ENV_SWITCH, GC.ENV_SWITCH, "LITHOCAM_FORCE_CPU"):
        monkeypatch.delenv(k, raising=False)
    assert not S.enabled()
    monkeypatch.setenv(S.ENV_SWITCH, "1")
    assert not S.enabled()                                   # no LITHOCAM_GPU_CLEAR: off
    monkeypatch.setenv(GC.ENV_SWITCH, "1")
    assert S.enabled()
    monkeypatch.setenv("LITHOCAM_FORCE_CPU", "1")
    assert not S.enabled() and not GC.GpuClear.service()


def test_service_without_a_gpu_path_is_a_fallback_never_a_clear(monkeypatch):
    """The service process has no GPU path (LITHOCAM_FORCE_CPU in its environment only: what a machine without CUDA
    gives): the client fails, and a pool worker that inherited no address fails the same way."""
    _env_on(monkeypatch)
    S.ensure_started(extra_env={"LITHOCAM_FORCE_CPU": "1"})
    assert S.service_pid() is not None
    with pytest.raises(S.ServiceError, match="no GPU path"):
        S.client()
    with pytest.raises(S.ServiceError):                    # not tried again in this run
        S.client()
    S.stop()
    monkeypatch.setenv(S.ENV_ADDR, "")                       # a worker whose parent could not start the service
    S.reset_client()
    with pytest.raises(S.ServiceError):
        S.client()
    assert S.service_pid() is None                           # a worker never starts a service of its own


@needs_core
def test_service_without_a_gpu_path_gives_bullet_verdicts_on_the_hull_part_fixture(bs, fx, monkeypatch):
    be, work, sp, inv, P = fx
    cell = be.cell
    Q = _poses(be, work, sp, inv, P, bs, n=60)
    ref = _bullet_only(cell, Q)
    _env_on(monkeypatch, self_=True, contact=True)
    S.ensure_started(extra_env={"LITHOCAM_FORCE_CPU": "1"})
    cell.gpu_clear = None
    GC.COUNTS.clear()
    cell.part_field.cache.clear()
    got = cell.in_collision_many(Q, certify=False)
    assert np.array_equal(got, ref)
    assert cell.gpu_clear.off and "GPU service" in cell.gpu_clear.off_reason
    assert GC.COUNTS["svc_fallbacks"] == 1 and GC.COUNTS["cleared"] == 0 and GC.COUNTS["gpu_contacts"] == 0
    cell.part_field.cache.clear()
    assert np.array_equal(cell.in_collision_many(Q, certify=False), ref) and cell._gpu_clear() is None


# ------------------------------------------------------------------------------------------- service vs in-process
def test_gpu_service_verdicts_equal_the_in_process_kernels(monkeypatch):
    _need_gpu()
    _env_on(monkeypatch)
    rng = np.random.default_rng(11)
    P, SP = _random_problem(rng), _self_problem(rng)
    key, scene = S.scene_of(_M(P, SP))
    c = S.client()
    for contact in (False, True):
        R, t, Rs, ts = _batch(rng, P, SP, 700)                # more than one 512-sample chunk
        nc, ct, snc, sct = c.verdicts(key, scene, R, t, Rs, ts, contact)
        rnc, rct = P.verdicts(R, t, contact=contact)
        rsnc, rsct = SP.verdicts(Rs, ts, contact=contact)
        assert np.array_equal(nc, rnc) and np.array_equal(ct, rct)
        assert np.array_equal(snc, rsnc) and np.array_equal(sct, rsct)
        assert (~rnc).any() and rnc.any() and (~rsnc).any() and rsnc.any()   # both outcomes occur
        nc2, ct2, snc2, _ = c.verdicts(key, scene, R, t, None, None, contact)
        assert snc2 is None and np.array_equal(nc2, rnc) and np.array_equal(ct2, rct)
    st = c.stats()
    assert st["svc_scene_builds"] == 1 and st["svc_launches"] == 4
    assert GC.COUNTS["svc_scene_sends"] >= 1 and GC.COUNTS["svc_requests"] >= 4
    t2 = np.array(t)
    t2[3, 0, 0, 0] = np.nan                                   # a non-finite pose is never cleared, as in-process
    assert c.verdicts(key, scene, R, t2, None, None, True)[0][3]


def test_gpu_service_merges_concurrent_requests_into_one_launch(monkeypatch):
    _need_gpu()
    _env_on(monkeypatch)
    monkeypatch.setenv("LITHOCAM_GPU_SERVICE_COALESCE_MS", "400")
    rng = np.random.default_rng(12)
    P = _random_problem(rng)
    key, scene = S.scene_of(_M(P))
    S.ensure_started()
    k = bytes.fromhex(os.environ[S.ENV_KEY])
    a, b = S.Client(os.environ[S.ENV_ADDR], k), S.Client(os.environ[S.ENV_ADDR], k)
    a.verdicts(key, scene, *_batch(rng, P, _self_problem(rng), 20)[:2], None, None, True)    # the scene is held
    Ra, ta = _batch(rng, P, _self_problem(rng), 300)[:2]
    Rb, tb = _batch(rng, P, _self_problem(rng), 200)[:2]
    msg = {"op": "check", "key": key, "scene": None, "Rs": None, "ts": None, "contact": True}
    a.conn.send(dict(msg, R=Ra, t=ta))
    b.conn.send(dict(msg, R=Rb, t=tb))
    ra, rb = a.conn.recv(), b.conn.recv()
    assert ra["merged"] == 2 and rb["merged"] == 2
    for r, R, t in ((ra, Ra, ta), (rb, Rb, tb)):
        nc, ct = P.verdicts(R, t, contact=True)
        assert np.array_equal(r["nc"], nc) and np.array_equal(r["ct"], ct)
    st = a.stats()
    assert st["svc_merged"] == 2 and st["svc_launches"] == 2 and st["svc_served_rows"] == 520
    a.close()
    b.close()


def test_gpu_service_holding_one_scene_asks_for_a_dropped_scene_again(monkeypatch):
    """LITHOCAM_GPU_SERVICE_SCENES=1 and two scenes asked in turn: each ask after the other scene drops it gets "need"
    from the service; the client sends the scene again and the answers stay the in-process ones."""
    _need_gpu()
    _env_on(monkeypatch)
    monkeypatch.setenv("LITHOCAM_GPU_SERVICE_SCENES", "1")
    rng = np.random.default_rng(31)
    P1, P2 = _random_problem(rng), _random_problem(rng)
    (k1, s1), (k2, s2) = S.scene_of(_M(P1)), S.scene_of(_M(P2))
    assert k1 != k2
    c = S.client()
    GC.COUNTS.clear()
    for key, scene, P in ((k1, s1, P1), (k2, s2, P2), (k1, s1, P1), (k2, s2, P2)):
        R, t = _batch(rng, P, _self_problem(rng), 120)[:2]
        nc, ct, _, _ = c.verdicts(key, scene, R, t, None, None, True)
        rn, rc = P.verdicts(R, t, contact=True)
        assert np.array_equal(nc, rn) and np.array_equal(ct, rc)
    assert GC.COUNTS["svc_scene_sends"] == 4                 # every scene sent again after the other dropped it
    assert c.stats()["svc_scene_builds"] == 4


@needs_core
def test_gpu_service_refusing_a_scene_for_memory_gives_bullet_and_keeps_the_filter_on(bs, fx, monkeypatch):
    """A memory reserve the device cannot keep: the service refuses the scene (ServiceRefused), the batch is Bullet's
    and counted as refused, and the filter stays on (a refusal is not a failure)."""
    _need_gpu()
    be, work, sp, inv, P = fx
    cell = be.cell
    Q = _poses(be, work, sp, inv, P, bs, n=60)
    ref = _bullet_only(cell, Q)
    _env_on(monkeypatch)
    S.ensure_started(extra_env={"LITHOCAM_GPU_CLEAR_RESERVE_MB": "100000000"})
    cell.gpu_clear = None
    GC.COUNTS.clear()
    cell.part_field.cache.clear()
    assert np.array_equal(cell.in_collision_many(Q, certify=False), ref)
    assert GC.COUNTS["refused"] >= 1 and GC.COUNTS["cleared"] == 0 and not GC.COUNTS["svc_fallbacks"]
    assert not cell.gpu_clear.off


def test_pool_workers_inherit_the_service_address(monkeypatch):
    """worker.pool.Pool._spawn puts the service's address and key into each worker's environment
    (gpu.service.export_env) when the service is on; without the switch it does not."""
    from lithocam.worker import pool as WP
    seen = []

    class _Stop(Exception):
        pass

    def fake_popen(args, env=None, **kw):
        seen.append(dict(env))
        raise _Stop()
    monkeypatch.setattr(WP.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(S, "ensure_started", lambda *a, **k: "127.0.0.1:5999")
    monkeypatch.setenv(S.ENV_KEY, "ab" * 16)
    _env_on(monkeypatch)
    p = WP.Pool(size=2, threads=1)
    for _ in range(2):
        with pytest.raises(_Stop):
            p._spawn()
    assert len(seen) == 2 and all(e[S.ENV_ADDR] == "127.0.0.1:5999" and e[S.ENV_KEY] == "ab" * 16 for e in seen)
    monkeypatch.delenv(S.ENV_SWITCH)
    seen.clear()
    with pytest.raises(_Stop):
        p._spawn()
    assert S.ENV_ADDR not in seen[0]


_CLIENT_CODE = r"""
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from lithocam.gpu import service as S
from test_gpu_clear import _random_problem
from test_gpu_service import _M, _batch, _self_problem
P = _random_problem(np.random.default_rng(21))
SP = _self_problem(np.random.default_rng(22))
key, scene = S.scene_of(_M(P, SP))
rng = np.random.default_rng(int(sys.argv[2]))
c = S.client()
out = {}
for i in range(6):
    R, t, Rs, ts = _batch(rng, P, SP, 150 + 37 * i)
    nc, ct, snc, sct = c.verdicts(key, scene, R, t, Rs, ts, bool(i % 2))
    out.update({"R%d" % i: R, "t%d" % i: t, "Rs%d" % i: Rs, "ts%d" % i: ts, "nc%d" % i: nc, "ct%d" % i: ct,
                "snc%d" % i: snc, "sct%d" % i: sct})
np.savez(sys.argv[3], **out)
import lithocam.gpu as G
print("CUDA_TOUCHED", int(G._wp is not None or G._wp_error is not None))
"""


def test_gpu_service_serves_two_client_processes_at_once(monkeypatch, tmp_path):
    """Two worker-like processes (they inherit the address, as pool workers do) check at the same time: each gets the
    in-process answers of its own poses, and the scene both use is built on the device once."""
    _need_gpu()
    _env_on(monkeypatch)
    addr = S.ensure_started()
    assert addr
    env = dict(os.environ, PYTHONPATH=str(SRC) + os.pathsep + str(HERE), LITHOCAM_WORKERS="1")
    ps = [subprocess.Popen([sys.executable, "-c", _CLIENT_CODE, str(HERE), str(100 + i), str(tmp_path / "c{}.npz".format(i))],
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for i in range(2)]
    outs = [p.communicate(timeout=300) for p in ps]
    assert all(p.returncode == 0 for p in ps), [o[1][-2000:] for o in outs]
    assert all("CUDA_TOUCHED 0" in o[0] for o in outs)      # the clients never opened Warp or CUDA
    assert S.service_pid() is not None
    P = _random_problem(np.random.default_rng(21))
    SP = _self_problem(np.random.default_rng(22))
    for i in range(2):
        d = np.load(tmp_path / "c{}.npz".format(i))
        for j in range(6):
            contact = bool(j % 2)
            nc, ct = P.verdicts(d["R%d" % j], d["t%d" % j], contact=contact)
            snc, sct = SP.verdicts(d["Rs%d" % j], d["ts%d" % j], contact=contact)
            assert np.array_equal(d["nc%d" % j], nc) and np.array_equal(d["ct%d" % j], ct)
            assert np.array_equal(d["snc%d" % j], snc) and np.array_equal(d["sct%d" % j], sct)
    st = S.client().stats()
    assert st["svc_scene_builds"] == 1 and st["svc_served"] == 12      # one device copy for both workers


def test_gpu_service_killed_mid_run_raises_for_the_fallback(monkeypatch):
    _need_gpu()
    _env_on(monkeypatch)
    rng = np.random.default_rng(13)
    P = _random_problem(rng)
    key, scene = S.scene_of(_M(P))
    c = S.client()
    R, t = _batch(rng, P, _self_problem(rng), 100)[:2]
    c.verdicts(key, scene, R, t, None, None, False)
    S._SVC["proc"].kill()
    S._SVC["proc"].wait(30)
    with pytest.raises(S.ServiceError, match="gone"):
        c.verdicts(key, scene, R, t, None, None, False)
    with pytest.raises(S.ServiceError):
        S.client()                                           # dead for the rest of the run


# ----------------------------------------------------------------------------------------------- station fixtures
@needs_core
@pytest.mark.parametrize("self_,contact", [(False, False), (True, True)])
def test_gpu_service_verdict_codes_equal_the_in_process_path(bs, fx, monkeypatch, self_, contact):
    _need_gpu()
    be, work, sp, inv, P = fx
    cell = be.cell
    Q = _poses(be, work, sp, inv, P, bs, n=150)
    _env_on(monkeypatch, service=False, self_=self_, contact=contact)
    ref_codes = GC.GpuClear(cell).verdicts(Q, None, 0.0)
    _env_on(monkeypatch, service=True, self_=self_, contact=contact)
    gc = GC.GpuClear(cell)
    GC.COUNTS.clear()
    codes = gc.verdicts(Q, None, 0.0)
    assert ref_codes is not None and codes is not None and not gc.off
    assert np.array_equal(codes, ref_codes)
    assert (codes != GC.V_BULLET).any() and GC.COUNTS["svc_rows"] == len(Q) and not GC.COUNTS["no_slot"]
    # and the cell's answers are Bullet's alone
    ref = _bullet_only(cell, Q)
    cell.gpu_clear = None
    cell.part_field.cache.clear()
    assert np.array_equal(cell.in_collision_many(Q, certify=False), ref)
    assert not cell.gpu_clear.off and GC.COUNTS["cleared"] > 0 and not GC.COUNTS["disagree"]


@needs_core
def test_gpu_service_killed_mid_run_gives_bullet_verdicts(bs, fx, monkeypatch):
    _need_gpu()
    be, work, sp, inv, P = fx
    cell = be.cell
    Q = _poses(be, work, sp, inv, P, bs, n=100)
    ref = _bullet_only(cell, Q)
    _env_on(monkeypatch, self_=True, contact=True)
    cell.gpu_clear = None
    GC.COUNTS.clear()
    cell.part_field.cache.clear()
    assert np.array_equal(cell.in_collision_many(Q, certify=False), ref)
    assert GC.COUNTS["svc_requests"] >= 1 and GC.COUNTS["cleared"] > 0 and not cell.gpu_clear.off
    S._SVC["proc"].kill()                                    # the service dies mid-run
    S._SVC["proc"].wait(30)
    cleared = GC.COUNTS["cleared"]
    cell.part_field.cache.clear()
    assert np.array_equal(cell.in_collision_many(Q, certify=False), ref)
    assert cell.gpu_clear.off and "GPU service" in cell.gpu_clear.off_reason
    assert GC.COUNTS["svc_fallbacks"] == 1 and GC.COUNTS["svc_fallback_rows"] > 0
    assert GC.COUNTS["cleared"] == cleared                   # nothing cleared after the death
