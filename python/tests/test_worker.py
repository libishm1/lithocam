# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""SP3 worker processes (lithocam.worker): protocol round trip and version mismatch, crash restart with one retry,
cancel without orphans, the memory cap, and expand with workers equal to the serial expand (a small multi-band
turntable program, collisions off and on)."""
import io
import os
import time

import numpy as np
import pytest

from lithocam.worker import protocol as P
from lithocam.worker import sysmem
from lithocam.worker.pool import JobCancelled, Pool, WorkerCoreMissing, WorkerCrashed, WorkerError
from needs_core import needs_core  # noqa: E402


# ---------------------------------------------------------------------------------------------- protocol
def test_frame_round_trip_with_attachment():
    obj = {"moves": [("rapid", np.array([1.0, 2.0, 3.0])), ("feed", (0.1, 0.2, 0.3), None, {"z": 1})],
           "q": np.linspace(-1, 1, 6)}
    buf = io.BytesIO()
    P.write_frame(buf, {"type": "generate", "id": 7}, P.pack(obj))
    P.write_frame(buf, {"type": "status", "id": 8})
    buf.seek(0)
    h, blob = P.read_frame(buf)
    assert h["type"] == "generate" and h["id"] == 7 and h["blob"]["n"] == len(blob)
    back = P.unpack(blob)
    assert np.array_equal(back["q"], obj["q"]) and back["q"].tobytes() == obj["q"].tobytes()
    assert back["moves"][1] == obj["moves"][1] and back["moves"][0][1].tobytes() == obj["moves"][0][1].tobytes()
    h2, b2 = P.read_frame(buf)
    assert h2 == {"type": "status", "id": 8} and b2 is None
    with pytest.raises(EOFError):
        P.read_frame(buf)


def test_frame_errors():
    good = P.encode({"type": "x", "id": 1}, b"abcdef")
    bad = good.replace(b"abcdef", b"abcdeX")
    with pytest.raises(P.ProtocolError):
        P.read_frame(io.BytesIO(bad))                       # digest mismatch
    with pytest.raises(EOFError):
        P.read_frame(io.BytesIO(good[:-2]))                 # stream ends inside the attachment
    with pytest.raises(P.ProtocolError):
        P.read_frame(io.BytesIO(b"not json\n"))
    with pytest.raises(P.ProtocolError):
        P.check_hello({"type": "hello", "protocol": P.PROTOCOL + 1})
    P.check_hello({"type": "hello", "protocol": P.PROTOCOL})


# ---------------------------------------------------------------------------------------------- pool
@pytest.fixture
def pool():
    p = Pool(2, threads=1, reserve_mb=0)
    yield p
    pids = p.alive_pids()
    p.shutdown()
    t = time.time() + 10
    while time.time() < t and any(sysmem.alive(x) for x in pids):
        time.sleep(0.05)
    assert not [x for x in pids if sysmem.alive(x)], "worker processes left after shutdown"


@needs_core  # the job module (worker/tasks.py) loads the core
def test_pool_round_trip(pool):
    obj = {"a": np.arange(5.0), "b": [("feed", (1.0, 2.0, 3.5))]}
    h, blob = pool.submit("echo", {"text": "hi"}, P.pack(obj)).result(60)
    assert h["echo"] == "hi"
    back = P.unpack(blob)
    assert back["a"].tobytes() == obj["a"].tobytes() and back["b"] == obj["b"]
    hs = [f.result(60)[0]["echo"] for f in [pool.submit("echo", {"text": str(k)}) for k in range(6)]]
    assert hs == [str(k) for k in range(6)]                 # each future gets its own reply
    with pytest.raises(WorkerError):
        pool.submit("no_such_job").result(60)               # an issue, the worker stays up
    assert pool.submit("echo", {"text": "still"}).result(60)[0]["echo"] == "still"


def test_version_mismatch(monkeypatch):
    monkeypatch.setenv("LITHOCAM_WORKER_TEST_PROTOCOL", str(P.PROTOCOL + 1))
    p = Pool(1, threads=1, reserve_mb=0)
    try:
        with pytest.raises(WorkerError) as e:
            p.submit("echo", {"text": "x"}).result(60)
        assert "version mismatch" in str(e.value)
        assert p.incompatible and any(ev["event"] == "version_mismatch" for ev in p.events)
    finally:
        p.shutdown()


def _running(pool, fut, timeout=30):
    t = time.time() + timeout
    while time.time() < t:
        for w in pool.workers():
            if w.job is not None and w.job.future is fut and w.state == "ready":
                return w
        time.sleep(0.02)
    raise AssertionError("job did not start")


@needs_core  # the job module (worker/tasks.py) loads the core
def test_killed_worker_is_restarted_and_the_job_retried_once(pool):
    fut = pool.submit("debug_sleep", {"seconds": 1.5}, P.pack("payload"))
    w = _running(pool, fut)
    time.sleep(0.3)
    pool.kill_worker(w, "test")                             # killed mid-task
    h, blob = fut.result(60)                                # retried on another worker, finished there
    assert P.unpack(blob) == "payload" and pool.stats["retries"] == 1 and pool.stats["deaths"] >= 1
    assert not sysmem.alive(w.pid)
    # killed twice: an error, not a third try
    fut = pool.submit("debug_sleep", {"seconds": 5.0})
    _running(pool, fut)
    pool.kill_worker(_running(pool, fut), "test")
    time.sleep(0.3)
    pool.kill_worker(_running(pool, fut), "test")
    with pytest.raises(WorkerCrashed) as e:
        fut.result(60)
    assert getattr(e.value, "lithocam_error", False) and "crashed twice" in str(e.value)
    assert pool.submit("echo", {"text": "after"}).result(60)[0]["echo"] == "after"   # the pool carries on


@needs_core  # the job module (worker/tasks.py) loads the core
def test_crash_twice_from_inside(pool):
    with pytest.raises(WorkerCrashed):
        pool.submit("debug_sleep", {"crash": 3}).result(60)
    assert pool.stats["retries"] == 1


@needs_core  # the job module (worker/tasks.py) loads the core
def test_cancel_kills_running_jobs_and_drops_queued(pool):
    tag = ("t", 1)
    futs = [pool.submit("debug_sleep", {"seconds": 30.0}, tag=tag) for _ in range(4)]
    w = _running(pool, futs[0])
    _running(pool, futs[1])
    pids = [x.pid for x in pool.workers() if x.job is not None]
    t0 = time.time()
    assert pool.cancel(tag) == 4
    for f in futs:
        with pytest.raises(JobCancelled):
            f.result(10)
    t = time.time() + 10
    while time.time() < t and any(sysmem.alive(p) for p in pids):
        time.sleep(0.05)
    assert not any(sysmem.alive(p) for p in pids), "a worker of the cancelled jobs is still running"
    assert time.time() - t0 < 10
    assert not sysmem.alive(w.pid)
    assert pool.submit("echo", {"text": "next"}).result(60)[0]["echo"] == "next"    # replaced on demand


@needs_core  # the job module (worker/tasks.py) loads the core
def test_memory_cap(monkeypatch):
    # the host's free RAM moves while the test runs (audit of 2026-12-06: 2 == 1 when it rose), so the pool reads a
    # host the test controls through its one RAM seam (sysmem.available_mb, sysmem.process_mb): free RAM falls only
    # by what the pool's own workers take, as on a quiet host. The real reading is still taken and must be sane.
    real = sysmem.available_mb()
    assert 0.0 < real < float("inf")
    pools, rss = [], 300.0

    def available_mb():
        return 64000.0 - rss * sum(1 for q in pools for w in q._alive() if w.pid)

    monkeypatch.setattr(sysmem, "available_mb", available_mb)
    monkeypatch.setattr(sysmem, "process_mb", lambda pid: {"rss_mb": rss})
    avail = sysmem.available_mb()
    # room for one estimated worker above the reserve: the pool starts one, never two
    p = Pool(4, threads=1, reserve_mb=avail - 1.5 * 600.0)
    pools.append(p)
    try:
        futs = [p.submit("debug_sleep", {"seconds": 0.5}) for _ in range(4)]
        for f in futs:
            f.result(120)
        assert p.stats["started"] == 1 and p.stats["memory_refusals"] >= 1
        assert any(ev["event"] == "memory_cap" for ev in p.events)
    finally:
        p.shutdown()
    # no room at all: nothing starts, the jobs fail at once (the expansion then runs serially)
    p = Pool(2, threads=1, reserve_mb=avail + 10000.0)
    pools[:] = [p]
    try:
        with pytest.raises(WorkerError):
            p.submit("echo", {"text": "x"}).result(30)
        assert p.stats["started"] == 0
    finally:
        p.shutdown()


# ---------------------------------------------------------------------------------------------- expand
def _multiband_session(tools_bands=3):
    """A small turntable program: three bands (movej home, setup at yaw 0 / 120 / 240, face and rough) on the
    coarse KR120 relief at stride 16."""
    from pathlib import Path
    from lithocam.studio import api, program
    root = Path(__file__).resolve().parents[2]
    s = api.Session.open(root / "examples" / "studio" / "temple_relief_kr120.lcs.json")
    s.load_part(s.station.part_path, keep_stock=True, stride=16)
    st = s.station
    st.turntable = {"diameter": 0.8, "height": 0.04, "driven": "operator"}
    old = st.programs[0].steps
    home = next(x for x in old if x.kind == "movej").params["joints"]
    pick = {x.kind: x for x in old}
    steps = [program.Step("set_tool", {"tool": "S1"})]
    for yaw in [0.0, 120.0, 240.0][:tools_bands]:
        steps.append(program.Step("movej", {"joints": list(home), "speed": 50.0}))
        steps.append(program.Step("setup", {"stock_margin": 0.0, "yaw": yaw, "tilt": 0.0}))
        steps.append(program.Step("face", dict(pick["face"].params)))
        steps.append(program.Step("rough_plane", dict(pick["rough_plane"].params, stepover=40.0)))
    steps.append(program.Step("movej", {"joints": list(home), "speed": 50.0}))
    st.programs[0].steps = steps
    return s


def _summary(ex, station):
    from lithocam import post
    from lithocam.studio import program
    dialect = program.ROBOTS[station.robot][2]
    q = ex.joints()
    ok = np.concatenate([g.ok for g in ex.segments])
    feed = np.concatenate([g.feed for g in ex.segments])
    return (q.tobytes(), ok.tobytes(), feed.tobytes(), repr([(r.kind, r.data) for r in ex.records]),
            post.write_files(ex.records, dialect, **program.post_options(station.robot, dialect)), list(ex.messages),
            list(ex.errors))


@needs_core
@pytest.mark.parametrize("collisions", [False, True])
def test_expand_with_workers_equals_serial(monkeypatch, collisions):
    from lithocam.studio import program
    from lithocam.studio.planner import make_backend
    from lithocam.worker import pool as wpool
    s = _multiband_session()
    if collisions:
        pytest.importorskip("tesseract_robotics")
    pr, tools = s._prog(s.station.programs[0].name), s._tool_map()
    out = {}
    for w in (1, 2, 4):
        monkeypatch.setenv("LITHOCAM_WORKERS", str(w))
        be = make_backend(s.station, program.CELLS) if collisions else None
        ex = program.expand(s.station, s.robot, pr, tools, s.part, None, backend=be)
        out[w] = _summary(ex, s.station)
        info = getattr(ex, "parallel_info", None)
        if w == 1:
            assert info is None                              # the serial path: no pool, no wrapper
        else:
            assert info["bands"] == 3 and info["bands_in_workers"]
            assert info["stats"].get("plan_worker", 0) == 6, info  # every CAM step planned in a worker
    wpool.shutdown_pool()
    names = ["joints", "ok", "feed", "records", "posted text", "messages", "errors"]
    for w in (2, 4):
        for k, name in enumerate(names):
            assert out[w][k] == out[1][k], "{} differ with {} workers".format(name, w)


@needs_core
def test_a_worker_cell_has_the_parents_clearances_and_plans_the_same(monkeypatch):
    """A station with 60 mm body clearances (on the 3-band program they cut the samples planned ok from 19751 to
    4066, probe of 2026-12-05): the worker's cell (worker.tasks.Ctx.cell) holds
    the station's clearances, fixtures and table as soon as it is built, as the parent's cell after program._expand
    set it up (stock_guard.apply_clearance, cellscene.prepare), so its reuse fingerprint (studio.reuse.backend_fp) is
    the parent's; and LITHOCAM_WORKERS=1 and 2 give the same plan. Before 2026-12-05 the worker's cell had no
    clearance until a step's plan put it on (reuse keys with no clearance)."""
    pytest.importorskip("tesseract_robotics")
    import pickle
    from lithocam import cellscene
    from lithocam.studio import cell_limits, parallel, program, reuse, stock_guard
    from lithocam.studio.planner import make_backend
    from lithocam.worker import pool as wpool
    from lithocam.worker import tasks
    s = _multiband_session(2)
    st = s.station
    st.body_clearance = {c: 60.0 for c in cell_limits.BODY_CLASSES}
    pr, tools = s._prog(st.programs[0].name), s._tool_map()
    want = {k: v for k, v in cell_limits.clearance_settings(st.body_clearance)[0].items() if v > 0}
    key, blob = parallel._station_key(st, s.robot, tools, s.part)
    wbe = tasks.Ctx(key, pickle.loads(blob)).cell()
    assert wbe.cell.body_clearance == want
    pbe = make_backend(st, program.CELLS)
    stock_guard.apply_clearance(pbe, st, 0.0)                    # program._expand's order
    cellscene.prepare(pbe, st)
    assert wbe.cell.body_clearance == pbe.cell.body_clearance and wbe.cell.obstacles == pbe.cell.obstacles
    old = reuse.STATE.get("cell_key")
    try:
        reuse.attach(pbe, "k")
        reuse.attach(wbe, "k")
        assert reuse.backend_fp(wbe) is not None and reuse.backend_fp(wbe) == reuse.backend_fp(pbe)
    finally:
        reuse.STATE["cell_key"] = old
    out = {}
    for w in (1, 2):
        monkeypatch.setenv("LITHOCAM_WORKERS", str(w))
        ex = program.expand(st, s.robot, pr, tools, s.part, None, backend=make_backend(st, program.CELLS))
        out[w] = _summary(ex, st)
        if w == 2:
            assert ex.parallel_info["stats"].get("plan_worker", 0) == 4, ex.parallel_info
    wpool.shutdown_pool()
    for k, name in enumerate(["joints", "ok", "feed", "records", "posted text", "messages", "errors"]):
        assert out[2][k] == out[1][k], "{} differ with 2 workers and a clearance".format(name)


@needs_core
def test_expand_cancel_leaves_no_worker(monkeypatch):
    import threading
    from lithocam.studio import program
    from lithocam.worker import pool as wpool
    s = _multiband_session()
    pr, tools = s._prog(s.station.programs[0].name), s._tool_map()
    monkeypatch.setenv("LITHOCAM_WORKERS", "2")
    monkeypatch.setenv("LITHOCAM_WORKER_TEST_CRASH", "")
    wpool.shutdown_pool()
    cancel = threading.Event()
    seen = []

    def progress(i, n, t):
        seen.append(i)
        if len(seen) == 3:
            cancel.set()                                     # cancelled at the third step
    with pytest.raises(program.Cancelled):
        program.expand(s.station, s.robot, pr, tools, s.part, None, progress=progress, cancel=cancel)
    p = wpool._POOL
    t = time.time() + 10
    while time.time() < t and any(w.job is not None for w in p.workers() if w.state != "dead"):
        time.sleep(0.05)
    assert not any(w.job is not None for w in p.workers() if w.state != "dead"), "a job of the cancelled run runs"
    pids = p.alive_pids()
    wpool.shutdown_pool()
    t = time.time() + 10
    while time.time() < t and any(sysmem.alive(x) for x in pids):
        time.sleep(0.05)
    assert not [x for x in pids if sysmem.alive(x)], "orphan worker processes"


@needs_core
def test_expand_worker_crash_twice_is_an_error_issue(monkeypatch):
    from lithocam.studio import program
    from lithocam.worker import pool as wpool
    s = _multiband_session(tools_bands=1)                    # one band: the CAM steps go out as generate jobs
    pr, tools = s._prog(s.station.programs[0].name), s._tool_map()
    monkeypatch.setenv("LITHOCAM_WORKERS", "2")
    monkeypatch.setenv("LITHOCAM_WORKER_TEST_CRASH", "generate")
    wpool.shutdown_pool()
    try:
        ex = program.expand(s.station, s.robot, pr, tools, s.part, None)
    finally:
        wpool.shutdown_pool()
    crash = [e for e in ex.errors if "crashed twice" in e]
    assert len(crash) == 2, ex.errors                        # face and rough: each an error, posting refused
    assert ex.parallel_info["pool"]["retries"] == 2
    _ = os


def test_worker_without_the_core_answers_with_a_typed_error():
    """Without the core the worker stays up and every job fails with WorkerCoreMissing (issue code no_core), not
    WorkerCrashed."""
    if os.environ.get("LITHOCAM_CORE") or _core_loads():
        pytest.skip("the core loads here: this test is about a worker without it")
    p = Pool(1, threads=1, reserve_mb=0)
    try:
        with pytest.raises(WorkerCoreMissing) as e:
            p.submit("echo", {"text": "hi"}).result(60)
        assert e.value.issues[0]["code"] == "no_core" and "_lithocam not found" in e.value.issues[0]["message"]
        with pytest.raises(WorkerCoreMissing):                  # the same worker answers again
            p.submit("echo", {"text": "again"}).result(60)
    finally:
        p.shutdown()


def _core_loads():
    try:
        from lithocam.studio.core import lc  # noqa: F401
        return True
    except ImportError:
        return False


def test_only_the_missing_core_is_worker_core_missing():
    """server.startup_issue and pool.job_error: the ImportError of the missing core gives WorkerCoreMissing; any other
    ImportError of the job module stays a plain WorkerError with its trace."""
    from lithocam.worker import pool as PL
    from lithocam.worker.server import startup_issue
    core = startup_issue(ImportError("_lithocam not found: build bindings/"))
    other = startup_issue(ModuleNotFoundError("No module named 'scipy'", name="scipy"))
    assert core["code"] == "no_core" and other["code"] == "import" and "scipy" in other["message"]
    assert "trace" in other and "trace" not in core
    assert type(PL.job_error([core])) is WorkerCoreMissing
    e = PL.job_error([other])
    assert type(e) is WorkerError and not isinstance(e, WorkerCoreMissing)
