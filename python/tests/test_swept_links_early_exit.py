# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Verdict-identical early exits and caches for swept collision checks and post_validator.walk:
1. program._swept_links skips pairs whose endpoints already failed discrete checks;
2. program._swept_any stops at the first hitting piece (used by post_validator.swept_pass);
3. robot.Cell._swept_cast returns True directly when ContactTestType_FIRST reports a non-arm contact
   (skipping ContactTestType_ALL) and caches exact-byte queries per scene (invalidated on scene change);
4. post_validator.walk batches URDF-chain flange FK and cut_run_twists skips unused FK."""
import numpy as np
import pytest

from lithocam.studio import post_validator, program


def _ref_swept_links(backend, qs, moves, oks, E=None) -> int:
    """Reference implementation before the early exit: casts all n-1 pairs via _swept_hits."""
    if backend is None or not getattr(backend, "checks_collision", False) or len(qs) < 2:
        return 0
    n = min(len(qs), len(moves), len(oks))
    sw = program._swept_hits(backend, np.asarray(qs[:n], float), None if E is None else np.asarray(E, float)[:n], True)
    hits = 0
    for k in range(1, n):
        if sw[k - 1] and oks[k] and oks[k - 1]:
            oks[k] = False
            hits += 1
    return hits


class _RecordingBackend:
    checks_collision = True

    def __init__(self, hit_fn):
        self._hit_fn = hit_fn
        self.calls = []

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        self.calls.append((np.asarray(qa, float).copy(), np.asarray(qb, float).copy(), ea, eb))
        return bool(self._hit_fn(qa, qb, ea, eb))


class _NoSweptBackend:
    checks_collision = True


@pytest.mark.parametrize("use_e", [False, True])
def test_swept_links_early_exit_matches_reference_and_skips_failed_endpoints(use_e):
    rng = np.random.default_rng(106)
    n = 40
    qs = np.cumsum(rng.uniform(-0.01, 0.01, size=(n, 6)), axis=0)
    moves = [("feed" if k % 5 else "rapid", np.zeros(3)) for k in range(n)]
    E = np.linspace(0.0, 0.2, n) if use_e else None

    patterns = [
        [True] * n,
        [False] * n,
        [k % 2 == 0 for k in range(n)],
        [k < 5 or k > 34 for k in range(n)],
        [bool(x) for x in rng.integers(0, 2, size=n)],
        [True, True, True, False, True, True] + [False] * (n - 6),
    ]

    def hit_fn(qa, qb, ea, eb):
        return (int(round(abs(float(qa[0])) * 1000)) % 3 == 0) or (ea is not None and eb is not None and eb > 0.15)

    for pat in patterns:
        be_ref = _RecordingBackend(hit_fn)
        be_new = _RecordingBackend(hit_fn)
        oks_ref = list(pat)
        oks_new = list(pat)
        h_ref = _ref_swept_links(be_ref, qs, moves, oks_ref, E=E)
        h_new = program._swept_links(be_new, qs, moves, oks_new, E=E)
        assert h_new == h_ref
        assert oks_new == oks_ref
        want_calls = sum(1 for k in range(1, n) if pat[k] and pat[k - 1])
        assert len(be_new.calls) == want_calls
        assert len(be_ref.calls) == n - 1


def test_swept_links_early_exit_matches_reference_on_fail_closed_backend():
    qs = np.zeros((10, 6))
    moves = [("feed", np.zeros(3))] * 10
    for pat in ([True] * 10, [False] * 10, [True, True, False, True, True, True, False, False, True, True]):
        oks_ref, oks_new = list(pat), list(pat)
        assert program._swept_links(_NoSweptBackend(), qs, moves, oks_new) == _ref_swept_links(
            _NoSweptBackend(), qs, moves, oks_ref)
        assert oks_new == oks_ref


@pytest.mark.parametrize("use_e", [False, True])
def test_swept_any_matches_swept_hits_and_stops_early(use_e):
    Q = np.zeros((2, 6))
    Q[1, 0] = np.radians(20.0)                      # 10 pieces at SWEPT_STEP_DEG = 2 deg
    E = np.array([0.0, np.radians(20.0)]) if use_e else None

    for hit_deg in (None, 0.5, 19.5, 9.5):          # clear, start piece, end piece, middle piece
        def hit_fn(qa, qb, ea, eb, _hd=hit_deg):
            if _hd is None:
                return False
            lo, hi = np.degrees(min(qa[0], qb[0])), np.degrees(max(qa[0], qb[0]))
            return lo - 1e-6 <= _hd <= hi + 1e-6

        be_ref = _RecordingBackend(hit_fn)
        be_new = _RecordingBackend(hit_fn)
        ref = bool(np.any(program._swept_hits(be_ref, Q, E, True)))
        got = program._swept_any(be_new, Q, E, True)
        assert got is ref
        if hit_deg is None:
            assert len(be_new.calls) == len(be_ref.calls) == 10
        elif hit_deg in (0.5, 19.5):
            assert len(be_new.calls) <= 2 < len(be_ref.calls)
        else:
            assert len(be_new.calls) < len(be_ref.calls)

    assert program._swept_any(_NoSweptBackend(), Q, E, True) is True
    assert program._swept_any(_NoSweptBackend(), Q, E, False) is False


def test_swept_cast_non_arm_first_hit_skips_all_and_cache_invalidates():
    pytest.importorskip("tesseract_robotics")
    from lithocam import robot as robot_mod
    from tesseract_robotics.tesseract_collision import ContactTestType_ALL

    cell = robot_mod.Cell("kr120")
    q0 = np.radians([0.0, -90.0, 90.0, 0.0, 30.0, 0.0])
    T = cell.fk(q0)
    cell.add_box_obstacle("wall", (0.6, 0.02, 0.6), (T[0, 3], 0.0, T[2, 3]))
    qa, qb = q0.copy(), q0.copy()
    qa[0], qb[0] = np.radians(-30.0), np.radians(30.0)
    qc = q0.copy()
    qc[0] = np.radians(-60.0)

    # Warm up managers then compare verdicts on colliding, clear, and endpoint-colliding pairs
    for a, b, want in ((qa, qb, True), (qc, qa, False), (q0, q0, True)):
        assert cell.in_collision_swept(a, b) is want

    # Verify fresh uncached non-arm hit skips ContactTestType_ALL, then repeated call hits per-scene cache
    cmgr = cell._cmgr
    orig_ct = cmgr.contactTest
    kinds = []

    class _ProxyMgr:
        def __getattr__(self, name):
            return getattr(cmgr, name)

        def contactTest(self, res, req):
            kinds.append(req.type)
            return orig_ct(res, req)

    cell._swept_cache.clear()
    cell._cmgr = _ProxyMgr()
    try:
        assert cell.in_collision_swept(qa, qb) is True
        assert ContactTestType_ALL not in kinds and len(kinds) == 1
        assert cell.in_collision_swept(qa, qb) is True      # served from per-scene cache
        assert len(kinds) == 1
    finally:
        cell._cmgr = cmgr

    # Scene change / drop_contact_managers invalidates the cache so a moved obstacle is never stale
    cell.drop_contact_managers()
    assert cell._swept_cache is None
    assert cell.in_collision_swept(qa, qb) is True
    assert cell.in_collision_swept(qc, qa) is False


def test_post_validator_walk_batch_fk_and_cut_run_twists_match_reference(monkeypatch):
    from lithocam.studio import kinematics
    from lithocam import post

    st = program.Station(
        robot="kr120",
        stock={"xmin": -150.0, "xmax": 150.0, "ymin": -150.0, "ymax": 150.0, "zmin": 0.0, "zmax": 100.0},
    )
    robot = program.load_robot(st.robot)
    tcp1 = np.eye(4)
    tcp1[2, 3] = 0.25
    tcp2 = np.eye(4)
    tcp2[2, 3] = 0.30
    q0 = np.radians([0.0, -70.0, 90.0, 0.0, 70.0, 0.0])
    recs = [
        post.Rec("start", {"name": "walk_equiv"}),
        post.Rec("tool", {"id": "mill_20", "tcp": tcp1.tolist()}),
        post.Rec("spindle", {"on": True, "rpm": 8000}),
        post.Rec("movej", {"q": q0.tolist()}),
    ]
    for k in range(1, 25):
        qk = q0 + np.radians([k * 0.5, 0.0, 0.0, k * 18.0, 0.0, k * 10.0])
        if k == 12:
            recs.append(post.Rec("tool", {"id": "mill_10", "tcp": tcp2.tolist()}))
        recs.append(post.Rec("movel", {"q": qk.tolist(), "v": 20.0, "cut": k % 4 != 0}))
    recs.append(post.Rec("spindle", {"on": False}))
    recs.append(post.Rec("dwell", {"seconds": 5.0}))
    recs.append(post.Rec("movej", {"q": (q0 + np.radians([5.0, 0.0, 0.0, 0.0, 0.0, 0.0])).tolist()}))

    rows_fast, _ = post_validator.walk(st, recs, robot)
    # Reference: disable batch URDF FK via a subclass overriding tcp so walk uses per-row robot.tcp(q)
    class _SlowRobot(kinematics.Robot):
        def tcp(self, q):
            return super().tcp(q)
    slow_robot = _SlowRobot(robot.name, robot.joints, robot.visuals, robot.root, robot.tcp_link,
                            robot.tcp_offset.copy(), list(robot.active), robot.carriers)
    rows_ref, _ = post_validator.walk(st, recs, slow_robot)
    assert len(rows_fast) == len(rows_ref)
    for rf, rr in zip(rows_fast, rows_ref):
        assert rf["k"] == rr["k"] and rf["cut"] == rr["cut"] and rf["reset"] == rr["reset"]
        assert rf["events"] == rr["events"]
        assert rf["L"] == rr["L"]
        assert np.allclose(rf["T"], rr["T"], atol=1e-15)

    # cut_run_twists with need_tcp=False matches need_tcp=True
    tw_fast = post_validator.cut_run_twists(st, recs, robot)
    orig_walk = post_validator.walk
    monkeypatch.setattr(post_validator, "walk", lambda s, r, rob, t=None, need_tcp=True: orig_walk(s, r, rob, t, True))
    tw_ref = post_validator.cut_run_twists(st, recs, robot)
    assert tw_fast == tw_ref and len(tw_fast) >= 1


def test_expand_end_to_end_identical_before_and_after(monkeypatch):
    """End-to-end equivalence on a real Tesseract cell with partial collisions: full program.expand produces
    identical joints, ok flags, feed flags, records, messages and errors with the optimizations vs reference."""
    pytest.importorskip("tesseract_robotics")
    from pathlib import Path
    from lithocam.studio import api, kinematics
    from lithocam.studio.planner import make_backend

    root = Path(__file__).resolve().parents[2]
    s = api.Session.open(root / "examples" / "studio" / "temple_relief_kr120.lcs.json")
    s.load_part(s.station.part_path, keep_stock=True, stride=16)
    st = s.station
    st.turntable = {"diameter": 0.8, "height": 0.04, "driven": "operator"}
    old = st.programs[0].steps
    home = next(x for x in old if x.kind == "movej").params["joints"]
    face_p = dict(next(x for x in old if x.kind == "face").params)
    st.programs[0].steps = [
        program.Step("set_tool", {"tool": "S1"}),
        program.Step("movej", {"joints": list(home), "speed": 50.0}),
        program.Step("setup", {"stock_margin": 0.0, "yaw": 120.0, "tilt": 0.0}),
        program.Step("face", face_p),
        program.Step("movej", {"joints": list(home), "speed": 50.0}),
    ]
    pr, tools = s._prog(st.programs[0].name), s._tool_map()

    def _sig(ex):
        return (
            [np.round(seg.q, 9).tolist() for seg in ex.segments],
            [list(seg.ok) for seg in ex.segments],
            [list(seg.feed) for seg in ex.segments],
            [(r.kind, r.data) for r in ex.records],
            list(ex.messages),
            list(ex.errors),
        )

    monkeypatch.setenv("LITHOCAM_WORKERS", "1")
    monkeypatch.setenv("LITHOCAM_PLAN_CACHE", "0")
    ex_new = program.expand(st, s.robot, pr, tools, s.part, None, backend=make_backend(st, program.CELLS))

    # Reference run: bypass _swept_links early exit, _swept_any early exit, _swept_cache, and batch FK in walk
    monkeypatch.setattr(program, "_swept_links", _ref_swept_links)
    monkeypatch.setattr(program, "_swept_any", lambda be, Q, E=None, u=True: bool(np.any(program._swept_hits(be, Q, E, u))))
    orig_walk = post_validator.walk

    class _SlowRobot(kinematics.Robot):
        def tcp(self, q):
            return super().tcp(q)

    def _ref_walk(s_, r, rob, t=None, need_tcp=True):
        if isinstance(rob, kinematics.Robot):
            rob = _SlowRobot(rob.name, rob.joints, rob.visuals, rob.root, rob.tcp_link,
                             rob.tcp_offset.copy(), list(rob.active), rob.carriers)
        return orig_walk(s_, r, rob, t, need_tcp=True)

    monkeypatch.setattr(post_validator, "walk", _ref_walk)
    be_ref = make_backend(st, program.CELLS)
    orig_cast = be_ref.cell._swept_cast

    def _uncached_cast(*a, **kw):
        be_ref.cell._swept_cache = {}
        return orig_cast(*a, **kw)

    monkeypatch.setattr(be_ref.cell, "_swept_cast", _uncached_cast)
    ex_ref = program.expand(st, s.robot, pr, tools, s.part, None, backend=be_ref)

    assert _sig(ex_new) == _sig(ex_ref)
    assert any(not all(seg.ok) for seg in ex_new.segments)       # band 2 actually triggered partial collisions
