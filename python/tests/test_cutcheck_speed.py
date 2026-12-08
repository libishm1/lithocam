"""The batched exact tool-body read (stock_guard.cylinder_gaps, used by StockGuard.body_gaps) against the one-cylinder
code it replaces (kept here as the reference): the same values bit for bit, the same body gaps, the same hit set of the
between-sample cut-move check (StockGuard.cut_moves_hit, O99) on random moves with near contacts; the arm move check
(StockGuard.arm_moves_hit: each joint row read once, under its own move's threshold) against its b4add89 code: the
same hits and the same moves sent to the exact sweep. The statue station
moves are replayed when a capture is given (LITHOCAM_CUTCHECK_CAPTURE: a folder of guard_*.pkl and calls.pkl)."""
import glob
import importlib
import os
import pickle

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")

from lithocam.studio import statue_ops as SO  # noqa: E402
from lithocam.studio import stock_guard as SG  # noqa: E402

# EXAMPLE geometry of the test stone and tool (mm; never defaults)
CELL_MM = 2.0
ORIGIN = np.array([-80.0, -80.0, -10.0])
SHAPE = (81, 81, 61)
STACK = [("shank", "shank", 5.0, 40.0, 80.0), ("holder", "holder", 15.0, 80.0, 140.0),
         ("spindle", "spindle", 40.0, 140.0, 300.0)]
CLEARANCE = {"shank": 1.0, "holder": 2.0, "spindle": 3.0}


def _body_gaps_ref(self, tips, axes, refine: bool = True) -> np.ndarray:
    """StockGuard.body_gaps before the batch (b4add89): one cylinder_gap call per (pose, body) under its clearance."""
    tips, axes = np.atleast_2d(tips), np.atleast_2d(axes)
    n, K = len(tips), len(self.stack)
    G = np.empty((n, K))
    pad = self._pad_of()
    for a in range(0, n, 20000):
        P = tips[a:a + 20000, None, :] + axes[a:a + 20000, None, :] * self._t[None, :, None]
        nd = (self._r + pad + self._need)[None, :]
        g = self.model.lower_bound(P, np.broadcast_to(nd, P.shape[:2])) - self._r[None, :] - pad[None, :]
        for k in range(K):
            G[a:a + 20000, k] = g[:, self._body == k].min(axis=1)
    if not refine:
        return G
    need = self._body_need()
    for k, (nm, cls, r, t0, t1) in enumerate(self.stack):
        pk = float(pad[self._body == k].max())
        ask = np.nonzero(G[:, k] - need[k] < 0)[0]
        reach = need[k] + pk + self.model.h + 1.0
        for i in ask:
            c = SG.cylinder_gap(self.model, tips[i], axes[i], r, t0, t1, reach) - pk
            G[i, k] = max(G[i, k], c)
    return G


def _arm_moves_hit_ref(self, QA, QB, EA, EB, endpoints_checked: bool = False) -> np.ndarray:
    """StockGuard.arm_moves_hit as of b4add89: both ends of every move read, under the largest req of the chunk."""
    QA = np.asarray(QA, float).reshape(-1, self.robot.dof)
    QB = np.asarray(QB, float).reshape(-1, self.robot.dof)
    m = len(QA)
    out = np.zeros(m, bool)
    if self.arm is None or not m:
        return out
    EA = np.asarray(EA, float).reshape(m)
    EB = np.asarray(EB, float).reshape(m)
    dq = np.abs(QB - QA)
    de = np.abs(EB - EA)
    rt = self._table_reach()
    mv = dq @ self.arm.reach + de * rt
    omega = dq.sum(axis=1) + de
    if not hasattr(self, "_arm_local_max"):
        self._arm_local_max = np.array([
            max(float(np.linalg.norm(self._arm_p[self._arm_sel[ln]], axis=1).max()),
                float(np.linalg.norm(self._mesh[ln].fc, axis=1).max()) if ln in self._mesh else 0.0)
            for ln in self.arm.links
        ])
    fa, fb = self.arm.frames(QA), self.arm.frames(QB)
    Xa, Xb = self._to_part(EA), self._to_part(EB)
    chord = np.zeros(m)
    for li, ln in enumerate(self.arm.links):
        Ta = np.einsum("nij,njk->nik", Xa, fa[ln])
        Tb = np.einsum("nij,njk->nik", Xb, fb[ln])
        dt = np.linalg.norm(Tb[:, :3, 3] - Ta[:, :3, 3], axis=1)
        dR = np.linalg.norm((Tb[:, :3, :3] - Ta[:, :3, :3]).reshape(m, 9), axis=1)
        chord = np.maximum(chord, dt + self._arm_local_max[li] * dR)
    arc = np.minimum(mv, chord + (2.0 / 3.0) * omega * mv)
    n = np.maximum(1, np.ceil(arc / self.ARM_MOVE_MM)).astype(np.int64)
    too = n > self.SWEPT_MAX
    out[too] = True
    need_sample = (~too) & (n > 1 if endpoints_checked else np.ones(m, bool))
    cand0 = np.nonzero(need_sample)[0]
    if not len(cand0):
        return out
    keep, self.arm_pad = self.arm_pad, 0.5 * self.ARM_MOVE_MM
    try:
        need = self.clearance.get("arm", 0.0)
        req = 0.5 * arc[cand0] + 2.0 * self.model.cell
        ma = np.empty(len(cand0))
        mb = np.empty(len(cand0))
        for c0 in range(0, len(cand0), 4096):
            sl = cand0[c0:c0 + 4096]
            rb = need + min(float(req[c0:c0 + 4096].max()) + 1e-6, 80.0) if self._mesh else None
            ma[c0:c0 + 4096] = self.arm_gaps(QA[sl], EA[sl], refine_below=rb)[0]
            mb[c0:c0 + 4096] = self.arm_gaps(QB[sl], EB[sl], refine_below=rb)[0]
        end_bad = (~(ma >= 0)) | (~(mb >= 0))
        safe = (~end_bad) & (np.minimum(ma, mb) > req)
        idx = cand0[~safe]
        if len(idx):
            cnt = (n[idx] - 1) if endpoints_checked else (n[idx] + 1)
            pos = np.repeat(np.arange(len(idx)), cnt)
            jj = idx[pos]
            off = np.repeat(np.cumsum(cnt) - cnt, cnt)
            num = (np.arange(int(cnt.sum())) - off) + (1 if endpoints_checked else 0)
            ts = num / np.repeat(n[idx], cnt)
            Qs = QA[jj] + (QB[jj] - QA[jj]) * ts[:, None]
            Es = EA[jj] + (EB[jj] - EA[jj]) * ts
            bad = np.zeros(len(jj), bool)
            for c0 in range(0, len(jj), 4096):
                bad[c0:c0 + 4096] = ~(self.arm_gaps(Qs[c0:c0 + 4096], Es[c0:c0 + 4096])[0] >= 0)
            cand = np.zeros(m, bool)
            np.logical_or.at(cand, jj, bad)
        else:
            cand = np.zeros(m, bool)
        cand[cand0[end_bad]] = True
    finally:
        self.arm_pad = keep
    for r in np.nonzero(cand)[0]:
        out[r] = self._arm_swept(QA[r], QB[r], float(EA[r]), float(EB[r]))
    return out


def _stone():
    ax = [ORIGIN[d] + np.arange(SHAPE[d]) * CELL_MM for d in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    P = np.stack([X, Y, Z], axis=-1)

    def box(lo, hi):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        q = np.maximum(lo - P, P - hi)
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)
    sdf = np.minimum(box([-50, -50, -10], [50, 50, 40]), box([20, -1, 40], [23, 1, 75]))   # a block and a thin fin
    sph = np.linalg.norm(P - np.array([-30.0, 30.0, 40.0]), axis=-1) - 18.0
    return SG.StockModel(np.minimum(sdf, sph).astype(np.float32), ORIGIN, CELL_MM, 200.0, "test")


class _Robot:
    dof = 6

    def tcp_many(self, Q):
        Q = np.asarray(Q, float).reshape(-1, 6)
        T = np.tile(np.eye(4), (len(Q), 1, 1))
        T[:, :3, :3] = SO._rotmat(Q[:, 3:])
        T[:, :3, 3] = Q[:, :3]
        return T


@pytest.fixture(scope="module")
def guard():
    return SG.StockGuard(None, _Robot(), np.eye(4), np.eye(4), 0.0, _stone(), STACK, CLEARANCE)


def _moves(seed, m):
    """Random short cutting moves whose tool bodies pass near the block top, the fin and the ball (m, rotvec)."""
    rng = np.random.default_rng(seed)
    tip = np.column_stack([rng.uniform(-70, 70, m), rng.uniform(-70, 70, m), rng.uniform(-30, 20, m)]) / 1000.0
    rv = np.column_stack([np.full(m, np.pi), np.zeros(m), np.zeros(m)]) + rng.normal(0, 0.15, (m, 3))
    QA = np.hstack([tip, rv])
    d = np.hstack([rng.normal(0, 2.5, (m, 3)) / 1000.0, rng.normal(0, np.radians(1.5), (m, 3))])
    return QA, QA + d


def test_cylinder_gaps_equal_cylinder_gap_bit_for_bit(guard, monkeypatch):
    rng = np.random.default_rng(7)
    m = 1500
    tips = np.column_stack([rng.uniform(-110, 110, m), rng.uniform(-110, 110, m), rng.uniform(-40, 140, m)])
    axes = rng.normal(0, 1, (m, 3)) * rng.uniform(0.5, 2.0, (m, 1))          # not unit: normalised inside
    r = rng.uniform(1.0, 30.0, m)
    t0 = rng.uniform(0.0, 60.0, m)
    t1 = t0 + rng.uniform(0.0, 120.0, m)
    reach = rng.uniform(1.0, 12.0, m)
    calls = _count_cylinder_gap(monkeypatch)
    new = SG.cylinder_gaps(guard.model, tips, axes, r, t0, t1, reach)
    assert calls["n"] == 0                       # the batch decides every finite row itself (no scalar fallback)
    ref = np.array([SG.cylinder_gap(guard.model, tips[j], axes[j], r[j], t0[j], t1[j], reach[j]) for j in range(m)])
    assert np.array_equal(new, ref)
    best = reach - guard.model.h
    assert (ref < best).sum() > 300 and (ref < 0).sum() > 50                    # near and inside cases are present
    # a non-finite row: its box holds no node in either code, both give reach - h, and the batch asks no fallback
    # (body_gaps keeps the NaN ball bound, so such a pose stays a hit)
    tn = tips.copy()
    tn[5] = np.nan
    calls["n"] = 0
    new = SG.cylinder_gaps(guard.model, tn, axes, r, t0, t1, reach)
    assert calls["n"] == 0 and new[5] == reach[5] - guard.model.h
    assert np.array_equal(np.delete(new, 5), np.delete(ref, 5))
    assert SG.cylinder_gap(guard.model, tn[5], axes[5], r[5], t0[5], t1[5], reach[5]) == new[5]


def _count_cylinder_gap(monkeypatch):
    calls = {"n": 0}
    real = SG.cylinder_gap

    def counted(*a, **k):
        calls["n"] += 1
        return real(*a, **k)
    monkeypatch.setattr(SG, "cylinder_gap", counted)
    return calls


def test_body_gaps_and_cut_move_hits_equal_the_reference(guard, monkeypatch):
    QA, QB = _moves(11, 400)
    E = np.zeros(len(QA))
    tips, axes = guard._part_poses_many(guard.robot.tcp_many(np.vstack([QA, QB])), np.zeros(2 * len(QA)))
    new_g = guard.body_gaps(tips, axes)
    new_hit = guard.cut_moves_hit(QA, QB, E, E)
    new_hit_ep = guard.cut_moves_hit(QA, QB, E, E, endpoints_checked=True)
    monkeypatch.setattr(SG.StockGuard, "body_gaps", _body_gaps_ref)
    ref_g = guard.body_gaps(tips, axes)
    ref_hit = guard.cut_moves_hit(QA, QB, E, E)
    assert np.array_equal(new_g, ref_g, equal_nan=True)
    assert np.array_equal(new_hit, ref_hit) and np.array_equal(new_hit_ep, ref_hit)
    m0 = ref_g - guard._body_need()[None, :]
    refined = (guard.body_gaps(tips, axes, refine=False) - guard._body_need()[None, :]) < 0
    assert refined.sum() > 100                                       # the exact read decides many pairs
    assert 0 < ref_hit.sum() < len(ref_hit) and ((m0 >= 0) & refined).any()


def _rebuild(mod, qual, d):
    """An object saved by its class and attributes (the capture keeps a robot without its local functions)."""
    cls = importlib.import_module(mod)
    for p in qual.split("."):
        cls = getattr(cls, p)
    o = object.__new__(cls)
    o.__dict__.update(d)
    return o


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("rebuild", "rebuild"):
            return _rebuild
        return super().find_class(module, name)


@pytest.mark.skipif(not os.environ.get("LITHOCAM_CUTCHECK_CAPTURE"), reason="no captured statue station moves")
def test_statue_station_moves_same_hits(monkeypatch):
    _replay_capture(os.environ["LITHOCAM_CUTCHECK_CAPTURE"], monkeypatch)


def test_capture_replay_runs_on_a_small_synthetic_capture(guard, tmp_path, monkeypatch):
    """The capture replay above, on a capture written here in its format (guard_K.pkl: module, class and attributes;
    calls.pkl: the calls with the reference outputs), so its code runs on every run, not only with a statue capture."""
    QA, QB = _moves(13, 120)
    E = np.zeros(len(QA))
    tips, axes = guard._part_poses_many(guard.robot.tcp_many(QA), E)
    calls = [{"guard": 0, "fn": "cut_moves_hit", "args": (QA, QB, E, E), "kw": {}},
             {"guard": 0, "fn": "cut_moves_hit", "args": (QA, QB, E, E), "kw": {"endpoints_checked": True}},
             {"guard": 0, "fn": "_hits_at", "args": (tips, axes), "kw": {}}]
    with monkeypatch.context() as mp:
        mp.setattr(SG.StockGuard, "body_gaps", _body_gaps_ref)
        for c in calls:
            c["out"] = np.asarray(getattr(guard, c["fn"])(*c["args"], **c["kw"]), bool)
    assert all(0 < c["out"].sum() < len(c["out"]) for c in calls)          # hits and clears in every call
    d = {k: v for k, v in guard.__dict__.items() if k != "_cg"}
    with open(tmp_path / "guard_0.pkl", "wb") as f:
        pickle.dump((SG.StockGuard.__module__, "StockGuard", d), f)
    with open(tmp_path / "calls.pkl", "wb") as f:
        pickle.dump(calls, f)
    seen = _replay_capture(str(tmp_path), monkeypatch)
    assert seen == len(calls)


def _replay_capture(cap, monkeypatch) -> int:
    gs = []
    for k in range(len(glob.glob(os.path.join(cap, "guard_*.pkl")))):
        with open(os.path.join(cap, "guard_%d.pkl" % k), "rb") as f:
            mod, name, d = _Unpickler(f).load()
        g = object.__new__(getattr(importlib.import_module(mod), name))
        g.__dict__.update(d)
        g._cg = SO.CutterGuard
        gs.append(g)
    with open(os.path.join(cap, "calls.pkl"), "rb") as f:
        calls = pickle.load(f)

    def run():
        return [np.asarray(getattr(gs[c["guard"]], c["fn"])(*c["args"], **c["kw"]), bool) for c in calls]
    new = run()
    monkeypatch.setattr(SG.StockGuard, "body_gaps", _body_gaps_ref)
    monkeypatch.setattr(SG.StockGuard, "arm_moves_hit", _arm_moves_hit_ref)
    ref = run()
    assert all(np.array_equal(a, b) for a, b in zip(new, ref))
    assert all(np.array_equal(a, c["out"]) for a, c in zip(ref, calls))
    return len(calls)


def _arm_guard(tilt_deg=0.0, table_y=0.0):
    """A guard whose stone top is a plane just under the wrist at q0, tilted by tilt_deg about the part's y axis
    (0: level, which a turn of the table about the part's z axis does not change); table_y (m) moves the table axis
    off the wrist so a turn moves the wrist over the stone."""
    pytest.importorskip("tesseract_robotics")
    from lithocam.robot import Cell
    from lithocam.studio import program
    robot = program.load_robot("irb6700")
    cell = Cell("irb6700")
    caps, mesh = SG.arm_capsules(cell, robot), SG.arm_meshes(cell, robot)
    work = np.eye(4)
    work[:3, 3] = [1.8, table_y, 0.8]                   # EXAMPLE work frame (m), upright table
    q0 = np.radians([0.0, 0.0, 0.0, 0.0, 30.0, 0.0])    # EXAMPLE posture the stone is placed against
    probe = SG.StockModel(np.ones((3, 3, 3), np.float32), np.zeros(3), 6.0)
    g0 = SG.StockGuard(None, robot, work, np.eye(4), 0.0, probe, [], {"arm": 10.0}, caps, mesh)
    fr, X = g0.arm.frames(q0[None]), g0._to_part(np.zeros(1))
    low = []                                            # the lowest point of the wrist mesh covers at q0 (part frame)
    for ln, cov in g0._mesh.items():
        if ln not in ("link_5", "link_6"):               # the wrist: the links that move most
            continue
        T = np.einsum("nij,njk->nik", X, fr[ln])[0]
        z = cov.fc @ T[2, :3] + T[2, 3] - cov.fr
        low.append((float(z.min()), ln, T[:3, :3] @ cov.fc[int(np.argmin(z))] + T[:3, 3]))
    top, _, p = min(low, key=lambda x: x[0])
    top -= 3.0                                          # EXAMPLE: the stone top 3 mm under the lowest link point
    cellmm = 6.0
    lo = p + np.array([-150.0, -150.0, -200.0])
    lo[2] = top - 200.0
    shape = (51, 51, 51)
    ax = [lo[d] + np.arange(shape[d]) * cellmm for d in range(3)]
    Xg, Yg, Zg = np.meshgrid(*ax, indexing="ij")
    s, c = np.sin(np.radians(tilt_deg)), np.cos(np.radians(tilt_deg))
    plane = (Xg - p[0]) * s + (Zg - top) * c                 # signed distance to the plane through (p_x, ., top)
    model = SG.StockModel(plane.astype(np.float32), lo, cellmm, 200.0, "arm test")
    g1 = SG.StockGuard(None, robot, work, np.eye(4), 0.0, model, [], {"arm": 10.0}, caps, mesh)
    down = 2.0 - float(g1.arm_gaps(q0[None], [0.0])[0][0])   # lowered until the arm margin at q0 is about 2 mm
    model = SG.StockModel((plane + down).astype(np.float32), lo, cellmm, 200.0, "arm test")
    return SG.StockGuard(None, robot, work, np.eye(4), 0.0, model, [], {"arm": 10.0}, caps, mesh), q0


def test_arm_moves_hit_equals_the_reference_near_the_stone(monkeypatch):
    g, q0 = _arm_guard()
    rng = np.random.default_rng(5)
    m = 32
    QA = q0[None] + rng.normal(0, np.radians(0.5), (m, 6))
    QB = QA + rng.normal(0, 1, (m, 6)) * np.radians(rng.uniform(0.05, 2.0, (m, 1)))
    QB[::2] = np.roll(QA, -1, axis=0)[::2]               # chained moves share rows (as the cut samples do)
    E = np.zeros(m)
    calls = {"n": 0}
    sw = SG.StockGuard._arm_swept

    def counted(self, *a):
        calls["n"] += 1
        return sw(self, *a)
    monkeypatch.setattr(SG.StockGuard, "_arm_swept", counted)
    new = [g.arm_moves_hit(QA, QB, E, E, endpoints_checked=f) for f in (False, True)]
    n_new = calls["n"]
    monkeypatch.setattr(SG.StockGuard, "arm_moves_hit", _arm_moves_hit_ref)
    calls["n"] = 0
    ref = [g.arm_moves_hit(QA, QB, E, E, endpoints_checked=f) for f in (False, True)]
    assert all(np.array_equal(a, b) for a, b in zip(new, ref))
    assert calls["n"] == n_new                            # the same moves go to the exact sweep
    assert 0 < ref[0].sum() < m and n_new > ref[0].sum()  # hits, clears, and screened moves found clear


def test_arm_moves_hit_equals_the_reference_with_table_turns(monkeypatch):
    """The same check with the table turning (EA != EB) against a tilted stone top, so the angle changes the gaps; and
    the end of one move is the next move's start joint row at another table angle: a row is the joints AND the angle
    (read once per distinct (q, e), never merged on q alone)."""
    g, q0 = _arm_guard(tilt_deg=25.0, table_y=0.4)
    rng = np.random.default_rng(6)
    m = 16
    QA = q0[None] + rng.normal(0, np.radians(0.5), (m, 6))
    QB = QA + rng.normal(0, 1, (m, 6)) * np.radians(rng.uniform(0.05, 2.0, (m, 1)))
    QB[::2] = np.roll(QA, -1, axis=0)[::2]
    # even moves near table angle -90 deg (the wrist far from the stone: screened clear, no exact sweep), odd ones near
    # 0 (the wrist in the stone): the end row of an even move is the next move's start row in joints, at a table
    # angle 90 deg away. Read on the joints alone, the clear move would take the row of the move in the stone.
    EA = np.radians(np.where(np.arange(m) % 2, 0.0, -90.0) + rng.normal(0, 0.5, m))
    EB = EA + np.radians(rng.normal(0, 0.3, m))
    assert (EA != EB).all() and len(np.unique(np.vstack([QA, QB]), axis=0)) < 2 * m
    g0, g90 = g.arm_gaps(np.vstack([q0, q0]), np.radians([0.0, -90.0]))[0]
    assert g0 < 0 < 50.0 < g90                             # the table angle takes the wrist out of the stone
    calls = {"n": 0}
    sw = SG.StockGuard._arm_swept

    def counted(self, *a):
        calls["n"] += 1
        return sw(self, *a)
    monkeypatch.setattr(SG.StockGuard, "_arm_swept", counted)
    new = [g.arm_moves_hit(QA, QB, EA, EB, endpoints_checked=f) for f in (False, True)]
    n_new = calls["n"]
    monkeypatch.setattr(SG.StockGuard, "arm_moves_hit", _arm_moves_hit_ref)
    calls["n"] = 0
    ref = [g.arm_moves_hit(QA, QB, EA, EB, endpoints_checked=f) for f in (False, True)]
    assert all(np.array_equal(a, b) for a, b in zip(new, ref))
    assert calls["n"] == n_new                             # the same moves go to the exact sweep
    for r in ref:
        assert not r[::2].any() and r[1::2].all()          # the moves away from the stone clear, the others hit
