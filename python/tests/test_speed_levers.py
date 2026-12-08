"""Speed levers 2 and 3 of the 2026-12-05 performance audit, same bits: the stone lower bound (StockModel._grid_bound,
stage stock.lower_bound) and the motion sampling of the guards (CutterGuard._moves_hit, stage guard.poses), each
against the d35eadd code kept here as the reference. Values are compared bit for bit (bytes), verdicts exactly. The
statue station calls are replayed when a capture is given (LITHOCAM_SPEED_CAPTURE: a folder of model_*.pkl,
guard_*.pkl, lb_calls.pkl and mv_calls.pkl, written by capture_speed.py)."""
import contextlib
import glob
import importlib
import os
import pickle

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")

from lithocam.studio import statue_ops as SO  # noqa: E402
from lithocam.studio import stock_guard as SG  # noqa: E402


def _bits(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


# ------------------------------------------------------------------------------------------------ references (d35eadd)
def _grid_bound_ref(self, P, g, hot, border_lb, frame=None) -> np.ndarray:
    og, shape_g, hi_g = frame if frame is not None else (self.origin_g, self.shape_g, self.hi_g)
    P = np.asarray(P, float)
    sh = P.shape[:-1]
    P = P.reshape(-1, 3)
    out = np.empty(len(P))
    f = g
    with np.errstate(invalid="ignore"):
        u = (P - og) / self.cell
        i0 = np.floor(np.where(np.isfinite(u), u, -1.0)).astype(np.int64)
    inside = np.all((i0 >= 0) & (i0 < shape_g - 1), axis=1)
    if (~inside).any():
        q = P[~inside]
        d = np.linalg.norm(np.maximum(np.maximum(og - q, q - hi_g), 0.0), axis=1)
        out[~inside] = d + border_lb
    if inside.any():
        ii = i0[inside]
        t = u[inside] - ii
        x, y, z = ii[:, 0], ii[:, 1], ii[:, 2]
        tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
        c00 = f[x, y, z] * (1 - tx) + f[x + 1, y, z] * tx
        c01 = f[x, y, z + 1] * (1 - tx) + f[x + 1, y, z + 1] * tx
        c10 = f[x, y + 1, z] * (1 - tx) + f[x + 1, y + 1, z] * tx
        c11 = f[x, y + 1, z + 1] * (1 - tx) + f[x + 1, y + 1, z + 1] * tx
        v = (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz
        err = self.cell * np.sqrt((t * (1 - t)).sum(axis=1))
        out[inside] = np.where(hot[x, y, z], -self.h, v - err)
    return out.reshape(sh)


@contextlib.contextmanager
def reference_lower_bound():
    """The d35eadd stone lower bound in place of the current one (also used by the replay scripts)."""
    keep = SG.StockModel.__dict__["_grid_bound"]
    SG.StockModel._grid_bound = _grid_bound_ref
    try:
        yield
    finally:
        SG.StockModel._grid_bound = keep


# ------------------------------------------------------------------------------------------------ fixtures
# EXAMPLE geometry of the test stone (mm; never defaults)
CELL_MM = 2.0
ORIGIN = np.array([-80.0, -80.0, -10.0])
SHAPE = (41, 47, 31)


def _stone(part: bool = False):
    ax = [ORIGIN[d] + np.arange(SHAPE[d]) * CELL_MM for d in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    P = np.stack([X, Y, Z], axis=-1)
    q = np.maximum(np.array([-60.0, -60.0, -10.0]) - P, P - np.array([-20.0, 0.0, 30.0]))
    sdf = np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)
    sph = np.linalg.norm(P - np.array([-40.0, -30.0, 35.0]), axis=-1) - 9.0
    return SG.StockModel(np.minimum(sdf, sph).astype(np.float32), ORIGIN, CELL_MM, 50.0, "test")


def _points(model, rng, n):
    """Points inside, at and beyond the padded grid, on cell planes, and not numbers."""
    lo, hi = model.origin_g, model.hi_g
    P = rng.uniform(lo - 30.0, hi + 30.0, (n, 3))
    k = rng.integers(0, n, n // 8)
    P[k] = model.origin_g + rng.integers(0, model.shape_g, (len(k), 3)) * model.cell     # on the nodes
    k = rng.integers(0, n, n // 16)
    P[k, rng.integers(0, 3, len(k))] = (lo + (model.shape_g - 1) * model.cell)[0]       # on the far planes
    P[:5] = [[np.nan, 0, 0], [np.inf, 0, 0], [0, -np.inf, 0], [0, 0, np.nan], [-0.0, -0.0, -0.0]]
    return P


def test_grid_bound_bits_on_random_and_edge_points():
    model = _stone()
    rng = np.random.default_rng(3)
    for n in (0, 1, 7, 4000):
        P = _points(model, rng, max(n, 6))[:n] if n else np.zeros((0, 3))
        for g, hot, blb in ((model.g, model.hot, model.border_lb),):
            assert _bits(model._grid_bound(P, g, hot, blb), _grid_bound_ref(model, P, g, hot, blb))
    # all inside (the path without the mask) and a (k, m, 3) batch
    P = rng.uniform(model.origin_g + 1.0, model.hi_g - 1.0, (50, 13, 3))
    assert _bits(model._grid_bound(P, model.g, model.hot, model.border_lb),
                 _grid_bound_ref(model, P, model.g, model.hot, model.border_lb))


def test_grid_bound_bits_on_other_grids_and_frames():
    """Any grid and frame (the part grid, the excess grid's own frame): random float32 values, random hot cells."""
    model = _stone()
    rng = np.random.default_rng(5)
    for shape, og in (((9, 12, 7), np.array([1.5, -3.0, 2.25])), ((30, 5, 18), np.array([-100.0, 40.0, 0.0]))):
        g = rng.normal(5.0, 20.0, shape).astype(np.float32)
        g[rng.random(shape) < 0.01] = np.inf
        hot = rng.random(tuple(s - 1 for s in shape)) < 0.2
        shp = np.array(shape)
        frame = (og, shp, og + (shp - 1) * model.cell)
        P = rng.uniform(og - 10.0, frame[2] + 10.0, (5000, 3))
        P[::97] = og + rng.integers(0, shp, (len(P[::97]), 3)) * model.cell
        assert _bits(model._grid_bound(P, g, hot, 1.25, frame), _grid_bound_ref(model, P, g, hot, 1.25, frame))
        Pin = rng.uniform(og, frame[2] - 1e-9, (777, 3))
        assert _bits(model._grid_bound(Pin, g, hot, 1.25, frame), _grid_bound_ref(model, Pin, g, hot, 1.25, frame))


def test_grid_bound_numpy_fallback_and_core_threads(monkeypatch):
    """The numpy path (no core, or LITHOCAM_STONE_BOUND_CORE=0) gives the reference bits; the compiled one gives them
    for every thread count."""
    model = _stone()
    rng = np.random.default_rng(6)
    P = _points(model, rng, 60000)
    ref = _grid_bound_ref(model, P, model.g, model.hot, model.border_lb)
    fn = SG._core_grid_bound()
    if fn is not None:
        for th in (1, 3, 8):
            monkeypatch.setattr(SG, "_bound_threads", lambda n, th=th: th)
            assert _bits(model._grid_bound(P, model.g, model.hot, model.border_lb), ref)
    monkeypatch.setenv("LITHOCAM_STONE_BOUND_CORE", "0")
    assert SG._core_grid_bound() is None
    assert _bits(model._grid_bound(P, model.g, model.hot, model.border_lb), ref)


def test_lower_bound_bits_with_need():
    model = _stone()
    rng = np.random.default_rng(4)
    P = _points(model, rng, 3000).reshape(100, 30, 3)
    need = rng.uniform(-5.0, 40.0, (100, 30))
    new = [model.lower_bound(P), model.lower_bound(P, need)]
    with reference_lower_bound():
        ref = [model.lower_bound(P), model.lower_bound(P, need)]
    assert all(_bits(a, b) for a, b in zip(new, ref))
    assert np.isnan(ref[0]).any() and np.isinf(ref[0]).any() and (ref[0] < 0).any() and (ref[0] > 20).any()


# ------------------------------------------------------------------------------------------------ cylinder reads
def _big_stone():
    """A 2 mm stone with a block, a thin fin and a ball (the cut-check test's stone)."""
    origin, shape, cell = np.array([-80.0, -80.0, -10.0]), (81, 81, 61), 2.0
    ax = [origin[d] + np.arange(shape[d]) * cell for d in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    P = np.stack([X, Y, Z], axis=-1)

    def box(lo, hi):
        q = np.maximum(np.asarray(lo, float) - P, P - np.asarray(hi, float))
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)
    sdf = np.minimum(box([-50, -50, -10], [50, 50, 40]), box([20, -1, 40], [23, 1, 75]))
    sph = np.linalg.norm(P - np.array([-30.0, 30.0, 40.0]), axis=-1) - 18.0
    return SG.StockModel(np.minimum(sdf, sph).astype(np.float32), origin, cell, 200.0, "test")


def _cylinders(seed, m):
    rng = np.random.default_rng(seed)
    tips = np.column_stack([rng.uniform(-110, 110, m), rng.uniform(-110, 110, m), rng.uniform(-40, 140, m)])
    axes = rng.normal(0, 1, (m, 3)) * rng.uniform(0.5, 2.0, (m, 1))
    axes[:40] = [0.0, 0.0, 1.0]                                  # upright bodies over the block top (flat contact)
    axes[40:60] = [1.0, 0.0, 0.0]
    r = rng.uniform(1.0, 80.0, m)
    t0 = rng.uniform(0.0, 60.0, m)
    t1 = t0 + rng.uniform(0.0, 330.0, m)
    reach = rng.uniform(1.0, 12.0, m)
    tips[-3:] = [[np.nan, 0, 0], [0.0, 0.0, 300.0], [-60.0, 60.0, 39.0]]   # not a number, far, against the ball
    return tips, axes, r, t0, t1, reach


def test_cylinder_gaps_compiled_culling_same_bits(monkeypatch):
    """The compiled candidate culling gives the values of the numpy block culling (d35eadd) and of cylinder_gap,
    bit for bit, for every thread count."""
    if SG._core_cyl_candidates() is None:
        pytest.skip("the core has no cylinder_candidates")
    model = _big_stone()
    tips, axes, r, t0, t1, reach = _cylinders(8, 2500)
    new = SG.cylinder_gaps(model, tips, axes, r, t0, t1, reach)
    monkeypatch.setattr(SG, "_cyl_threads", lambda n: 7)
    new7 = SG.cylinder_gaps(model, tips, axes, r, t0, t1, reach)
    monkeypatch.setenv("LITHOCAM_CYL_CORE", "0")
    ref_cull = SG.cylinder_gaps(model, tips, axes, r, t0, t1, reach)        # numpy culling, screened rows
    monkeypatch.setattr(SG, "CUBE_SCREEN", False)
    ref = SG.cylinder_gaps(model, tips, axes, r, t0, t1, reach)             # the d35eadd code path
    one = np.array([SG.cylinder_gap(model, tips[j], axes[j], r[j], t0[j], t1[j], reach[j]) for j in range(len(r))])
    assert _bits(new, ref) and _bits(new7, ref) and _bits(ref_cull, ref) and _bits(ref, one)
    best = reach - model.h
    assert (ref < best).sum() > 500 and (ref < 0).sum() > 100


# ------------------------------------------------------------------------------------------------ a small statue
# What the captured statue station holds, small (the capture is 2.2 GB and outside the repo): a roughed block with a
# statue (a box part) split off under its allowance, the swept boxes of a posted roughing level, the blank clip, and
# a StockGuard with a tool stack on it. EXAMPLE geometry (mm; never defaults).
S_ORIGIN, S_SHAPE, S_CELL = np.array([-50.0, -50.0, -10.0]), (51, 51, 51), 2.0
S_STACK = [("shank", "shank", 5.0, 30.0, 60.0), ("holder", "holder", 12.0, 60.0, 110.0),
           ("spindle", "spindle", 30.0, 110.0, 220.0)]
S_CLEARANCE = {"shank": 1.0, "holder": 2.0, "spindle": 3.0}


def _box_mesh(lo, hi):
    """A closed box mesh (V, F), faces outwards."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    V = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1],
                  [x0, y1, z1]], float)
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7],
                  [2, 7, 6], [3, 0, 4], [3, 4, 7]], np.int64)
    return V, F


def _rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _statue_model(swept=True, cuts=True):
    """The small statue's stone model; swept=False or cuts=False leaves that credit out (the same stone)."""
    from lithocam import statue as S
    ax = [S_ORIGIN[d] + np.arange(S_SHAPE[d]) * S_CELL for d in range(3)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1)

    def box(lo, hi):
        q = np.maximum(np.asarray(lo, float) - P, P - np.asarray(hi, float))
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)
    # the blank [-40, 40]^2 x [0, 80]; the posted level at z 60 cleared x > 20 above it
    sdf = np.minimum(box([-40, -40, 0], [40, 40, 60]), box([-40, -40, 60], [20, 40, 80])).astype(np.float32)
    g2 = S.Grid2(np.array([-50.0, -50.0]), S_CELL, (51, 51))
    mask = np.zeros((51, 51), bool)
    mask[37:46, 5:46] = True                                   # x 24..40, y -40..40
    boxes = S.SweptBoxes(g2, 2, [(60.0, mask)], 5.0, 20.0)
    # a second setup turned 30 deg about z (its own frame: rows along its x'), a level at z' 70
    mask2 = np.zeros((51, 51), bool)
    mask2[30:44, 10:40] = True
    boxes2 = S.SweptBoxes(g2, 2, [(70.0, mask2)], 4.0, 15.0)
    assert boxes.ok and boxes2.ok
    blank = _box_mesh([-40, -40, 0], [40, 40, 80])
    fc = None
    if cuts:                                                   # the joined free cubes of the posted level's pieces
        pieces = [[24.0, y, 60.0, 40.0, y, 60.0] for y in np.arange(-36.0, 37.0, 4.0)]
        fc = SG.FreeCubes(SG.cut_solids([(np.eye(3), [60.0], pieces, [])], 5.0, 20.0, 0.0, 0.5), blank)
        assert fc.ok
    m = SG.StockModel(sdf, S_ORIGIN, S_CELL, 3.0, "a small statue", part=_box_mesh([-15, -15, 0], [15, 15, 50]),
                      allowance=2.0, swept=[(np.eye(3), boxes), (_rot_z(30.0), boxes2)] if swept else [],
                      cuts=fc, blank=SG.BlankClip(*blank))
    assert m.part is not None and m.blank is not None
    return m


class _StatueRobot:
    dof = 6

    def tcp_many(self, Q):
        Q = np.asarray(Q, float).reshape(-1, 6)
        T = np.tile(np.eye(4), (len(Q), 1, 1))
        T[:, :3, :3] = SO._rotmat(Q[:, 3:])
        T[:, :3, 3] = Q[:, :3]
        return T


@pytest.fixture(scope="module")
def statue():
    m = _statue_model()
    return m, SG.StockGuard(None, _StatueRobot(), np.eye(4), np.eye(4), 0.0, m, S_STACK, S_CLEARANCE)


def _statue_points(m, seed):
    rng = np.random.default_rng(seed)
    P = np.vstack([_points(m, rng, 6000), rng.uniform([-45, -45, -5], [45, 45, 90], (6000, 3))])
    return P, rng.uniform(-5.0, 40.0, len(P))


def test_small_statue_lower_bounds_same_bits(statue):
    """As test_statue_station_lower_bounds_same_bits on the small statue: _lower_bound with the part split off, the
    swept boxes of two setups (one turned) and lower_bound with the joined free cubes and the blank, with and
    without need, the compiled grid bound against the d35eadd one."""
    m, _ = statue
    P, need = _statue_points(m, 12)
    new = [m._lower_bound(P), m._lower_bound(P, need), m.lower_bound(P, need)]
    with reference_lower_bound():
        ref = [m._lower_bound(P), m._lower_bound(P, need), m.lower_bound(P, need)]
    assert all(_bits(a, b) for a, b in zip(new, ref))
    # the cases are there: inside the stone, the part's exact read, the swept boxes, the credits raise bounds
    r = ref[1]
    assert (r < 0).sum() > 100 and (r > 20).sum() > 100
    assert (ref[1] > ref[0]).sum() > 50 and (ref[2] > ref[1]).sum() > 50


def test_small_statue_each_credit_raises_bounds_on_its_own():
    """The swept boxes (each setup) and the joined free cubes each raise bounds the others do not: the fixture reads
    every credit (a credit left out of _lower_bound or lower_bound changes these counts)."""
    full = _statue_model()
    P, need = _statue_points(full, 12)
    no_swept = _statue_model(swept=False)
    no_cuts = _statue_model(cuts=False)
    a, b = full._lower_bound(P, need), no_swept._lower_bound(P, need)
    assert (a > b).sum() > 50 and not (a < b).any()                       # the swept boxes alone
    turned = _statue_model()
    turned.swept = turned.swept[:1]                                        # the turned setup left out
    assert (a > turned._lower_bound(P, need)).sum() > 10
    c, d = full.lower_bound(P, need), no_cuts.lower_bound(P, need)
    # the free cubes alone decide points (bound >= need) the model without them leaves undecided; none the other way
    # (a credit is asked only below need, so values above need may differ: the verdicts are what must hold)
    assert ((c >= need) & ~(d >= need)).sum() > 20 and not ((d >= need) & ~(c >= need)).any()


def _statue_moves(seed, m):
    """Short joint moves of the tool over the block top, the cleared level and the statue's top, the table turning."""
    rng = np.random.default_rng(seed)
    tip = np.column_stack([rng.uniform(-45, 45, m), rng.uniform(-45, 45, m), rng.uniform(45, 100, m)]) / 1000.0
    rv = np.column_stack([np.full(m, np.pi), np.zeros(m), np.zeros(m)]) + rng.normal(0, 0.2, (m, 3))
    QA = np.hstack([tip, rv])
    d = np.hstack([rng.normal(0, 4.0, (m, 3)) / 1000.0, rng.normal(0, np.radians(3.0), (m, 3))])
    EA = rng.uniform(-0.3, 0.3, m)
    return QA, QA + d, EA, EA + rng.normal(0, 0.05, m)


def test_small_statue_move_checks_same_verdicts(statue, monkeypatch):
    """As test_statue_station_move_checks_same_verdicts on the small statue: joint and cut move checks of the stone
    guard (CutterGuard._moves_hit sampling) with the table turning, and the body gaps, the same verdicts and bits
    with the d35eadd culling and grid bound."""
    _, g = statue
    QA, QB, EA, EB = _statue_moves(13, 300)
    tips, axes = g._part_poses_many(g.robot.tcp_many(QA), EA)

    def run():
        return [np.asarray(g.joint_moves_hit(QA, QB, EA, EB), bool), np.asarray(g.cut_moves_hit(QA, QB, EA, EB), bool),
                g.body_gaps(tips, axes)]
    new = run()
    monkeypatch.setenv("LITHOCAM_CYL_CORE", "0")
    monkeypatch.setattr(SG, "CUBE_SCREEN", False)
    with reference_lower_bound():
        ref = run()
    assert all(np.array_equal(a, b) for a, b in zip(new[:2], ref[:2])) and _bits(new[2], ref[2])
    for v in ref[:2]:
        assert 0 < v.sum() < len(v), v.sum()                         # both verdicts occur
    assert (ref[2] < 0).any() and (ref[2] > 0).any()


# ------------------------------------------------------------------------------------------------ station replay
def _rebuild(mod, qual, d):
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


def _load_models(cap):
    out = {}
    for p in glob.glob(os.path.join(cap, "model_*.pkl")):
        with open(p, "rb") as f:
            out[int(os.path.basename(p)[6:-4])] = _Unpickler(f).load()
    return out


@pytest.mark.skipif(not os.environ.get("LITHOCAM_SPEED_CAPTURE"), reason="no captured statue station calls")
def test_statue_station_lower_bounds_same_bits():
    cap = os.environ["LITHOCAM_SPEED_CAPTURE"]
    models = _load_models(cap)
    with open(os.path.join(cap, "lb_calls.pkl"), "rb") as f:
        calls = [c for c in pickle.load(f) if c["model"] in models]
    assert calls
    new = [models[c["model"]]._lower_bound(c["P"], c["need"]) for c in calls]
    with reference_lower_bound():
        ref = [models[c["model"]]._lower_bound(c["P"], c["need"]) for c in calls]
    assert all(_bits(a, b) for a, b in zip(new, ref))
    assert all(_bits(np.asarray(a, float), np.asarray(c["out"], float)) for a, c in zip(ref, calls))


@pytest.mark.skipif(not os.environ.get("LITHOCAM_SPEED_CAPTURE"), reason="no captured statue station calls")
def test_statue_station_move_checks_same_verdicts(monkeypatch):
    """The captured move checks of both guards: the same verdicts with the d35eadd culling and grid bound, and as
    captured."""
    cap = os.environ["LITHOCAM_SPEED_CAPTURE"]
    gs = {}
    for p in glob.glob(os.path.join(cap, "guard_*.pkl")):
        with open(p, "rb") as f:
            mod, name, d = _Unpickler(f).load()
        g = object.__new__(getattr(importlib.import_module(mod), name))
        g.__dict__.update(d)
        if isinstance(g, SG.StockGuard):
            g._cg = SO.CutterGuard
        gs[int(os.path.basename(p)[6:-4])] = g
    with open(os.path.join(cap, "mv_calls.pkl"), "rb") as f:
        calls = [c for c in pickle.load(f) if c["guard"] in gs]
    assert calls

    def run():
        return [np.asarray(getattr(gs[c["guard"]], c["fn"])(*c["args"], **c["kw"]), bool) for c in calls]
    new = run()
    monkeypatch.setenv("LITHOCAM_CYL_CORE", "0")
    monkeypatch.setattr(SG, "CUBE_SCREEN", False)
    with reference_lower_bound():
        ref = run()
    assert all(np.array_equal(a, b) for a, b in zip(new, ref))
    assert all(np.array_equal(a, c["out"]) for a, c in zip(ref, calls))
