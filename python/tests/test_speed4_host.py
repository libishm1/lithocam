# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""dev/speed4 (2026-11-21): host-side speed-ups with the same bits as before.

* fastnp.unique and fastnp.scatter_add against np.unique and np.add.at.
* statue.occupancy (crossing toggles and a running parity) against the searchsorted scan (`_occupancy_scan`).
* finestock.resample (separable, blocked, threaded) against the per-slice resample (`_resample_slices`).
* statue.mesh_edges (1-D key), statue.curvature and statue.vertex_normals (bincount sums, the edge table shared)
  against the code before the change (copied below), and edgedetect.detect with the old functions patched in.

Each item: (a) bit-for-bit equality, (b) determinism (also across thread counts), (d) a speed guard that compares the
old and the new path in the same test (new not slower than old, best of 3 interleaved; never an absolute time). These
are CPU paths with no GPU variant, so there is no CPU-fallback case (c).
"""
import time

import numpy as np
import pytest

from lithocam import edgedetect as ED
from lithocam import fastnp
from lithocam import finestock as FS
from lithocam import statue as S
from lithocam.sdfstock import SdfStock


# ---------------------------------------------------------------- references: the code before the change
def _vertex_normals_ref(V, F):
    A = V[F]
    c = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    N = np.zeros_like(V, dtype=float)
    for k in range(3):
        np.add.at(N, F[:, k], c)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)


def _curvature_ref(V, F, VN=None):
    V = np.asarray(V, float)
    VN = _vertex_normals_ref(V, F) if VN is None else VN
    E = S._mesh_edges_rows(F)
    E = np.vstack([E, E[:, ::-1]])
    i, j = E[:, 0], E[:, 1]
    t1 = S._perp(VN)
    t2 = np.cross(VN, t1)
    e = V[j] - V[i]
    dn = VN[j] - VN[i]
    ex, ey = np.einsum("ij,ij->i", e, t1[i]), np.einsum("ij,ij->i", e, t2[i])
    nx, ny = np.einsum("ij,ij->i", dn, t1[i]), np.einsum("ij,ij->i", dn, t2[i])
    ATA = np.zeros((len(V), 3, 3))
    ATb = np.zeros((len(V), 3))
    r1 = np.stack([ex, ey, np.zeros_like(ex)], 1)
    r2 = np.stack([np.zeros_like(ex), ex, ey], 1)
    np.add.at(ATA, i, r1[:, :, None] * r1[:, None, :] + r2[:, :, None] * r2[:, None, :])
    np.add.at(ATb, i, r1 * nx[:, None] + r2 * ny[:, None])
    scale = np.trace(ATA, axis1=1, axis2=2)[:, None, None]
    sol = np.linalg.solve(ATA + 1e-9 * np.maximum(scale, 1e-12) * np.eye(3)[None], ATb[:, :, None])[:, :, 0]
    a, b, c = sol[:, 0], sol[:, 1], sol[:, 2]
    tr, det = a + c, a * c - b * b
    disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0.0))
    kmax, kmin = tr / 2 + disc, tr / 2 - disc
    vx = np.where(np.abs(b) > 1e-12, kmax - c, np.where(a >= c, 1.0, 0.0))
    vy = np.where(np.abs(b) > 1e-12, b, np.where(a >= c, 0.0, 1.0))
    ln = np.maximum(np.hypot(vx, vy), 1e-30)
    dmax = (vx / ln)[:, None] * t1 + (vy / ln)[:, None] * t2
    dmin = np.cross(VN, dmax)
    return kmax, kmin, dmax, dmin


def _bits(a):
    a = np.ascontiguousarray(a)
    return a.view(np.uint8) if a.dtype != bool else a


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(_bits(a), _bits(b))


def _best(fn, n=3):
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return min(t)


def _interleaved(old, new, n=3):
    """Best time of each over n interleaved runs (old, new, old, new, ...): both see the same machine load."""
    to, tn = [], []
    for _ in range(n):
        to.append(_best(old, 1))
        tn.append(_best(new, 1))
    return min(to), min(tn)


# ---------------------------------------------------------------- meshes
def _sphere(level=3, r=40.0, c=(3.3, -7.1, 52.9)):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
                  (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
                  (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
                  (6, 2, 10), (8, 6, 7), (9, 8, 1)], np.int64)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    for _ in range(level):
        e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        uk, inv = np.unique(e[:, 0] * len(V) + e[:, 1], return_inverse=True)
        M = V[uk // len(V)] + V[uk % len(V)]
        M /= np.linalg.norm(M, axis=1, keepdims=True)
        mid = len(V) + inv.reshape(3, -1).T
        V = np.vstack([V, M])
        ab, bc, ca = mid[:, 0], mid[:, 1], mid[:, 2]
        F = np.concatenate([np.c_[F[:, 0], ab, ca], np.c_[F[:, 1], bc, ab], np.c_[F[:, 2], ca, bc], np.c_[ab, bc, ca]])
    rng = np.random.default_rng(7)
    rad = r * (1 + 0.15 * np.sin(3 * V[:, 0]) * np.cos(2 * V[:, 1])) + rng.uniform(-0.05, 0.05, len(V))
    return V * rad[:, None] + np.asarray(c), F


def _box(lo, hi):
    """A closed axis-aligned box (12 triangles, outward)."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    V = np.array([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                  (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], float)
    F = np.array([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
                  (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)], np.int64)
    return V, F


def _padma(n=160):
    """The shipped Padma relief (examples/data/padma_relief.npz) resampled to n x n vertices, as the edge-detection
    profile (outputs 2026-11-21 edge_detect/scripts/profile_1m.py) at a smaller n."""
    from pathlib import Path
    d = np.load(Path(__file__).resolve().parents[2] / "examples" / "data" / "padma_relief.npz")
    Z = d["heights"].astype(float) * float(d["z_scale_mm"])
    u = np.linspace(0, Z.shape[0] - 1, n)
    i0 = np.floor(u).astype(int).clip(0, Z.shape[0] - 2)
    f = u - i0
    A = Z[i0] * (1 - f)[:, None] + Z[i0 + 1] * f[:, None]
    ZZ = A[:, i0] * (1 - f)[None, :] + A[:, i0 + 1] * f[None, :]
    ny, nx = ZZ.shape
    X, Y = np.meshgrid(np.linspace(0, float(d["width_mm"]), nx), np.linspace(0, float(d["height_mm"]), ny))
    V = np.c_[X.ravel(), Y.ravel(), ZZ.ravel()]
    i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    return V, np.r_[np.c_[i, i + 1, i + nx + 1], np.c_[i, i + nx + 1, i + nx]]


def _relief(n=120, seed=3):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 200, n)
    X, Y = np.meshgrid(x, x)
    Z = 8 * np.sin(X / 13) * np.cos(Y / 17) + 4 * np.exp(-((X - 90) ** 2 + (Y - 110) ** 2) / 300) \
        + rng.uniform(-0.02, 0.02, X.shape)
    V = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()
    F = np.r_[np.c_[i, i + 1, i + n + 1], np.c_[i, i + n + 1, i + n]]
    return V, F


# ---------------------------------------------------------------- fastnp
@pytest.mark.parametrize("n", [0, 1, 7, 50_000])
def test_fastnp_unique_equals_numpy(n):
    rng = np.random.default_rng(n)
    for a in (rng.integers(-1000, 1000, n), rng.integers(0, 2 ** 40, n), rng.integers(0, 5, (n, 3)).astype(np.int32)):
        assert _same(fastnp.unique(a), np.unique(a))
        u, inv = fastnp.unique(a, return_inverse=True)
        u2, inv2 = np.unique(a.ravel(), return_inverse=True)
        assert _same(u, u2) and np.array_equal(inv, inv2.reshape(-1))
        u, c = fastnp.unique(a, return_counts=True)
        u2, c2 = np.unique(a, return_counts=True)
        assert _same(u, u2) and np.array_equal(c, c2)
        u, inv, c = fastnp.unique(a, return_inverse=True, return_counts=True)
        u2, inv2, c2 = np.unique(a.ravel(), return_inverse=True, return_counts=True)
        assert _same(u, u2) and np.array_equal(inv, inv2.reshape(-1)) and np.array_equal(c, c2)


def test_fastnp_scatter_add_equals_add_at():
    rng = np.random.default_rng(11)
    n, m = 1000, 40_000
    idx = rng.integers(0, n, m)
    for shape in ((m,), (m, 3), (m, 3, 3)):
        vals = rng.normal(size=shape) * 10.0 ** rng.integers(-8, 9, shape)     # a wide dynamic range: order matters
        ref = np.zeros((n,) + shape[1:])
        np.add.at(ref, idx, vals)
        assert _same(fastnp.scatter_add(n, idx, vals), ref)
    with pytest.raises(IndexError):
        fastnp.scatter_add(3, np.array([0, 3]), np.ones(2))


# ---------------------------------------------------------------- occupancy (fine stock, mesh_field)
@pytest.mark.parametrize("cell,shift", [(1.0, (0.0, 0.0, 0.0)), (0.7, (0.31, -0.17, 0.05)), (2.0, (0.5, 0.5, 0.5))])
def test_occupancy_equals_scan_sphere(cell, shift):
    V, F = _sphere(3)
    lo = V.min(0) - 3 * cell + np.asarray(shift)
    shape = tuple(int(np.ceil((V.max(0)[k] - lo[k]) / cell)) + 4 for k in range(3))
    a = S.occupancy(V, F, lo, cell, shape)
    b = S._occupancy_scan(V, F, lo, cell, shape)
    assert a.shape == b.shape and a.dtype == b.dtype == bool
    assert np.array_equal(a, b) and 0 < int(a.sum()) < a.size


def test_occupancy_equals_scan_on_grid_planes():
    """Box faces exactly on voxel-centre planes (crossing keys equal to sample keys) and a box poking out of the
    grid: the ties and the clipping decide as in the scan."""
    for lo_b, hi_b in (((2.0, 3.0, 4.0), (9.0, 11.0, 7.0)), ((-3.0, 2.5, 1.0), (6.5, 30.0, 5.0))):
        V, F = _box(lo_b, hi_b)
        for axis_shift in (0.0, 1e-13, -1e-13):
            o = np.array([0.0, 0.0, axis_shift])
            a = S.occupancy(V, F, o, 1.0, (12, 14, 10))
            b = S._occupancy_scan(V, F, o, 1.0, (12, 14, 10))
            assert np.array_equal(a, b)


def test_occupancy_deterministic_and_matches_mesh_field():
    V, F = _sphere(2)
    lo = V.min(0) - 2.0
    shape = (60, 60, 60)
    a = S.occupancy(V, F, lo, 1.5, shape)
    assert np.array_equal(a, S.occupancy(V, F, lo, 1.5, shape))
    f = S.mesh_field(V, F, 2.0, 6.0)
    assert np.array_equal(f.occ, S._occupancy_scan(V, F, f.origin, 2.0, f.occ.shape))


def test_occupancy_not_slower_than_scan():
    V, F = _sphere(4)
    lo = V.min(0) - 2.0
    shape = (110, 110, 110)                          # 1.3 M voxels
    told, tnew = _interleaved(lambda: S._occupancy_scan(V, F, lo, 0.8, shape),
                              lambda: S.occupancy(V, F, lo, 0.8, shape))
    assert tnew <= told, (told, tnew)


# ---------------------------------------------------------------- resample (fine stock start)
def _rough(seed=5, cell=6.0, shape=(30, 26, 34), origin=(-80.3, -60.9, 12.2)):
    rng = np.random.default_rng(seed)
    src = SdfStock(rng.uniform(-18, 18, shape).astype(np.float32), np.asarray(origin, float), cell, 3.0)
    return src


@pytest.mark.parametrize("cell,origin,shape", [(1.0, (-70.0, -55.0, 20.0), (90, 80, 100)),
                                               (0.5, (-95.25, -70.5, 0.75), (60, 70, 50)),       # partly outside
                                               (1.3, (-10.0, -10.0, 100.0), (40, 30, 70))])
def test_resample_equals_slices(cell, origin, shape, monkeypatch):
    src = _rough()
    a = SdfStock(np.zeros(shape, np.float32), np.asarray(origin, float), cell, 3.0)
    b = SdfStock(np.zeros(shape, np.float32), np.asarray(origin, float), cell, 3.0)
    FS._resample_slices(src, a)
    monkeypatch.setattr(FS, "RESAMPLE_BLOCK", 7_000)            # several blocks
    FS.resample(src, b)
    assert _same(a.sdf, b.sdf)


def test_resample_same_for_any_thread_count(monkeypatch):
    src = _rough(seed=9)
    out = []
    for nt in ("1", "3", "0"):
        monkeypatch.setenv("LITHOCAM_THREADS", nt)
        monkeypatch.setattr(FS, "RESAMPLE_BLOCK", 20_000)
        st = SdfStock(np.zeros((70, 60, 80), np.float32), np.array([-60.0, -50.0, 30.0]), 1.0, 3.0)
        out.append(FS.resample(src, st).sdf)
    assert _same(out[0], out[1]) and _same(out[0], out[2])


def test_resample_not_slower_than_slices():
    src = _rough(seed=2)

    def mk():
        return SdfStock(np.zeros((110, 100, 120), np.float32), np.array([-75.0, -55.0, 15.0]), 1.0, 3.0)
    told, tnew = _interleaved(lambda: FS._resample_slices(src, mk()), lambda: FS.resample(src, mk()))
    assert tnew <= told, (told, tnew)


# ---------------------------------------------------------------- edges, curvature, edge detection
@pytest.mark.parametrize("dtype", [np.int64, np.int32])
def test_mesh_edges_equals_rows(dtype):
    V, F = _sphere(3)
    F = F.astype(dtype)
    a, b = S.mesh_edges(F), S._mesh_edges_rows(F)
    assert _same(a, b)
    rng = np.random.default_rng(1)
    G = rng.integers(0, 300, (2000, 3)).astype(dtype)            # not a manifold, repeated and degenerate edges
    assert _same(S.mesh_edges(G), S._mesh_edges_rows(G))


def test_vertex_normals_and_curvature_equal_reference():
    for V, F in (_sphere(3), _relief(80)):
        assert _same(S.vertex_normals(V, F), _vertex_normals_ref(V, F))
        for a, b in zip(S.curvature(V, F), _curvature_ref(V, F)):
            assert _same(a, b)
        VN = S.vertex_normals(V, F)
        for a, b in zip(S.curvature(V, F, VN, E=S.mesh_edges(F)), _curvature_ref(V, F, VN)):
            assert _same(a, b)


def _chains_same(e1, e2):
    if len(e1.chains) != len(e2.chains):
        return False
    for a, b in zip(e1.chains, e2.chains):
        if (a.id, a.kind, a.closed) != (b.id, b.kind, b.closed):
            return False
        for f in ("points", "tangents", "normal_left", "normal_right", "vertices"):
            if not _same(getattr(a, f), getattr(b, f)):
                return False
        if (a.length, a.angle_deg, a.extra) != (b.length, b.angle_deg, b.extra):
            return False
    return True


def test_feature_lines_and_detect_equal_reference(monkeypatch):
    V, F = _padma(160)
    new_lines = S.feature_lines(V, F, min_curvature=0.05, min_length=3.0)
    new_es = ED.detect(V, F)
    assert new_lines and any(c.kind in ("ridge", "valley") for c in new_es.chains)
    monkeypatch.setattr(S, "mesh_edges", S._mesh_edges_rows)
    monkeypatch.setattr(S, "curvature", lambda V_, F_, VN=None, E=None: _curvature_ref(V_, F_, VN))
    monkeypatch.setattr(S, "vertex_normals", _vertex_normals_ref)
    old_lines = S.feature_lines(V, F, min_curvature=0.05, min_length=3.0)
    assert len(old_lines) == len(new_lines)
    for a, b in zip(old_lines, new_lines):
        assert a.kind == b.kind and all(_same(getattr(a, f), getattr(b, f))
                                        for f in ("vertices", "points", "normals", "strength"))
    old_es = ED.detect(V, F)
    assert _chains_same(old_es, new_es)
    assert [g.id for g in old_es.groups] == [g.id for g in new_es.groups]
    assert (old_es.face_group is None and new_es.face_group is None) or _same(old_es.face_group, new_es.face_group)


def test_detect_deterministic():
    V, F = _padma(120)
    assert _chains_same(ED.detect(V, F), ED.detect(V, F))


def test_edges_and_curvature_not_slower_than_reference():
    V, F = _relief(260)                                         # 134 k triangles
    told, tnew = _interleaved(lambda: S._mesh_edges_rows(F), lambda: S.mesh_edges(F))
    assert tnew <= told, ("mesh_edges", told, tnew)
    told, tnew = _interleaved(lambda: _curvature_ref(V, F), lambda: S.curvature(V, F))
    assert tnew <= told, ("curvature", told, tnew)
