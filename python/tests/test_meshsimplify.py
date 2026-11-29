# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""meshsimplify: measured, error-bounded simplification (meshoptimizer through the optional _lithocam_meshopt module).

Analytic shapes (sphere, a box with creases, a thin wall), determinism, scale invariance, the measured bound against
the stated target and float margin, the statue.decimate switch, and the fallback when the module is absent. Tests of
the meshoptimizer backend skip when the module is not built (bindings/CMakeLists.txt, LITHOCAM_MESHOPT_DIR)."""
import numpy as np
import pytest

pytest.importorskip("manifold3d")

from lithocam import meshsimplify as MS  # noqa: E402
from lithocam import statue as S  # noqa: E402

needs_module = pytest.mark.skipif(not MS.available(), reason=MS.NOT_BUILT)


def icosphere(level, r=1.0):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
                  (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], dtype=float)
    F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
                  (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
                  (6, 2, 10), (8, 6, 7), (9, 8, 1)], dtype=np.int64)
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
    return V * r, F


def grid_box(size=(10.0, 10.0, 10.0), n=8):
    """Closed box [0, size], each face an n x n grid of quads split into triangles, outward normals."""
    idx, V, F = {}, [], []

    def vid(p):
        k = tuple(np.round(p, 9))
        if k not in idx:
            idx[k] = len(V)
            V.append(p)
        return idx[k]

    size = np.asarray(size, dtype=float)
    for ax in range(3):
        for hi in (0, 1):
            u, v = [a for a in range(3) if a != ax]
            for i in range(n):
                for j in range(n):
                    q = []
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = np.zeros(3)
                        p[ax] = size[ax] * hi
                        p[u] = size[u] * (i + di) / n
                        p[v] = size[v] * (j + dj) / n
                        q.append(vid(p))
                    a, b, c, d = q
                    tris = [(a, b, c), (a, c, d)]
                    nrm = np.cross(V[b] - V[a], V[c] - V[a])
                    want = 1.0 if hi else -1.0
                    if np.sign(nrm[ax]) != want:
                        tris = [(a, c, b), (a, d, c)]
                    F += tris
    return np.array(V), np.array(F, dtype=np.int64)


def volume(V, F):
    return float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0)


# ---------------------------------------------------------------- measurement (no module needed)
def test_measure_self_and_shrunk_copy():
    V, F = icosphere(2, 50.0)
    d = MS.measure(V, F, V, F, samples=3000)
    assert d.max_mm < 1e-9 and d.inside_mm < 1e-9 and d.signed_input and d.signed_output
    d = MS.measure(V, F, 0.99 * V, F, samples=3000)           # a copy 1 % smaller: 0.5 mm inside, nothing outside
    assert d.forward_max_mm == pytest.approx(0.5, abs=1e-9)
    assert 0.45 < d.backward_max_mm <= 0.5 + 1e-9
    assert d.inside_mm == pytest.approx(0.5, abs=1e-9) and d.outside_mm == 0.0
    d = MS.measure(V, F, 1.01 * V, F, samples=3000)           # 1 % larger: outside, not inside
    assert d.outside_mm == pytest.approx(0.5, abs=1e-9) and d.inside_mm == 0.0


def test_closed_oriented():
    V, F = grid_box(n=2)
    assert MS.closed_oriented(F)
    assert not MS.closed_oriented(F[1:])                        # a hole
    G = F.copy()
    G[0] = G[0, ::-1]
    assert not MS.closed_oriented(G)                            # one face flipped


@needs_module
def test_kernel_matches_numpy():
    V, F = icosphere(3, 20.0)
    rng = np.random.default_rng(7)
    P = rng.normal(size=(400, 3)) * 15.0
    d1, f1, W1 = MS.closest(V, F, P)
    d2, f2, W2 = MS._closest_numpy(V, F, P)
    assert np.allclose(d1, d2, atol=1e-9)
    Q1 = np.einsum("ij,ijk->ik", W1, V[F[f1]])
    assert np.allclose(np.linalg.norm(P - Q1, axis=1), d1, atol=1e-9)


# ---------------------------------------------------------------- meshoptimizer backend
@needs_module
@pytest.mark.parametrize("target", [0.3, 0.1, 0.03])
def test_sphere_within_target(target):
    """At 0.03 mm the input's own chord sag (about 0.012 mm) leaves nothing to collapse within the bound, and the
    library's float32 quadric reads collapses there as error 0: the contract must still hold (locks or the input)."""
    V, F = icosphere(5, 50.0)                                   # 20,480 triangles
    r = MS.simplify(V, F, max_dev_mm=target, samples=300_000)
    assert r.backend == "meshoptimizer" and r.ok
    if target >= 0.1:
        assert len(r.F) < 0.4 * len(F)
    else:
        assert len(r.F) <= len(F)
    assert r.closed_out and r.manifold_out
    assert r.deviation.max_mm <= target + r.margin_mm           # the contract
    dense = MS.measure(V, F, r.V, r.F, spacing=target / 10, samples=1_500_000)   # an independent, denser measure
    assert dense.max_mm <= target + r.margin_mm + dense.cover_mm
    assert set(map(tuple, np.round(r.V, 12))) <= set(map(tuple, np.round(V, 12)))   # a subset of the input vertices


@needs_module
def test_box_creases_kept():
    V, F = grid_box((40.0, 30.0, 20.0), n=8)
    r = MS.simplify(V, F, max_dev_mm=0.05)
    assert r.ok and r.closed_out and r.manifold_out
    assert r.deviation.max_mm <= 1e-9 * 70                      # planar faces: no deviation at all
    assert volume(r.V, r.F) == pytest.approx(40 * 30 * 20, rel=1e-12)
    corners = {(x, y, z) for x in (0.0, 40.0) for y in (0.0, 30.0) for z in (0.0, 20.0)}
    assert corners <= set(map(tuple, r.V))
    assert len(r.F) <= 60
    # crease_deg locks every vertex on the 12 box edges: those polylines stay vertex for vertex
    rl = MS.simplify(V, F, max_dev_mm=0.05, crease_deg=30.0)
    on_edge = np.sum(np.isclose(V, 0) | np.isclose(V, [40.0, 30.0, 20.0]), axis=1) >= 2
    assert set(map(tuple, V[on_edge])) <= set(map(tuple, rl.V))
    assert rl.ok and rl.closed_out


@needs_module
@pytest.mark.parametrize("target", [0.1, 0.3, 0.6])
def test_thin_wall_does_not_collapse(target):
    V, F = grid_box((60.0, 40.0, 1.0), n=12)                    # a wall 1 mm thick
    r = MS.simplify(V, F, max_dev_mm=target)
    assert r.ok and r.closed_out and r.manifold_out
    assert volume(r.V, r.F) == pytest.approx(60 * 40 * 1.0, rel=1e-9)
    assert np.isclose(r.V[:, 2], 0).any() and np.isclose(r.V[:, 2], 1).any()


@needs_module
def test_wavy_thin_wall_keeps_thickness():
    """A 1 mm wall with a 2 mm sine ripple on both faces: the two faces stay apart everywhere."""
    V, F = grid_box((60.0, 40.0, 1.0), n=40)
    V = V.copy()
    V[:, 2] += 2.0 * np.sin(2 * np.pi * V[:, 0] / 30.0)
    r = MS.simplify(V, F, max_dev_mm=0.3)
    assert r.ok and r.closed_out and r.manifold_out
    assert volume(r.V, r.F) == pytest.approx(volume(V, F), rel=0.05)
    assert r.deviation.max_mm <= 0.3 + r.margin_mm


@needs_module
def test_open_border_locked():
    V, F = icosphere(4, 30.0)
    keep = (V[F][:, :, 2] > 0).all(axis=1)                      # an open cap: its rim is a border
    F = F[keep]
    used = np.unique(F)
    border = set()
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    k, c = np.unique(e, axis=0, return_counts=True)
    for a, b in k[c == 1]:
        border |= {int(a), int(b)}
    r = MS.simplify(V, F, max_dev_mm=0.5)
    assert r.ok and not r.closed_in
    assert {tuple(V[i]) for i in border} <= set(map(tuple, r.V))
    assert len(r.F) < len(F) and len(used) > len(r.V)


@needs_module
def test_deterministic():
    V, F = icosphere(5, 40.0)
    a = MS.simplify(V, F, max_dev_mm=0.1, samples=300_000)
    b = MS.simplify(V, F, max_dev_mm=0.1, samples=300_000)
    assert np.array_equal(a.V, b.V) and np.array_equal(a.F, b.F)
    assert a.library_error_mm == b.library_error_mm and a.deviation.as_dict() == b.deviation.as_dict()


@needs_module
def test_scale_invariant():
    V, F = icosphere(5, 40.0)
    a = MS.simplify(V, F, rel=0.001, samples=300_000)
    b = MS.simplify(8.0 * V, F, rel=0.001, samples=300_000)                      # a power of two: exact in floating point
    assert np.array_equal(a.F, b.F) and np.array_equal(8.0 * a.V, b.V)
    c = MS.simplify(10.0 * V, F, rel=0.001, samples=300_000)
    assert abs(len(c.F) - len(a.F)) <= 0.02 * len(a.F)
    diag = np.linalg.norm(np.ptp(10.0 * V, axis=0))
    assert c.deviation.max_mm / diag <= 0.001 + MS.FLOAT_MARGIN_REL


def test_no_passing_try_returns_input(monkeypatch):
    """Every try measured above the target: the input comes back, flagged, after max_tries."""
    V, F = icosphere(3, 40.0)
    real = MS._measure

    def too_far(*a, **k):
        d, viol = real(*a, **k)
        d.backward_max_mm = 99.0
        return d, viol

    monkeypatch.setattr(MS, "_measure", too_far)
    with pytest.warns(RuntimeWarning, match="input is returned"):
        r = MS.simplify(V, F, max_dev_mm=0.5, max_tries=3, samples=2000, backend="manifold3d")
    assert r.backend == "none" and r.tries == 3
    assert np.array_equal(r.V, V) and np.array_equal(r.F, F) and r.deviation.max_mm == 0.0


# ---------------------------------------------------------------- statue.decimate switch and the fallback
def test_drop_fins():
    """A back-to-back face pair glued onto a closed mesh is removed; the mesh is closed again and nothing else goes."""
    V, F = icosphere(2, 10.0)
    a, b = F[0, 0], F[0, 1]                                     # an edge of the mesh
    d = int(np.setdiff1d(np.arange(len(V)), F[np.any(np.isin(F, [a, b]), axis=1)].ravel())[0])   # far from it
    G = np.vstack([F, [[a, b, d], [a, d, b]]])                 # a fin hanging on edge (a, b)
    assert not MS.closed_oriented(G)
    assert set(MS._bad_vertices(G, len(V)).tolist()) == {int(a), int(b)}     # edge (a, b) is on four faces
    H = MS._drop_fins(G)
    assert np.array_equal(H, F) and MS.closed_oriented(H)
    assert np.array_equal(MS._drop_fins(F), F)


STATUE_GLB = S.cache_dir() / "si_washington" / "george-washington-greenough-150k-4096.glb"


@needs_module
@pytest.mark.skipif(not STATUE_GLB.is_file(), reason="statue not in the user cache (examples/statue_turntable.py "
                                                     "--fetch); the test never downloads")
def test_statue_pinches_repaired():
    """On the example statue meshoptimizer's collapses pinch thin parts (edges on 4 or 6 faces, back-to-back pairs):
    the result must still be a closed manifold within the target."""
    from lithocam import glb as glbmod
    V, F = S.weld(glbmod.load_glb(str(STATUE_GLB)))
    V = S.place_on_table(S.y_up_to_z_up(V), 1000.0)
    r = MS.simplify(V, F, max_dev_mm=0.6, samples=500_000)
    assert r.backend == "meshoptimizer" and r.ok
    assert r.closed_out and r.manifold_out and len(r.F) < len(F)
    assert r.deviation.max_mm <= 0.6 + r.margin_mm


def _present(V, F, t):
    from lithocam.meshfix import to_manifold
    s = to_manifold(V, F).simplify(float(t)).to_mesh()
    return np.asarray(s.vert_properties, dtype=float)[:, :3], np.asarray(s.tri_verts, dtype=np.int64)


def test_switch_off_is_the_present_method(monkeypatch):
    monkeypatch.delenv("LITHOCAM_SIMPLIFY", raising=False)
    V, F = icosphere(4, 50.0)
    Vd, Fd = S.decimate(V, F, 0.3)
    Vp, Fp = _present(V, F, 0.3)
    assert Vd.dtype == Vp.dtype and Fd.dtype == Fp.dtype
    assert Vd.tobytes() == Vp.tobytes() and Fd.tobytes() == Fp.tobytes()


@needs_module
def test_switch_on_uses_meshsimplify(monkeypatch):
    monkeypatch.setenv("LITHOCAM_SIMPLIFY", "meshopt")
    V, F = icosphere(4, 50.0)
    Vd, Fd = S.decimate(V, F, 0.3)
    r = MS.simplify(V, F, max_dev_mm=0.3)               # the switch uses the defaults
    assert np.array_equal(Vd, r.V) and np.array_equal(Fd, r.F)
    assert MS.last_result is not None and MS.last_result.ok and MS.last_result.backend == "meshoptimizer"


def test_module_absent_fallback(monkeypatch):
    monkeypatch.setitem(MS._mod_cache, "mod", None)
    assert not MS.available()
    V, F = icosphere(3, 50.0)
    with pytest.warns(RuntimeWarning, match="meshoptimizer backend not found"):
        r = MS.simplify(V, F, max_dev_mm=0.5, samples=4000)
    assert r.backend in ("manifold3d", "none") and r.ok and r.deviation is not None
    assert r.deviation.max_mm <= 0.5 + r.margin_mm
    with pytest.raises(ImportError):
        MS.simplify(V, F, max_dev_mm=0.5, backend="meshoptimizer")
    monkeypatch.setenv("LITHOCAM_SIMPLIFY", "meshopt")           # the switch: the present method, unchanged, warned
    with pytest.warns(RuntimeWarning, match="fell back"):
        Vd, Fd = S.decimate(V, F, 0.3)
    Vp, Fp = _present(V, F, 0.3)
    assert Vd.tobytes() == Vp.tobytes() and Fd.tobytes() == Fp.tobytes()
