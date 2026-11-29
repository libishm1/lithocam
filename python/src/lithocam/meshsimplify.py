# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Mesh simplification to a stated deviation, with the deviation measured on the result (an optional backend for
statue.decimate, switched on by LITHOCAM_SIMPLIFY=meshopt; docs/TOLERANCE.md, "Planning mesh simplification").

Backend. meshoptimizer (MIT, https://github.com/zeux/meshoptimizer, tested at tag v1.3), meshopt_simplifyWithAttributes
with the absolute error option, through the optional module _lithocam_meshopt (bindings/meshopt_nanobind.cpp, built
when LITHOCAM_MESHOPT_DIR is set). The library collapses edges onto existing vertices: the result is a subset of the
input vertices, none moved, so every result vertex lies on the input surface. It reports its own error, a quadric
estimate of the distance from the collapsed vertices to the planes of the faces they replaced. That estimate is not a
bound, so every result is measured here and the library's number is only reported.

Measurement (measure()). Exact point-to-triangle distances, both ways:
* forward: sample points of the input surface to the simplified surface; backward: sample points of the simplified
  surface to the input. Max and area-weighted RMS per direction. The two-sided (Hausdorff) value is the larger max.
* Samples: every vertex once, plus a barycentric grid on each triangle with n = ceil(L / (sqrt(3) s)) divisions
  (L its longest edge, s the sample spacing; the centroid when n = 1). s starts at target / 4 and is coarsened until
  each direction holds about `samples` points.
* cover_mm, the covering radius: no point of a sampled triangle is farther than L / (n sqrt(3)) from a sample. A
  distance to a surface changes by at most the distance moved, so the true one-sided maximum is at most the sampled
  maximum + cover_mm. The sampled maximum is a lower bound of the true one.
* Sign: from the angle-weighted pseudo-normal of the closest face, edge or vertex (Baerentzen and Aanaes 2005), exact
  for a closed, consistently oriented mesh. inside_mm is the deepest point of the simplified surface inside the input
  solid: a tool path planned on that surface cuts into the part there (a gouge). outside_mm is the other side (stock
  left on). Both come from both directions where the mesh measured against is closed.
* The distance kernel is _lithocam_meshopt.closest (AABB tree, threads) when the module is present, else
  statue.MeshQuery (numpy, same closest-point rule).

Contract (simplify()). The measured two-sided maximum is at most the target plus FLOAT_MARGIN_REL times the bounding
box diagonal, and a closed oriented input stays closed. A try that misses the deviation lowers the library target by
the measured overshoot (target / measured, times 0.95), as long as the measured maximum falls by at least 10 % from
try to try. When it stalls, the next try instead locks the input vertices around every sample farther than
REPAIR_FRACTION times the target (the sample's own triangle forward, the nearest input face backward) at the same
library target. meshoptimizer does not check the link condition, so on thin parts a collapse can pinch the surface:
back-to-back face pairs are dropped (they enclose nothing), and if edges with other than two faces remain, the next
try locks the input vertices PINCH_RINGS rings around them at the same library target (the manifold3d backend
halves its target instead). If no try passes (max_tries), the input
comes back unchanged (backend "none").
Why the locks: meshoptimizer evaluates its quadric error in float32 on positions rescaled to the unit box, so below
a relative deviation of about 1e-3 of the extent the error it sees is rounding noise (a 100 mm sphere: collapses
reported at error 0.0 deviated 0.076 mm). Lowering its target does not remove those collapses; locking does. Without the module, simplify()
runs the present method (manifold3d Manifold.simplify) under the same contract with the numpy kernel and fewer
samples, and decimate() (the statue.decimate switch) runs the present method unchanged; both warn. Deterministic:
the same input gives the same output (the library and the kernel are single-valued; threads split fixed blocks).
"""
from __future__ import annotations

import importlib.util
import math
import os
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from . import fastnp as _fastnp

SQRT3 = math.sqrt(3.0)
FLOAT_MARGIN_REL = 1e-9      # stated float margin of a measured deviation, as a fraction of the bounding-box diagonal
DEFAULT_SAMPLES = 2_000_000  # sample points per direction (about), with the compiled distance kernel
PINCH_RINGS = 2             # a retry after a pinch locks the input vertices this many rings around it
REPAIR_FRACTION = 0.8        # a retry locks the input vertices near samples farther than this times the target
NUMPY_SAMPLES = 50_000       # the same without it (statue.MeshQuery measures about 2,000 points per second)
MODULE = "_lithocam_meshopt"
NOT_BUILT = ("meshoptimizer backend not found: build the optional module " + MODULE + " (bindings/CMakeLists.txt, "
             "-DLITHOCAM_MESHOPT_DIR=<meshoptimizer v1.3 source>) and put its folder in LITHOCAM_MESHOPT_CORE or "
             "LITHOCAM_CORE")

_mod_cache: Dict[str, object] = {}


def _load_module():
    """The compiled _lithocam_meshopt module, or None. Looks for an importable module, then a file named
    _lithocam_meshopt*.pyd / .so in LITHOCAM_MESHOPT_CORE, LITHOCAM_CORE, the repo's build_py/Release and build_py.
    sys.path is not changed."""
    if "mod" in _mod_cache:
        return _mod_cache["mod"]
    mod = None
    try:
        import _lithocam_meshopt as mod  # type: ignore
    except ImportError:
        repo = Path(__file__).resolve().parents[3]
        for d in [os.environ.get("LITHOCAM_MESHOPT_CORE", ""), os.environ.get("LITHOCAM_CORE", ""),
                  repo / "build_py" / "Release", repo / "build_py"]:
            if not d or not Path(d).is_dir():
                continue
            hits = sorted(p for p in Path(d).iterdir() if p.name.startswith(MODULE + ".") and p.suffix in (".pyd", ".so"))
            for p in hits:
                try:
                    spec = importlib.util.spec_from_file_location(MODULE, str(p))
                    m = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(m)
                    mod = m
                    break
                except (ImportError, OSError):
                    continue
            if mod is not None:
                break
    _mod_cache["mod"] = mod
    return mod


def available() -> bool:
    """True when the meshoptimizer backend module loads."""
    return _load_module() is not None


# ---------------------------------------------------------------- topology
def _edges(F):
    """Directed half-edges (3m, 2) in face order: (0,1), (1,2), (2,0) of each face."""
    return np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0).reshape(3, -1, 2).transpose(1, 0, 2) \
        .reshape(-1, 2)


def closed_oriented(F) -> bool:
    """Every undirected edge on exactly two faces, used once in each direction (a closed, consistently oriented
    surface). Same answer as `_closed_oriented_isin` (the reference): with the half-edge keys hk all distinct, the
    reversed keys rk are distinct too (the reversal is one to one), so rk lies in hk exactly when the two sorted
    arrays are equal."""
    F = np.asarray(F, dtype=np.int64)
    if len(F) == 0:
        return False
    h = _edges(F)
    nv = int(F.max()) + 1
    hs = np.sort(h[:, 0] * nv + h[:, 1])
    if np.any(hs[1:] == hs[:-1]):
        return False
    rs = np.sort(h[:, 1] * nv + h[:, 0])
    return bool(np.array_equal(hs, rs))


def _closed_oriented_isin(F) -> bool:
    """The reference of `closed_oriented` (the code before 2026-11-21 speed4)."""
    F = np.asarray(F, dtype=np.int64)
    if len(F) == 0:
        return False
    h = _edges(F)
    nv = int(F.max()) + 1
    hk = h[:, 0] * nv + h[:, 1]
    if len(np.unique(hk)) != len(hk):
        return False
    rk = h[:, 1] * nv + h[:, 0]
    return bool(np.all(np.isin(rk, hk)))


def manifold_ok(V, F) -> Optional[bool]:
    """manifold3d status NoError (None when manifold3d is not installed)."""
    try:
        from .meshfix import to_manifold
    except ImportError:
        return None
    try:
        return str(to_manifold(V, F).status()).split(".")[-1] == "NoError"
    except ImportError:
        return None


def _compact(V, F):
    """Only the vertices F uses, in their input order; F renumbered."""
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    used = np.unique(F)
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return np.asarray(V, dtype=float)[used], remap[F]


def _drop_fins(F):
    """F without back-to-back pairs (two faces on the same three vertices, opposite orientation): the zero-volume fins
    an edge collapse leaves where a thin part pinches. Dropping a pair does not change the surface."""
    F = np.asarray(F, dtype=np.int64)
    if len(F) < 2:
        return F
    key = np.sort(F, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    return F[cnt[inv] != 2] if np.any(cnt == 2) else F


def _bad_vertices(F, nv: int) -> np.ndarray:
    """Vertices on edges not shared by exactly two faces in opposite directions."""
    h = _edges(F)
    und = np.sort(h, axis=1)
    k = und[:, 0] * nv + und[:, 1]
    uk, inv, c = np.unique(k, return_inverse=True, return_counts=True)
    hk = h[:, 0] * nv + h[:, 1]
    _, hinv, hc = np.unique(hk, return_inverse=True, return_counts=True)
    bad = (c[inv.reshape(-1)] != 2) | (hc[hinv.reshape(-1)] != 1)
    return np.unique(h[bad].ravel())


def _grow(F, seed: np.ndarray, nv: int, rings: int) -> np.ndarray:
    """seed and its `rings`-ring neighbours on the mesh F (boolean mask over nv vertices)."""
    m = np.zeros(nv, dtype=bool)
    m[seed] = True
    h = _edges(F)
    for _ in range(rings):
        hit = m[h[:, 0]] | m[h[:, 1]]
        m[h[hit].ravel()] = True
    return m


def _crease_lock(V, F, crease_deg: float) -> np.ndarray:
    """1 for the vertices of edges whose faces meet at more than crease_deg (and of edges not on exactly two faces)."""
    A = V[F]
    n = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    h = _edges(F)
    key = np.sort(h, axis=1)
    k1 = key[:, 0] * len(V) + key[:, 1]
    order = np.argsort(k1, kind="stable")
    ks = k1[order]
    starts = np.r_[0, np.nonzero(ks[1:] != ks[:-1])[0] + 1]
    counts = np.diff(np.r_[starts, len(ks)])
    face = order // 3
    lock = np.zeros(len(V), dtype=np.uint8)
    two = counts == 2
    fa, fb = face[starts[two]], face[starts[two] + 1]
    cosang = np.einsum("ij,ij->i", n[fa], n[fb])
    sharp = cosang < math.cos(math.radians(float(crease_deg)))
    for sel in (starts[two][sharp], starts[~two]):
        e = key[order[sel]]
        lock[e.ravel()] = 1
    return lock


# ---------------------------------------------------------------- measurement
@dataclass
class Deviation:
    """Measured deviation between an input mesh and its simplification, mm. See the module docstring."""
    forward_max_mm: float      # input surface -> simplified surface
    forward_rms_mm: float
    backward_max_mm: float     # simplified surface -> input surface
    backward_rms_mm: float
    inside_mm: float           # deepest point of the simplified surface inside the input (gouge side); nan: unsigned
    outside_mm: float          # farthest point of the simplified surface outside the input (stock side); nan: unsigned
    cover_mm: float            # covering radius of the samples (true max <= sampled max + cover_mm)
    samples: Tuple[int, int]   # sample points (forward, backward)
    signed_input: bool         # the input is closed and oriented (backward sign defined)
    signed_output: bool        # the output is closed and oriented (forward sign defined)

    @property
    def max_mm(self) -> float:
        """Two-sided sampled maximum (Hausdorff lower bound)."""
        return max(self.forward_max_mm, self.backward_max_mm)

    def as_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["max_mm"] = self.max_mm
        return d


def _sample_count(n):
    """Points emitted per triangle for n divisions: the grid without its corners, or the centroid when n = 1."""
    return np.where(n <= 1, 1, (n + 1) * (n + 2) // 2 - 3)


def _sample_surface(V, F, spacing: float, budget: int):
    """(points, weights, cover, owner): every used vertex once and a barycentric grid per triangle (module
    docstring). weights split each triangle's area equally over its points (corners included), for an area-weighted
    RMS. owner (k, 3): the vertices a sample belongs to (a vertex sample: that vertex three times; a triangle sample:
    its triangle)."""
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=np.int64)
    if len(F) == 0:
        return np.zeros((0, 3)), np.zeros(0), 0.0, np.zeros((0, 3), dtype=np.int64)
    A = V[F]
    L = np.max(np.linalg.norm(A[:, [1, 2, 0]] - A, axis=2), axis=1)
    area = 0.5 * np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1)
    used = _fastnp.unique(F)
    s = max(float(spacing), 1e-12)
    for _ in range(40):                       # coarsen s until the count fits the budget (or n = 1 everywhere)
        n = np.clip(np.ceil(L / (SQRT3 * s)), 1, 512).astype(np.int64)
        cnt = int(_sample_count(n).sum()) + len(used)
        if cnt <= budget or n.max() == 1:
            break
        s *= max(1.05, math.sqrt(cnt / budget))
    tot = np.where(n <= 1, 4, (n + 1) * (n + 2) // 2).astype(float)       # points per triangle incl. corners
    wper = area / tot
    vw = _fastnp.scatter_add(len(V), F.T.reshape(-1), np.tile(wper, 3))     # add.at over k = 0, 1, 2, same sums
    P = [V[used]]
    W = [vw[used]]
    O = [np.repeat(used[:, None], 3, axis=1)]
    for k in np.unique(n):
        idx = np.nonzero(n == k)[0]
        if k == 1:
            T = np.full((1, 3), 1.0 / 3.0)
        else:
            ij = [(i, j) for i in range(k + 1) for j in range(k + 1 - i)]
            T = np.array([(k - i - j, i, j) for i, j in ij if not ((i == 0 and j == 0) or (i == k) or (j == k))],
                         dtype=float) / k
        P.append(np.einsum("tk,mkd->mtd", T, A[idx]).reshape(-1, 3))
        W.append(np.repeat(wper[idx], len(T)))
        O.append(np.repeat(F[idx], len(T), axis=0))
    cover = float(np.max(L / (n * SQRT3)))
    return np.concatenate(P), np.concatenate(W), cover, np.concatenate(O)


def _closest_numpy(V, F, P):
    """Exact closest points with statue.MeshQuery (grid search widened until every point has a hit), or a brute
    force over all triangles when the search radius would cover many cells."""
    from .statue import MeshQuery, _closest_on_tris
    q = MeshQuery(V, F)
    d = np.full(len(P), np.inf)
    fid = np.full(len(P), -1, dtype=np.int64)
    Wb = np.zeros((len(P), 3))
    todo = np.arange(len(P))
    r = q.h
    while len(todo) and r <= 8 * q.h:
        dd, _, ff, ww = q.closest(P[todo], r)
        hit = np.isfinite(dd) & (dd <= r)      # within r: no farther cell can hold a closer triangle
        d[todo[hit]], fid[todo[hit]], Wb[todo[hit]] = dd[hit], ff[hit], ww[hit]
        todo = todo[~hit]
        r *= 2
    if len(todo):                              # brute force for the far points
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        per = max(1, int(2_000_000 // max(len(F), 1)))
        for s in range(0, len(todo), per):
            t = todo[s:s + per]
            Pq = np.repeat(P[t], len(F), axis=0)
            _, dd, ww = _closest_on_tris(Pq, np.tile(a, (len(t), 1)), np.tile(b, (len(t), 1)), np.tile(c, (len(t), 1)))
            dd = dd.reshape(len(t), len(F))
            j = np.argmin(dd, axis=1)
            d[t] = dd[np.arange(len(t)), j]
            fid[t] = j
            Wb[t] = ww.reshape(len(t), len(F), 3)[np.arange(len(t)), j]
    return d, fid, Wb


def closest(V, F, P):
    """Exact closest point on the mesh (V, F) for each row of P: (distance, face, barycentric weights)."""
    V = np.ascontiguousarray(V, dtype=np.float64)
    F = np.ascontiguousarray(F, dtype=np.int64).reshape(-1, 3)
    P = np.ascontiguousarray(P, dtype=np.float64).reshape(-1, 3)
    if len(F) == 0:
        return np.full(len(P), np.inf), np.full(len(P), -1, dtype=np.int64), np.zeros((len(P), 3))
    mod = _load_module()
    if mod is not None:
        try:
            nt = int(os.environ.get("LITHOCAM_THREADS", "0"))      # as studio.core.threads: 0 = one per CPU
        except ValueError:
            nt = 0
        d, f, W = mod.closest(V, F, P, nt)
        return np.asarray(d), np.asarray(f), np.asarray(W)
    return _closest_numpy(V, F, P)


class _PseudoNormals:
    """Angle-weighted pseudo-normals of faces, edges and vertices (Baerentzen and Aanaes 2005)."""

    def __init__(self, V, F):
        self.V, self.F = V, F
        A = V[F]
        n = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
        self.fn = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
        # np.add.at over the corners k = 0, 1, 2 in turn and over the half-edges in order, as ordered bincounts
        # (fastnp.scatter_add: the same float64 sums)
        vals = []
        for k in range(3):
            e1 = A[:, (k + 1) % 3] - A[:, k]
            e2 = A[:, (k + 2) % 3] - A[:, k]
            c = np.einsum("ij,ij->i", e1, e2) / np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1),
                                                          1e-300)
            vals.append(np.arccos(np.clip(c, -1.0, 1.0))[:, None] * self.fn)
        self.vn = _fastnp.scatter_add(len(V), F.T.reshape(-1), np.concatenate(vals)).astype(V.dtype, copy=False)
        key = np.sort(_edges(F), axis=1)
        k1 = key[:, 0] * len(V) + key[:, 1]
        _, inv = _fastnp.unique(k1, return_inverse=True)
        self.slot = inv.reshape(-1, 3)                  # face f, edge e (0: v0v1, 1: v1v2, 2: v2v0) -> edge id
        self.en = _fastnp.scatter_add(int(inv.max()) + 1, inv, np.repeat(self.fn, 3, axis=0))

    def signed(self, P, d, fid, W):
        """d with the sign of (P - closest) . pseudo-normal (negative inside)."""
        ok = fid >= 0
        s = np.ones(len(d))
        if not ok.any():
            return d.copy()
        f, w, p = fid[ok], W[ok], P[ok]
        Q = np.einsum("ij,ijk->ik", w, self.V[self.F[f]])
        zero = w <= 0.0
        nz = zero.sum(axis=1)
        pn = self.fn[f].copy()
        e = nz == 1                                    # on an edge: the zero weight's vertex is opposite it
        if e.any():
            k0 = np.argmax(zero[e], axis=1)
            pn[e] = self.en[self.slot[f[e], (k0 + 1) % 3]]
        v = nz == 2                                    # at a vertex
        if v.any():
            k = np.argmax(~zero[v], axis=1)
            pn[v] = self.vn[self.F[f[v], k]]
        s[ok] = np.where(np.einsum("ij,ij->i", p - Q, pn) < 0.0, -1.0, 1.0)
        return s * d


def measure(V0, F0, V1, F1, spacing: Optional[float] = None, samples: int = DEFAULT_SAMPLES) -> Deviation:
    """Two-sided deviation of (V1, F1) from (V0, F0), mm (module docstring). spacing: the finest sample spacing
    wanted (default: 1/200 of the input's bounding-box diagonal); it is coarsened to keep about `samples` points per
    direction."""
    return _measure(V0, F0, V1, F1, spacing, samples)[0]


def _measure(V0, F0, V1, F1, spacing, samples, violate: Optional[float] = None):
    """(Deviation, the input vertices near samples farther than `violate` from the other surface, or None)."""
    V0 = np.asarray(V0, dtype=float)
    V1 = np.asarray(V1, dtype=float)
    F0 = np.asarray(F0, dtype=np.int64).reshape(-1, 3)
    F1 = np.asarray(F1, dtype=np.int64).reshape(-1, 3)
    if spacing is None:
        spacing = float(np.linalg.norm(np.ptp(V0, axis=0))) / 200.0
    P0, w0, c0, own0 = _sample_surface(V0, F0, spacing, samples)
    P1, w1, c1, _ = _sample_surface(V1, F1, spacing, samples)
    d01, f01, W01 = closest(V1, F1, P0)       # input samples -> output
    d10, f10, W10 = closest(V0, F0, P1)       # output samples -> input
    s_in, s_out = closed_oriented(F0), closed_oriented(F1)
    inside, outside = [], []
    if s_in and len(P1):
        sd = _PseudoNormals(V0, F0).signed(P1, d10, f10, W10)     # < 0: output point inside the input
        inside.append(max(0.0, -float(sd.min())))
        outside.append(max(0.0, float(sd.max())))
    if s_out and len(P0) and len(F1):
        sd = _PseudoNormals(V1, F1).signed(P0, d01, f01, W01)     # > 0: input point outside the output
        inside.append(max(0.0, float(sd.max())))
        outside.append(max(0.0, -float(sd.min())))

    def rms(d, w):
        return float(math.sqrt(np.sum(w * d * d) / max(np.sum(w), 1e-300))) if len(d) else 0.0

    viol = None
    if violate is not None:
        a = own0[d01 > violate].ravel()                        # input samples far from the output: their vertices
        b = F0[f10[(d10 > violate) & (f10 >= 0)]].ravel()      # output samples far from the input: the nearest face
        viol = _fastnp.unique(np.concatenate([a, b]))
    return Deviation(
        forward_max_mm=float(d01.max()) if len(d01) else 0.0, forward_rms_mm=rms(d01, w0),
        backward_max_mm=float(d10.max()) if len(d10) else 0.0, backward_rms_mm=rms(d10, w1),
        inside_mm=max(inside) if inside else float("nan"), outside_mm=max(outside) if outside else float("nan"),
        cover_mm=max(c0, c1), samples=(len(P0), len(P1)), signed_input=s_in, signed_output=s_out), viol


# ---------------------------------------------------------------- simplification
@dataclass
class Result:
    """A simplification and what was measured on it."""
    V: np.ndarray
    F: np.ndarray
    backend: str                         # "meshoptimizer", "manifold3d", or "none" (the input, nothing passed)
    target_mm: float
    library_error_mm: Optional[float]    # the library's own estimate (meshoptimizer result_error), not a bound
    deviation: Optional[Deviation]       # measured; None when measure=False
    closed_in: bool
    closed_out: bool
    manifold_out: Optional[bool]
    ok: bool                             # measured max <= target + margin, closed kept (False when not measured)
    tries: int
    margin_mm: float
    seconds: Dict[str, float] = field(default_factory=dict)
    message: str = ""
    locked: int = 0                      # input vertices locked (creases and repairs) in the returned try

    def summary(self) -> Dict[str, object]:
        d = {k: v for k, v in asdict(self).items() if k not in ("V", "F", "deviation")}
        d["triangles"] = int(len(self.F))
        d["deviation"] = self.deviation.as_dict() if self.deviation is not None else None
        return d


def _run_meshopt(mod, V, F, target, keep_border, lock):
    opts = int(mod.ErrorAbsolute) | (int(mod.LockBorder) if keep_border else 0)
    lk = np.zeros(0, dtype=np.uint8) if lock is None else np.where(lock != 0, int(mod.VertexLock), 0).astype(np.uint8)
    Fo, err = mod.simplify(np.ascontiguousarray(V, dtype=np.float32), np.ascontiguousarray(F, dtype=np.uint32),
                           float(target), opts, lk, 0)
    return np.asarray(Fo, dtype=np.int64), float(err)


def _run_manifold(V, F, target):
    from .meshfix import to_manifold
    m = to_manifold(V, F)
    if str(m.status()).split(".")[-1] != "NoError":
        raise ValueError("manifold3d simplify: the mesh is not a closed manifold ({})".format(m.status()))
    s = m.simplify(float(target)).to_mesh()
    return np.asarray(s.vert_properties, dtype=float)[:, :3], np.asarray(s.tri_verts, dtype=np.int64)


def simplify(V, F, max_dev_mm: Optional[float] = None, rel: Optional[float] = None, keep_border: bool = True,
             crease_deg: Optional[float] = None, backend: str = "auto", measure_result: bool = True,
             max_tries: int = 8, samples: Optional[int] = None, spacing: Optional[float] = None) -> Result:
    """Fewer triangles within a stated deviation, measured (module docstring).

    max_dev_mm: the deviation target in mm. rel: the target as a fraction of the input's bounding-box diagonal (scale
    invariant). With both, the smaller wins. keep_border: open-boundary vertices do not move (meshoptimizer
    LockBorder). crease_deg: vertices on edges whose faces meet at more than this angle are locked, so those creases
    stay exactly. backend: "auto" (meshoptimizer when built, else manifold3d with a warning), "meshoptimizer" or
    "manifold3d". measure_result=False skips the measurement and the retries (the library's number only).
    samples: sample points per direction (default DEFAULT_SAMPLES with the module, NUMPY_SAMPLES without).
    spacing: finest sample spacing (default target / 4)."""
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    diag = float(np.linalg.norm(np.ptp(V, axis=0))) if len(V) else 0.0
    targets = [t for t in (max_dev_mm, None if rel is None else float(rel) * diag) if t is not None]
    if not targets:
        raise ValueError("simplify: give max_dev_mm or rel")
    target = float(min(targets))
    if not target > 0:
        raise ValueError("simplify: the target must be > 0")
    margin = FLOAT_MARGIN_REL * diag
    closed_in = closed_oriented(F)
    message = ""
    mod = _load_module() if backend in ("auto", "meshoptimizer") else None
    if backend == "meshoptimizer" and mod is None:
        raise ImportError(NOT_BUILT)
    if backend == "auto" and mod is None:
        message = NOT_BUILT + "; used manifold3d Manifold.simplify (the present method) under the same measurement"
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    name = "meshoptimizer" if mod is not None else "manifold3d"
    lock = _crease_lock(V, F, crease_deg) if (crease_deg is not None and mod is not None) else None
    if crease_deg is not None and mod is None:
        message += ("; " if message else "") + "crease_deg is not applied by manifold3d"
    t_simp = t_meas = 0.0
    lib_t = target
    locked = 0 if lock is None else int(np.count_nonzero(lock))
    prev_max = None
    sp = target / 4.0 if spacing is None else float(spacing)
    if samples is None:
        samples = DEFAULT_SAMPLES if _load_module() is not None else NUMPY_SAMPLES
    for k in range(1, max(1, int(max_tries)) + 1):
        t0 = time.perf_counter()
        if mod is not None:
            Fk, err = _run_meshopt(mod, V, F, lib_t, keep_border, lock)
            Fk = _drop_fins(Fk)
            Vo, Fo = _compact(V, Fk)
        else:
            Vo, Fo = _run_manifold(V, F, lib_t)
            err = None
        t_simp += time.perf_counter() - t0
        closed_out = closed_oriented(Fo)
        if not measure_result:
            return Result(Vo, Fo, name, target, err, None, closed_in, closed_out, manifold_ok(Vo, Fo), False, k, margin,
                          {"simplify": t_simp, "measure": 0.0}, message, locked)
        if closed_in and not closed_out and mod is not None:   # a pinch: lock the input 2-ring around it, same target
            bad = _bad_vertices(Fk, len(V))
            if lock is None:
                lock = np.zeros(len(V), dtype=np.uint8)
            ring = _grow(F, bad, len(V), PINCH_RINGS)
            fresh = bool(np.any(lock[ring] == 0))
            lock[ring] = 1
            locked = int(np.count_nonzero(lock))
            if not fresh:
                lib_t *= 0.5
            continue
        t0 = time.perf_counter()
        dev, viol = _measure(V, F, Vo, Fo, sp, samples, violate=REPAIR_FRACTION * target if mod is not None else None)
        t_meas += time.perf_counter() - t0
        within = dev.max_mm <= target + margin
        kept = closed_out or not closed_in
        if within and kept:
            return Result(Vo, Fo, name, target, err, dev, closed_in, closed_out, manifold_ok(Vo, Fo), True, k, margin,
                          {"simplify": t_simp, "measure": t_meas}, message, locked)
        if not kept:
            lib_t *= 0.5
            continue
        progress = prev_max is None or dev.max_mm < 0.9 * prev_max
        prev_max = dev.max_mm
        if progress:                                           # the overshoot shrinks with the target: lower it
            lib_t *= min(0.8, 0.95 * target / dev.max_mm)
            continue
        if viol is not None and len(viol):                     # stalled (the float32 floor): lock the violations
            if lock is None:
                lock = np.zeros(len(V), dtype=np.uint8)
            fresh = bool(np.any(lock[viol] == 0))
            lock[viol] = 1
            locked = int(np.count_nonzero(lock))
            if fresh:
                continue
        lib_t *= min(0.8, 0.95 * target / dev.max_mm)
    message += ("; " if message else "") + ("no try within {:.4g} mm and closed after {} tries; the input is returned"
                                            .format(target, max_tries))
    warnings.warn(message, RuntimeWarning, stacklevel=2)
    dev0 = Deviation(0.0, 0.0, 0.0, 0.0, 0.0 if closed_in else float("nan"), 0.0 if closed_in else float("nan"), 0.0,
                     (0, 0), closed_in, closed_in)
    return Result(V.copy(), F.copy(), "none", target, None, dev0, closed_in, closed_in, manifold_ok(V, F), True,
                  max_tries, margin, {"simplify": t_simp, "measure": t_meas}, message, locked)


last_result: Optional[Result] = None


def decimate(V, F, tolerance: float) -> Tuple[np.ndarray, np.ndarray]:
    """statue.decimate under LITHOCAM_SIMPLIFY=meshopt: simplify(V, F, max_dev_mm=tolerance). The Result (measured
    deviation, library error, times) is kept in meshsimplify.last_result. Without the module: a warning and the
    present method (manifold3d Manifold.simplify, the same arrays as statue.decimate without the switch)."""
    global last_result
    if not available():                       # the present method, unchanged, and say so
        warnings.warn(NOT_BUILT + "; LITHOCAM_SIMPLIFY=meshopt fell back to manifold3d Manifold.simplify (unmeasured)",
                      RuntimeWarning, stacklevel=3)
        last_result = None
        return _run_manifold(V, F, tolerance)
    r = simplify(V, F, max_dev_mm=float(tolerance))
    last_result = r
    return r.V, r.F
