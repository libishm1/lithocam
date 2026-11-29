# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
"""Scan registration and the three-way comparison of the design, the milled (simulated) stock and a scan.

The numbers come from the C++ core (include/lithocam/registration.hpp, bound in _lithocam) when the module has it,
else from the numpy reference (lithocam.surfcompare). LITHOCAM_SCANREG=numpy forces the reference. See
docs/SCAN_COMPARE.md for the method and the citations.

A `Surface` is a set of samples with unit normals (the comparison works on samples) plus an optional display mesh
whose vertices map to samples (for colour maps):
  mesh         every vertex (area-weighted normal) and, on meshes under 300k vertices, every face centre;
  cloud        the points, normals by PCA of 16 neighbours (oriented by propagation, or toward a viewpoint);
  heightfield  the cells of a Z-map run or relief grid (normals from the height gradient).

Readers (no third-party packages): STL (ascii and binary), OBJ, PLY (ascii and binary little-endian; vertices,
optional nx ny nz, faces), XYZ / PTS / CSV / TXT point clouds (the first three numeric columns), GLB (lithocam.glb)
and Z-map runs (.npz from studio.process.zmap_stock: cell, x0, y0, heights, target).

Distances are signed + where the first surface (the result: scan or milled) lies above or outside the second (the
reference). Design samples farther than `cover` from every result sample (faces the scan never saw, the slab under a
relief) are left out of the reference-to-result direction and counted.
"""
from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import surfcompare as sc

POINT_SUFFIXES = (".xyz", ".pts", ".csv", ".txt")
MESH_SUFFIXES = (".stl", ".obj", ".ply", ".glb")
SUFFIXES = MESH_SUFFIXES + POINT_SUFFIXES + (".npz",)


# ---------------------------------------------------------------- engine
def core():
    """The _lithocam module when it carries the registration kernels (and LITHOCAM_SCANREG is not 'numpy')."""
    if os.environ.get("LITHOCAM_SCANREG", "").lower() == "numpy":
        return None
    try:
        from .studio.core import lc
    except ImportError:
        return None
    return lc if all(hasattr(lc, n) for n in ("GridNN", "icp", "coarse_align", "kabsch", "surface_distances")) else None


def engine() -> str:
    return "c++" if core() is not None else "numpy"


def _flat(P) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(P, dtype=float).reshape(-1))


def _m4(T) -> np.ndarray:
    return np.asarray(T, dtype=float).reshape(4, 4)


def _apply(T, P) -> np.ndarray:
    T = _m4(T)
    return np.asarray(P, dtype=float) @ T[:3, :3].T + T[:3, 3]


# ---------------------------------------------------------------- surfaces
@dataclass
class Surface:
    name: str
    points: np.ndarray                       # (n, 3) samples
    normals: np.ndarray                      # (n, 3) unit normals
    kind: str = "mesh"                       # mesh | cloud | heightfield
    V: Optional[np.ndarray] = None           # display vertices (k, 3)
    F: Optional[np.ndarray] = None           # display triangles (m, 3); None: show V as points
    vidx: Optional[np.ndarray] = None        # sample index of every display vertex
    source: str = ""

    def transformed(self, T) -> "Surface":
        T = _m4(T)
        return Surface(self.name, _apply(T, self.points), self.normals @ T[:3, :3].T, self.kind,
                       None if self.V is None else _apply(T, self.V), self.F, self.vidx, self.source)

    def summary(self) -> Dict[str, object]:
        lo, hi = self.points.min(0), self.points.max(0)
        return {"name": self.name, "kind": self.kind, "samples": int(len(self.points)),
                "triangles": 0 if self.F is None else int(len(self.F)),
                "bbox_min": [round(float(v), 4) for v in lo], "bbox_max": [round(float(v), 4) for v in hi]}


def weld(tris: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(V, F) of a triangle soup (m, 3, 3): exactly equal corners become one vertex."""
    P = np.asarray(tris, dtype=float).reshape(-1, 3)
    V, inv = np.unique(P, axis=0, return_inverse=True)
    return V, inv.reshape(-1, 3).astype(np.int64)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    lc = core()
    if lc is not None:
        return np.asarray(lc.mesh_vertex_normals(_flat(V), np.asarray(F, dtype=np.int32).reshape(-1)), float).reshape(-1, 3)
    T = V[F]
    x = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], x)
    L = np.linalg.norm(N, axis=1, keepdims=True)
    return np.where(L > 0, N / np.maximum(L, 1e-300), 0.0)


def mesh_surface(tris=None, V=None, F=None, name: str = "mesh", centres: Optional[bool] = None) -> Surface:
    """Samples of a triangle mesh (soup `tris` or indexed V, F); see the module text."""
    if V is None:
        V, F = weld(tris)
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    used = np.zeros(len(V), bool)
    used[F.ravel()] = True
    if not used.all():                                   # drop unreferenced vertices (no normal)
        remap = np.cumsum(used) - 1
        V, F = V[used], remap[F]
    N = vertex_normals(V, F)
    P, Nn = V, N
    if centres if centres is not None else len(V) < 300000:
        T = V[F]
        x = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        L = np.linalg.norm(x, axis=1)
        ok = L > 0
        P = np.vstack([V, T[ok].mean(1)])
        Nn = np.vstack([N, x[ok] / L[ok, None]])
    good = np.linalg.norm(Nn, axis=1) > 0.5
    if not good.all():                                   # degenerate vertex normals: keep them out of the samples
        keep = np.flatnonzero(good)
        pos = np.full(len(P), -1, np.int64)
        pos[keep] = np.arange(len(keep))
        vidx = pos[: len(V)]
        P, Nn = P[keep], Nn[keep]
    else:
        vidx = np.arange(len(V))
    return Surface(name, P, Nn, "mesh", V, F, vidx)


def estimate_normals(P: np.ndarray, k: int = 16, viewpoint: Optional[Sequence[float]] = None) -> np.ndarray:
    """Unit normals of a point cloud (C++ PCA + propagation; numpy fallback: PCA on a 20k sample by brute force,
    oriented toward the viewpoint or +z, spread to every point by nearest sample)."""
    P = np.asarray(P, dtype=float)
    lc = core()
    if lc is not None:
        vp = [] if viewpoint is None else [float(v) for v in viewpoint]
        return np.asarray(lc.estimate_normals(_flat(P), int(k), vp), float).reshape(-1, 3)
    S = P if len(P) <= 20000 else P[np.random.default_rng(0).choice(len(P), 20000, replace=False)]
    N = np.zeros_like(S)
    for a in range(0, len(S), 500):
        D = np.linalg.norm(S[a: a + 500, None, :] - S[None], axis=2)
        nb = np.argsort(D, axis=1)[:, :k]
        for r, idx in enumerate(nb):
            Q = S[idx] - S[idx].mean(0)
            w, v = np.linalg.eigh(Q.T @ Q)
            N[a + r] = v[:, 0]
    ref = (np.asarray(viewpoint, float)[None] - S) if viewpoint is not None else np.array([[0.0, 0.0, 1.0]])
    N *= np.where(np.einsum("ij,ij->i", N, np.broadcast_to(ref, N.shape)) < 0, -1.0, 1.0)[:, None]
    if len(S) == len(P):
        return N
    _, i = sc.GridNN(S, sc._spacing(S)).query(P)
    return N[i]


def cloud_surface(P: np.ndarray, normals: Optional[np.ndarray] = None, name: str = "cloud", k: int = 16,
                  viewpoint: Optional[Sequence[float]] = None) -> Surface:
    P = np.asarray(P, dtype=float).reshape(-1, 3)
    P = P[np.all(np.isfinite(P), axis=1)]
    if len(P) < 3:
        raise ValueError("{}: fewer than 3 points".format(name))
    if normals is None:
        N = estimate_normals(P, k, viewpoint)
    else:
        N = np.asarray(normals, float).reshape(-1, 3)
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)
    return Surface(name, P, N, "cloud", P, None, np.arange(len(P)))


def heightfield_surface(H: np.ndarray, cell: float, x0: float = 0.0, y0: float = 0.0, name: str = "heightfield",
                        mask=None, display_max: int = 600) -> Surface:
    """Samples of a height grid H[j, i] at (x0 + i cell, y0 + j cell) and a display mesh of at most
    display_max x display_max vertices."""
    H = np.asarray(H, dtype=float)
    P, N = sc.heightfield_points(H, cell, x0, y0, mask)
    ok = np.isfinite(H) & np.isfinite(np.gradient(np.where(np.isfinite(H), H, np.nan), cell)[0])
    ok &= np.isfinite(np.gradient(np.where(np.isfinite(H), H, np.nan), cell)[1])
    if mask is not None:
        ok &= mask
    index = np.full(H.shape, -1, np.int64)
    index[ok] = np.arange(int(ok.sum()))
    s = max(1, int(math.ceil(max(H.shape) / float(display_max))))
    jj, ii = np.arange(0, H.shape[0], s), np.arange(0, H.shape[1], s)
    G = H[np.ix_(jj, ii)]
    X, Y = np.meshgrid(x0 + ii * cell, y0 + jj * cell)
    V = np.column_stack([X.ravel(), Y.ravel(), G.ravel()])
    vid = index[np.ix_(jj, ii)].ravel()
    ny, nx = G.shape
    a = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    F = np.vstack([np.column_stack([a, a + 1, a + nx + 1]), np.column_stack([a, a + nx + 1, a + nx])])
    good = np.all(vid[F] >= 0, axis=1)
    return Surface(name, P, N, "heightfield", np.where(np.isfinite(V), V, 0.0), F[good], vid)


# ---------------------------------------------------------------- readers
def read_stl(path) -> np.ndarray:
    from .viz import read_stl as _r
    return np.asarray(_r(str(path)), dtype=float).reshape(-1, 3, 3)


def read_obj(path) -> Tuple[np.ndarray, np.ndarray]:
    V, F = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                V.append([float(t) for t in line.split()[1:4]])
            elif line.startswith("f "):
                idx = []
                for t in line.split()[1:]:
                    i = int(t.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(V) + i)
                for k in range(1, len(idx) - 1):          # fan-triangulate polygons
                    F.append([idx[0], idx[k], idx[k + 1]])
    if not V:
        raise ValueError("{}: no vertices".format(Path(path).name))
    return np.asarray(V, float), np.asarray(F, np.int64).reshape(-1, 3)


_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
              "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
              "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def read_ply(path) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """(V, F or None, normals or None) of a PLY file (ascii or binary little-endian)."""
    data = Path(path).read_bytes()
    end = data.find(b"end_header")
    if not data.startswith(b"ply") or end < 0:
        raise ValueError("{}: not a PLY file".format(Path(path).name))
    eol = data.index(b"\n", end) + 1
    header = data[:eol].decode("ascii", "replace").splitlines()
    fmt, elements = "", []
    for line in header:
        t = line.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            elements.append([t[1], int(t[2]), []])
        elif t[0] == "property" and elements:
            if t[1] == "list":
                elements[-1][2].append(("list", t[2], t[3], t[4]))
            else:
                elements[-1][2].append(("scalar", t[1], t[2]))
    if fmt not in ("ascii", "binary_little_endian"):
        raise ValueError("{}: PLY format '{}' not read (ascii and binary_little_endian are)".format(
            Path(path).name, fmt))
    V = F = N = None
    body = data[eol:]
    if fmt == "ascii":
        tokens = body.split()
        pos = 0
        for name, count, props in elements:
            rows = []
            for _ in range(count):
                row = []
                for p in props:
                    if p[0] == "list":
                        n = int(tokens[pos])
                        row.append([float(x) for x in tokens[pos + 1: pos + 1 + n]])
                        pos += 1 + n
                    else:
                        row.append(float(tokens[pos]))
                        pos += 1
                rows.append(row)
            V, F, N = _ply_element(name, props, rows, V, F, N)
    else:
        off = 0
        for name, count, props in elements:
            if all(p[0] == "scalar" for p in props):
                dt = np.dtype([(p[2], "<" + _PLY_TYPES[p[1]]) for p in props])
                arr = np.frombuffer(body, dt, count, off)
                off += dt.itemsize * count
                rows = None
                if name == "vertex":
                    V = np.column_stack([arr[c].astype(float) for c in ("x", "y", "z")])
                    if all(c in dt.names for c in ("nx", "ny", "nz")):
                        N = np.column_stack([arr[c].astype(float) for c in ("nx", "ny", "nz")])
                continue
            # faces: a list of indices (and maybe other properties); fast path for all-triangle faces
            if name == "face" and len(props) == 1 and props[0][0] == "list":
                ct, it = "<" + _PLY_TYPES[props[0][1]], "<" + _PLY_TYPES[props[0][2]]
                tri = np.dtype([("n", ct), ("i", it, (3,))])
                if count and off + tri.itemsize * count <= len(body):
                    arr = np.frombuffer(body, tri, count, off)
                    if np.all(arr["n"] == 3):
                        F = arr["i"].astype(np.int64)
                        off += tri.itemsize * count
                        continue
            rows = []
            for _ in range(count):
                row = []
                for p in props:
                    if p[0] == "list":
                        ct, it = np.dtype("<" + _PLY_TYPES[p[1]]), np.dtype("<" + _PLY_TYPES[p[2]])
                        n = int(np.frombuffer(body, ct, 1, off)[0])
                        off += ct.itemsize
                        row.append(np.frombuffer(body, it, n, off).astype(float).tolist())
                        off += it.itemsize * n
                    else:
                        t = np.dtype("<" + _PLY_TYPES[p[1]])
                        row.append(float(np.frombuffer(body, t, 1, off)[0]))
                        off += t.itemsize
                rows.append(row)
            V, F, N = _ply_element(name, props, rows, V, F, N)
    if V is None:
        raise ValueError("{}: no vertex element".format(Path(path).name))
    return V, F, N


def _ply_element(name, props, rows, V, F, N):
    names = [p[2] if p[0] == "scalar" else p[3] for p in props]
    if name == "vertex":
        A = np.asarray([[r[names.index(c)] for c in ("x", "y", "z")] for r in rows], float).reshape(-1, 3)
        V = A
        if all(c in names for c in ("nx", "ny", "nz")):
            N = np.asarray([[r[names.index(c)] for c in ("nx", "ny", "nz")] for r in rows], float).reshape(-1, 3)
    elif name == "face":
        li = [k for k, p in enumerate(props) if p[0] == "list"]
        if li:
            tris = []
            for r in rows:
                idx = [int(v) for v in r[li[0]]]
                tris += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
            F = np.asarray(tris, np.int64).reshape(-1, 3)
    return V, F, N


def read_points(path) -> np.ndarray:
    """(n, 3) from a text point cloud: the first three numeric columns of every line that has them (headers, a PTS
    count line and extra columns such as intensity or colour are skipped)."""
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            t = line.replace(",", " ").replace(";", " ").split()
            if len(t) < 3:
                continue
            try:
                rows.append([float(t[0]), float(t[1]), float(t[2])])
            except ValueError:
                continue
    if not rows:
        raise ValueError("{}: no x y z rows".format(Path(path).name))
    return np.asarray(rows, float)


def zmap_surface(path, step: int = -1, which: str = "heights", name: str = "", display_max: int = 600) -> Surface:
    """A Z-map run (.npz, studio.process): the stock after a step ('heights', default the last) or the design on the
    same grid ('target')."""
    z = np.load(path, allow_pickle=False)
    cell, x0, y0 = float(z["cell"]), float(z["x0"]), float(z["y0"])
    if which == "target":
        H = np.asarray(z["target"], float)
        label = "design grid"
    else:
        H = np.asarray(z["heights"][step], float)
        names = list(z["names"]) if "names" in z.files else []
        label = "milled after {}".format(names[step]) if names else "milled"
    return heightfield_surface(H, cell, x0, y0, name or "{} ({})".format(label, Path(path).name),
                               display_max=display_max)


def load_surface(path, k: int = 16, viewpoint=None, name: str = "") -> Surface:
    """Read any supported file as a Surface; units are the file's (lithocam works in mm)."""
    p = Path(path)
    s = p.suffix.lower()
    nm = name or p.name
    if s == ".stl":
        out = mesh_surface(read_stl(p), name=nm)
    elif s == ".glb":
        from .glb import load_glb
        out = mesh_surface(load_glb(p), name=nm)
    elif s == ".obj":
        V, F = read_obj(p)
        out = mesh_surface(V=V, F=F, name=nm) if len(F) else cloud_surface(V, name=nm, k=k, viewpoint=viewpoint)
    elif s == ".ply":
        V, F, N = read_ply(p)
        out = mesh_surface(V=V, F=F, name=nm) if F is not None and len(F) else cloud_surface(V, N, nm, k, viewpoint)
    elif s in POINT_SUFFIXES:
        out = cloud_surface(read_points(p), name=nm, k=k, viewpoint=viewpoint)
    elif s == ".npz":
        out = zmap_surface(p, name=nm)
    else:
        raise ValueError("unsupported file '{}': use one of {}".format(p.name, ", ".join(SUFFIXES)))
    out.source = str(p)
    return out


# ---------------------------------------------------------------- registration
@dataclass
class Registration:
    T: np.ndarray                   # 4x4: the source moved by T lies on the target
    method: str
    rms_before: float
    rms_after: float
    iterations: int
    converged: bool
    translation: float              # |t| of T, units of the data
    rotation_deg: float
    pairs_rms: float = float("nan")  # picked pairs: RMS of the pair residuals after Kabsch
    coarse_candidate: int = -1
    diagnostics: str = ""
    engine: str = ""

    def to_dict(self) -> Dict[str, object]:
        d = {k: (None if isinstance(v, float) and v != v else v) for k, v in self.__dict__.items() if k != "T"}
        d["T"] = np.round(self.T, 9).tolist()
        return d


def kabsch(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares rigid motion of 3+ point pairs (src[i] -> dst[i])."""
    src, dst = np.asarray(src, float).reshape(-1, 3), np.asarray(dst, float).reshape(-1, 3)
    if len(src) != len(dst) or len(src) < 3:
        raise ValueError("need 3 or more point pairs (got {} and {})".format(len(src), len(dst)))
    lc = core()
    if lc is not None:
        return _m4(lc.kabsch(_flat(src), _flat(dst)))
    a, b = src.mean(0), dst.mean(0)
    s = np.linalg.svd(src - a, compute_uv=False)
    if not s[1] > 1e-12 * max(s[0], 1e-300):
        raise ValueError("the picked points are collinear (or coincide); pick 3 points not on one line")
    U, _, Vt = np.linalg.svd((src - a).T @ (dst - b))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, b - R @ a
    return T


def register(source: Surface, target: Surface, method: str = "auto", pairs=None, max_points: int = 60000,
             trim: float = 0.1, max_iterations: int = 50) -> Registration:
    """Move `source` (a scan) onto `target` (the design).
    method: 'auto' = coarse alignment (PCA frames x 24 axis permutations, identity and a centre shift) + ICP;
    'pairs' = Kabsch of 3+ picked pairs ([(source xyz, target xyz), ...]) + ICP; 'icp' = ICP from where it is
    (median-centre shift when the clouds are far apart)."""
    if method not in ("auto", "pairs", "icp"):
        raise ValueError("method must be auto, pairs or icp (got '{}')".format(method))
    S, B, nB = source.points, target.points, target.normals
    T0, pair_rms = np.eye(4), float("nan")
    if method == "pairs":
        if pairs is None or len(pairs) < 3:
            raise ValueError("method 'pairs' needs 3 or more (source point, target point) pairs")
        ps = np.asarray([p[0] for p in pairs], float)
        pt = np.asarray([p[1] for p in pairs], float)
        T0 = kabsch(ps, pt)
        pair_rms = float(np.sqrt(np.mean(np.sum((_apply(T0, ps) - pt) ** 2, axis=1))))
    lc = core()
    cand = -1
    if lc is not None:
        grid = lc.GridNN(_flat(B), 0.0)
        nb = _flat(nB)
        src = _flat(S)
        if method == "auto":
            c = lc.coarse_align(src, grid, nb, 8, 3000)
            T0, cand = _m4(c.transform), int(c.candidate)
        p = lc.IcpParams()
        p.max_points, p.trim_fraction, p.max_iterations = int(max_points), float(trim), int(max_iterations)
        p.prealign = method == "icp"
        r = lc.icp(src, grid, nb, T0.reshape(-1).tolist(), p)
        T = _m4(r.transform)
        return Registration(T, method, fit_rms(source, target, np.eye(4), trim, grid), fit_rms(source, target, T, trim, grid),
                            int(r.iterations), bool(r.converged), float(np.linalg.norm(T[:3, 3])), _angle(T), pair_rms,
                            cand, str(r.diagnostics), "c++")
    # numpy reference: candidates identity and a median-centre shift (no PCA search), then surfcompare.icp
    cands = [T0]
    if method == "auto":
        sh = np.eye(4)
        sh[:3, 3] = np.median(B, 0) - np.median(S, 0)
        cands.append(sh)
    best = None
    for k, C in enumerate(cands):
        r = sc.icp(_apply(C, S), B, nB, max_iter=max_iterations, trim=1.0 - trim, samples=max_points)
        T = r.T @ C
        if best is None or r.rms_after < best[1].rms_after:
            best = (T, r, k)
    T, r, cand = best
    return Registration(T, method, fit_rms(source, target, np.eye(4), trim), fit_rms(source, target, T, trim),
                        int(r.iterations), bool(r.converged),
                        float(np.linalg.norm(T[:3, 3])), _angle(T), pair_rms, cand if method == "auto" else -1, "",
                        "numpy")


def fit_rms(source: Surface, target: Surface, T, trim: float = 0.1, grid=None, samples: int = 20000) -> float:
    """Trimmed point-to-plane RMS of the source (a stride sample of at most `samples`) moved by T against the target:
    the worst `trim` fraction of the pairs by distance is left out, as in the ICP."""
    S = source.points[:: max(1, len(source.points) // samples)]
    s, _, d = _distances(_apply(T, S), target, grid)
    keep = np.argsort(d)[: max(3, int(math.floor(len(d) * (1.0 - trim))))]
    return float(np.sqrt(np.mean(s[keep] ** 2)))


def _angle(T) -> float:
    R = _m4(T)[:3, :3]
    c = (np.trace(R) - 1) / 2
    s = np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    return float(math.degrees(math.atan2(s, c)))


# ---------------------------------------------------------------- comparison
def stats(u: np.ndarray, s: Optional[np.ndarray] = None) -> Dict[str, float]:
    u = np.asarray(u, float)
    if len(u) == 0:
        return {"n": 0}
    lc = core()
    if lc is not None:
        d = lc.deviation_stats(_flat(u), _flat(s) if s is not None else [])
        out = dict(max=d.max, mean=d.mean, rms=d.rms, p95=d.p95, p99=d.p99, n=int(d.n))
        if s is not None:
            out.update(max_above=d.max_above, max_below=d.max_below)
        return out
    return sc._summary(u, s)


def _distances(A: np.ndarray, B: Surface, grid=None):
    """(signed, unsigned point to plane, point to point) from points A to surface B."""
    lc = core()
    if lc is not None:
        g = grid if grid is not None else lc.GridNN(_flat(B.points), 0.0)
        r = lc.surface_distances(_flat(A), g, _flat(B.normals), True)
        s = np.asarray(r.signed_distance, float)
        idx = np.asarray(r.index, np.int64)
        d = np.linalg.norm(A - B.points[idx], axis=1)
        return s, np.asarray(r.unsigned_distance, float), d
    nn = sc.GridNN(B.points, sc._spacing(B.points))
    d, i = nn.query(A)
    s0 = np.einsum("ij,ij->i", A - B.points[i], B.normals[i])
    u = np.minimum(np.abs(s0), d)
    return np.sign(s0) * u, u, d


def spacing(P: np.ndarray) -> float:
    return sc._spacing(np.asarray(P, float)) / 2.0


def compare(result: Surface, reference: Surface, tolerance: float = 0.1, cover: Optional[float] = None
            ) -> Dict[str, object]:
    """Deviation of `result` (scan or milled) from `reference` (design, or the milled stock for scan vs milled).
    result_to_reference: every result sample. reference_to_result: the reference samples the result covers (within
    `cover`, default 10 result sample spacings + 10 x tolerance, and projecting within 3 spacings of the nearest
    result sample); the rest are counted, not measured. Signed + where the result is above or outside."""
    A, B = result.points, reference.points
    sAB, uAB, _ = _distances(A, reference)
    sBA, uBA, dBA = _distances(B, result)
    h = spacing(A)
    cover = float(cover) if cover else 10.0 * h + 10.0 * float(tolerance)
    # covered: near a result sample (within `cover`) and projecting onto its tangent plane within 3 sample spacings
    # of it (a reference sample beyond the edge of a scan projects far from the edge sample)
    lateral = np.sqrt(np.maximum(dBA * dBA - sBA * sBA, 0.0))
    inside = (dBA <= cover) & (lateral <= 3.0 * h)
    sBA = -sBA                                         # + where the result is above the reference
    out = {"result": result.name, "reference": reference.name, "engine": engine(), "tolerance": float(tolerance),
           "cover": cover, "result_to_reference": stats(uAB, sAB),
           "reference_to_result": stats(uBA[inside], sBA[inside]),
           "reference_samples_outside_cover": int((~inside).sum()), "reference_samples": int(len(B))}
    out["hausdorff"] = float(max(out["result_to_reference"].get("max", 0.0),
                                 out["reference_to_result"].get("max", 0.0)))
    out["within_tolerance"] = float(np.mean(np.abs(sAB) <= tolerance)) if len(sAB) else float("nan")
    sb = np.where(inside, sBA, np.nan)
    out["_signed_result"], out["_signed_reference"] = sAB, sb
    return out


def public(res: Dict[str, object]) -> Dict[str, object]:
    """The comparison without its per-sample arrays (for JSON)."""
    return {k: v for k, v in res.items() if not k.startswith("_")}


def colors(signed: np.ndarray, tolerance: float, scale: Optional[float] = None) -> np.ndarray:
    """(n, 3) colours: white within +-tolerance, white to red above up to +scale, white to blue below down to -scale;
    grey where the value is NaN (outside the cover)."""
    s = np.asarray(signed, float)
    scale = float(scale) if scale else max(3.0 * tolerance, float(np.nanpercentile(np.abs(s), 99)) if np.isfinite(s).any() else 1.0)
    t = np.clip((np.abs(s) - tolerance) / max(scale - tolerance, 1e-12), 0.0, 1.0)
    t = np.where(np.abs(s) <= tolerance, 0.0, 0.25 + 0.75 * t)       # a step at the tolerance shows the band
    C = np.ones((len(s), 3))
    up, dn = s > 0, s < 0
    C[up, 1] = C[up, 2] = 1.0 - t[up]
    C[dn, 0] = C[dn, 1] = 1.0 - t[dn]
    C[~np.isfinite(s)] = 0.55
    return C


def display_colors(surface: Surface, signed: np.ndarray, tolerance: float, scale: Optional[float] = None
                   ) -> np.ndarray:
    """Colour per display vertex of `surface` from per-sample signed values."""
    vid = surface.vidx if surface.vidx is not None else np.arange(len(surface.points))
    v = np.where(vid >= 0, np.asarray(signed, float)[np.maximum(vid, 0)], np.nan)
    return colors(v, tolerance, scale)


def legend_text(tolerance: float, scale: float, units: str = "mm") -> str:
    return "blue: below by {s:.3g} {u} or more | white: within +-{t:.3g} {u} | red: above by {s:.3g} {u} or more".format(
        s=scale, t=tolerance, u=units)


def report_markdown(title: str, results: Dict[str, Dict[str, object]], registration: Optional[Registration] = None,
                    notes: Sequence[str] = ()) -> str:
    """Markdown report: registration and one table row per comparison (values in the data's units, mm)."""
    L = ["# " + title, ""]
    for n in notes:
        L.append("- " + n)
    if notes:
        L.append("")
    if registration is not None:
        r = registration
        L += ["## Registration ({}, {} engine)".format(r.method, r.engine), "",
              "| quantity | value |", "|---|---|",
              "| translation | {:.4f} mm |".format(r.translation), "| rotation | {:.4f} deg |".format(r.rotation_deg),
              "| trimmed RMS before | {:.4f} mm |".format(r.rms_before),
              "| trimmed RMS after | {:.4f} mm |".format(r.rms_after),
              "| iterations | {} ({}) |".format(r.iterations, "converged" if r.converged else "not converged")]
        if r.pairs_rms == r.pairs_rms:
            L.append("| picked pairs RMS | {:.4f} mm |".format(r.pairs_rms))
        if r.diagnostics:
            L.append("| notes | {} |".format(r.diagnostics.strip()))
        L.append("")
    L += ["## Deviations (mm; + = result above or outside the reference)", "",
          "| comparison | direction | max | mean | RMS | p95 | p99 | max above | max below | n |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for key, res in results.items():
        for d, lab in (("result_to_reference", "{} -> {}"), ("reference_to_result", "{} -> {}")):
            st = res[d]
            a, b = (res["result"], res["reference"]) if d == "result_to_reference" else (res["reference"], res["result"])
            if not st.get("n"):
                continue
            L.append("| {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {} |".format(
                key, lab.format(a, b), st["max"], st["mean"], st["rms"], st["p95"], st["p99"],
                st.get("max_above", float("nan")), st.get("max_below", float("nan")), st["n"]))
    L += ["", "| comparison | Hausdorff | within +-tol (result samples) | tolerance | reference samples outside "
          "cover |", "|---|---|---|---|---|"]
    for key, res in results.items():
        L.append("| {} | {:.4f} | {:.1%} | {:g} | {} of {} (cover {:.3g}) |".format(
            key, res["hausdorff"], res["within_tolerance"], res["tolerance"], res["reference_samples_outside_cover"],
            res["reference_samples"], res["cover"]))
    return "\n".join(L) + "\n"


def write_report(path_md, title: str, results: Dict[str, Dict[str, object]],
                 registration: Optional[Registration] = None, notes: Sequence[str] = (),
                 extra: Optional[Dict[str, object]] = None) -> Tuple[str, str]:
    """Write the Markdown report and a JSON twin next to it; returns both paths."""
    md = Path(path_md)
    md.write_text(report_markdown(title, results, registration, notes), encoding="utf-8")
    js = md.with_suffix(".json")
    data = {"title": title, "notes": list(notes), "comparisons": {k: public(v) for k, v in results.items()},
            "registration": registration.to_dict() if registration is not None else None}
    if extra:
        data.update(extra)
    js.write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    return str(md), str(js)
