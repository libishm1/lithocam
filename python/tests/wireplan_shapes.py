# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Analytic ruled-face reports and adjacencies for the lithocam.wireplan tests (numpy only). Units mm.

Every size here is a test value, not a process value."""
import math

import numpy as np


def _plane_chords(poly, direction, n):
    """n chords of the planar convex polygon `poly` (k, 3) along `direction` (in its plane), evenly across it."""
    poly = np.asarray(poly, float)
    c = poly.mean(0)
    nrm = np.cross(poly[1] - poly[0], poly[2] - poly[0])
    nrm /= np.linalg.norm(nrm)
    d = np.asarray(direction, float)
    d = d - (d @ nrm) * nrm
    d /= np.linalg.norm(d)
    w = np.cross(nrm, d)
    off = (poly - c) @ w
    out = []
    for i in range(n):
        o = off.min() + (i + 0.5) / n * (off.max() - off.min())
        p = c + o * w
        ts = []
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            sa, sb = (a - p) @ w, (b - p) @ w
            if (sa > 0) != (sb > 0):
                x = a + sa / (sa - sb) * (b - a)
                ts.append((x - p) @ d)
        if len(ts) >= 2:
            out.append((p + min(ts) * d, p + max(ts) * d))
    return out


def _face(index, rulings, normal_fn, surface="plane", label="wire"):
    rs = []
    for p0, p1 in rulings:
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = np.asarray(normal_fn((p0 + p1) / 2), float)
        n = n / np.linalg.norm(n)
        rs.append({"p0": p0.tolist(), "p1": p1.tolist(), "length": float(np.linalg.norm(p1 - p0)),
                   "normal": n.tolist()})
    return {"index": index, "surface": surface, "ruled": "exact", "family": None, "label": label,
            "reason": "test face", "rulings": rs, "coverage": 1.0}


def prism(n_sides=6, radius=100.0, height=400.0, z0=0.0, n_rulings=7, side_family="horizontal"):
    """(report, adjacency) of a vertical prism over a regular polygon: faces 0..n-1 the sides, n the top, n+1 the
    bottom. The side faces' report rulings run `side_family` (horizontal: a plane family the grouping re-derives)."""
    ang = 2 * math.pi * np.arange(n_sides) / n_sides
    base = np.c_[radius * np.cos(ang), radius * np.sin(ang), np.full(n_sides, z0)]
    top = base + [0, 0, height]
    faces, edges, bnd = [], [], {}
    for k in range(n_sides):
        a, b = base[k], base[(k + 1) % n_sides]
        quad = np.array([a, b, top[(k + 1) % n_sides], top[k]])
        out = np.r_[(a + b)[:2] / 2, 0]
        out /= np.linalg.norm(out)
        d = (b - a) if side_family == "horizontal" else np.array([0, 0, 1.0])
        faces.append(_face(k, _plane_chords(quad, d, n_rulings), lambda p, o=out: o))
        bnd[str(k)] = quad.tolist()
        edges.append({"faces": [k, (k + 1) % n_sides],
                      "points": [b.tolist(), ((b + top[(k + 1) % n_sides]) / 2).tolist(),
                                 top[(k + 1) % n_sides].tolist()]})
        edges.append({"faces": [k, n_sides], "points": [top[k].tolist(), top[(k + 1) % n_sides].tolist()]})
        edges.append({"faces": [k, n_sides + 1], "points": [a.tolist(), b.tolist()]})
    faces.append(_face(n_sides, _plane_chords(top, [1, 0, 0], n_rulings), lambda p: [0, 0, 1.0]))
    faces.append(_face(n_sides + 1, _plane_chords(base[::-1], [1, 0, 0], n_rulings), lambda p: [0, 0, -1.0]))
    bnd[str(n_sides)] = top.tolist()
    bnd[str(n_sides + 1)] = base[::-1].tolist()
    edges = [{"faces": sorted(e["faces"]), "points": e["points"]} for e in edges]
    rules = {"wire_diameter": 7.0, "tool_radius": 5.0}
    adj = {"source": "given", "edges": edges, "boundaries": {k: [v] for k, v in bnd.items()}}
    return {"faces": faces, "rules": rules, "scale": float(2 * radius + height)}, adj


def cylinder_strips(radius=100.0, height=300.0, n_theta=24, per_strip=3, n_z=4):
    """(report, V, F, face_triangles): the side of a faceted cylinder (n_theta facets, n_z rows) split into strips of
    `per_strip` facets; each strip is a mesh face whose rulings are vertical lines at its facet centres."""
    th = 2 * math.pi * np.arange(n_theta) / n_theta
    zs = np.linspace(0.0, height, n_z + 1)
    V = np.array([[radius * math.cos(t), radius * math.sin(t), z] for z in zs for t in th])
    F, owner = [], []
    for r in range(n_z):
        for k in range(n_theta):
            a, b = r * n_theta + k, r * n_theta + (k + 1) % n_theta
            c, d = a + n_theta, b + n_theta
            F += [[a, b, d], [a, d, c]]
            owner += [k // per_strip] * 2
    F = np.array(F)
    owner = np.array(owner)
    faces, tris = [], []
    for s in range(n_theta // per_strip):
        rs = []
        for k in range(s * per_strip, (s + 1) * per_strip):
            p = (V[k] + V[(k + 1) % n_theta]) / 2
            rs.append((p.copy(), p + [0, 0, height]))
        faces.append(_face(s, rs, lambda q: np.r_[q[:2], 0], surface="mesh"))
        tris.append(np.nonzero(owner == s)[0])
    return {"faces": faces, "rules": {"wire_diameter": 7.0}, "scale": float(2 * radius + height)}, V, F, tris


def hypar_face(index=0, L=400.0, W=300.0, h=(150.0, 250.0, 250.0, 150.0), n=9):
    """One hyperbolic paraboloid face z = h00 (1-u)(1-v) + h10 u (1-v) + h01 (1-u) v + h11 u v over [0, L] x [0, W],
    rulings of constant u (lines along y), outward normal up."""
    h00, h10, h01, h11 = h

    def z(x, y):
        u, v = x / L, y / W
        return h00 * (1 - u) * (1 - v) + h10 * u * (1 - v) + h01 * (1 - u) * v + h11 * u * v

    def normal(p):
        u, v = p[0] / L, p[1] / W
        zx = ((h10 - h00) * (1 - v) + (h11 - h01) * v) / L
        zy = ((h01 - h00) * (1 - u) + (h11 - h10) * u) / W
        return [-zx, -zy, 1.0]
    rs = [((x, 0.0, z(x, 0.0)), (x, W, z(x, W))) for x in (np.arange(n) + 0.5) / n * L]
    return _face(index, rs, normal, surface="bspline")


def crossing_pair(scale=100.0, n=10):
    """(report, adjacency): face 0 has vertical rulings in the plane y = 0, x < 0; face 1 is a hyperbolic paraboloid
    from the shared edge x = y = 0 whose rulings (100 (s, s, 0) to 100 (-s, -s / 2, 1)) pass through face 0's
    rulings. Each face alone is fine; the two must not chain."""
    ss = (np.arange(n) + 0.5) / n
    A = [((-s * scale, 0, 0), (-s * scale, 0, scale)) for s in ss]
    B = [((s * scale, s * scale, 0), (-s * scale, -0.5 * s * scale, scale)) for s in ss]

    def nb(p):
        t = p[2] / scale
        s = p[1] / scale / (1 - 1.5 * t) if abs(1 - 1.5 * t) > 1e-9 else 0.0
        return np.cross([1 - 2 * t, 1 - 1.5 * t, 0], [-2 * s, -1.5 * s, 1])
    rep = {"faces": [_face(0, A, lambda p: [0, -1.0, 0], surface="bspline"), _face(1, B, nb, surface="bspline")],
           "rules": {"wire_diameter": 7.0}, "scale": 3 * scale}
    adj = {"source": "given", "edges": [{"faces": [0, 1], "points": [[0, 0, 0], [0, 0, scale / 2], [0, 0, scale]]}]}
    return rep, adj
