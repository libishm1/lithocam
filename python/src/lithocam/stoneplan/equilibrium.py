# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
# Sources: Frahan.StonePack.Core/Masonry/Equilibrium/{EquilibriumMatrixBuilder,FrictionConeBuilder}.cs,
# Masonry/Solvers/{RbeQpFormulation,MasonryStabilityChecker,CraStabilityChecker,AdmmQpSolver}.cs.
"""Rigid-block equilibrium with Coulomb friction for freed pieces and stacked blocks (lithocam.offcut).

RBE (rigid block equilibrium; Livesley 1978, doi:10.1002/nme.1620121207; Kao et al. 2022, doi:10.1016/j.cad.2022.103216,
Eq. 14): contact forces at the vertices of every contact polygon, f = (f_n+, f_n-, f_t1, f_t2) per vertex, balance the
weight of every free block (force and moment about its centre of mass); the friction cone |f_t| <= mu f_n is a K-face
pyramid INSCRIBED in the true cone (mu_eff = mu cos(pi/K): conservative). The penalty QP
    min 1/2 (|f_n+|^2 + gamma |f_n-|^2 + |f_t|^2)   s.t. equilibrium, pyramid, f_n+- >= 0
is always feasible; the verdict reads the tension it needs: max f_n- <= 1e-3 x max compression -> stable.

CRA (coupled rigid-block analysis, Kao et al. 2022, Eqs. 8-11) rejects force states that only exist through
self-stress (the H-model: a beam held between two columns by friction alone). An alternating convex certificate:
given the engaged contacts and friction directions of the force state, a least-squares search for virtual block
motions dq with relative contact closing eps at every engaged vertex and sliding against friction; residual <= 0.5 eps
-> certified; otherwise the kinematically rejected contacts lose their normal force (complementarity) and the force QP
is solved again. "Certified" is sound (a feasible point of the CRA constraints); "not certified" is conservative.

The QP solver is a dense ADMM in the OSQP form (Stellato et al. 2020, doi:10.1007/s12532-020-00179-2), with the
closed-form least-squares KKT point first (the Hessian is diagonal). Sized for a few blocks and contacts.

mu (the static friction coefficient of the contact) has NO default: pass a sourced value or call sourced_friction().
Units: SI (m, kg/m^3, m/s^2) or mm with density in kg/mm^3: the verdict is scale-free; forces come out in the units of
density x volume x gravity.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ------------------------------------------------------------------ data model
@dataclass
class Block:
    id: str
    tris: np.ndarray               # closed outward triangle mesh, T x 3 x 3
    density: float
    fixed: bool = False

    def __post_init__(self):
        self.tris = np.asarray(self.tris, dtype=float).reshape(-1, 3, 3)

    def volume_com(self) -> Tuple[float, np.ndarray]:
        """Signed volume (origin tetrahedra) and volume-weighted centre of mass."""
        a, b, c = self.tris[:, 0], self.tris[:, 1], self.tris[:, 2]
        v6 = np.einsum("ij,ij->i", a, np.cross(b, c))
        V = float(v6.sum() / 6.0)
        if abs(V) < 1e-300:
            return 0.0, self.tris.reshape(-1, 3).mean(0)
        com = ((a + b + c) * v6[:, None]).sum(0) / (4.0 * v6.sum())
        return V, com


@dataclass
class Interface:
    a: str                         # block on the -normal side
    b: str                         # block the normal points into
    polygon: np.ndarray            # contact polygon vertices, K x 3
    normal: np.ndarray             # unit, from a into b

    def __post_init__(self):
        self.polygon = np.asarray(self.polygon, dtype=float).reshape(-1, 3)
        n = np.asarray(self.normal, dtype=float)
        self.normal = n / np.linalg.norm(n)
        h = np.array([1.0, 0, 0]) if abs(self.normal[0]) < 0.9 else np.array([0, 1.0, 0])
        self.t1 = np.cross(self.normal, h)
        self.t1 /= np.linalg.norm(self.t1)
        self.t2 = np.cross(self.normal, self.t1)


def box_tris(x0, y0, z0, x1, y1, z1) -> np.ndarray:
    V = np.array([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                  (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)])
    T = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6), (0, 4, 7),
         (0, 7, 3), (1, 2, 6), (1, 6, 5)]
    return V[np.asarray(T)]


def _clip_convex(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Intersection of two convex 2D polygons (Sutherland-Hodgman; Q counter-clockwise)."""
    out = [tuple(p) for p in P]
    for i in range(len(Q)):
        a, b = Q[i], Q[(i + 1) % len(Q)]
        inp, out = out, []
        if not inp:
            break
        side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])  # noqa: E731
        for j in range(len(inp)):
            p, q = np.asarray(inp[j]), np.asarray(inp[(j + 1) % len(inp)])
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(tuple(p))
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                out.append(tuple(p + t * (q - p)))
    return np.asarray(out).reshape(-1, 2)


def _ccw(P2: np.ndarray) -> np.ndarray:
    c = P2.mean(0)
    return P2[np.argsort(np.arctan2(P2[:, 1] - c[1], P2[:, 0] - c[0]))]


def _faces_of(tris: np.ndarray, ang_tol: float) -> List[Tuple[np.ndarray, float, np.ndarray]]:
    """Group coplanar triangles of a convex mesh into planar faces: (outward normal, offset, vertices)."""
    faces: List[Tuple[np.ndarray, float, List[np.ndarray]]] = []
    for t in tris:
        n = np.cross(t[1] - t[0], t[2] - t[0])
        L = float(np.linalg.norm(n))
        if L < 1e-300:
            continue
        n /= L
        d = float(n @ t[0])
        for f in faces:
            if float(f[0] @ n) > math.cos(ang_tol) and abs(f[1] - d) < 1e-9 * max(1.0, abs(d)) + 1e-12:
                f[2].extend(t)
                break
        else:
            faces.append((n, d, list(t)))
    return [(n, d, np.unique(np.round(np.asarray(v), 12), axis=0)) for n, d, v in faces]


def detect_interfaces(blocks: Sequence[Block], dist_tol: float = 1e-6, ang_tol_deg: float = 5.0
                      ) -> List[Interface]:
    """Face-to-face contacts between CONVEX blocks: opposite coplanar faces within dist_tol; the contact polygon is
    the intersection of the two faces (a planar convex clip)."""
    at = math.radians(ang_tol_deg)
    F = [_faces_of(b.tris, at) for b in blocks]
    out: List[Interface] = []
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            for ni, di, Vi in F[i]:
                for nj, dj, Vj in F[j]:
                    if float(ni @ nj) > -math.cos(at) or abs(di + dj) > dist_tol:
                        continue
                    h = np.array([1.0, 0, 0]) if abs(ni[0]) < 0.9 else np.array([0, 1.0, 0])
                    u = np.cross(ni, h)
                    u /= np.linalg.norm(u)
                    v = np.cross(ni, u)
                    A2, B2 = _ccw(np.c_[Vi @ u, Vi @ v]), _ccw(np.c_[Vj @ u, Vj @ v])
                    C = _clip_convex(A2, B2)
                    if len(C) < 3:
                        continue
                    x, y = C[:, 0], C[:, 1]
                    area = 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))
                    if area < 1e-12 * max(1.0, float(np.ptp(Vi, axis=0).max()) ** 2):
                        continue
                    P = C[:, 0:1] * u + C[:, 1:2] * v + di * ni
                    out.append(Interface(blocks[i].id, blocks[j].id, P, ni))
    return out


# ------------------------------------------------------------------ equilibrium matrix and friction pyramid
@dataclass
class System:
    A: np.ndarray                  # 6 rows per free block x 4 columns per contact vertex (n+, n-, t1, t2)
    w: np.ndarray                  # weight wrench per free block: sum of contact wrenches = -w
    free: List[str]
    cols: List[Tuple[int, int]]    # (interface, vertex) per 4-column group
    weight: Dict[str, float]


def build_system(blocks: Sequence[Block], ifaces: Sequence[Interface], gravity=(0.0, 0.0, -9.80665)) -> System:
    g = np.asarray(gravity, dtype=float)
    free = [b.id for b in blocks if not b.fixed]
    row = {bid: 6 * k for k, bid in enumerate(free)}
    com, weight = {}, {}
    for b in blocks:
        V, c = b.volume_com()
        com[b.id] = c
        weight[b.id] = b.density * abs(V)
    cols = [(k, v) for k, f in enumerate(ifaces) for v in range(len(f.polygon))]
    A = np.zeros((6 * len(free), 4 * len(cols)))
    j = 0
    for k, f in enumerate(ifaces):
        for v, p in enumerate(f.polygon):
            for bid, s in ((f.b, 1.0), (f.a, -1.0)):          # force on b = +f, on a = -f
                if bid not in row:
                    continue
                r0, r = row[bid], p - com[bid]
                for c, e in enumerate((f.normal, -f.normal, f.t1, f.t2)):
                    A[r0:r0 + 3, 4 * j + c] += s * e
                    A[r0 + 3:r0 + 6, 4 * j + c] += s * np.cross(r, e)
            j += 1
    w = np.zeros(6 * len(free))
    for bid in free:
        w[row[bid]:row[bid] + 3] = weight[bid] * g
    return System(A, w, free, cols, weight)


def friction_pyramid(n_vertices: int, mu: float, faces: int = 8, inscribed: bool = True) -> Tuple[np.ndarray, float]:
    """Rows cos(th_k) f_t1 + sin(th_k) f_t2 - mu_eff (f_n+ - f_n-) <= 0, K per vertex; mu_eff = mu cos(pi/K) when
    inscribed (the pyramid lies inside the Coulomb cone)."""
    if mu is None or not mu > 0:
        raise ValueError("mu (static friction coefficient) must be a sourced value > 0; it has no default")
    if faces < 3:
        raise ValueError("faces must be >= 3")
    me = mu * math.cos(math.pi / faces) if inscribed else mu
    G = np.zeros((faces * n_vertices, 4 * n_vertices))
    for v in range(n_vertices):
        for k in range(faces):
            th = 2 * math.pi * k / faces
            r = faces * v + k
            G[r, 4 * v:4 * v + 4] = (-me, me, math.cos(th), math.sin(th))
    return G, me


# ------------------------------------------------------------------ dense OSQP-form ADMM
def admm_qp(Pd: np.ndarray, q: np.ndarray, C: np.ndarray, lo: np.ndarray, hi: np.ndarray, x0=None,
            eps_abs: float = 1e-7, eps_rel: float = 1e-7, rho: float = 0.1, sigma: float = 1e-6,
            alpha: float = 1.6, max_iter: int = 20000):
    """min 1/2 x'Px + q'x s.t. lo <= Cx <= hi (P dense or its diagonal as a vector). OSQP iteration with per-row
    rho (equalities x 1e3, free rows 1e-6) and the OSQP adaptive-rho rule. Returns (x, status)."""
    n = len(q)
    P = np.diag(Pd) if Pd.ndim == 1 else np.asarray(Pd, dtype=float)
    eq = np.isclose(lo, hi)
    free = np.isinf(lo) & np.isinf(hi)

    def rows(r):
        return np.where(eq, 1e3 * r, np.where(free, 1e-6, r))

    def factor(R):
        L = np.linalg.cholesky(P + sigma * np.eye(n) + C.T @ (R[:, None] * C))
        return lambda b: np.linalg.solve(L.T, np.linalg.solve(L, b))

    R = rows(rho)
    solve = factor(R)
    x = np.zeros(n) if x0 is None else np.asarray(x0, dtype=float).copy()
    z = np.clip(C @ x, lo, hi)
    y = np.zeros(len(lo))
    for it in range(max_iter):
        xt = solve(sigma * x - q + C.T @ (R * z - y))
        zt = C @ xt
        x = alpha * xt + (1 - alpha) * x
        zr = alpha * zt + (1 - alpha) * z
        zn = np.clip(zr + y / R, lo, hi)
        y = y + R * (zr - zn)
        z = zn
        if it % 25 == 0 or it == max_iter - 1:
            Cx = C @ x
            rp = float(np.abs(Cx - z).max(initial=0.0))
            rd = float(np.abs(P @ x + q + C.T @ y).max(initial=0.0))
            sp = max(float(np.abs(Cx).max(initial=0.0)), float(np.abs(z).max(initial=0.0)))
            sd = max(float(np.abs(P @ x).max(initial=0.0)), float(np.abs(C.T @ y).max(initial=0.0)),
                     float(np.abs(q).max(initial=0.0)))
            if rp <= eps_abs + eps_rel * sp and rd <= eps_abs + eps_rel * sd:
                return x, "optimal"
            if it and it % 100 == 0:                           # OSQP adaptive rho
                ratio = math.sqrt((rp / max(sp, 1e-30)) / max(rd / max(sd, 1e-30), 1e-30))
                if ratio > 5.0 or ratio < 0.2:
                    rho = min(max(rho * ratio, 1e-6), 1e6)
                    R = rows(rho)
                    solve = factor(R)
    return x, "max_iter"

# ------------------------------------------------------------------ RBE
def _feasible_point(A, b, G, lob, hib) -> Optional[np.ndarray]:
    """A point of {A f = b, G f <= 0, lob <= f <= hib} minimising the summed f_n- (scipy HiGHS), or None if empty.
    Without scipy: None is never returned and the ADMM decides."""
    try:
        from scipy.optimize import linprog
    except ImportError:                                       # pragma: no cover
        return np.zeros(A.shape[1])
    n = A.shape[1]
    c = np.zeros(n)
    c[1::4] = 1.0
    bounds = [(None if np.isinf(l) else l, None if np.isinf(h) else h) for l, h in zip(lob, hib)]
    r = linprog(c, A_ub=G, b_ub=np.zeros(len(G)), A_eq=A, b_eq=b, bounds=bounds, method="highs")
    return r.x if r.status == 0 else None


@dataclass
class RbeResult:
    stable: bool
    status: str
    message: str
    forces: np.ndarray             # V x 4: (f_n+, f_n-, f_t1, f_t2) per contact vertex
    max_compression: float
    max_tension: float
    max_utilization: float         # |f_t| / (mu_eff f_n) over loaded vertices
    system: Optional[System] = None


def rbe(blocks: Sequence[Block], ifaces: Sequence[Interface], mu: float, faces: int = 8, inscribed: bool = True,
        gravity=(0.0, 0.0, -9.80665), gamma: float = 1e3, zero_cols: Sequence[int] = ()) -> RbeResult:
    """Penalty RBE (Kao 2022 Eq. 14). zero_cols forces force columns to 0 (the CRA complementarity step)."""
    touched = {f.a for f in ifaces} | {f.b for f in ifaces}
    free = [b for b in blocks if not b.fixed]
    for b in free:
        if b.id not in touched:
            return RbeResult(False, "infeasible", "free block '{}' has no contact (floating)".format(b.id),
                             np.zeros((0, 4)), 0, 0, 0)
        if abs(b.volume_com()[0]) < 1e-300:
            return RbeResult(False, "infeasible", "free block '{}' has zero volume (open or flat mesh)".format(b.id),
                             np.zeros((0, 4)), 0, 0, 0)
    if not free:
        return RbeResult(True, "optimal", "all blocks are fixed", np.zeros((0, 4)), 0, 0, 0)
    S = build_system(blocks, ifaces, gravity)
    nv = len(S.cols)
    G, me = friction_pyramid(nv, mu, faces, inscribed)
    n = 4 * nv
    H = np.tile([1.0, gamma, 1.0, 1.0], nv)
    lob, hib = np.full(n, -np.inf), np.full(n, np.inf)
    lob[0::4] = lob[1::4] = 0.0
    for c in zero_cols:
        lob[c] = hib[c] = 0.0
    C = np.vstack([S.A, G, np.eye(n)])
    lo = np.r_[-S.w, np.full(len(G), -np.inf), lob]
    hi = np.r_[-S.w, np.zeros(len(G)), hib]
    # least-squares KKT point of the equality-constrained diagonal QP: x = H^-1 A' lambda
    Hi = 1.0 / H
    x0 = None
    try:
        K = (S.A * Hi) @ S.A.T
        lam = np.linalg.lstsq(K, -S.w, rcond=None)[0]
        x0 = Hi * (S.A.T @ lam)
        for c in zero_cols:
            x0[c] = 0.0
        fn = x0[0::4] - x0[1::4]                            # split preserves A f and the pyramid rows
        x0[0::4], x0[1::4] = np.maximum(fn, 0.0), np.maximum(-fn, 0.0)
    except np.linalg.LinAlgError:
        pass
    scale = max(1e-300, float(np.abs(S.w).max()))
    # feasibility first (LP, HiGHS): the pyramid forces f_n+ - f_n- >= 0 at every vertex, so a load that needs
    # tension makes the set {A f = -w, pyramid, bounds} EMPTY (the Lean cra_farkas alternative). The QP below only
    # runs on a non-empty set.
    lp = _feasible_point(S.A, -S.w / scale, G, lob, hib)
    if lp is None:
        F0 = np.zeros((nv, 4))
        return RbeResult(False, "infeasible", "NOT RBE-stable: no compressive force state inside the friction cone "
                         "balances the load (the piece tips or slides)", F0, 0.0, float("inf"), float("inf"), S)
    if x0 is None or not np.all(G @ x0 <= 1e-9 * scale):
        x0 = lp * scale
    ok_ls = (x0 is not None and np.all(G @ x0 <= 1e-9 * scale) and float(x0[1::4].max(initial=0.0)) <= 0.0 and
             float(np.abs(S.A @ x0 + S.w).max(initial=0.0)) <= 1e-9 * scale and not zero_cols)
    if ok_ls:
        x, status = x0, "optimal"
    else:
        xs, status = admm_qp(H, np.zeros(n), C, lo / scale, hi / scale, None if x0 is None else x0 / scale,
                             eps_abs=1e-5, eps_rel=1e-5, max_iter=40000)
        x = xs * scale
    res = float(np.abs(S.A @ x + S.w).max(initial=0.0)) / scale
    F = x.reshape(-1, 4)
    comp = float(F[:, 0].max(initial=0.0))
    ten = float(F[:, 1].max(initial=0.0))
    floor = max(1e-300, 1e-4 * comp)
    ft = np.hypot(F[:, 2], F[:, 3])
    util = float(np.where(F[:, 0] >= floor, ft / (me * np.maximum(F[:, 0], floor)), 0.0).max(initial=0.0))
    if status != "optimal":
        return RbeResult(False, status, "RBE QP did not converge ({})".format(status), F, comp, ten, util, S)
    if res > 1e-3:
        return RbeResult(False, "audit", "equilibrium residual {:.1e} (relative) after the solve: inconclusive"
                         .format(res), F, comp, ten, util, S)
    stable = ten <= 1e-3 * max(comp, 1e-300)
    msg = ("RBE-stable: compressive force state (max compression {:.4g}, friction utilization {:.2f})".format(
        comp, util) if stable else
        "NOT RBE-stable: needs tension {:.4g} against compression {:.4g}".format(ten, comp))
    return RbeResult(stable, status, msg, F, comp, ten, util, S)


# ------------------------------------------------------------------ CRA
@dataclass
class CraResult:
    stable: bool
    certified: bool
    message: str
    iterations: int
    residual: float                # worst engaged-contact residual, in units of eps
    rbe: RbeResult
    final: RbeResult


def _mean_edge(ifaces) -> float:
    e = [float(np.linalg.norm(f.polygon[(i + 1) % len(f.polygon)] - f.polygon[i]))
         for f in ifaces for i in range(len(f.polygon))]
    return max(1e-12, float(np.mean(e))) if e else 1.0


def cra(blocks: Sequence[Block], ifaces: Sequence[Interface], mu: float, faces: int = 8, inscribed: bool = True,
        gravity=(0.0, 0.0, -9.80665), max_outer: int = 12) -> CraResult:
    """CRA by alternating convex certificate search (port of CraStabilityChecker.Check)."""
    r0 = rbe(blocks, ifaces, mu, faces, inscribed, gravity)
    if not r0.stable:
        return CraResult(False, False, "RBE-unstable, so CRA-unstable: " + r0.message, 0, float("nan"), r0, r0)
    if r0.system is None:
        return CraResult(True, True, r0.message, 0, 0.0, r0, r0)
    eps = 1e-4 * _mean_edge(ifaces)
    eta = 100.0 * eps
    S = r0.system
    nq = S.A.shape[0]
    # geometric duality: relative virtual displacement of a contact component = column of A transposed x dq
    Ag = S.A
    zero: set = set()
    cur = r0
    last = float("nan")
    for outer in range(1, max_outer + 1):
        F = cur.forces
        fn = F[:, 0] - F[:, 1]
        maxfn = float(fn.max(initial=0.0))
        ftol = max(1e-300, 1e-2 * maxfn)
        eng = [v for v in range(len(F)) if fn[v] > ftol]
        fr = [v for v in range(len(F)) if math.hypot(F[v, 2], F[v, 3]) > ftol]
        if not eng:
            return CraResult(False, False, "no engaged contact remains: CRA-unstable", outer, last, r0, cur)
        wgt = np.sqrt(np.maximum(fn[eng], 0.0) / max(maxfn, 1e-300))
        nb = len(fr)
        m = nq + nb
        rows, rhs = [], []
        for i, v in enumerate(eng):                         # w (closing - eps) / eps; closing = -(A' dq)_n
            r = np.zeros(m)
            r[:nq] = -wgt[i] * Ag[:, 4 * v] / eps
            rows.append(r)
            rhs.append(wgt[i])
        for i, v in enumerate(fr):                          # (dd_t + beta f_t_hat) / eps
            ft = math.hypot(F[v, 2], F[v, 3])
            for c, comp in ((2, F[v, 2] / ft), (3, F[v, 3] / ft)):
                r = np.zeros(m)
                r[:nq] = Ag[:, 4 * v + c] / eps
                r[nq + i] = comp
                rows.append(r)
                rhs.append(0.0)
        J, t = np.asarray(rows), np.asarray(rhs)
        H = J.T @ J + 1e-9 * np.eye(m)
        cvec = -J.T @ t
        ineq, ub = [], []
        for v in range(len(F)):
            r = np.zeros(m)
            r[:nq] = -Ag[:, 4 * v]
            ineq.append(r)
            ub.append(eps)                                  # non-penetration: closing <= eps
            for c in (0, 2, 3):
                r = np.zeros(m)
                r[:nq] = Ag[:, 4 * v + c]
                ineq.append(r)
                ub.append(eta)
                ineq.append(-r)
                ub.append(eta)
        Ci, ub = np.asarray(ineq), np.asarray(ub)
        try:
            x = np.linalg.solve(H, -cvec)
        except np.linalg.LinAlgError:
            x = None
        feas = x is not None and np.all(Ci @ x <= ub + 0.05 * eta) and np.all(x[nq:] >= -1e-12)
        if not feas:
            Cb = np.vstack([Ci, np.eye(m)[nq:]]) if nb else Ci
            lo = np.r_[np.full(len(Ci), -np.inf), np.zeros(nb)]
            hi = np.r_[ub, np.full(nb, np.inf)]
            x, st = admm_qp(H, cvec, Cb, lo, hi, x, eps_abs=1e-6, eps_rel=1e-5, max_iter=6000)
            if st != "optimal":
                x, st = admm_qp(H, cvec, Cb, lo, hi, x, eps_abs=1e-4, eps_rel=1e-4, max_iter=20000)
            if st != "optimal":
                return CraResult(False, False, "certificate QP did not converge (iteration {})".format(outer),
                                 outer, last, r0, cur)
        dq, beta = x[:nq], x[nq:]
        dn = np.asarray([-float(Ag[:, 4 * v] @ dq) for v in eng])   # closing
        resid = wgt * np.abs(dn - eps) / eps
        last = float(resid.max(initial=0.0))
        align = []
        for i, v in enumerate(fr):
            ft = math.hypot(F[v, 2], F[v, 3])
            d1, d2 = float(Ag[:, 4 * v + 2] @ dq), float(Ag[:, 4 * v + 3] @ dq)
            align.append(math.hypot(d1 + beta[i] * F[v, 2] / ft, d2 + beta[i] * F[v, 3] / ft) / eps)
        if last <= 0.5:
            return CraResult(True, True, "CRA-certified stable: a consistent virtual motion exists (residual "
                             "{:.2f} eps, {} engaged contacts, iteration {})".format(last, len(eng), outer),
                             outer, last, r0, cur)
        drop = max(0.5, 0.75 * last)
        before = len(zero)
        for i, v in enumerate(eng):
            if resid[i] > drop:
                zero.update((4 * v, 4 * v + 1))
        for i, v in enumerate(fr):
            if align[i] > 2.0:
                zero.update((4 * v + 2, 4 * v + 3))
        if len(zero) == before:
            return CraResult(False, False, "not CRA-certifiable: residual {:.2f} eps and no further restriction"
                             .format(last), outer, last, r0, cur)
        cur = rbe(blocks, ifaces, mu, faces, inscribed, gravity, zero_cols=sorted(zero))
        if not cur.stable:
            return CraResult(False, False, "CRA-UNSTABLE: the RBE force state relied on kinematically impossible "
                             "contacts (self-stress). " + cur.message, outer, last, r0, cur)
    return CraResult(False, False, "not CRA-certified within {} iterations (conservative)".format(max_outer),
                     max_outer, last, r0, cur)


# ------------------------------------------------------------------ friction source
FRICTION_QUANTITIES = ("friction_coefficient", "static_friction_coefficient", "sliding_friction_coefficient",
                       "friction_angle", "basic_friction_angle", "residual_friction_angle")


def sourced_friction(material: str) -> Optional[Dict[str, object]]:
    """The lowest sourced static friction coefficient for a material from lithocam.materials_mechanics, or None when
    no row exists. Angles (deg) are converted with tan. The low end is taken: the sliding check is conservative."""
    from .. import materials_mechanics as mm
    best = None
    for r in mm.lookup(material):
        q = str(r.get("quantity", ""))
        if q not in FRICTION_QUANTITIES or r.get("low") is None:
            continue
        lo = float(r["low"])
        mu = math.tan(math.radians(lo)) if "angle" in q else lo
        if mu > 0 and (best is None or mu < best["mu"]):
            best = {"mu": mu, "quantity": q, "row": r}
    return best


def resting_piece(piece_tris, support_polygons, support_normal=(0.0, 0.0, 1.0), density: float = 2700.0,
                  mu: Optional[float] = None, gravity=(0.0, 0.0, -9.80665), coupled: bool = True):
    """One freed piece on fixed support faces (e.g. the kerf floor or the bench): RBE, then CRA when coupled.
    support_polygons: list of contact polygons (K x 3) on the piece's underside; support_normal points from the
    support into the piece. Returns CraResult (coupled) or RbeResult."""
    ground = Block("support", box_tris(-1, -1, -2, 1, 1, -1), 1.0, fixed=True)
    piece = Block("piece", piece_tris, density)
    ifs = [Interface("support", "piece", P, support_normal) for P in support_polygons]
    return cra([ground, piece], ifs, mu, gravity=gravity) if coupled else rbe([ground, piece], ifs, mu,
                                                                              gravity=gravity)
