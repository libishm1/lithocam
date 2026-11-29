# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Fit a part inside a scanned stone: where it goes, how much stone is left round it, or why it does not fit.

    res = fit_part(part_V, part_F, stock, allowance_mm=5.0, rotation="axis", axis=(0, 0, 1))
    res.ok, res.placement (4x4, part mm -> cell mm), res.least_margin_mm, res.where, res.margin_vertex_mm
    res.refusal         None, or {"code": "DOES_NOT_FIT", "regions": [...]} with the best placement still given

Margin. For a point x on the part surface, its clearance is its depth inside the INNER solid (the scan shrunk by
the uncertainty u): -(signed distance to the scan + u). Its margin is the clearance minus the caller's allowance.
The least margin is the smallest over the part surface. The part fits when the least margin is >= 0.

Search (deterministic; no random numbers):
1. Rotations allowed: "fixed" (the start orientation only), "axis" (`n_axis` equal turns about a cell-frame axis
   through the start orientation; `up` or `face_down` set the start so a part direction points to cell +z or -z,
   and turn about z), "free" (directions of the part's z axis on a spherical Fibonacci lattice of `n_dirs` plus the
   six axis directions, each with `n_spins` equal turns about it; the start orientation is in the set).
2. For each rotation the translation is found by a pattern search (14 directions, the step halved when no move
   improves) on the grid INNER field, from the deepest grid node of INNER, using `coarse_samples` surface points of
   the part (farthest-point sampled).
3. The `top_k` best are refined together in rotation (small turns about the allowed axes) and translation, with
   `refine_samples` points, down to `min_turn_deg` and cell / 16.
4. The `verify_k` best refined placements are compared EXACTLY (no grid) on a coarse lattice of the part surface;
   the best is then measured exactly on a fine lattice (spacing `verify_spacing_mm`): every lattice point gets its
   exact signed distance to the scan mesh. Every part surface point lies within the lattice's covering radius r of
   a sample and the distance is 1-Lipschitz, so the true least margin is in [least_margin - r, least_margin].

Objectives: maximise the least margin. The secondary objective of the brief, the roughing volume outside the part
within the rock, is rock volume - part volume for every placement where the part lies inside the rock, so it cannot
separate two fitting placements; it is reported, and ties are broken by the order of the rotation set.
The search is a grid plus local refinement, not a proof of the global best: the report states its size.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from . import _geom as G
from .stock import ScannedStock

_TRANS_DIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] +
                       [[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
_TRANS_DIRS /= np.linalg.norm(_TRANS_DIRS, axis=1, keepdims=True)


class FitError(ValueError):
    """Codes: BAD_ARGUMENT, NEGATIVE, NON_FINITE, EMPTY, NOT_CLOSED, INSIDE_OUT, DOES_NOT_FIT,
    ENTERS_UNSEEN_REGION (from require())."""

    def __init__(self, code: str, message: str = ""):
        if not message:
            code, message = "BAD_ARGUMENT", code
        super().__init__("{}: {}".format(code, message))
        self.code = code
        self.message = message


def _allowance(x) -> float:
    if x is None:
        raise FitError("BAD_ARGUMENT", "state the allowance in mm (stone left round the part); there is no default")
    try:
        x = float(x)
    except (TypeError, ValueError):
        raise FitError("BAD_ARGUMENT", "the allowance must be a number")
    if not math.isfinite(x):
        raise FitError("NON_FINITE", "the allowance is not finite")
    if x < 0:
        raise FitError("NEGATIVE", "the allowance must be >= 0 mm (got {})".format(x))
    return x


def _part(part_V, part_F):
    V = np.asarray(part_V, dtype=np.float64)
    F = np.asarray(part_F)
    if V.size == 0 or F.size == 0:
        raise FitError("EMPTY", "the part mesh has no vertices or no faces")
    if not np.all(np.isfinite(V)):
        raise FitError("NON_FINITE", "the part mesh has non-finite coordinates")
    PV, PF = G.as_mesh(V, F)
    et = G.edge_table(PF)
    if not (np.all(et.count == 2) and np.all(et.forward == 1)):
        raise FitError("NOT_CLOSED", "the part mesh must be closed and consistently oriented")
    if G.signed_volume(PV, PF) <= 0:
        raise FitError("INSIDE_OUT", "the part mesh is inside out (negative volume)")
    return PV, PF


@dataclass
class FitResult:
    ok: bool
    placement: np.ndarray
    allowance_mm: float
    uncertainty_mm: float
    least_margin_mm: float
    least_clearance_mm: float
    margin_lower_bound_mm: float
    where: dict
    margin_vertex_mm: np.ndarray
    volumes: dict
    search: dict
    verification: dict
    refusal: Optional[dict] = None
    warnings: List[str] = field(default_factory=list)
    unseen: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "placement": np.asarray(self.placement).tolist(), "allowance_mm": self.allowance_mm,
                "uncertainty_mm": self.uncertainty_mm, "least_margin_mm": self.least_margin_mm,
                "least_clearance_mm": self.least_clearance_mm, "margin_lower_bound_mm": self.margin_lower_bound_mm,
                "where": self.where, "margin_vertex_min_mm": float(self.margin_vertex_mm.min()),
                "margin_vertex_max_mm": float(self.margin_vertex_mm.max()), "volumes": self.volumes,
                "search": self.search, "verification": self.verification, "refusal": self.refusal,
                "warnings": list(self.warnings), "unseen": self.unseen}

    def require(self) -> "FitResult":
        if not self.ok:
            raise FitError(self.refusal["code"], self.refusal["message"])
        return self


# ---------------------------------------------------------------- rotation sets
def fibonacci_dirs(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(np.maximum(0, 1 - z * z))
    phi = math.pi * (3 - math.sqrt(5)) * i
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def rotation_set(mode: str, R0: np.ndarray, axis=(0, 0, 1), n_axis: int = 72, n_dirs: int = 60,
                 n_spins: int = 12):
    """(rotations (K, 3, 3), description). Each rotation maps the part frame to the cell frame."""
    if mode == "fixed":
        return R0[None].copy(), {"mode": "fixed", "rotations": 1}
    if mode == "axis":
        ang = 2 * math.pi * np.arange(n_axis) / n_axis
        Rs = np.stack([G.rotation_about(axis, a) @ R0 for a in ang])
        return Rs, {"mode": "axis", "axis": list(map(float, axis)), "rotations": int(n_axis),
                    "step_deg": 360.0 / n_axis}
    if mode == "free":
        dirs = np.vstack([np.eye(3), -np.eye(3), fibonacci_dirs(n_dirs)])
        dirs = np.vstack([[0, 0, 1.0], dirs])
        _, first = np.unique(np.round(dirs, 9), axis=0, return_index=True)
        dirs = dirs[np.sort(first)]
        Rs = []
        for d in dirs:
            A = G.rotation_aligning([0, 0, 1.0], d)
            for k in range(n_spins):
                Rs.append(G.rotation_about(d, 2 * math.pi * k / n_spins) @ A @ R0)
        spacing = math.degrees(math.sqrt(4 * math.pi / len(dirs)))
        return np.stack(Rs), {"mode": "free", "directions": int(len(dirs)), "spins": int(n_spins),
                              "rotations": int(len(Rs)), "direction_spacing_deg": spacing,
                              "spin_step_deg": 360.0 / n_spins}
    raise FitError("BAD_ARGUMENT", "rotation must be fixed, axis or free")


def farthest_points(P: np.ndarray, k: int) -> np.ndarray:
    """Deterministic farthest-point sample (starts at the point farthest from the centroid)."""
    if len(P) <= k:
        return P.copy()
    sel = [int(np.argmax(((P - P.mean(0)) ** 2).sum(1)))]
    d = ((P - P[sel[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        sel.append(i)
        d = np.minimum(d, ((P - P[i]) ** 2).sum(1))
    return P[sel]


# ---------------------------------------------------------------- evaluation
def _margins(stock: ScannedStock, S: np.ndarray, Rs: np.ndarray, ts: np.ndarray, allowance: float,
             max_pts: int = 2_000_000, allow_unseen: bool = False) -> np.ndarray:
    K = len(Rs)
    out = np.empty(K)
    per = max(1, max_pts // max(len(S), 1))
    for i in range(0, K, per):
        R, t = Rs[i:i + per], ts[i:i + per]
        X = np.einsum("kij,nj->kni", R, S) + t[:, None, :]
        Y = X.reshape(-1, 3)
        sd = (stock.sd_scan(Y) if allow_unseen else stock.sd_certain_grid(Y)).reshape(len(R), len(S)) + stock.u
        out[i:i + per] = (-sd).min(1) - allowance
    return out


def _pattern_translate(stock, S, Rs, t0, step0, step_min, allowance, allow_unseen=False, max_iter=60):
    B = len(Rs)
    t = np.repeat(np.asarray(t0, float)[None], B, 0) if np.ndim(t0) == 1 else np.asarray(t0, float).copy()
    step = np.full(B, float(step0))
    D = np.vstack([np.zeros((1, 3)), _TRANS_DIRS])
    cur = _margins(stock, S, Rs, t, allowance, allow_unseen=allow_unseen)
    evals = B
    for _ in range(max_iter):
        act = step >= step_min
        if not act.any():
            break
        idx = np.nonzero(act)[0]
        cand = t[idx, None, :] + step[idx, None, None] * D[None, 1:]
        Rr = np.repeat(Rs[idx], len(D) - 1, axis=0)
        m = _margins(stock, S, Rr, cand.reshape(-1, 3), allowance, allow_unseen=allow_unseen).reshape(len(idx), -1)
        evals += m.size
        j = np.argmax(m, axis=1)
        mv = m[np.arange(len(idx)), j]
        better = mv > cur[idx] + 1e-9
        bi = idx[better]
        t[bi] = cand[better, j[better]]
        cur[bi] = mv[better]
        step[idx[~better]] *= 0.5
    return t, cur, evals


def _refine(stock, S, Rs, ts, cur, allowance, rot_axes, turn0, turn_min, step0, step_min, allow_unseen=False,
            max_iter=120):
    B = len(Rs)
    Rs, ts, cur = Rs.copy(), ts.copy(), cur.copy()
    turn = np.full(B, float(turn0))
    step = np.full(B, float(step0))
    moves = [("t", d) for d in _TRANS_DIRS] + [("r", s * np.asarray(a, float)) for a in rot_axes for s in (1, -1)]
    evals = 0
    for _ in range(max_iter):
        act = (turn >= turn_min) | (step >= step_min)
        if not act.any():
            break
        idx = np.nonzero(act)[0]
        CR, CT = [], []
        for kind, v in moves:
            if kind == "t":
                CR.append(Rs[idx])
                CT.append(ts[idx] + step[idx, None] * v[None])
            else:
                Rm = np.stack([G.rotation_about(v, turn[i]) for i in idx])
                CR.append(np.einsum("kij,kjl->kil", Rm, Rs[idx]))
                CT.append(ts[idx])
        CR = np.stack(CR, 1)
        CT = np.stack(CT, 1)
        m = _margins(stock, S, CR.reshape(-1, 3, 3), CT.reshape(-1, 3), allowance,
                     allow_unseen=allow_unseen).reshape(len(idx), -1)
        evals += m.size
        j = np.argmax(m, axis=1)
        mv = m[np.arange(len(idx)), j]
        better = mv > cur[idx] + 1e-9
        bi = idx[better]
        Rs[bi] = CR[better, j[better]]
        ts[bi] = CT[better, j[better]]
        cur[bi] = mv[better]
        nb = idx[~better]
        turn[nb] *= 0.5
        step[nb] *= 0.5
    return Rs, ts, cur, evals


# ---------------------------------------------------------------- the fit
def fit_part(part_V, part_F, stock: ScannedStock, allowance_mm: float, rotation: str = "free",
             axis: Sequence[float] = (0.0, 0.0, 1.0), start: Optional[np.ndarray] = None,
             up: Optional[Sequence[float]] = None, face_down: Optional[Sequence[float]] = None,
             n_axis: int = 72, n_dirs: int = 60, n_spins: int = 12, top_k: int = 8, verify_k: int = 3,
             coarse_samples: int = 96, refine_samples: int = 384, min_turn_deg: float = 0.05,
             verify_spacing_mm: Optional[float] = None, max_verify_samples: int = 60_000,
             allow_unseen: bool = False, accept_unstated_uncertainty: bool = False) -> FitResult:
    """`allowance_mm`: stone to leave round the part (no default). `accept_unstated_uncertainty`: a stock without a
    stated uncertainty gives ok=False (UNCERTAINTY_NOT_GIVEN) unless this is True (recorded). `allow_unseen`: measure the margin against the
    repaired solid, unseen region included (default False: against the certain solid); recorded in the result. `start`: 3x3 or 4x4 start orientation of the
    part in the cell (default: the part's own axes). `up`: a part direction that must point to cell +z; `face_down`:
    the outward normal of a part face that must point to cell -z (both turn only about z)."""
    t_start = time.perf_counter()
    allowance = _allowance(allowance_mm)
    PV, PF = _part(part_V, part_F)
    R0 = np.eye(3)
    if start is not None:
        S0 = np.asarray(start, float)
        R0 = S0[:3, :3]
    if up is not None or face_down is not None:
        if rotation == "free":
            raise FitError("BAD_ARGUMENT", "up / face_down fix the vertical: use rotation='axis' (about z) or 'fixed'")
        if up is not None and face_down is not None:
            raise FitError("BAD_ARGUMENT", "give up or face_down, not both")
        if up is not None:
            R0 = G.rotation_aligning(R0 @ np.asarray(up, float), [0, 0, 1.0]) @ R0
        else:
            R0 = G.rotation_aligning(R0 @ np.asarray(face_down, float), [0, 0, -1.0]) @ R0
        axis = (0.0, 0.0, 1.0)
    T = PV[PF]
    cen = (T.mean(1) * G.face_normals(PV, PF)[1][:, None]).sum(0) / G.area(PV, PF)
    dense, dense_tri, _ = G.sample_surface(PV, PF, max(np.sqrt(G.area(PV, PF) / 4000.0), 1e-6))
    cand_pts = np.vstack([PV, dense]) - cen
    Sc = farthest_points(cand_pts, coarse_samples)
    Sr = farthest_points(cand_pts, refine_samples)
    Rs, desc = rotation_set(rotation, R0, axis, n_axis, n_dirs, n_spins)
    g = (stock.grid if allow_unseen else stock.grid_certain) + stock.u
    deep = np.unravel_index(int(np.argmin(g)), g.shape)
    t0 = stock.origin + stock.cell * np.asarray(deep, float)
    step0 = max(4 * stock.cell, 0.1 * float(np.linalg.norm(stock.V.max(0) - stock.V.min(0))))
    tc, mc, ev1 = _pattern_translate(stock, Sc, Rs, t0, step0, stock.cell / 4, allowance, allow_unseen)
    order = np.lexsort((np.arange(len(mc)), -mc))
    top = order[:min(top_k, len(order))]
    if rotation == "fixed":
        rot_axes, turn0 = [], 0.0
    elif rotation == "axis":
        rot_axes, turn0 = [np.asarray(axis, float) / np.linalg.norm(axis)], math.radians(desc["step_deg"] / 2)
    else:
        rot_axes = [np.eye(3)[k] for k in range(3)]
        turn0 = math.radians(max(desc["direction_spacing_deg"], desc["spin_step_deg"]) / 2)
    m_ref = _margins(stock, Sr, Rs[top], tc[top], allowance, allow_unseen=allow_unseen)
    Rr, tr, mr, ev2 = _refine(stock, Sr, Rs[top], tc[top], m_ref, allowance, rot_axes, turn0,
                              math.radians(min_turn_deg), 2 * stock.cell, stock.cell / 16, allow_unseen)
    order2 = np.lexsort((np.arange(len(mr)), -mr))[:max(1, verify_k)]
    # exact verification on a dense lattice; the best exact result wins
    best = None
    # candidates compared exactly on a coarser lattice (about a sixth of the samples), the best one checked densely
    for i in order2:
        Tm = np.eye(4)
        Tm[:3, :3], Tm[:3, 3] = Rr[i], tr[i] - Rr[i] @ cen
        m = _exact_least(PV, PF, stock, Tm, allowance, verify_spacing_mm, max_verify_samples // 6, allow_unseen) \
            if len(order2) > 1 else 0.0
        if best is None or m > best[0] + 1e-12:
            best = (m, int(i), Tm)
    _, ib, Tm = best
    res = verify_placement(PV, PF, stock, Tm, allowance, verify_spacing_mm, max_verify_samples, allow_unseen,
                           accept_unstated_uncertainty)
    elapsed = time.perf_counter() - t_start
    search = dict(desc)
    search.update({"translation_start": "deepest grid node of the certain solid" if not allow_unseen else
                   "deepest grid node of the repaired solid", "coarse_samples": int(len(Sc)),
                   "refine_samples": int(len(Sr)), "top_k": int(len(top)), "verify_k": int(len(order2)),
                   "coarse_evaluations": int(ev1), "refine_evaluations": int(ev2), "min_turn_deg": min_turn_deg,
                   "translation_step_min_mm": stock.cell / 16, "grid_cell_mm": stock.cell,
                   "best_grid_margin_mm": float(mr[ib]), "time_s": elapsed, "deterministic": True})
    res.search = search
    return res


def _exact_least(PV, PF, stock, Tm, allowance, spacing_mm, max_samples, allow_unseen=False) -> float:
    area = G.area(PV, PF)
    spacing = spacing_mm * math.sqrt(6) if spacing_mm else max(stock.cell, math.sqrt(2.3 * area / max_samples))
    VP, _, _ = G.sample_surface(PV, PF, spacing)
    X = G.transform_points(Tm, np.vstack([VP, PV]))
    sd = stock.exact_sd(X) if allow_unseen else stock.exact_sd_certain(X)
    return float((-(sd + stock.u) - allowance).min())


def verify_placement(part_V, part_F, stock: ScannedStock, T, allowance_mm: float,
                     spacing_mm: Optional[float] = None, max_samples: int = 60_000,
                     allow_unseen: bool = False, accept_unstated_uncertainty: bool = False) -> FitResult:
    """Exact check of ANY placement T (4x4, part mm -> cell mm), from this module's search or another (for example
    lithocam.scanblank.fit, whose T maps the design into the blank's frame). Every point of a lattice on the part
    surface gets its exact signed distance to the certain solid (or, with allow_unseen, to the repaired solid);
    margin = -(distance + u) - allowance. `ok` is decided on the LOWER BOUND (least lattice margin minus the
    lattice's covering radius), never on the lattice minimum."""
    allowance = _allowance(allowance_mm)
    PV, PF = _part(part_V, part_F)
    Tm = np.asarray(T, float)
    if Tm.shape != (4, 4) or not np.all(np.isfinite(Tm)):
        raise FitError("NON_FINITE" if Tm.shape == (4, 4) else "BAD_ARGUMENT", "the placement must be a finite 4x4")
    area = G.area(PV, PF)
    spacing = spacing_mm or max(stock.cell / 2, math.sqrt(2.3 * area / max_samples))
    VP, VT, cover = G.sample_surface(PV, PF, spacing)
    X = G.transform_points(Tm, VP)
    sd_rep = stock.exact_sd(X)
    sd_cer = stock.exact_sd_certain(X) if stock.seen is not None else sd_rep
    sd = sd_rep if allow_unseen else sd_cer
    m = -(sd + stock.u) - allowance
    k = int(np.argmin(m))
    mbest = float(m[k])
    lower = mbest - cover
    gdiff = float(np.abs(stock.sd_scan(X) - sd_rep).max())
    Xv = G.transform_points(Tm, PV)
    sdv = stock.exact_sd(Xv) if allow_unseen else stock.exact_sd_certain(Xv)
    mv = -(sdv + stock.u) - allowance
    _, q, _, _ = stock.md.query(X[k:k + 1])
    q = q[0]
    dvec = X[k] - q
    nd = float(np.linalg.norm(dvec))
    # the nearest point of the INNER surface: from the scan point q, u along the inward side toward x
    if nd > 0:
        inner_pt = q + (stock.u * dvec / nd if sd_rep[k] < 0 else -stock.u * dvec / nd)
    else:
        inner_pt = q
    where = {"part_point_mm": VP[k].tolist(), "cell_point_mm": X[k].tolist(), "nearest_scan_point_mm": q.tolist(),
             "nearest_inner_point_mm": inner_pt.tolist(), "signed_distance_to_scan_mm": float(sd_rep[k]),
             "signed_distance_to_certain_mm": float(sd_cer[k]), "part_triangle": int(VT[k])}
    # the unseen region: samples inside the repaired solid (with margin) but not inside the certain one
    m_rep = -(sd_rep + stock.u) - allowance
    m_cer = -(sd_cer + stock.u) - allowance
    in_unseen = (m_cer < 0) & (m_rep >= 0)
    unseen = {"allowed": bool(allow_unseen), "samples_entering": int(in_unseen.sum()),
              "deepest_mm": float((-m_cer[in_unseen]).max()) if in_unseen.any() else 0.0,
              "certain_least_margin_mm": float(m_cer.min()), "repaired_least_margin_mm": float(m_rep.min()),
              "stock_has_unseen_region": stock.seen is not None}
    warnings = list(getattr(stock, "warnings", []))
    if allow_unseen:
        warnings.append("UNSEEN_ALLOWED: the margin counts the region the scanner did not see as stone")
    pvol = G.signed_volume(PV, PF)
    rock = stock.volume_scan_mm3
    vols = {"rock_scan_mm3": rock, "rock_inner_mm3": stock.volume("inner"), "part_mm3": pvol,
            "remove_mm3": rock - pvol,
            "note": "remove = rock (repaired scan) - part; the same for every placement inside the rock"}
    verification = {"method": "exact signed distance at every lattice point of the part surface",
                    "against": "repaired solid (unseen allowed)" if allow_unseen else "certain solid",
                    "samples": int(len(VP)), "spacing_mm": float(spacing), "covering_radius_mm": float(cover),
                    "grid_vs_exact_max_mm_sampled": gdiff, "grid_error_bound_mm": stock.grid_error_bound_mm(),
                    "part_vertices_checked": int(len(PV)), "ok_decided_on": "margin_lower_bound_mm"}
    ok = lower >= 0
    refusal = None
    unstated = "UNCERTAINTY_NOT_GIVEN" in getattr(stock, "flags", [])
    if unstated and accept_unstated_uncertainty:
        warnings.append("UNCERTAINTY_ACCEPTED_UNSTATED: the caller accepts 0 mm scan uncertainty")
    if ok and unstated and not accept_unstated_uncertainty:
        ok = False
        refusal = {"code": "UNCERTAINTY_NOT_GIVEN", "message": "the margin {:.3f} mm (lower bound {:.3f} mm) holds "
                   "only with 0 mm scan uncertainty, which nobody stated: give the uncertainty, or pass "
                   "accept_unstated_uncertainty=True (recorded)".format(mbest, lower), "regions": []}
    elif not ok:
        if in_unseen.any() and not allow_unseen and m_rep.min() - cover >= 0:
            code, why = "ENTERS_UNSEEN_REGION", ("the part enters the region the scanner did not see (up to {:.3f} "
                                                 "mm); allow_unseen=True accepts it, recorded".format(unseen["deepest_mm"]))
        elif mbest >= 0:
            code, why = "MARGIN_NOT_PROVEN", ("the least lattice margin {:.3f} mm is positive but the lower bound "
                                              "{:.3f} mm is not".format(mbest, lower))
        else:
            code, why = "DOES_NOT_FIT", "the part sticks out of the stone that is certainly there"
        refusal = {"code": code, "message": "least margin {:.3f} mm, lower bound {:.3f} mm (allowance {:.3f} mm, "
                   "uncertainty {:.3f} mm): {}".format(mbest, lower, allowance, stock.u, why),
                   "regions": _regions(PF, VT, m, sd, VP, X, in_unseen)}
    return FitResult(ok, Tm, allowance, stock.u, mbest, mbest + allowance, lower, where, mv, vols,
                     {"mode": "given placement"}, verification, refusal, warnings, unseen)


def _regions(PF, VT, m, sd, VP, X, in_unseen=None, limit: int = 10) -> List[dict]:
    """Connected patches of part triangles holding samples with negative margin."""
    bad_tri = np.unique(VT[m < 0])
    if len(bad_tri) == 0:
        return []
    et = G.edge_table(PF)
    pairs = G.manifold_face_pairs(et)
    isbad = np.zeros(len(PF), bool)
    isbad[bad_tri] = True
    pairs = pairs[isbad[pairs[:, 0]] & isbad[pairs[:, 1]]]
    lab = G.components(len(PF), pairs)
    out = []
    sample_lab = lab[VT]
    for L in np.unique(lab[bad_tri]):
        s = (sample_lab == L) & (m < 0)
        if not s.any():
            continue
        i = np.nonzero(s)[0][int(np.argmin(m[s]))]
        out.append({"samples": int(s.sum()), "worst_margin_mm": float(m[i]), "worst_part_point_mm": VP[i].tolist(),
                    "worst_cell_point_mm": X[i].tolist(), "outside_by_mm": float(max(sd[i], 0.0)),
                    "in_unseen_region": bool(in_unseen[i]) if in_unseen is not None else False,
                    "centroid_part_mm": VP[s].mean(0).tolist()})
    out.sort(key=lambda r: r["worst_margin_mm"])
    return out[:limit]
