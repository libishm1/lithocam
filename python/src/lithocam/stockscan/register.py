# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Place the scan in the cell frame: a rigid fit from point pairs, or a 4x4 given by hand.

    reg = fit_point_pairs(scan_pts, cell_pts, max_residual_mm=1.0, max_scale_error=0.01)
    reg.T            4x4, scan frame (mm) -> cell frame (mm)
    reg.residuals_mm, reg.rms_mm, reg.max_mm, reg.loo_mm, reg.statement
    reg = from_matrix(T, tol=1e-6)      # by hand: T is checked to be rigid

Point pairs: N >= 3 points picked on the scan and the same points measured on the real rock in the cell frame, both
in mm. The fits are the existing ones of lithocam.scanblank.marker_transform (scan points as the markers' model
coordinates, cell points as their world coordinates): the rigid least-squares fit (scanreg.kabsch) gives the
placement; the similarity fit (scale=True) is used ONLY to read the implied scale, never as a placement. When that
scale differs from 1 by more than the caller's `max_scale_error`, the fit is refused as a unit or scale error (a
scan in metres read as mm gives about 0.001 or 1000). This module adds the bounds, the refusals, the conditioning
test and the leave-one-out residuals that marker_transform does not have.

Conditioning test (stated): the centred scan points have singular values s1 >= s2 >= s3. When s2 / s1 is below
`min_spread_ratio` the points are near collinear and the rotation about their line is not determined: refused. The
ratio is a method threshold (dimensionless) the caller may change; the report gives the value.

Leave-one-out: for each point, the fit without it predicts that point; its distance to the measured point is its
leave-one-out residual. A point whose leave-one-out residual exceeds `max_residual_mm` is flagged as suspect (a wrong
pick or a wrong measurement), with the RMS the other points reach without it.

Spread against the rock (stated). With `rock_points` (the scan's vertices, say): the RMS distance of the picks from
their centroid divided by that of the rock points must reach `min_rock_spread_ratio` (0.25, a method value the
caller may change), else CLUSTERED: picks bunched on one spot of a large rock pin it down only near that spot.

Predicted error over the rock. The error a fit carries to a point r of the rock is predicted from the pick error
(`pick_error_mm`, the caller's RMS error of one pick and its measurement; when not given it is estimated from the
residuals as RMS * sqrt(N / (N - 2)), with a warning) by the standard first-order formula of point-based rigid
registration: error(r)^2 = e^2 / N * (1 + 1/3 * sum_k d_k^2 / f_k^2), d_k the distance of r from principal axis k
of the picks, f_k the RMS distance of the picks from that axis. Its largest value over `rock_points` is reported,
and refused over `max_predicted_error_mm` (PREDICTED_ERROR). Without rock points or bound: a warning.

Mirror. When the best orthogonal map of the pairs is a reflection and fits at least twice as well (RMS) as the best
rotation, the frames are mirrored (a left-handed measuring frame, or an axis flipped): MIRRORED.

Refusals raise `RegistrationRefused` with a code: TOO_FEW, SHAPE, NON_FINITE, COLLINEAR, CLUSTERED, MIRRORED, SCALE,
RESIDUAL, PREDICTED_ERROR, NOT_RIGID.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


class RegistrationRefused(ValueError):
    def __init__(self, code: str, message: str, details=None):
        super().__init__("{}: {}".format(code, message))
        self.code = code
        self.message = message
        self.details = details or {}


@dataclass
class Registration:
    T: np.ndarray
    method: str
    statement: str
    n_points: int = 0
    residuals_mm: List[float] = field(default_factory=list)
    rms_mm: Optional[float] = None
    max_mm: Optional[float] = None
    loo_mm: List[Optional[float]] = field(default_factory=list)
    suspect_points: List[int] = field(default_factory=list)
    implied_scale: Optional[float] = None
    spread_ratio: Optional[float] = None
    predicted_error: dict = field(default_factory=dict)
    bounds: dict = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    scan_points: Optional[np.ndarray] = None
    pick_error_mm: Optional[float] = None

    def assess(self, rock_points):
        """Spread and predicted-error checks against a rock (scan frame); refuses CLUSTERED or PREDICTED_ERROR.
        Pure: returns (record, warnings) and leaves this registration unchanged, so one registration used for two
        stocks is checked against each. ScannedStock calls it with its own vertices every time."""
        if self.scan_points is None:
            return {}, []
        b = self.bounds
        w: List[str] = []
        pe = _assess(self.scan_points, np.asarray(rock_points, float).reshape(-1, 3), self.rms_mm,
                     self.pick_error_mm, b.get("max_predicted_error_mm"), b.get("min_rock_spread_ratio", 0.25), w)
        return pe, w

    def as_dict(self) -> dict:
        return {"T": np.asarray(self.T).tolist(), "method": self.method, "statement": self.statement,
                "n_points": self.n_points, "residuals_mm": self.residuals_mm, "rms_mm": self.rms_mm,
                "max_mm": self.max_mm, "loo_mm": self.loo_mm, "suspect_points": self.suspect_points,
                "implied_scale": self.implied_scale, "spread_ratio": self.spread_ratio,
                "predicted_error": self.predicted_error, "bounds": self.bounds,
                "warnings": self.warnings}

    def apply(self, P) -> np.ndarray:
        P = np.asarray(P, float)
        return P @ self.T[:3, :3].T + self.T[:3, 3]


def _rigid(A: np.ndarray, B: np.ndarray, scale: bool = False):
    """R, t, s from scanblank.marker_transform (rigid, or similarity when scale)."""
    from ..scanblank import Marker, marker_transform
    ms = [Marker("p{}".format(i), b, a) for i, (a, b) in enumerate(zip(A, B))]
    T, rep = marker_transform(ms, scale=scale)
    s = float(rep["scale"])
    return T[:3, :3] / s, T[:3, 3], s


def _spread(A: np.ndarray) -> float:
    S = np.linalg.svd(A - A.mean(0), compute_uv=False)
    return float(S[1] / S[0]) if S[0] > 0 else 0.0


def predicted_error(A: np.ndarray, R_pts: np.ndarray, e: float) -> np.ndarray:
    """First-order predicted error at points R_pts of a rigid fit from picks A with per-pick RMS error e."""
    c = A.mean(0)
    X = A - c
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    Y = (np.asarray(R_pts, float) - c) @ Vt.T
    Xa = X @ Vt.T
    n = len(A)
    tot = np.ones(len(Y))
    for k in range(3):
        o = [j for j in range(3) if j != k]
        f2 = float(np.mean((Xa[:, o] ** 2).sum(1)))
        d2 = (Y[:, o] ** 2).sum(1)
        tot += d2 / max(f2, 1e-300) / 3.0
    return np.sqrt(e * e / n * tot)


def _mirror_check(A, B):
    """(reflection fits much better, rms rotation, rms reflection)."""
    ca, cb = A.mean(0), B.mean(0)
    X, Y = A - ca, B - cb
    U, S, Vt = np.linalg.svd(X.T @ Y)
    Rf = Vt.T @ U.T
    if np.linalg.det(Rf) >= 0:
        return False, None, None
    D = np.diag([1.0, 1.0, -1.0])
    Rr = Vt.T @ D @ U.T
    rr = float(np.sqrt(np.mean(((X @ Rr.T) - Y) ** 2) * 3))
    rf = float(np.sqrt(np.mean(((X @ Rf.T) - Y) ** 2) * 3))
    return rf < 0.5 * rr, rr, rf


def _assess(A, Rk, rms, pick_error_mm, max_predicted_error_mm, min_rock_spread_ratio, warnings) -> dict:
    n = len(A)
    sp_p = float(np.sqrt(np.mean(((A - A.mean(0)) ** 2).sum(1))))
    sp_r = float(np.sqrt(np.mean(((Rk - Rk.mean(0)) ** 2).sum(1))))
    if sp_r > 0 and sp_p / sp_r < min_rock_spread_ratio:
        raise RegistrationRefused("CLUSTERED", "the picks spread {:.1f} mm (RMS from their centroid) on a rock that "
                                  "spreads {:.1f} mm: ratio {:.3f} < {:.3f}. Pick points over the whole "
                                  "rock".format(sp_p, sp_r, sp_p / sp_r, min_rock_spread_ratio),
                                  {"pick_spread_mm": sp_p, "rock_spread_mm": sp_r})
    if pick_error_mm is None:
        e = rms * float(np.sqrt(n / (n - 2))) if n > 2 else rms
        warnings.append("pick error not stated: estimated {:.3f} mm from the residuals".format(e))
    else:
        e = float(pick_error_mm)
    pr = predicted_error(A, Rk, e)
    i = int(np.argmax(pr))
    pe = {"pick_error_mm": e, "max_mm": float(pr[i]), "at_scan_point_mm": Rk[i].tolist(),
          "mean_mm": float(pr.mean()), "bound_mm": max_predicted_error_mm, "spread_ratio_to_rock": sp_p / sp_r}
    if max_predicted_error_mm is None:
        warnings.append("no predicted-error bound given: {:.3f} mm at the farthest rock point not "
                        "checked".format(pr[i]))
    elif pr[i] > max_predicted_error_mm:
        raise RegistrationRefused("PREDICTED_ERROR", "the predicted placement error reaches {:.3f} mm at the "
                                  "rock point {} (bound {:.3f} mm): add picks spread over the rock".format(
                                      pr[i], np.round(Rk[i], 1).tolist(), max_predicted_error_mm), pe)
    return pe


def fit_point_pairs(scan_pts, cell_pts, max_residual_mm: Optional[float], max_scale_error: Optional[float],
                    min_spread_ratio: float = 0.05, rock_points=None, max_predicted_error_mm: Optional[float] = None,
                    pick_error_mm: Optional[float] = None, min_rock_spread_ratio: float = 0.25,
                    allow_coplanar: bool = False) -> Registration:
    """Rigid fit scan -> cell from point pairs (both mm). `max_residual_mm`: the largest residual the caller accepts
    (None: not checked, with a warning). `max_scale_error`: the accepted |implied scale - 1| (None: not checked, with
    a warning)."""
    A = np.asarray(scan_pts, float).reshape(-1, 3)
    B = np.asarray(cell_pts, float).reshape(-1, 3)
    if A.shape != B.shape:
        raise RegistrationRefused("SHAPE", "{} scan points and {} cell points: pairs needed".format(len(A), len(B)))
    n = len(A)
    if n < 3:
        raise RegistrationRefused("TOO_FEW", "{} point pairs; at least 3 are needed".format(n))
    for name, x in (("point", A), ("point", B), ("rock point", rock_points)):
        if x is not None and not np.all(np.isfinite(np.asarray(x, float))):
            raise RegistrationRefused("NON_FINITE", "a {} has a non-finite coordinate".format(name))
    for name, x in (("max_residual_mm", max_residual_mm), ("max_scale_error", max_scale_error),
                    ("max_predicted_error_mm", max_predicted_error_mm), ("pick_error_mm", pick_error_mm)):
        if x is not None and (not np.isfinite(x) or x < 0):
            raise RegistrationRefused("NON_FINITE" if not np.isfinite(x) else "NEGATIVE",
                                      "{} must be finite and >= 0".format(name))
    warnings = []
    sr = _spread(A)
    if sr < min_spread_ratio:
        raise RegistrationRefused("COLLINEAR", "the scan points are near collinear: second / first singular value of "
                                  "the centred points = {:.4f} < {:.4f}; the turn about their line is not "
                                  "determined. Pick points spread over the rock".format(sr, min_spread_ratio),
                                  {"spread_ratio": sr})
    sr_b = _spread(B)
    if sr_b < min_spread_ratio:
        raise RegistrationRefused("COLLINEAR", "the measured cell points are near collinear (ratio {:.4f})".format(sr_b),
                                  {"spread_ratio": sr_b})
    S3 = np.linalg.svd(A - A.mean(0), compute_uv=False)
    plan = float(S3[2] / S3[0]) if S3[0] > 0 else 0.0
    if plan < min_spread_ratio:
        if not allow_coplanar:
            raise RegistrationRefused("COPLANAR", "the scan picks are near one plane (third / first singular value "
                                      "{:.4f} < {:.4f}): a mirrored measuring frame cannot be told from a true one, "
                                      "and the turn is weakly fixed off the plane. Pick a point off the plane, or "
                                      "pass allow_coplanar=True (recorded)".format(plan, min_spread_ratio),
                                      {"planarity_ratio": plan})
        warnings.append("COPLANAR_ALLOWED: picks near one plane (ratio {:.4f}); a mirrored frame is not "
                        "detectable".format(plan))
    mir, rr, rf = _mirror_check(A, B)
    if mir:
        raise RegistrationRefused("MIRRORED", "the pairs fit a REFLECTION (RMS {:.3f} mm) far better than any rotation "
                                  "(RMS {:.3f} mm): one frame is mirrored (a left-handed measuring frame or a flipped "
                                  "axis). Check the axes of the measuring device and of the scan".format(rf, rr),
                                  {"rms_rotation_mm": rr, "rms_reflection_mm": rf})
    _, _, s = _rigid(A, B, scale=True)
    if max_scale_error is None:
        warnings.append("no scale bound given: the implied scale {:.6f} was not checked".format(s))
    elif abs(s - 1.0) > max_scale_error:
        hint = ""
        for name, f in (("1000 (m read as mm)", 1000.0), ("0.001 (mm read as m)", 0.001), ("25.4 (inch read as mm)", 25.4),
                        ("1/25.4 (mm read as inch)", 1 / 25.4), ("10 (cm read as mm)", 10.0), ("0.1 (mm read as cm)", 0.1)):
            if abs(s / f - 1.0) < 0.05:
                hint = "; a factor near " + name
        raise RegistrationRefused("SCALE", "the point pairs imply a scale of {:.6f} between scan and cell (bound "
                                  "|s - 1| <= {}): a unit or scale error{}. Check the unit stated for the scan file and "
                                  "for the measured points".format(s, max_scale_error, hint), {"implied_scale": s})
    R, t, _ = _rigid(A, B)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    res = np.linalg.norm(A @ R.T + t - B, axis=1)
    rms, mx = float(np.sqrt(np.mean(res ** 2))), float(res.max())
    loo: List[Optional[float]] = []
    suspect = []
    for i in range(n):
        m = np.arange(n) != i
        if m.sum() < 3 or _spread(A[m]) < min_spread_ratio:
            loo.append(None)
            continue
        Ri, ti, _ = _rigid(A[m], B[m])
        e = float(np.linalg.norm(Ri @ A[i] + ti - B[i]))
        loo.append(e)
        if max_residual_mm is not None and e > max_residual_mm:
            suspect.append(i)
    if max_residual_mm is None:
        warnings.append("no residual bound given: the residuals were not checked")
    elif mx > max_residual_mm:
        worst = int(np.argmax(res))
        raise RegistrationRefused("RESIDUAL", "largest residual {:.3f} mm at point {} exceeds the bound {:.3f} mm (RMS "
                                  "{:.3f} mm); suspect points by leave-one-out: {}".format(
                                      mx, worst, max_residual_mm, rms, suspect or "none"),
                                  {"residuals_mm": res.tolist(), "loo_mm": loo, "suspect_points": suspect})
    pe = {}
    if rock_points is not None:
        pe = _assess(A, np.asarray(rock_points, float).reshape(-1, 3), rms, pick_error_mm, max_predicted_error_mm,
                     min_rock_spread_ratio, warnings)
    stmt = ("rigid least-squares fit (rotation and translation, no scale) of {} point pairs, scan frame -> cell frame, "
            "mm; RMS {:.3f} mm, max {:.3f} mm; implied scale if scale were free {:.6f}; spread ratio {:.3f}".format(
                n, rms, mx, s, sr))
    if suspect:
        warnings.append("leave-one-out flags points {} as suspect".format(suspect))
    return Registration(T, "point_pairs", stmt, n, res.tolist(), rms, mx, loo, suspect, s, sr, pe,
                        {"max_residual_mm": max_residual_mm, "max_scale_error": max_scale_error,
                         "min_spread_ratio": min_spread_ratio, "min_rock_spread_ratio": min_rock_spread_ratio,
                         "max_predicted_error_mm": max_predicted_error_mm}, warnings, A.copy(), pick_error_mm)


def from_matrix(T, tol: float = 1e-6) -> Registration:
    """A placement given by hand (4x4, scan mm -> cell mm), checked rigid: R^T R = I and det R = +1 within `tol`,
    last row (0, 0, 0, 1)."""
    T = np.asarray(T, float)
    if T.shape != (4, 4):
        raise RegistrationRefused("NOT_RIGID", "a 4x4 matrix is needed, got {}".format(T.shape))
    if not np.all(np.isfinite(T)):
        raise RegistrationRefused("NON_FINITE", "the matrix has non-finite entries")
    if np.linalg.det(T[:3, :3]) < 0:
        raise RegistrationRefused("MIRRORED", "the matrix mirrors (det R < 0): a rigid placement cannot")
    R = T[:3, :3]
    e_orth = float(np.abs(R.T @ R - np.eye(3)).max())
    det = float(np.linalg.det(R))
    e_row = float(np.abs(T[3] - np.array([0, 0, 0, 1.0])).max())
    if e_orth > tol or abs(det - 1.0) > tol or e_row > tol:
        raise RegistrationRefused("NOT_RIGID", "the matrix is not a rigid placement: |R^T R - I| = {:.3g}, det R = "
                                  "{:.6f}, last row error {:.3g} (tolerance {:.3g}). A scale or a mirror is not "
                                  "allowed".format(e_orth, det, e_row, tol),
                                  {"orthogonality_error": e_orth, "det": det, "last_row_error": e_row})
    return Registration(T.copy(), "by_hand", "placement given by hand as a 4x4 (scan mm -> cell mm), checked rigid "
                        "within {:.3g}; no residual exists for it".format(tol), bounds={"tol": tol},
                        warnings=["placed by hand: no measurement checks this placement"])
