# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Planar cubic B-splines as plain data (numpy only): clamped open curves and periodic closed curves.

A curve is (degree, knots, control points). A closed curve is stored unclamped: its m distinct control points are
wrapped (the first `degree` repeated at the end, n = m + degree points), the knots are 0, 1, ..., n + degree and the
parameter domain is [degree, n]. An open curve is clamped: knots 0 (degree + 1 times), uniform interior knots, 1
(degree + 1 times); domain [0, 1]. Evaluation follows the basis function algorithm of Piegl and Tiller, The NURBS
Book (1997), A2.2; derivatives use the derivative curve (degree p - 1 on the inner knots).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


def basis(U: np.ndarray, p: int, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Span index (N,) and the p + 1 non-zero basis values (N, p + 1) at parameters t; the values belong to the
    control points span - p ... span."""
    U = np.asarray(U, float)
    t = np.asarray(t, float)
    n = len(U) - p - 2
    span = np.clip(np.searchsorted(U, t, side="right") - 1, p, n)
    N = np.zeros((len(t), p + 1))
    N[:, 0] = 1.0
    left = np.zeros((p + 1, len(t)))
    right = np.zeros((p + 1, len(t)))
    for j in range(1, p + 1):
        left[j] = t - U[span + 1 - j]
        right[j] = U[span + j] - t
        saved = np.zeros(len(t))
        for r in range(j):
            den = right[r + 1] + left[j - r]
            temp = N[:, r] / np.where(den == 0, 1.0, den)
            N[:, r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        N[:, j] = saved
    return span, N


@dataclass
class BSpline2:
    degree: int
    knots: np.ndarray          # full knot vector
    ctrl: np.ndarray           # (n, 2) control points (wrapped for a closed curve)
    closed: bool

    @property
    def domain(self) -> Tuple[float, float]:
        p = self.degree
        return float(self.knots[p]), float(self.knots[len(self.ctrl)])

    def _eval(self, U, p, P, t):
        span, N = basis(U, p, t)
        out = np.zeros((len(t), P.shape[1]))
        for r in range(p + 1):
            out += N[:, r:r + 1] * P[span - p + r]
        return out

    def derivative(self, der: int):
        """(knots, degree, control points) of the der-th derivative curve."""
        U, p, P = np.asarray(self.knots, float), self.degree, np.asarray(self.ctrl, float)
        for _ in range(der):
            dU = U[p + 1:p + len(P)] - U[1:len(P)]
            P = p * (P[1:] - P[:-1]) / np.where(dU == 0, 1.0, dU)[:, None]
            U = U[1:-1]
            p -= 1
        return U, p, P

    def second_derivative_bound(self) -> float:
        """Upper bound of |C''(t)| over the whole domain: for a cubic, C'' is a degree-1 B-spline, so it never leaves
        the convex hull of its control points."""
        U, p, P = self.derivative(2)
        return float(np.max(np.hypot(P[:, 0], P[:, 1]))) if len(P) else 0.0

    def evaluate(self, t, der: int = 0) -> np.ndarray:
        """Point (der 0), first or second derivative (der 1, 2) at parameters t."""
        U, p, P = self.derivative(der)
        if p < 0:
            return np.zeros((len(np.atleast_1d(t)), 2))
        return self._eval(U, p, P, np.atleast_1d(np.asarray(t, float)))

    def curvature(self, t) -> np.ndarray:
        """Signed curvature (1/mm): positive where the curve turns left. Where the speed |C'| vanishes (a cusp or
        a stop: below 1e-9 of the control polygon's size per unit parameter) the curvature is infinite."""
        d1 = self.evaluate(t, 1)
        d2 = self.evaluate(t, 2)
        num = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        sp = np.hypot(d1[:, 0], d1[:, 1])
        P = np.asarray(self.ctrl, float)
        tiny = 1e-9 * max(float(np.max(np.ptp(P, axis=0))), 1e-300)
        with np.errstate(divide="ignore", invalid="ignore"):
            k = num / np.maximum(sp ** 3, 1e-300)
        return np.where(sp <= tiny, np.inf, k)

    def speed_may_vanish(self) -> bool:
        """True when |C'(t)| can reach 0 somewhere. C' is a B-spline of degree p - 1 whose value on each span is a
        convex combination of p consecutive derivative control points; if the origin lies in none of those convex
        hulls (for a cubic: triangles of three consecutive points), the speed is never 0. Conservative: a True can
        also come from a very sharp but regular turn."""
        U, p, Q = self.derivative(1)
        if len(Q) < p:
            return True
        tiny = 1e-9 * max(float(np.max(np.ptp(np.asarray(self.ctrl, float), axis=0))), 1e-300)
        if np.any(np.hypot(Q[:, 0], Q[:, 1]) <= tiny):
            return True
        for i in range(len(Q) - p + 1):
            H = Q[i:i + p]
            if p == 3:
                a, b, c = H
                s1 = a[0] * b[1] - a[1] * b[0]
                s2 = b[0] * c[1] - b[1] * c[0]
                s3 = c[0] * a[1] - c[1] * a[0]
                if (s1 >= 0 and s2 >= 0 and s3 >= 0) or (s1 <= 0 and s2 <= 0 and s3 <= 0):
                    return True
            elif p == 2:
                a, b = H
                if abs(a[0] * b[1] - a[1] * b[0]) <= tiny * max(np.hypot(*a), np.hypot(*b)) and a @ b <= 0:
                    return True
        return False

    def as_dict(self, frame=None, depth: float = 0.0) -> dict:
        p = self.degree
        d = {"degree": int(p), "closed": bool(self.closed), "rational": False,
             "knots": [float(k) for k in self.knots], "domain": list(self.domain),
             "control_points_uv": [[float(x), float(y)] for x, y in self.ctrl]}
        if self.closed:
            d["periodic"] = True
            d["distinct_control_points"] = int(len(self.ctrl) - p)
        if frame is not None:
            W = frame.to_world(self.ctrl, depth)
            d["control_points_xyz"] = [[float(x), float(y), float(z)] for x, y, z in W]
        return d


def closed_knots(m: int, p: int = 3) -> np.ndarray:
    return np.arange(m + 2 * p + 1, dtype=float)


def open_knots(m: int, p: int = 3) -> np.ndarray:
    inner = np.linspace(0.0, 1.0, m - p + 1)
    return np.r_[np.zeros(p), inner, np.ones(p)]
