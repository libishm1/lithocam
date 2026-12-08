# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Feasibility map of one toolpath (O73(a); planner maths note of 2026-12-02, section 3).

For path samples s_i (TCP poses), spin angles phi_j about the tool axis and closed-form IK postures k (up to 8 for an
OPW arm, studio.analytic_ik branch codes 0..7), every cell (i, j, k) gets the FIRST failing test, in this order:

    1 unreachable        no IK solution of branch k (or it fails the FK check)
    2 joint_limit        outside the robot's joint limits
    3 cable              outside the cable allowance (axis 4, axis 6, their sum, the wrist rule against axis 5)
    4 wrist_singular     |sin q5| < eps["wrist"]
    5 elbow_singular     |sin(elbow angle)| < eps["elbow"] (shoulder-elbow and elbow-wrist-centre lines in line)
    6 shoulder_singular  distance of the wrist centre from axis 1 < eps["shoulder"] (metres, the URDF unit)
    7 cell_collision     the caller's cell check (robot links, spindle, fixtures, table)
    8 stone_collision    the caller's stone check (the stone left after the setup)
    0 clear

The eps values have NO defaults here: the caller passes them and states them as EXAMPLE parameters. Every test is a
callable or an array from the caller, so the map runs on any arm with a closed-form IK and on synthetic data.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np

CLEAR, UNREACHABLE, JOINT_LIMIT, CABLE, WRIST, ELBOW, SHOULDER, CELL, STONE = range(9)
NAMES = ["clear", "unreachable", "joint_limit", "cable", "wrist_singular", "elbow_singular", "shoulder_singular",
         "cell_collision", "stone_collision"]
COLOURS = ["#ffffff", "#3b3b3b", "#7b3294", "#c2a5cf", "#e66101", "#fdb863", "#b35806", "#2166ac", "#d6604d"]


def spin_poses(T: np.ndarray, phis: np.ndarray) -> np.ndarray:
    """(N, M, 4, 4): each TCP pose T (N, 4, 4) turned by phi (M,) rad about its own z axis (the tool axis)."""
    T = np.asarray(T, float).reshape(-1, 4, 4)
    c, s = np.cos(phis), np.sin(phis)
    Rz = np.zeros((len(phis), 4, 4))
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1] = c, -s, s, c
    Rz[:, 2, 2] = Rz[:, 3, 3] = 1.0
    return np.einsum("nij,mjk->nmik", T, Rz)


def singular_measures(ik, Q: np.ndarray):
    """(wrist |sin q5|, elbow |sin angle|, shoulder wrist-centre distance from axis 1) per joint row Q (n, 6), from the
    closed-form model's axes (analytic_ik.AnalyticIK: w, p, ax, W at zero) by product of exponentials."""
    Q = np.asarray(Q, float).reshape(-1, 6)
    n = len(Q)
    wrist = np.abs(np.sin(Q[:, 4]))

    # joint 2 axis point moved by joint 1; joint 3 axis point by joints 1, 2; the wrist centre by joints 1..3
    def moved(P, upto):
        Rr = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        tt = np.zeros((n, 3))
        for k in range(upto):
            Rk = ik.ax[k].rotm(Q[:, k])
            tk = ik.p[k] - Rk @ ik.p[k]
            tt = tt + np.einsum("nij,nj->ni", Rr, tk)
            Rr = Rr @ Rk
        return np.einsum("nij,j->ni", Rr, P) + tt
    P2 = moved(ik.p[1], 1)
    P3 = moved(ik.p[2], 2)
    Wc = moved(ik.W, 3)
    e1, e2 = P3 - P2, Wc - P3
    elbow = np.linalg.norm(np.cross(e1, e2), axis=1) / (np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1))
    a0 = ik.w[0] / np.linalg.norm(ik.w[0])
    v = Wc - ik.p[0]
    shoulder = np.linalg.norm(v - (v @ a0)[:, None] * a0, axis=1)
    return wrist, elbow, shoulder


def cable_ok(Q: np.ndarray, cab: Optional[dict]) -> np.ndarray:
    """True where the joint rows keep the cable allowance of studio.cell_limits.cable_settings (None: no allowance
    stated, every row passes and the caller says so)."""
    Q = np.asarray(Q, float).reshape(-1, 6)
    ok = np.ones(len(Q), bool)
    if not cab:
        return ok
    rule = cab.get("wrist_rule")
    n4 = getattr(rule, "n4", 0.0) if rule is not None else 0.0
    n6 = getattr(rule, "n6", 0.0) if rule is not None else 0.0
    j4, j6 = np.degrees(Q[:, 3] - n4), np.degrees(Q[:, 5] - n6)
    for key, v in (("axis4", j4), ("axis6", j6), ("axis46_sum", j4 + j6)):
        lim = (cab.get(key) or {}).get("deg")
        if lim is not None:
            ok &= np.abs(v) <= float(lim)
    if rule is not None:
        A = rule.allowance_deg(Q[:, 4])
        turn = np.maximum(np.maximum(np.abs(j4), np.abs(j6)), np.abs(j4 + j6))
        ok &= np.isfinite(A) & (turn <= A)
    return ok


def feasibility_map(T_tcp: np.ndarray, phis: np.ndarray, solve: Callable, lower, upper, eps: Dict[str, float],
                    measures: Callable, cable: Optional[Callable] = None, cell_hit: Optional[Callable] = None,
                    stone_hit: Optional[Callable] = None, n_branch: int = 8):
    """The map (module text). T_tcp (N, 4, 4) TCP poses of the path samples; phis (M,) rad; solve(T (K, 4, 4)) ->
    (Q (K, n_branch, 6), valid (K, n_branch)) of the TCP poses; lower, upper (6,) rad; eps {"wrist", "elbow",
    "shoulder"} (no defaults); measures(Q (n, 6)) -> (wrist, elbow, shoulder) arrays; cable(Q) -> ok, cell_hit(Q, i)
    and stone_hit(Q, i) -> hit (n,) bool for the rows Q of path sample indices i (n,). Returns (codes (N, M, K) int8,
    Q (N, M, K, 6))."""
    for k in ("wrist", "elbow", "shoulder"):
        if k not in eps:
            raise ValueError("eps[{!r}] is not set: the singularity thresholds have no default".format(k))
    T = spin_poses(T_tcp, np.asarray(phis, float))
    N, M = T.shape[:2]
    Qa, Va = solve(T.reshape(-1, 4, 4))
    Qa = np.asarray(Qa, float).reshape(N, M, n_branch, 6)
    Va = np.asarray(Va, bool).reshape(N, M, n_branch)
    code = np.full((N, M, n_branch), CLEAR, np.int8)
    code[~Va] = UNREACHABLE
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    live = Va.copy()
    inlim = np.all((Qa >= lo - 1e-9) & (Qa <= hi + 1e-9), axis=-1)
    code[live & ~inlim] = JOINT_LIMIT
    live &= inlim
    idx = np.nonzero(live)
    if cable is not None and len(idx[0]):
        ok = cable(Qa[idx])
        bad = tuple(a[~ok] for a in idx)
        code[bad] = CABLE
        live[bad] = False
    idx = np.nonzero(live)
    if len(idx[0]):
        w, e, s = measures(Qa[idx])
        for val, lim, c in ((w, eps["wrist"], WRIST), (e, eps["elbow"], ELBOW), (s, eps["shoulder"], SHOULDER)):
            bad = val < float(lim)
            sel = tuple(a[bad] for a in idx)
            sel_live = live[sel]
            sel = tuple(a[sel_live] for a in sel)
            code[sel] = c
            live[sel] = False
    for fn, c in ((cell_hit, CELL), (stone_hit, STONE)):
        idx = np.nonzero(live)
        if fn is None or not len(idx[0]):
            continue
        hit = np.asarray(fn(Qa[idx], idx[0]), bool)
        sel = tuple(a[hit] for a in idx)
        code[sel] = c
        live[sel] = False
    return code, Qa


def best_code(code: np.ndarray) -> np.ndarray:
    """(N, M): CLEAR where any posture is clear, else the failing test reached latest (the posture that got
    furthest down the list of tests)."""
    c = code.astype(int)
    rank = np.where(c == CLEAR, 100, c)
    return np.where((c == CLEAR).any(axis=-1), CLEAR, rank.max(axis=-1)).astype(np.int8)


def plot(code: np.ndarray, phis: np.ndarray, path: str, title: str = "", posted_phi=None, s_label="path sample",
         panels: Sequence[int] = (), px: int = 4):
    """PNG of the map (Qt offscreen painter; the studio's GUI stack, no plotting library): s on x, phi (deg) on y;
    the best posture per cell first, then one panel per posture in `panels`; the posted spin as a green line
    (posted_phi (N,) rad, or a scalar)."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    win_fonts = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")
    if os.name == "nt" and os.path.isdir(win_fonts):
        os.environ.setdefault("QT_QPA_FONTDIR", win_fonts)          # the offscreen platform finds no fonts alone
    from PySide6.QtCore import QPointF, QRectF
    from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])  # noqa: F841  (fonts need an application)
    maps = [("best posture per cell", best_code(code))] + [("posture {}".format(k), code[:, :, k]) for k in panels]
    N, M = code.shape[:2]
    ph = np.degrees(np.asarray(phis, float))
    cw = max(1, min(max(px, 12), int(1100 / max(N, 1))))
    ch = max(4, int(180 / max(M, 1)))
    L, top, gap = 70, 60, 34
    W = max(L + N * cw + 20, 1000)
    H = top + len(maps) * (M * ch + gap) + 40
    img = QImage(W, H, QImage.Format_RGB32)
    img.fill(QColor("#ffffff"))
    p = QPainter(img)
    p.setFont(QFont("Arial", 8))
    p.setPen(QColor("#000000"))
    p.drawText(QPointF(6, 14), title)
    used = sorted(set(np.unique(code).tolist()) | {CLEAR})
    x = 6
    for c in used:
        p.fillRect(QRectF(x, 22, 12, 10), QColor(COLOURS[c]))
        p.setPen(QColor("#888888"))
        p.drawRect(QRectF(x, 22, 12, 10))
        p.setPen(QColor("#000000"))
        p.drawText(QPointF(x + 15, 31), NAMES[c])
        x += 20 + 6 * len(NAMES[c])
    if posted_phi is not None:
        p.setPen(QPen(QColor("#00a651"), 2))
        p.drawLine(QPointF(x, 27), QPointF(x + 14, 27))
        p.setPen(QColor("#000000"))
        p.drawText(QPointF(x + 17, 31), "posted spin")
    pp = None
    if posted_phi is not None:
        pp = np.degrees(np.broadcast_to(np.asarray(posted_phi, float), (N,))) % 360.0
    for m, (ttl, mp) in enumerate(maps):
        y0 = top + m * (M * ch + gap)
        p.setPen(QColor("#000000"))
        p.drawText(QPointF(L, y0 - 4), ttl)
        for i in range(N):
            for j in range(M):
                p.fillRect(QRectF(L + i * cw, y0 + (M - 1 - j) * ch, cw, ch), QColor(COLOURS[int(mp[i, j])]))
        p.setPen(QColor("#888888"))
        p.drawRect(QRectF(L, y0, N * cw, M * ch))
        p.setPen(QColor("#000000"))
        for j in range(0, M, max(1, M // 4)):
            p.drawText(QPointF(4, y0 + (M - 1 - j) * ch + ch), "{:.0f} deg".format(ph[j]))
        if pp is not None and len(ph) > 1:
            d = ph[1] - ph[0]
            p.setPen(QPen(QColor("#00a651"), 2))
            for i in range(N):
                yy = y0 + (M - 0.5 - (pp[i] - ph[0]) / d) * ch
                p.drawLine(QPointF(L + i * cw, yy), QPointF(L + (i + 1) * cw, yy))
    p.setPen(QColor("#000000"))
    p.drawText(QPointF(L, H - 12), "{} (0 .. {}); spin phi on y".format(s_label, N - 1))
    p.end()
    if not img.save(path):
        raise OSError("cannot write {}".format(path))
