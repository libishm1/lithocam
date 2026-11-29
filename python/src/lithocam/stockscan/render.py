# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""PNG pictures of the scanned-stock steps, drawn with PySide6 (QPainter on a QImage, offscreen). Optional: without
PySide6 every function raises ImportError with a message and the numbers (JSON) stay complete.

Views are orthographic. Shaded meshes are drawn far to near (painter's order) with flat Lambert shading. Every
panel has a scale bar; legends and colour bars sit outside the drawing area.
"""
from __future__ import annotations

import math
import os
import sys
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import _geom as G


def _qt():
    try:
        if sys.platform == "win32":
            os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtCore, QtGui
    except ImportError as e:
        raise ImportError("stockscan.render needs PySide6 for PNG pictures ({}); the JSON reports do not".format(e))
    if QtGui.QGuiApplication.instance() is None:
        _qt.app = QtGui.QGuiApplication([])
    return QtCore, QtGui


# ---------------------------------------------------------------- views
def view_matrix(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """Rows: screen x, screen y (up), toward the viewer. Azimuth about +z from +x; elevation above the xy plane."""
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    d = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])    # toward the viewer
    up = np.array([0, 0, 1.0])
    x = np.cross(up, d)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    return np.stack([x, y, d])


AXIS_VIEWS = {"top": (np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.0]]), "x", "y"),
              "front": (np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]]), "x", "z"),
              "side": (np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0.0]]), "y", "z")}

VIRIDIS = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], float)


def ramp(t: np.ndarray, stops: np.ndarray = VIRIDIS) -> np.ndarray:
    t = np.clip(np.asarray(t, float), 0, 1) * (len(stops) - 1)
    i = np.minimum(np.floor(t).astype(int), len(stops) - 2)
    w = (t - i)[:, None]
    return stops[i] * (1 - w) + stops[i + 1] * w


def nice(x: float) -> float:
    if x <= 0:
        return 1.0
    p = 10 ** math.floor(math.log10(x))
    for m in (1, 2, 5, 10):
        if m * p >= x:
            return m * p
    return 10 * p


class Panel:
    """A drawing rectangle with an equal-scale map from view coordinates (mm) to pixels."""

    def __init__(self, painter, rect, lo, hi, title: str = "", QtCore=None, QtGui=None):
        self.p, self.QtCore, self.QtGui = painter, QtCore, QtGui
        x, y, w, h = rect
        self.rect = rect
        span = np.maximum(np.asarray(hi, float) - np.asarray(lo, float), 1e-9)
        self.s = min((w - 20) / span[0], (h - 70) / span[1])
        c = (np.asarray(lo, float) + np.asarray(hi, float)) / 2
        self.cx, self.cy = x + w / 2, y + 30 + (h - 70) / 2
        self.c = c
        self.title = title
        p = painter
        p.setPen(QtGui.QPen(QtGui.QColor(60, 60, 60), 1))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawRect(QtCore.QRectF(x, y, w, h))
        f = p.font()
        f.setPointSizeF(11)
        f.setBold(True)
        p.setFont(f)
        p.drawText(QtCore.QRectF(x + 8, y + 4, w - 16, 24), QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, title)
        f.setBold(False)
        f.setPointSizeF(9.5)
        p.setFont(f)

    def px(self, Q) -> np.ndarray:
        Q = np.asarray(Q, float).reshape(-1, 2)
        return np.stack([self.cx + (Q[:, 0] - self.c[0]) * self.s, self.cy - (Q[:, 1] - self.c[1]) * self.s], 1)

    def scale_bar(self, label_unit: str = "mm"):
        QtCore, QtGui = self.QtCore, self.QtGui
        x, y, w, h = self.rect
        L = nice(0.22 * w / self.s)
        Lp = L * self.s
        y0 = y + h - 18
        p = self.p
        p.setPen(QtGui.QPen(QtGui.QColor(20, 20, 20), 2))
        p.drawLine(QtCore.QPointF(x + 14, y0), QtCore.QPointF(x + 14 + Lp, y0))
        for xx in (x + 14, x + 14 + Lp):
            p.drawLine(QtCore.QPointF(xx, y0 - 5), QtCore.QPointF(xx, y0 + 5))
        p.drawText(QtCore.QPointF(x + 20 + Lp, y0 + 5), "{:g} {}".format(L, label_unit))

    def polyline(self, Q, color, width=1.5, dash=False, closed=False):
        QtCore, QtGui = self.QtCore, self.QtGui
        P = self.px(Q)
        pen = QtGui.QPen(QtGui.QColor(*color), width)
        if dash:
            pen.setStyle(QtCore.Qt.DashLine)
        self.p.setPen(pen)
        pts = [QtCore.QPointF(*q) for q in P]
        if closed and len(pts) > 2:
            self.p.drawPolygon(pts)
        else:
            self.p.drawPolyline(pts)

    def segments(self, S2, color, width=1.5, dash=False):
        QtCore, QtGui = self.QtCore, self.QtGui
        pen = QtGui.QPen(QtGui.QColor(*color), width)
        if dash:
            pen.setStyle(QtCore.Qt.DashLine)
        self.p.setPen(pen)
        A = self.px(S2[:, 0])
        B = self.px(S2[:, 1])
        self.p.drawLines([QtCore.QLineF(QtCore.QPointF(*a), QtCore.QPointF(*b)) for a, b in zip(A, B)])

    def mesh(self, V2, depth, F, colors, outline=None):
        """Faces (projected 2D vertices V2, per-vertex depth toward the viewer) far to near, colours (m, 3)."""
        QtCore, QtGui = self.QtCore, self.QtGui
        P = self.px(V2)
        order = np.argsort(depth[F].mean(1), kind="stable")
        p = self.p
        for i in order:
            c = colors[i]
            col = QtGui.QColor(int(c[0]), int(c[1]), int(c[2]))
            p.setBrush(col)
            p.setPen(QtGui.QPen(col if outline is None else QtGui.QColor(*outline), 0.6))
            p.drawPolygon([QtCore.QPointF(*P[j]) for j in F[i]])

    def marker(self, Q, color, size=6, shape="dot", width=2):
        QtCore, QtGui = self.QtCore, self.QtGui
        p = self.p
        for q in self.px(Q):
            if shape == "dot":
                p.setPen(QtGui.QPen(QtGui.QColor(20, 20, 20), 1))
                p.setBrush(QtGui.QColor(*color))
                p.drawEllipse(QtCore.QPointF(*q), size, size)
            else:
                p.setPen(QtGui.QPen(QtGui.QColor(*color), width))
                p.drawLine(QtCore.QPointF(q[0] - size, q[1] - size), QtCore.QPointF(q[0] + size, q[1] + size))
                p.drawLine(QtCore.QPointF(q[0] - size, q[1] + size), QtCore.QPointF(q[0] + size, q[1] - size))

    def text(self, Q, s, color=(20, 20, 20), dx=8, dy=-8, bold=False):
        QtCore, QtGui = self.QtCore, self.QtGui
        q = self.px(Q)[0]
        f = self.p.font()
        f.setBold(bold)
        self.p.setFont(f)
        br = self.p.boundingRect(QtCore.QRectF(q[0] + dx, q[1] + dy - 14, 600, 20), QtCore.Qt.AlignLeft, s)
        x0, y0, w0, h0 = self.rect
        if br.right() > x0 + w0 - 6:                       # keep the label inside the panel
            br.moveRight(x0 + w0 - 6)
        if br.left() < x0 + 6:
            br.moveLeft(x0 + 6)
        self.p.setPen(QtGui.QPen(QtGui.QColor(*color), 1))
        self.p.setBrush(QtGui.QColor(255, 255, 255, 225))
        self.p.drawRect(br.adjusted(-3, -1, 3, 1))
        self.p.drawText(br, QtCore.Qt.AlignLeft, s)
        f.setBold(False)
        self.p.setFont(f)


def shade(V, F, base, Rv, light=(0.3, 0.5, 0.8)) -> np.ndarray:
    """Per-face colour: base (m, 3) or (3,) times a Lambert term in view space."""
    N, _ = G.face_normals(V, F)
    Nv = N @ Rv.T
    L = np.asarray(light, float)
    L /= np.linalg.norm(L)
    k = 0.5 + 0.5 * np.abs(Nv @ L)
    base = np.broadcast_to(np.asarray(base, float), (len(F), 3))
    return np.clip(base * k[:, None], 0, 255)


class Figure:
    def __init__(self, width: int, height: int, title: str):
        self.QtCore, self.QtGui = _qt()
        QtCore, QtGui = self.QtCore, self.QtGui
        self.img = QtGui.QImage(width, height, QtGui.QImage.Format_RGB32)
        self.img.fill(QtGui.QColor(255, 255, 255))
        self.p = QtGui.QPainter(self.img)
        self.p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        f = QtGui.QFont("Segoe UI" if sys.platform == "win32" else "Liberation Sans")
        f.setPointSizeF(14)
        f.setBold(True)
        self.p.setFont(f)
        self.p.setPen(QtGui.QColor(20, 20, 20))
        self.p.drawText(QtCore.QRectF(16, 6, width - 32, 32), QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, title)
        f.setPointSizeF(9.5)
        f.setBold(False)
        self.p.setFont(f)
        self.w, self.h = width, height

    def panel(self, rect, lo, hi, title) -> Panel:
        return Panel(self.p, rect, lo, hi, title, self.QtCore, self.QtGui)

    def legend(self, x, y, items: Sequence[Tuple[str, Tuple[int, int, int], str]], width=330):
        """items: (label, colour, kind: 'fill' | 'line' | 'dash' | 'dot' | 'cross' | 'text')."""
        QtCore, QtGui = self.QtCore, self.QtGui
        p = self.p
        yy = y
        for label, col, kind in items:
            if kind == "fill":
                p.setPen(QtGui.QPen(QtGui.QColor(60, 60, 60), 1))
                p.setBrush(QtGui.QColor(*col))
                p.drawRect(QtCore.QRectF(x, yy - 9, 22, 14))
            elif kind in ("line", "dash"):
                pen = QtGui.QPen(QtGui.QColor(*col), 2.5)
                if kind == "dash":
                    pen.setStyle(QtCore.Qt.DashLine)
                p.setPen(pen)
                p.drawLine(QtCore.QPointF(x, yy - 2), QtCore.QPointF(x + 22, yy - 2))
            elif kind == "dot":
                p.setPen(QtGui.QPen(QtGui.QColor(20, 20, 20), 1))
                p.setBrush(QtGui.QColor(*col))
                p.drawEllipse(QtCore.QPointF(x + 11, yy - 2), 6, 6)
            elif kind == "cross":
                p.setPen(QtGui.QPen(QtGui.QColor(*col), 2))
                p.drawLine(QtCore.QPointF(x + 5, yy - 8), QtCore.QPointF(x + 17, yy + 4))
                p.drawLine(QtCore.QPointF(x + 5, yy + 4), QtCore.QPointF(x + 17, yy - 8))
            p.setPen(QtGui.QPen(QtGui.QColor(20, 20, 20), 1))
            rect = QtCore.QRectF(x + (0 if kind == "text" else 30), yy - 11, width - 30, 400)
            br = p.boundingRect(rect, QtCore.Qt.TextWordWrap, label)
            p.drawText(rect, QtCore.Qt.TextWordWrap, label)
            yy += max(22, br.height() + 6)
        return yy

    def colorbar(self, x, y, h, vmin, vmax, label, stops=VIRIDIS, ticks=6):
        QtCore, QtGui = self.QtCore, self.QtGui
        p = self.p
        n = 120
        for i in range(n):
            c = ramp(np.array([1 - (i + 0.5) / n]), stops)[0]
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(int(c[0]), int(c[1]), int(c[2])))
            p.drawRect(QtCore.QRectF(x, y + i * h / n, 26, h / n + 1))
        p.setPen(QtGui.QPen(QtGui.QColor(20, 20, 20), 1))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawRect(QtCore.QRectF(x, y, 26, h))
        for k in range(ticks):
            v = vmin + (vmax - vmin) * k / (ticks - 1)
            yy = y + h - h * k / (ticks - 1)
            p.drawLine(QtCore.QPointF(x + 26, yy), QtCore.QPointF(x + 32, yy))
            p.drawText(QtCore.QPointF(x + 36, yy + 4), "{:.1f}".format(v))
        p.drawText(QtCore.QRectF(x - 10, y - 52, 260, 40), QtCore.Qt.TextWordWrap, label)

    def note(self, x, y, text, width=330):
        QtCore = self.QtCore
        rect = QtCore.QRectF(x, y, width, 2000)
        br = self.p.boundingRect(rect, QtCore.Qt.TextWordWrap, text)
        self.p.setPen(self.QtGui.QColor(20, 20, 20))
        self.p.drawText(rect, QtCore.Qt.TextWordWrap, text)
        return y + br.height() + 8

    def save(self, path):
        self.p.end()
        if not self.img.save(str(path)):
            raise OSError("could not write {}".format(path))
        return str(path)


def _bounds2(P2, pad=0.05):
    lo, hi = P2.min(0), P2.max(0)
    d = (hi - lo).max() * pad
    return lo - d, hi + d


# ---------------------------------------------------------------- pictures
def picture_repair(path, before: Tuple[np.ndarray, np.ndarray], after, added: dict, title: str,
                   loops: Optional[List[np.ndarray]] = None, notes: str = ""):
    """Two oblique views from below of the scan before and after repair; the closed underside highlighted."""
    fig = Figure(1700, 860, title)
    Vb, Fb = before
    Va, Fa = after
    Rv = view_matrix(-60, -28)
    lo, hi = _bounds2(np.vstack([Vb, Va]) @ Rv[:2].T)
    for k, (V, F, name) in enumerate(((Vb, Fb, "Before repair (scan as read), seen from below"),
                                      (Va, Fa, "After repair, seen from below"))):
        pn = fig.panel((16 + k * 670, 46, 660, 800), lo, hi, name)
        base = np.tile([200, 190, 175], (len(F), 1)).astype(float)
        if k == 1:
            base[added.get("underside_cap", np.zeros(len(F), bool))] = [235, 120, 30]
            base[added.get("underside_wall", np.zeros(len(F), bool))] = [250, 180, 80]
            base[added.get("hole_fill", np.zeros(len(F), bool))] = [70, 140, 220]
        C = shade(V, F, base, Rv, light=(0.1, 0.2, 1.0))
        Nv, _ = G.face_normals(V, F)
        back = (Nv @ Rv[2]) < 0
        C[back] = C[back] * 0.55 + np.array([120, 40, 40]) * 0.45          # inside faces seen through holes
        pn.mesh(V @ Rv[:2].T, V @ Rv[2], F, C)
        if k == 0 and loops:
            for L in loops:
                pn.polyline(V[np.append(L, L[0])] @ Rv[:2].T, (220, 20, 20), 2.5)
        pn.scale_bar()
    y = fig.legend(1370, 70, [("Scan surface", (200, 190, 175), "fill"),
                              ("Inside of the scan, seen through an opening", (160, 80, 75), "fill"),
                              ("Open boundary loop (before)", (220, 20, 20), "line"),
                              ("Closed underside: cap on the table plane", (235, 120, 30), "fill"),
                              ("Closed underside: wall from the loop to the plane", (250, 180, 80), "fill"),
                              ("Small hole filled", (70, 140, 220), "fill")])
    fig.note(1370, y + 10, notes)
    return fig.save(path)


def picture_registration(path, V_cell, F, scan_pts_cell, cell_pts, title: str, exaggerate: float, notes: str = ""):
    """Plan and elevation of the registered rock with the measured points, the fitted points and residual arrows
    (exaggerated by `exaggerate`, stated)."""
    fig = Figure(1700, 860, title)
    res = cell_pts - scan_pts_cell
    for k, (name, view) in enumerate((("Plan (cell x right, y up)", "top"), ("Elevation (cell x right, z up)", "front"))):
        R, ax, ay = AXIS_VIEWS[view]
        P2 = V_cell @ R[:2].T
        lo, hi = _bounds2(np.vstack([P2, cell_pts @ R[:2].T]), 0.12)
        pn = fig.panel((16 + k * 670, 46, 660, 800), lo, hi, name)
        C = shade(V_cell, F, [215, 210, 200], R)
        pn.mesh(P2, V_cell @ R[2], F, C)
        a = scan_pts_cell @ R[:2].T
        b = (scan_pts_cell + exaggerate * res) @ R[:2].T
        pn.segments(np.stack([a, b], 1), (200, 30, 30), 2.2)
        pn.marker(cell_pts @ R[:2].T, (30, 30, 200), 7, "cross", 2.5)
        pn.marker(a, (250, 200, 0), 5, "dot")
        for i, q in enumerate(a):
            pn.text(q, "P{}".format(i + 1), (20, 20, 20), 9, -9, bold=True)
        pn.scale_bar()
    y = fig.legend(1370, 70, [("Registered scan (cell frame)", (215, 210, 200), "fill"),
                              ("Point measured on the rock in the cell", (30, 30, 200), "cross"),
                              ("Same point on the scan, after the fit", (250, 200, 0), "dot"),
                              ("Residual, drawn {:g} times longer".format(exaggerate), (200, 30, 30), "line")])
    fig.note(1370, y + 10, notes)
    return fig.save(path)


def picture_fit_sections(path, scan, inner, part_cell, where: dict, title: str, notes: str = ""):
    """Three orthographic sections through the least-margin point: scan, INNER and the placed part; the
    least-margin point and its distance to INNER dimensioned."""
    fig = Figure(1900, 860, title)
    x = np.asarray(where["cell_point_mm"])
    q = np.asarray(where["nearest_inner_point_mm"])
    m = where["margin_mm"]
    Vs, Fs = scan
    allV = np.vstack([Vs, part_cell[0]])
    specs = (("Section z = {:.1f} mm (plan)".format(x[2]), 2, "top"), ("Section y = {:.1f} mm".format(x[1]), 1, "front"),
             ("Section x = {:.1f} mm".format(x[0]), 0, "side"))
    plo, phi = part_cell[0].min(0), part_cell[0].max(0)
    for k, (name, axis, view) in enumerate(specs):
        R, ax, ay = AXIS_VIEWS[view]
        # the plane through the least-margin point, moved inside the part's middle 70 % so it cuts the part
        e = phi[axis] - plo[axis]
        val = float(np.clip(x[axis], plo[axis] + 0.15 * e, phi[axis] - 0.15 * e))
        name = name.replace("{:.1f}".format(x[axis]), "{:.1f}".format(val))
        lo, hi = _bounds2(allV @ R[:2].T, 0.06)
        pn = fig.panel((16 + k * 520, 46, 510, 800), lo, hi, name + "  ({} right, {} up)".format(ax, ay))
        for (V, F), col, w, dash in ((scan, (40, 40, 40), 2.0, False), (inner, (140, 140, 140), 1.6, True),
                                     (part_cell, (30, 90, 200), 2.4, False)):
            S2 = G.slice_mesh(V, F, axis, val)
            if len(S2):
                pn.segments(S2 @ R[:2].T, col, w, dash)
        a, b = x @ R[:2].T, q @ R[:2].T
        pn.segments(np.array([[a, b]]), (210, 20, 20), 2.0)
        pn.marker(a[None], (230, 30, 30), 6, "dot")
        off, offq = abs(float(x[axis] - val)), abs(float(q[axis] - val))
        lab = "m = {:.1f} mm".format(m)
        if off >= 0.5:
            lab += "; point {:.0f} mm off this plane".format(off)
        if offq >= 0.5:
            lab += "; line seen at an angle"
        pn.text(a, lab, (180, 0, 0), 10, -10, bold=True)
        pn.scale_bar()
    y = fig.legend(1586, 70, [("Scan surface (section)", (40, 40, 40), "line"),
                              ("INNER: scan shrunk by the uncertainty (a few mm: on the scan line at this scale)", (140, 140, 140), "dash"),
                              ("Part, placed (section)", (30, 90, 200), "line"),
                              ("Least-margin point on the part", (230, 30, 30), "dot"),
                              ("Clearance to the nearest INNER point (a 3D line, drawn projected)", (210, 20, 20), "line")], width=300)
    fig.note(1586, y + 10, notes, width=300)
    return fig.save(path)


def picture_margin_map(path, part_cell, margin_v, title: str, notes: str = "", where=None):
    """The part, drawn in its own frame, coloured by its margin at its placement (mm, per vertex, mean per face),
    two views, colour bar. Pass a refined mesh (_geom.refine) for a smooth map."""
    fig = Figure(1700, 860, title)
    V, F = part_cell
    mf = margin_v[F].mean(1)
    vmin, vmax = float(margin_v.min()), float(margin_v.max())
    t = (mf - vmin) / max(vmax - vmin, 1e-9)
    base = ramp(t)
    for k, (name, az, el) in enumerate((("Part frame, from the front left, above", -60, 25),
                                        ("Part frame, from the back right, below", 120, -25))):
        Rv = view_matrix(az, el)
        P2 = V @ Rv[:2].T
        lo, hi = _bounds2(P2, 0.08)
        pn = fig.panel((16 + k * 670, 46, 660, 800), lo, hi, name)
        C = shade(V, F, base, Rv, light=(0.2, 0.3, 0.9))
        pn.mesh(P2, V @ Rv[2], F, C)
        if where is not None:
            pn.marker((np.asarray(where["part_point_mm"]) @ Rv[:2].T)[None], (230, 30, 30), 6, "dot")
        pn.scale_bar()
    fig.colorbar(1380, 120, 420, vmin, vmax, "Margin, mm (clearance to INNER minus the allowance)")
    y = fig.legend(1370, 580, [("Least-margin point", (230, 30, 30), "dot")])
    fig.note(1370, y + 6, notes)
    return fig.save(path)
