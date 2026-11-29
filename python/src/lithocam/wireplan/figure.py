# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""One figure per wire cut for a check by eye: where the bow frame is, where the stone is, where they meet.

    info = sweep_figure(path, data)          # data: SweepFigureData; writes a PNG, returns the numbers it shows

Panels: (1) top view along the table axis and (2) a side view across the worst contact, orthographic, equal axes,
with a scale bar in mm: the part filled dark grey, the stone present light grey, the wire lines black, the table and
pedestal as dashed outlines, the frame swept over the whole cut as one blue silhouette (the union of each frame body's
outline at every sample), and the frame at three poses (start, worst, end) as thin blue outlines. (3) A zoom on the
worst contact: the offending body red, what it meets, and the least gap (or the penetration) as a dimension line in
mm. (4) A strip chart of the least gap between frame and stone, and between frame and part, against the ruling
number, with the zero line, the clearance line and the refused stretches shaded.

The title is the plan's own verdict (SweepFigureData.plan_verdict, from the hull proof of lithocam.wireplan.sweep);
the figure computes no verdict of its own. The gaps it draws are samples for the eye.

What the numbers are: at each sampled pose (lithocam.wireplan.sweep.sample_sweep) the frame bodies are sampled on
their surfaces every `point_step`; the gap to the part is the exact signed distance of the part mesh (negative:
penetration), taken on the 16 points per body and pose that a voxel distance of the part (cell point_step / 2) ranks
nearest; the gap to the stone is the voxel stock's signed distance (lithocam.sdfstock: within the grid it is
limited to +-band x cell, so a value at that limit means "at least that far" or "at least that deep"); the gap to the
table and pedestal is the exact distance of their cylinders. These are samples, not the hull proof of
lithocam.wireplan.sweep (which decides the plan's verdict). Rendering uses PySide6 (QPainter on an image, no window).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._common import apply, cylinder_sdf, grid_sdf, hull2, mesh_sdf, unit
from .sweep import sample_sweep, surface_points

PART = (80, 80, 80)
STONE = (205, 205, 205)
FRAME = (31, 100, 200)
CONTACT = (215, 30, 30)
WIRE = (0, 0, 0)


@dataclass
class SweepFigureData:
    """Everything in the part frame, model units (mm). poses: chosen tool0 poses per ruling (None: no reach); rulings
    (n, 2, 3) and normals (n, 3) of the cut as reached (leads included), wire_radius for the kerf offset; bodies: frame
    body points in the tool0 frame; stock: the SdfStock before the cut (the stone present); part: (V, F);
    fixtures: [{"name", "base", "axis", "radius", "height"}] cylinders; clearance: the frame clearance (or None)."""
    part_name: str
    group: int
    kind: str
    table_deg: Optional[float]
    poses: Sequence[Optional[np.ndarray]]
    rulings: np.ndarray
    normals: np.ndarray
    wire_radius: float
    bodies: Dict[str, np.ndarray]
    stock: object
    part: Tuple[np.ndarray, np.ndarray]
    fixtures: Sequence[Dict[str, object]] = ()
    clearance: Optional[float] = None
    max_step: float = 25.0
    point_step: float = 10.0
    chart_cap: float = 100.0
    refused_rulings: Sequence[int] = ()
    labels: Sequence[str] = ()
    plan_verdict: str = "plan verdict not given"
    kerf_excess: float = field(default=None, kw_only=True)      # required: see lithocam.wireplan._common.grid_sdf

    def __post_init__(self):
        if self.kerf_excess is None:
            raise TypeError("SweepFigureData: state kerf_excess (0 for a stock that is the stone itself)")


# ---------------------------------------------------------------- the numbers

def _ranges(xs: Sequence[int]) -> List[Tuple[int, int]]:
    out = []
    for x in sorted(set(xs)):
        if out and x == out[-1][1] + 1:
            out[-1] = (out[-1][0], x)
        else:
            out.append((x, x))
    return out


def _grad(f, p, h):
    g = np.zeros(3)
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        g[k] = (f(p + e)[0] - f(p - e)[0]) / (2 * h)
    n = np.linalg.norm(g)
    return g / n if n > 0 else np.array([0.0, 0.0, 1.0])


def measure(d: SweepFigureData) -> Dict[str, object]:
    """Gaps per sample and the worst contact (see the module text)."""
    sw = sample_sweep(d.poses, d.bodies, d.max_step)
    idx = [i for i, p in enumerate(d.poses) if p is not None]
    ruling = np.interp(np.asarray(sw.param), np.arange(len(idx)), np.asarray(idx, float))
    dense = {k: surface_points(P, d.point_step) for k, P in d.bodies.items()}
    stone = grid_sdf(d.stock, kerf_excess=d.kerf_excess)
    V, F = np.asarray(d.part[0], float), np.asarray(d.part[1], np.int64)
    exact = mesh_sdf(V, F)
    from ..sdfstock import SdfStock
    pgrid = grid_sdf(SdfStock.from_mesh(V, F, d.point_step / 2, band=4.0), kerf_excess=0.0)   # ranking only

    def part(Q):
        """Exact signed distance (capped at chart_cap) on the 16 points the part's voxel distance ranks nearest."""
        g = pgrid(Q)
        c = np.argsort(g)[:16]
        out = np.full(len(Q), np.inf)
        out[c] = exact.capped_signed(Q[c], d.chart_cap)
        return out
    lo, hi = V.min(axis=0) - d.chart_cap, V.max(axis=0) + d.chart_cap
    fx = [(f["name"], cylinder_sdf(f["base"], f["axis"], f["radius"], f["height"])) for f in d.fixtures]
    S = len(sw.poses)
    g_stone = np.full(S, np.inf)
    g_part = np.full(S, np.inf)
    g_fix = np.full(S, np.inf)
    best = {"stone": (np.inf, None), "part": (np.inf, None), "fixture": (np.inf, None)}
    for s, T in enumerate(sw.poses):
        for name, P in dense.items():
            Q = apply(T, P)
            ds = stone(Q)
            k = int(np.argmin(ds))
            if ds[k] < g_stone[s]:
                g_stone[s] = ds[k]
            if ds[k] < best["stone"][0]:
                best["stone"] = (float(ds[k]), (s, name, Q[k], "stock"))
            near = np.all((Q >= lo) & (Q <= hi), axis=1) & (ds < d.chart_cap)   # part gap >= stone gap
            if near.any():
                dp = part(Q[near])
                k = int(np.argmin(dp))
                if dp[k] < g_part[s]:
                    g_part[s] = dp[k]
                if dp[k] < best["part"][0]:
                    best["part"] = (float(dp[k]), (s, name, Q[near][k], "part"))
            for fname, f in fx:
                df = f(Q)
                k = int(np.argmin(df))
                g_fix[s] = min(g_fix[s], float(df[k]))
                if df[k] < best["fixture"][0]:
                    best["fixture"] = (float(df[k]), (s, name, Q[k], fname))
    cl = d.clearance if d.clearance is not None else 0.0
    if best["part"][0] < cl or (best["part"][0] <= 0):
        what = "part"
    else:
        what = min(("stone", "fixture"), key=lambda w: best[w][0])
        if not math.isfinite(best[what][0]):
            what = "part"
    gap, (s, body, p, target) = best[what][0], best[what][1]
    # the nearest point of what it meets
    if target == "part":
        from ..ruledmesh import closest_on_triangles
        A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        X, _ = closest_on_triangles(np.repeat(p[None], len(F), axis=0), A, B, C)
        q = X[int(np.argmin(np.linalg.norm(X - p, axis=1)))]
    elif target == "stock":
        q = p - gap * _grad(stone, p, d.stock.cell / 2)
    else:
        f = dict(fx)[target]
        q = p - gap * _grad(f, p, 1.0)
    series = {"stone": g_stone, "part": g_part, "fixture": g_fix}
    gs = series["stone" if what == "stone" else ("part" if what == "part" else "fixture")]
    bad = sorted({int(round(ruling[i])) for i in range(S) if gs[i] < cl}) if d.clearance is not None else []
    return {"sweep": sw, "ruling": ruling, "gap_stone": g_stone, "gap_part": g_part, "gap_fixture": g_fix,
            "what": what, "target": target, "gap": gap, "sample": s, "body": body, "p": p, "q": q,
            "bad_rulings": bad, "dense": dense}


def verdict_words(d: SweepFigureData, m: Dict[str, object]) -> str:
    cl = d.clearance if d.clearance is not None else 0.0
    rg = _ranges(m["bad_rulings"])
    where = ", ".join("{} to {}".format(a, b) if a != b else str(a) for a, b in rg)
    gap = m["gap"]
    if gap < cl:
        how = "deepest {:.0f} mm".format(-gap) if gap < 0 else "least gap {:.1f} mm".format(gap)
        tgt = {"part": "the part", "stock": "the stone (waste)"}.get(m["target"], "the " + str(m["target"]))
        return "frame meets {} at rulings {}, {}, body {}".format(tgt, where, how, m["body"])
    return "frame clear (least gap {:.0f} mm, body {} to the {})".format(gap, m["body"], m["target"])


# ---------------------------------------------------------------- drawing

class _Panel:
    def __init__(self, painter, rect, right, up, pts2_bounds, title):
        self.p, self.r = painter, rect                  # rect: x, y, w, h (pixels)
        self.R, self.U = np.asarray(right, float), np.asarray(up, float)
        lo, hi = pts2_bounds
        x, y, w, h = rect
        self.top, self.bottom = 26, 46                  # title above, scale bar below
        span = np.maximum(hi - lo, 1e-6)
        self.s = min((w - 20) / span[0], (h - self.top - self.bottom) / span[1])
        cx, cy = (lo + hi) / 2
        self.cx = x + w / 2 - cx * self.s
        self.cy = y + self.top + (h - self.top - self.bottom) / 2 + cy * self.s
        self.title = title

    def uv(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        return np.c_[P @ self.R, P @ self.U]

    def xy(self, P):
        Q = self.uv(P)
        return np.c_[self.cx + Q[:, 0] * self.s, self.cy - Q[:, 1] * self.s]


def _qt():
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QBrush, QColor, QFont, QGuiApplication, QImage, QPainter, QPen, QPolygonF
    return dict(QPointF=QPointF, QRectF=QRectF, Qt=Qt, QBrush=QBrush, QColor=QColor, QFont=QFont,
                QGuiApplication=QGuiApplication, QImage=QImage, QPainter=QPainter, QPen=QPen, QPolygonF=QPolygonF)


_hull2 = hull2


class _Fig:
    def __init__(self, W, H):
        self.q = q = _qt()
        import os
        import sys
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        if sys.platform == "win32":             # the offscreen plug-in reads fonts only from here on Windows
            os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts"))
        self.app = q["QGuiApplication"].instance() or q["QGuiApplication"](["lithocam-figure"])
        self.W, self.H = W, H
        self.img = q["QImage"](W, H, q["QImage"].Format_ARGB32)
        self.img.fill(q["QColor"](255, 255, 255))
        self.p = q["QPainter"](self.img)
        self.p.setRenderHint(q["QPainter"].Antialiasing)

    def pen(self, rgb, w=1.0, alpha=255, dash=False):
        q = self.q
        pen = q["QPen"](q["QColor"](*rgb, alpha))
        pen.setWidthF(w)
        if dash:
            pen.setStyle(q["Qt"].DashLine)
        self.p.setPen(pen)

    def nofill(self):
        self.p.setBrush(self.q["Qt"].NoBrush)

    def fill(self, rgb, alpha=255):
        self.p.setBrush(self.q["QBrush"](self.q["QColor"](*rgb, alpha)))

    def poly(self, XY):
        q = self.q
        self.p.drawPolygon(q["QPolygonF"]([q["QPointF"](float(a), float(b)) for a, b in XY]))

    def line(self, a, b):
        q = self.q
        self.p.drawLine(q["QPointF"](float(a[0]), float(a[1])), q["QPointF"](float(b[0]), float(b[1])))

    def text(self, x, y, s, size=11, bold=False, rgb=(0, 0, 0)):
        f = self.q["QFont"]("Arial", size)
        f.setBold(bold)
        self.p.setFont(f)
        self.p.setPen(self.q["QColor"](*rgb))
        self.p.drawText(int(x), int(y), s)

    def clip(self, rect):
        x, y, w, h = rect
        self.p.setClipRect(self.q["QRectF"](x, y, w, h))

    def noclip(self):
        self.p.setClipping(False)

    def silhouette(self, polys, rgb, rect):
        """The union of filled polygons as one translucent area with one crisp outline."""
        q = self.q
        layer = q["QImage"](self.W, self.H, q["QImage"].Format_ARGB32)
        layer.fill(q["QColor"](0, 0, 0, 0))
        lp = q["QPainter"](layer)
        x, y, w, h = rect
        lp.setClipRect(q["QRectF"](x, y, w, h))
        lp.setPen(q["Qt"].NoPen)
        lp.setBrush(q["QBrush"](q["QColor"](*rgb, 255)))
        for XY in polys:
            if len(XY) >= 3:
                lp.drawPolygon(q["QPolygonF"]([q["QPointF"](float(a), float(b)) for a, b in XY]))
        lp.end()
        ptr = layer.constBits()
        A = np.frombuffer(ptr, np.uint8, count=layer.sizeInBytes()).reshape(self.H, layer.bytesPerLine())
        A = A[:, :self.W * 4].reshape(self.H, self.W, 4).copy()
        a = A[:, :, 3] > 0
        edge = a & ~(np.roll(a, 1, 0) & np.roll(a, -1, 0) & np.roll(a, 1, 1) & np.roll(a, -1, 1))
        out = np.zeros_like(A)
        out[a] = [rgb[2], rgb[1], rgb[0], 60]                     # BGRA, translucent
        out[edge] = [rgb[2], rgb[1], rgb[0], 255]
        self._keep = out
        img = q["QImage"](out.data, self.W, self.H, self.W * 4, q["QImage"].Format_ARGB32)
        self.p.drawImage(0, 0, img)

    def save(self, path):
        self.p.end()
        self.img.save(str(path))


def _stone_cells(stock, right, up):
    """Projected solid voxels of the stone present: unique 2D cells (u, v) at the voxel size."""
    G = np.asarray(stock.sdf)
    idx = np.argwhere(G <= 0)
    P = np.asarray(stock.origin) + idx * stock.cell
    uv = np.c_[P @ right, P @ up]
    k = np.unique(np.floor(uv / stock.cell).astype(np.int64), axis=0)
    return k * stock.cell, stock.cell


def _scale_bar(fig, panel):
    x, y, w, h = panel.r
    target = 0.25 * (w - 20) / panel.s
    nice = [10, 20, 50, 100, 200, 250, 500, 1000, 2000]
    L = max([n for n in nice if n <= target] or [10])
    px = L * panel.s
    y0 = y + h - 20
    fig.pen(WIRE, 2)
    fig.line((x + 12, y0), (x + 12 + px, y0))
    fig.line((x + 12, y0 - 5), (x + 12, y0 + 5))
    fig.line((x + 12 + px, y0 - 5), (x + 12 + px, y0 + 5))
    fig.text(x + 18 + px, y0 + 5, "{:g} mm".format(L), 10)


def _fixture_outline(fig, panel, f):
    b, a = np.asarray(f["base"], float), unit(f["axis"])
    r, hgt = float(f["radius"]), float(f["height"])
    th = np.linspace(0, 2 * math.pi, 73)
    e1 = unit(np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]))
    e2 = np.cross(a, e1)
    ring = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
    P = np.vstack([b + r * ring, b + a * hgt + r * ring])
    fig.pen(PART, 1.2, dash=True)
    fig.nofill()
    fig.poly(panel.xy(P)[_hull2_idx(panel.uv(P))])


def _hull2_idx(Q):
    H = _hull2(Q)
    out = []
    for h in H:
        out.append(int(np.argmin(np.linalg.norm(Q - h, axis=1))))
    return out


def _view(fig, rect, right, up, d: SweepFigureData, m, title, extent=None):
    V, F = np.asarray(d.part[0], float), np.asarray(d.part[1], np.int64)
    cells, h = _stone_cells(d.stock, right, up)
    sw = m["sweep"]
    allp = [np.c_[V @ right, V @ up], cells, cells + h]
    for P in sw.points.values():
        Q = P.reshape(-1, 3)
        allp.append(np.c_[Q @ right, Q @ up])
    allp = np.vstack(allp)
    bounds = (allp.min(axis=0), allp.max(axis=0)) if extent is None else extent
    pn = _Panel(fig.p, rect, right, up, bounds, title)
    x, y, w, hh = rect
    fig.pen((150, 150, 150), 1)
    fig.nofill()
    fig.p.drawRect(int(x), int(y), int(w), int(hh))
    fig.text(x + 8, y + 18, title, 12, True)
    fig.clip((x + 1, y + pn.top, w - 2, hh - pn.top - pn.bottom))
    # stone present
    fig.p.setPen(fig.q["Qt"].NoPen)
    fig.fill(STONE)
    for c in cells:
        a = np.array([pn.cx + c[0] * pn.s, pn.cy - (c[1] + h) * pn.s])
        fig.p.drawRect(fig.q["QRectF"](a[0], a[1], h * pn.s + 0.6, h * pn.s + 0.6))
    for f in d.fixtures:
        _fixture_outline(fig, pn, f)
    # frame swept over the cut
    polys = []
    for name, P in sw.points.items():
        for s in range(P.shape[0]):
            Q = pn.uv(P[s])
            H = _hull2(Q)
            if len(H) >= 3:
                polys.append(np.c_[pn.cx + H[:, 0] * pn.s, pn.cy - H[:, 1] * pn.s])
    fig.silhouette(polys, FRAME, (x + 1, y + pn.top, w - 2, hh - pn.top - pn.bottom))
    # the part over the frame's translucent area, so it stays readable; the outlines below show the frame on it
    # part (the pen of the same colour hides the seams between triangles)
    fig.pen(PART, 0.8)
    fig.fill(PART)
    XY = pn.xy(V)
    for t in F:
        fig.poly(XY[t])
    # the frame at three poses
    S = len(sw.poses)
    for j, (s, lab) in enumerate(((0, "start"), (m["sample"], "worst"), (S - 1, "end"))):
        fig.pen(FRAME, 1.3)
        fig.nofill()
        c = []
        for name, P in sw.points.items():
            H = _hull2(pn.uv(P[s]))
            if len(H) >= 3:
                fig.poly(np.c_[pn.cx + H[:, 0] * pn.s, pn.cy - H[:, 1] * pn.s])
                c.append(H.mean(axis=0))
        if c:
            cc = np.max(np.array(c), axis=0)
            fig.text(pn.cx + cc[0] * pn.s + 4, pn.cy - cc[1] * pn.s - 4 + 15 * j, lab, 10, True, FRAME)
    # wire lines (kerf-offset rulings)
    fig.pen(WIRE, 0.8)
    for r, n in zip(d.rulings, d.normals):
        XY = pn.xy(r + n * d.wire_radius)
        fig.line(XY[0], XY[1])
    # the worst contact
    a, b = pn.xy([m["p"], m["q"]])
    fig.pen(CONTACT, 2.2)
    fig.line(a, b)
    fig.fill(CONTACT)
    fig.p.drawEllipse(fig.q["QPointF"](float(a[0]), float(a[1])), 4.5, 4.5)
    fig.noclip()
    _scale_bar(fig, pn)
    return pn


def _zoom(fig, rect, d: SweepFigureData, m, right, up):
    p, q = np.asarray(m["p"]), np.asarray(m["q"])
    gap = m["gap"]
    sw = m["sweep"]
    s = m["sample"]
    T = sw.poses[s]
    body = apply(T, d.bodies[m["body"]])
    c = (p + q) / 2
    half = max(4 * abs(gap), 80.0)
    span = np.array([half, half])
    cu = np.array([c @ right, c @ up])
    pn = _Panel(fig.p, rect, right, up, (cu - span, cu + span), "")
    x, y, w, hh = rect
    fig.pen((150, 150, 150), 1)
    fig.nofill()
    fig.p.drawRect(int(x), int(y), int(w), int(hh))
    fig.text(x + 8, y + 18, "3  zoom on the worst contact (same direction as view 2)", 12, True)
    fig.clip((x + 1, y + pn.top, w - 2, hh - pn.top - pn.bottom))
    cells, h = _stone_cells(d.stock, right, up)
    fig.p.setPen(fig.q["Qt"].NoPen)
    fig.fill(STONE)
    for cc in cells:
        a = np.array([pn.cx + cc[0] * pn.s, pn.cy - (cc[1] + h) * pn.s])
        fig.p.drawRect(fig.q["QRectF"](a[0], a[1], h * pn.s + 0.6, h * pn.s + 0.6))
    for f in d.fixtures:
        _fixture_outline(fig, pn, f)
    V, F = np.asarray(d.part[0], float), np.asarray(d.part[1], np.int64)
    fig.pen(PART, 0.8)
    fig.fill(PART)
    XY = pn.xy(V)
    for t in F:
        fig.poly(XY[t])
    for name, P in sw.points.items():                    # the other bodies at that pose: blue outlines
        if name == m["body"]:
            continue
        H = _hull2(pn.uv(P[s]))
        if len(H) >= 3:
            fig.pen(FRAME, 1.3)
            fig.nofill()
            fig.poly(np.c_[pn.cx + H[:, 0] * pn.s, pn.cy - H[:, 1] * pn.s])
    H = _hull2(pn.uv(body))
    fig.pen(CONTACT, 1.5)
    fig.fill(CONTACT, 150)
    fig.poly(np.c_[pn.cx + H[:, 0] * pn.s, pn.cy - H[:, 1] * pn.s])
    a, b = pn.xy([p, q])
    fig.pen(WIRE, 1.6)
    fig.line(a, b)
    v = b - a
    if np.linalg.norm(v) > 1e-6:
        n = np.array([-v[1], v[0]]) / np.linalg.norm(v) * 7
        fig.line(a - n, a + n)
        fig.line(b - n, b + n)
    mid = (a + b) / 2
    lab = "{} mm {}".format("{:.1f}".format(abs(gap)), "penetration" if gap < 0 else "gap")
    fig.noclip()
    fig.fill((255, 255, 255), 235)
    fig.pen(WIRE, 1)
    tx = mid[0] + 12 if mid[0] + 210 < x + w else mid[0] - 210
    ty = max(mid[1] - 12, y + pn.top + 16)
    fig.p.drawRect(int(tx - 4), int(ty - 15), 190, 21)
    fig.text(tx, ty, lab, 12, True)
    tgt = {"part": "the part", "stock": "the stone present"}.get(m["target"], "the " + str(m["target"]))
    fig.text(x + 8, y + hh - 26, "body {} (red) and {}, at ruling {:.1f}".format(
        m["body"], tgt, float(m["ruling"][s])), 11)
    _scale_bar_small(fig, pn)


def _scale_bar_small(fig, pn):
    x, y, w, h = pn.r
    target = 0.25 * (w - 20) / pn.s
    nice = [1, 2, 5, 10, 20, 50, 100, 200]
    L = max([n for n in nice if n <= target] or [1])
    px = L * pn.s
    y0 = y + h - 8
    fig.pen(WIRE, 2)
    fig.line((x + w - 20 - px, y0), (x + w - 20, y0))
    fig.text(x + w - 20 - px - 60, y0 + 4, "{:g} mm".format(L), 10)


def _chart(fig, rect, d: SweepFigureData, m):
    x, y, w, h = rect
    fig.pen((150, 150, 150), 1)
    fig.nofill()
    fig.p.drawRect(int(x), int(y), int(w), int(h))
    fig.text(x + 8, y + 18, "4  least gap along the cut (mm; negative: penetration)", 12, True)
    fig.text(x + 470, y + 18, "light grey: frame to the stone present    dark grey: frame to the part    dashed: "
             "clearance    shaded: contact, or no reach (labelled)    beyond +-{:g} mm drawn at the edge".format(
                 d.chart_cap), 10)
    L, R, Tp, B = x + 70, x + w - 20, y + 30, y + h - 34
    cap = d.chart_cap
    r = np.asarray(m["ruling"])
    n = max(int(np.ceil(r.max())) if len(r) else 1, 1)

    def X(v):
        return L + (v - 0) / max(n, 1e-9) * (R - L)

    def Y(v):
        return B - (np.clip(v, -cap, cap) + cap) / (2 * cap) * (B - Tp)
    # refused stretches
    fig.p.setPen(fig.q["Qt"].NoPen)
    fig.fill(CONTACT, 45)
    for a, b in _ranges(list(m["bad_rulings"]) + list(d.refused_rulings)):
        x0, x1 = max(X(a - 0.5), L), min(X(b + 0.5), R)
        fig.p.drawRect(fig.q["QRectF"](x0, Tp, x1 - x0, B - Tp))
    for a, b in _ranges(list(d.refused_rulings)):
        fig.text(max(X(a - 0.5), L) + 2, B - 6, "no reach", 9, False, CONTACT)
        fig.p.setPen(fig.q["Qt"].NoPen)
    # axes
    fig.pen(WIRE, 1)
    fig.line((L, Tp), (L, B))
    fig.line((L, Y(0)), (R, Y(0)))
    for v in (-cap, -cap / 2, cap / 2, cap):
        fig.pen((210, 210, 210), 1)
        fig.line((L, Y(v)), (R, Y(v)))
        fig.text(L - 50, Y(v) + 4, "{:g}".format(v), 9)
    fig.text(L - 50, Y(0) + 4, "0", 9)
    step = max(1, int(round(n / 20)))
    for k in range(0, n + 1, step):
        fig.pen(WIRE, 1)
        fig.line((X(k), B), (X(k), B + 4))
        fig.text(X(k) - 6, B + 16, str(k), 9)
    fig.text(R - 120, B + 30, "ruling number", 10)
    if d.clearance is not None:
        fig.pen(WIRE, 1.2, dash=True)
        fig.line((L, Y(d.clearance)), (R, Y(d.clearance)))
    for key, rgb, wdt in (("gap_stone", STONE, 3.0), ("gap_part", PART, 2.0)):
        g = np.where(np.isfinite(m[key]), m[key], cap)       # no frame point within the cap: drawn at the cap
        fig.pen(rgb, wdt)
        for i in range(1, len(r)):
            if np.isfinite(g[i - 1]) and np.isfinite(g[i]):
                fig.line((X(r[i - 1]), Y(g[i - 1])), (X(r[i]), Y(g[i])))
    s = m["sample"]
    fig.fill(CONTACT)
    fig.p.setPen(fig.q["Qt"].NoPen)
    fig.p.drawEllipse(fig.q["QPointF"](float(X(r[s])), float(Y(m["gap"]))), 4, 4)


def _legend(fig, x, y, d: SweepFigureData):
    items = [("fill", PART, "part"), ("fill", STONE, "stone present before the cut"),
             ("frame", FRAME, "frame swept over the whole cut"), ("line", FRAME, "frame at start, worst, end"),
             ("line", WIRE, "wire"), ("dash", PART, "table and pedestal"), ("line", CONTACT, "worst contact"),
             ("dash", WIRE, "clearance (chart)" if d.clearance is not None else "")]
    cx = x
    for kind, rgb, lab in items:
        if not lab:
            continue
        if kind in ("fill", "frame"):
            fig.pen(rgb if kind == "frame" else (120, 120, 120), 1.5)
            fig.fill(rgb, 70 if kind == "frame" else 255)
            fig.p.drawRect(int(cx), int(y - 11), 22, 13)
        else:
            fig.pen(rgb, 2, dash=(kind == "dash"))
            fig.line((cx, y - 4), (cx + 22, y - 4))
        fig.text(cx + 28, y, lab, 10)
        cx += 34 + 7 * len(lab)


def sweep_figure(path, d: SweepFigureData, up_axis=(0.0, 0.0, 1.0)) -> Dict[str, object]:
    """Writes the figure (see the module text) and returns the numbers it shows."""
    m = measure(d)
    W, H = 1800, 1260
    fig = _Fig(W, H)
    words = verdict_words(d, m)
    head = "{}  G{} {}  table {}:  {}".format(d.part_name, d.group, d.kind, "-" if d.table_deg is None else
                                             "{:g} deg".format(d.table_deg), d.plan_verdict)
    fig.text(20, 30, head if len(head) <= 150 else head[:147] + "...", 15, True,
             WIRE if d.plan_verdict.startswith("frame clear") else CONTACT)
    fig.text(20, 52, "the plan's verdict above (hull proof); below, sampled gaps for the eye only: " + words, 11)
    _legend(fig, 20, 76, d)
    zz = unit(up_axis)
    top_r = unit(np.cross([0.0, 1.0, 0.0], zz)) if abs(zz[1]) < 0.9 else np.array([1.0, 0, 0])
    top_r = np.array([1.0, 0, 0]) if np.allclose(zz, [0, 0, 1]) else top_r
    top_u = np.cross(zz, top_r)
    g = np.asarray(m["q"]) - np.asarray(m["p"])
    gh = g - (g @ zz) * zz
    if np.linalg.norm(gh) < 1e-6:
        gh = top_r
    d_side = unit(np.cross(zz, unit(gh)))                  # look across the gap: it shows at its full length
    side_r = np.cross(zz, -d_side)
    side_r = unit(side_r)
    y0, ph = 90, 754
    _view(fig, (20, y0, 580, ph), top_r, top_u, d, m, "1  top view (along the table axis)")
    _view(fig, (610, y0, 580, ph), side_r, zz, d, m, "2  side view (across the worst contact)")
    _zoom(fig, (1200, y0, 580, ph), d, m, side_r, zz)
    _chart(fig, (20, y0 + ph + 12, 1760, H - (y0 + ph + 12) - 14), d, m)
    fig.save(path)
    return {"file": str(path), "part": d.part_name, "group": d.group, "kind": d.kind, "table_deg": d.table_deg,
            "verdict": d.plan_verdict, "sampled": words, "what": m["target"], "body": m["body"],
            "gap_mm": float(m["gap"]),
            "at_ruling": float(m["ruling"][m["sample"]]), "least_gap_stone_mm": float(np.min(m["gap_stone"])),
            "least_gap_part_mm": float(np.min(m["gap_part"])) if np.isfinite(np.min(m["gap_part"])) else None,
            "least_gap_fixture_mm": float(np.min(m["gap_fixture"])) if np.isfinite(np.min(m["gap_fixture"]))
            else None, "rulings_in_contact": m["bad_rulings"], "clearance_mm": d.clearance,
            "samples": len(m["sweep"].poses), "point_step_mm": d.point_step,
            "stone_gap_limit_mm": float(d.stock.band * d.stock.cell),
            "note": "gaps from frame surface points every {:g} mm at each sampled pose; the stone gap is the voxel "
                    "stock's signed distance, limited to +-{:g} mm inside its grid (a value at that limit means at "
                    "least that); the part gap is the exact signed distance of the part mesh".format(
                        d.point_step, d.stock.band * d.stock.cell)}
