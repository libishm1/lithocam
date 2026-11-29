# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Render a STEP part (and optionally a planned toolpath) to a PNG for a visual check, with no window and no GPU.

    python render_part.py PART.step OUT.png [--path PATH.npz] [--title TEXT] [--az DEG] [--el DEG] [--size W H]

A numpy z-buffer: lithocam.mesh's triangles, flat shaded, with the B-rep edges drawn where they are visible. With
--path (written by plan_part.py) a second panel shows the cutting moves (orange), the links (blue) and the
unreachable or colliding samples (red dots) on the part.
Needs OCP, numpy and Pillow, and lithocam on the path (PYTHONPATH = <repo>/python/src): the modelling environment.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np


def view_matrix(az_deg: float, el_deg: float) -> np.ndarray:
    """Rows: screen x, screen y (up), towards the viewer. az from +x towards +y, el above the xy plane."""
    az, el = math.radians(az_deg), math.radians(el_deg)
    d = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])   # towards the viewer
    x = np.cross([0.0, 0.0, 1.0], d)
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    return np.array([x, y, d])


def edge_polylines(shape, step_mm: float = 2.0):
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    def st(cls, name):
        return getattr(cls, name + "_s", None) or getattr(cls, name)
    out, seen = [], {}
    ex = TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        e = ex.Current()
        b = seen.setdefault(hash(e), [])
        if not any(e.IsSame(o) for o in b):
            b.append(e)
            ed = TopoDS.Edge(e)
            if not st(BRep_Tool, "Degenerated")(ed):
                c = BRepAdaptor_Curve(ed)
                n = max(2, min(400, int(st(GCPnts_AbscissaPoint, "Length")(c) / step_mm) + 2))
                u = np.linspace(c.FirstParameter(), c.LastParameter(), n)
                out.append(np.array([[p.X(), p.Y(), p.Z()] for p in (c.Value(t) for t in u)]))
        ex.Next()
    return out


class Raster:
    """Orthographic z-buffer of triangles, in a fixed frame shared by every panel."""

    def __init__(self, tris, V, size, pad=30):
        self.V, self.W, self.H = V, size[0], size[1]
        P = tris.reshape(-1, 3) @ V.T
        lo, hi = P.min(0), P.max(0)
        self.s = min((self.W - 2 * pad) / max(hi[0] - lo[0], 1e-9), (self.H - 2 * pad) / max(hi[1] - lo[1], 1e-9))
        self.c = (lo + hi) / 2

    def project(self, X):
        P = (np.asarray(X, float).reshape(-1, 3) @ self.V.T)
        return np.column_stack([(P[:, 0] - self.c[0]) * self.s + self.W / 2,
                                self.H / 2 - (P[:, 1] - self.c[1]) * self.s, P[:, 2]])

    def draw(self, tris, base=(0.80, 0.78, 0.74)):
        img = np.ones((self.H, self.W, 3)) * np.array([1.0, 1.0, 1.0])
        z = np.full((self.H, self.W), -np.inf)
        T = self.project(tris.reshape(-1, 3)).reshape(-1, 3, 3)
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        ln = np.linalg.norm(n, axis=1)
        n = n / np.where(ln > 0, ln, 1)[:, None]
        light = self.V.T @ np.array([-0.35, 0.55, 0.76])
        shade = 0.30 + 0.70 * np.abs(n @ (light / np.linalg.norm(light)))
        for t, sh in zip(T, shade):
            x0, x1 = max(int(np.floor(t[:, 0].min())), 0), min(int(np.ceil(t[:, 0].max())), self.W - 1)
            y0, y1 = max(int(np.floor(t[:, 1].min())), 0), min(int(np.ceil(t[:, 1].max())), self.H - 1)
            if x1 < x0 or y1 < y0:
                continue
            X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            (ax, ay, az), (bx, by, bz), (cx, cy, cz) = t
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(den) < 1e-12:
                continue
            w0 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / den
            w1 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / den
            w2 = 1 - w0 - w1
            m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            if not m.any():
                continue
            zz = w0 * az + w1 * bz + w2 * cz
            sub = z[y0:y1 + 1, x0:x1 + 1]
            m &= zz > sub
            sub[m] = zz[m]
            img[y0:y1 + 1, x0:x1 + 1][m] = np.array(base) * sh
        self.z = z
        return img

    def visible(self, Q, slack_mm=0.6):
        xi = np.clip(Q[:, 0].astype(int), 0, self.W - 1)
        yi = np.clip(Q[:, 1].astype(int), 0, self.H - 1)
        zb = self.z[yi, xi]
        return (zb == -np.inf) | (Q[:, 2] >= zb - slack_mm)


def lines(draw, R, polylines, colour, width, slack_mm):
    for L in polylines:
        Q = R.project(L)
        vis = R.visible(Q, slack_mm)
        for k in range(len(Q) - 1):
            if vis[k] and vis[k + 1] and np.all(np.isfinite(Q[k:k + 2])):
                draw.line([tuple(Q[k, :2]), tuple(Q[k + 1, :2])], fill=colour, width=width)


def render(step: str, out: str, path: str = "", title: str = "", az: float = -60.0, el: float = 32.0,
           size=(900, 640)) -> str:
    from PIL import Image, ImageDraw
    from lithocam.mesh import triangles_from_shape
    from lithocam.ruled import read_step
    shape = read_step(step)
    tris = np.asarray(triangles_from_shape(shape, 0.1), float)
    V = view_matrix(az, el)
    data = np.load(path, allow_pickle=False) if path else None
    wires = [data[k] for k in sorted(data.files) if k.startswith("wire_")] if data is not None else []
    frame = np.concatenate([tris.reshape(-1, 3)] + wires) if wires else tris     # the view frames the wires too
    R = Raster(frame, V, size)
    img = R.draw(tris)
    edges = edge_polylines(shape)
    panels = []
    base = Image.fromarray((img * 255).astype(np.uint8))
    d = ImageDraw.Draw(base)
    lines(d, R, edges, (40, 40, 40), 2, 0.8 / R.s * 2 + 0.6)
    panels.append(base)
    if data is not None:
        cut = [data[k] for k in sorted(data.files) if k.startswith("cut_")]
        link = [data[k] for k in sorted(data.files) if k.startswith("link_")]
        p2 = Image.fromarray((img * 255).astype(np.uint8))
        d2 = ImageDraw.Draw(p2)
        lines(d2, R, edges, (90, 90, 90), 1, 0.8 / R.s * 2 + 0.6)
        lines(d2, R, link, (60, 110, 220), 1, 1e9)
        if wires:                                           # the wire at each cutting sample, not depth-tested
            lines(d2, R, wires, (235, 110, 20), 1, 1e9)
        else:
            lines(d2, R, cut, (235, 110, 20), 1, 3.0)
        bad = data["bad"] if "bad" in data.files else np.zeros((0, 3))
        for q in (R.project(bad) if len(bad) else []):
            d2.ellipse([q[0] - 2, q[1] - 2, q[0] + 2, q[1] + 2], fill=(220, 0, 0))
        panels.append(p2)
    W = sum(p.width for p in panels)
    canvas = Image.new("RGB", (W, size[1] + 46), (255, 255, 255))
    x = 0
    for p in panels:
        canvas.paste(p, (x, 46))
        x += p.width
    dc = ImageDraw.Draw(canvas)
    dc.text((10, 6), title or Path(step).name, fill=(0, 0, 0))
    dc.text((10, 26), "part (B-rep edges dark)", fill=(60, 60, 60))
    if path:
        dc.text((size[0] + 10, 26), "planned: orange = cutting moves (a wire step: the wire at each cutting sample), "
                "blue = links, red dots = unreachable or colliding samples", fill=(60, 60, 60))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step")
    ap.add_argument("out")
    ap.add_argument("--path", default="", help="toolpath .npz from plan_part.py (part frame, mm)")
    ap.add_argument("--title", default="")
    ap.add_argument("--az", type=float, default=-60.0)
    ap.add_argument("--el", type=float, default=32.0)
    ap.add_argument("--size", type=int, nargs=2, default=(900, 640))
    a = ap.parse_args(argv)
    print("wrote", render(a.step, a.out, a.path, a.title, a.az, a.el, tuple(a.size)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
