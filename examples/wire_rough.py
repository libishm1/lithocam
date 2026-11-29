# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Automatic wire roughing of the statue scan (stage W2a, lithocam.wirerough), compared with the hand-made side and
front profiles of the statue example.

    python examples/wire_rough.py --out OUT_DIR [--copy-to DIR] [--station examples/studio/statue_ur10e.lcs.json]

The part, the stock box and the turntable come from the statue example's station file (the scan is the one the
statue example writes to the user cache, ${LITHOCAM_DATA}/si_washington/statue_ur10e.stl; run
examples/statue_turntable.py once if it is missing). The kerf is the bead size of the wire tool in that station's tool
library. Every other value below is a LABELLED EXAMPLE, not a recommendation: set allowance, minimum radius, table
angles, tilts and stop rules for your wire, stone and cell.

Writes to OUT_DIR: wire_rough_plan.json; view_NN.png per chosen cut (silhouette, allowance offset, wire curve, stock,
removed area hatched, scale bar); thickness_after_02.png, _04, _08 and _final (stone left on the part, colour bar in
mm); stone_left_chart.png; comparison.md and comparison.json (hand-made profiles against the automatic cuts).
"""
import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(ROOT / "examples"))

# ---------------------------------------------------------------- LABELLED EXAMPLE values (not recommendations)
EXAMPLE = {
    "allowance_mm": 4.0,          # EXAMPLE: stone left over the statue after the wire, for the milling to take
    "min_radius_mm": 10.0,        # EXAMPLE: least radius the wire path may bend to
    "resolution_mm": 1.0,         # EXAMPLE: view raster pixel (contour, curve check spacing = half of it)
    "cell_mm": 4.0,               # EXAMPLE: stock grid cell for the removed volume
    "table_angles_deg": list(range(0, 180, 15)),   # EXAMPLE: indexed table positions offered to the planner
    "tilts_deg": [0.0, 25.0],     # EXAMPLE: wire tilt towards the table axis the cell can hold
    "max_cuts": 12,               # EXAMPLE stop rule
    "min_gain_mm3": 50_000.0,     # EXAMPLE stop rule: 0.05 dm3
    "patch_threshold_mm": 15.0,   # EXAMPLE: report part regions with more stone left than this
    "fixture_clearance_mm": 5.0,  # EXAMPLE: least gap between the wire and the turntable
}
STAGES = (2, 4, 8)


def load_station(path: Path):
    st = json.loads(path.read_text(encoding="utf-8"))
    from lithocam.statue import expand_data_path
    part = Path(expand_data_path(st["part_path"]))
    tools = (path.parent / st["tool_library"]).resolve()
    kerf = None
    with open(tools, encoding="utf-8") as f:
        rows = [r for r in f if not r.lstrip().startswith("#")]
    for r in csv.DictReader(rows):
        if r.get("kind") == "diamond_wire":
            kerf = float(r["diameter"])
            kerf_src = "{} ({}) in {}".format(r["id"], r["name"], tools.name)
            break
    if kerf is None:
        raise RuntimeError("no diamond_wire tool in " + str(tools))
    tt = st["turntable"]
    return st, part, kerf, kerf_src, 1000.0 * float(tt["diameter"]) / 2.0, 1000.0 * float(tt["height"])


def disc(radius, z0, z1, n=96):
    """Closed prism over a regular n-gon circumscribing the circle (covers the table top)."""
    r = radius / math.cos(math.pi / n)
    a = 2 * np.pi * np.arange(n) / n
    ring = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
    V = np.vstack([np.c_[ring, np.full(n, z0)], np.c_[ring, np.full(n, z1)], [[0, 0, z0], [0, 0, z1]]])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j + n, j], [i, i + n, j + n], [2 * n, j, i], [2 * n + 1, i + n, j + n]]
    return V, np.array(F)


def handmade_outlines(V, F, wire_r, clearance, outer_only):
    """The statue example's two-view profiles (examples/statue_turntable.py wire_blank, via
    examples/bunny_wire_and_mill.py silhouette): side (x, z) with the wire along y, front (y, z) with the wire
    along x; outline closed by the wire radius + 2 mm and offset by the clearance."""
    import bunny_wire_and_mill as pipe
    tris = V[F]
    side = pipe.silhouette(tris[:, :, [0, 2]], close_r=wire_r + 2.0, clearance=clearance)
    front = pipe.silhouette(tris[:, :, [1, 2]], close_r=wire_r + 2.0, clearance=clearance)
    seeds = []
    for cs, d, to3 in ((side, [0, 1, 0], lambda P: np.c_[P[:, 0], np.zeros(len(P)), P[:, 1]]),
                       (front, [1, 0, 0], lambda P: np.c_[np.zeros(len(P)), P[:, 0], P[:, 1]])):
        polys = [np.asarray(L, float) for L in cs.to_polygons()]
        if outer_only:            # the outer outline only: a wire cannot cut the holes of the outline
            polys = [max(polys, key=lambda P: abs(0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1)
                                                               - np.roll(P[:, 0], -1) * P[:, 1])))]
        loops = [to3(P) for P in polys]
        seeds.append({"direction": d, "loops_xyz": loops,
                      "label": "hand-made {} profile".format("side" if d[1] else "front")})
    return seeds


# ---------------------------------------------------------------- pictures (Qt offscreen)
def qt():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if os.name == "nt":                      # the offscreen platform finds no fonts unless told where they are
        os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
    from PySide6 import QtCore, QtGui
    app = QtGui.QGuiApplication.instance() or QtGui.QGuiApplication([])
    return QtCore, QtGui, app


def np_to_qimage(QtGui, rgb):
    rgb = np.ascontiguousarray(rgb.astype(np.uint8))
    h, w, _ = rgb.shape
    img = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
    return img.copy()


def nice_step(span):
    raw = span / 5.0
    p = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if m * p >= raw:
            return m * p
    return 10 * p


VIRIDIS = np.array([[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137],
                    [53, 183, 121], [109, 205, 89], [180, 222, 44], [253, 231, 37]], float)


def cmap(t):
    t = np.clip(np.asarray(t, float), 0, 1) * (len(VIRIDIS) - 1)
    i = np.minimum(np.floor(t).astype(int), len(VIRIDIS) - 2)
    f = (t - i)[..., None]
    return VIRIDIS[i] * (1 - f) + VIRIDIS[i + 1] * f


def view_png(path, cut, con, wc, frame, stock_mask, kept_edge, offset_loops, box_poly, info):
    QtCore, QtGui, _ = qt()
    nu, nv = con.grid.shape
    h = con.grid.h
    rgb = np.full((nu, nv, 3), 255.0)
    rgb[con.fixture] = (196, 206, 216)
    rgb[stock_mask] = (233, 222, 198)
    removed = stock_mask & ~kept_edge & ~con.fixture
    I, J = np.nonzero(removed)
    hatch = ((I + J) % 8) < 2
    rgb[removed] = (245, 214, 200)
    rgb[I[hatch], J[hatch]] = (192, 80, 77)
    rgb[con.filled] = (80, 80, 80)
    img = np.transpose(rgb, (1, 0, 2))[::-1]                      # rows from top (v down), columns along u
    scale = min(820.0 / nu, 820.0 / nv)
    W, H = int(nu * scale), int(nv * scale)
    left, top, panel = 30, 70, 330
    canvas = QtGui.QImage(left + W + panel, top + H + 70, QtGui.QImage.Format_RGB32)
    canvas.fill(QtGui.QColor(255, 255, 255))
    p = QtGui.QPainter(canvas)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.drawImage(QtCore.QRectF(left, top, W, H), np_to_qimage(QtGui, img))

    def to_px(P):
        P = np.asarray(P, float)
        x = left + (P[:, 0] - con.grid.origin[0]) / h * scale
        y = top + H - (P[:, 1] - con.grid.origin[1]) / h * scale
        return [QtCore.QPointF(a, b) for a, b in zip(x, y)]

    def poly(P, pen, closed=True):
        p.setPen(pen)
        p.setBrush(QtCore.Qt.NoBrush)
        pts = to_px(P)
        if closed:
            p.drawPolygon(QtGui.QPolygonF(pts))
        else:
            p.drawPolyline(QtGui.QPolygonF(pts))
    pen_box = QtGui.QPen(QtGui.QColor(30, 30, 30), 1.5)
    poly(box_poly, pen_box)
    pen_off = QtGui.QPen(QtGui.QColor(31, 119, 180), 1.6, QtCore.Qt.DashLine)
    for L in offset_loops:
        poly(L, pen_off)
    pen_c = QtGui.QPen(QtGui.QColor(230, 120, 0), 2.6)
    from lithocam.wirerough import _grid as G
    for pc in wc.pieces:
        if G.in_convex(pc.polyline, box_poly, 0.5 * info["kerf"]).any():      # pieces outside the stock are not cut
            poly(pc.polyline, pen_c, closed=pc.closed)
    # scale bar
    span_mm = nu * h
    bar = nice_step(span_mm / 1.5)
    bx, by = left + 10, top + H + 30
    p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 3))
    p.drawLine(QtCore.QPointF(bx, by), QtCore.QPointF(bx + bar / h * scale, by))
    p.setFont(QtGui.QFont("Arial", 11))
    p.drawText(QtCore.QPointF(bx, by + 20), "{:g} mm".format(bar))
    # title and legend panel
    p.setFont(QtGui.QFont("Arial", 14, QtGui.QFont.Bold))
    p.drawText(QtCore.QPointF(left, 30), info["title"])
    p.setFont(QtGui.QFont("Arial", 11))
    p.drawText(QtCore.QPointF(left, 52), info["subtitle"])
    x0, y0 = left + W + 25, top + 10
    items = [("fill", (80, 80, 80), "part silhouette"),
             ("line", (31, 119, 180), "allowance offset ({:g} mm)".format(info["allowance"]), True),
             ("line", (230, 120, 0), "wire curve (axis)"),
             ("fill", (233, 222, 198), "stock before this cut"),
             ("hatch", (192, 80, 77), "removed by this cut"),
             ("line", (30, 30, 30), "stock box outline"),
             ("fill", (196, 206, 216), "turntable (fixture)")]
    for k, it in enumerate(items):
        y = y0 + 28 * k
        col = QtGui.QColor(*it[1])
        if it[0] == "fill":
            p.setPen(QtGui.QPen(QtGui.QColor(120, 120, 120), 1))
            p.setBrush(col)
            p.drawRect(QtCore.QRectF(x0, y - 9, 26, 16))
        elif it[0] == "hatch":
            p.setPen(QtGui.QPen(QtGui.QColor(120, 120, 120), 1))
            p.setBrush(QtGui.QBrush(col, QtCore.Qt.BDiagPattern))
            p.drawRect(QtCore.QRectF(x0, y - 9, 26, 16))
        else:
            pen = QtGui.QPen(col, 2.4, QtCore.Qt.DashLine if len(it) > 3 else QtCore.Qt.SolidLine)
            p.setPen(pen)
            p.drawLine(QtCore.QPointF(x0, y), QtCore.QPointF(x0 + 26, y))
        p.setPen(QtGui.QColor(0, 0, 0))
        p.drawText(QtCore.QPointF(x0 + 36, y + 5), it[2])
    y = y0 + 28 * len(items) + 20
    for line in info["lines"]:
        p.drawText(QtCore.QPointF(x0, y), line)
        y += 22
    p.end()
    canvas.save(str(path))


def zbuffer(V, F, d, up, w, h_img, pad=0.04):
    """Nearest triangle per pixel of an orthographic view along d (numpy)."""
    from lithocam.wirerough.contour import view_frame
    fr = view_frame(d, up)
    Q = fr.to_plane(V)
    z = fr.depth(V)
    lo, hi = Q.min(0), Q.max(0)
    span = hi - lo
    s = min((w * (1 - 2 * pad)) / span[0], (h_img * (1 - 2 * pad)) / span[1])
    off = np.array([(w - span[0] * s) / 2, (h_img - span[1] * s) / 2])
    X = (Q - lo) * s + off
    X[:, 1] = h_img - X[:, 1]
    X[:, 0] = w - X[:, 0]                  # screen right = d x up (the frame's u axis is up x d)
    T = X[F]
    Z = z[F]
    tri_id = np.full((h_img, w), -1, dtype=np.int64)
    depth = np.full((h_img, w), np.inf)
    x0 = np.maximum(np.floor(T[:, :, 0].min(1)).astype(int), 0)
    x1 = np.minimum(np.ceil(T[:, :, 0].max(1)).astype(int), w - 1)
    y0 = np.maximum(np.floor(T[:, :, 1].min(1)).astype(int), 0)
    y1 = np.minimum(np.ceil(T[:, :, 1].max(1)).astype(int), h_img - 1)
    from lithocam.wirerough._grid import _pairs
    for k, xx, yy in _pairs(x0, x1, y0, y1):
        px, py = xx + 0.5, yy + 0.5
        a, b, c = T[k, 0], T[k, 1], T[k, 2]
        den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        l1 = ((b[:, 1] - c[:, 1]) * (px - c[:, 0]) + (c[:, 0] - b[:, 0]) * (py - c[:, 1])) / den
        l2 = ((c[:, 1] - a[:, 1]) * (px - c[:, 0]) + (a[:, 0] - c[:, 0]) * (py - c[:, 1])) / den
        l3 = 1 - l1 - l2
        ins = ok & (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        zz = l1 * Z[k, 0] + l2 * Z[k, 1] + l3 * Z[k, 2]
        k, xx, yy, zz = k[ins], xx[ins], yy[ins], zz[ins]
        o = np.lexsort((zz, yy * w + xx))
        key = (yy * w + xx)[o]
        first = np.r_[True, key[1:] != key[:-1]]
        sel = o[first]
        cur = depth[yy[sel], xx[sel]]
        better = zz[sel] < cur
        depth[yy[sel][better], xx[sel][better]] = zz[sel][better]
        tri_id[yy[sel][better], xx[sel][better]] = k[sel][better]
    return tri_id, fr


def thickness_png(path, V, F, th, vmax, title, subtitle, allowance):
    QtCore, QtGui, _ = qt()
    w, hh = 480, 720
    T = V[F]
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    col = cmap((th - 0.0) / vmax)
    panels = []
    for d, name in (([0, 1, 0], "front (looking along +y)"), ([0, -1, 0], "back (looking along -y)")):
        tid, fr = zbuffer(V, F, d, [0, 0, 1], w, hh)
        rgb = np.full((hh, w, 3), 255.0)
        m = tid >= 0
        nn = nrm[tid[m]]
        shade = 0.35 + 0.65 * np.abs(nn[:, 0] * d[0] + nn[:, 1] * d[1] + nn[:, 2] * d[2])
        rgb[m] = col[tid[m]] * shade[:, None]
        panels.append((np_to_qimage(QtGui, rgb), name))
    left, top = 20, 70
    canvas = QtGui.QImage(left + 2 * w + 40 + 170, top + hh + 40, QtGui.QImage.Format_RGB32)
    canvas.fill(QtGui.QColor(255, 255, 255))
    p = QtGui.QPainter(canvas)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setFont(QtGui.QFont("Arial", 14, QtGui.QFont.Bold))
    p.drawText(QtCore.QPointF(left, 30), title)
    p.setFont(QtGui.QFont("Arial", 11))
    p.drawText(QtCore.QPointF(left, 52), subtitle)
    for k, (img, name) in enumerate(panels):
        x = left + k * (w + 20)
        p.drawImage(QtCore.QPointF(x, top), img)
        p.drawText(QtCore.QPointF(x + 10, top + hh + 25), name)
    # colour bar
    bx, by, bw, bh = left + 2 * w + 60, top + 40, 26, hh - 120
    for i in range(bh):
        c = cmap(1 - i / (bh - 1))
        p.setPen(QtGui.QColor(int(c[0]), int(c[1]), int(c[2])))
        p.drawLine(bx, by + i, bx + bw, by + i)
    p.setPen(QtGui.QColor(0, 0, 0))
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawRect(bx, by, bw, bh)
    step = nice_step(vmax)
    v = 0.0
    while v <= vmax + 1e-9:
        y = by + bh - v / vmax * bh
        p.drawLine(QtCore.QPointF(bx + bw, y), QtCore.QPointF(bx + bw + 6, y))
        p.drawText(QtCore.QPointF(bx + bw + 10, y + 5), "{:g}".format(v))
        v += step
    p.drawText(QtCore.QPointF(bx - 10, by - 18), "stone left, mm")
    p.drawText(QtCore.QPointF(bx - 10, by + bh + 30), "(at or above {:g}:".format(vmax))
    p.drawText(QtCore.QPointF(bx - 10, by + bh + 48), " top colour)")
    p.end()
    canvas.save(str(path))


def chart_png(path, vols, hand2, title):
    QtCore, QtGui, _ = qt()
    W, H = 900, 560
    L, R, T, B = 90, 280, 60, 70
    canvas = QtGui.QImage(W, H, QtGui.QImage.Format_RGB32)
    canvas.fill(QtGui.QColor(255, 255, 255))
    p = QtGui.QPainter(canvas)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    n = len(vols) - 1
    ymax = max(vols) * 1.05
    step = nice_step(ymax)
    ymax = math.ceil(ymax / step) * step
    pw, ph = W - L - R, H - T - B

    def X(i):
        return L + pw * i / max(n, 1)

    def Y(v):
        return T + ph * (1 - v / ymax)
    p.setFont(QtGui.QFont("Arial", 14, QtGui.QFont.Bold))
    p.drawText(QtCore.QPointF(L, 32), title)
    p.setFont(QtGui.QFont("Arial", 11))
    p.setPen(QtGui.QPen(QtGui.QColor(225, 225, 225), 1))
    v = 0.0
    while v <= ymax + 1e-9:
        p.drawLine(QtCore.QPointF(L, Y(v)), QtCore.QPointF(L + pw, Y(v)))
        v += step
    p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 1.2))
    p.drawLine(QtCore.QPointF(L, T), QtCore.QPointF(L, T + ph))
    p.drawLine(QtCore.QPointF(L, T + ph), QtCore.QPointF(L + pw, T + ph))
    v = 0.0
    while v <= ymax + 1e-9:
        p.drawText(QtCore.QRectF(L - 70, Y(v) - 10, 62, 20), QtCore.Qt.AlignRight, "{:g}".format(v))
        v += step
    for i in range(n + 1):
        p.drawText(QtCore.QRectF(X(i) - 15, T + ph + 6, 30, 20), QtCore.Qt.AlignCenter, str(i))
    p.drawText(QtCore.QRectF(L, T + ph + 32, pw, 20), QtCore.Qt.AlignCenter, "wire cuts")
    p.save()
    p.translate(22, T + ph / 2)
    p.rotate(-90)
    p.drawText(QtCore.QRectF(-120, -10, 240, 20), QtCore.Qt.AlignCenter, "stone left over the part, dm3")
    p.restore()
    pen = QtGui.QPen(QtGui.QColor(230, 120, 0), 2.6)
    p.setPen(pen)
    p.drawPolyline(QtGui.QPolygonF([QtCore.QPointF(X(i), Y(v)) for i, v in enumerate(vols)]))
    p.setBrush(QtGui.QColor(230, 120, 0))
    for i, v in enumerate(vols):
        p.drawEllipse(QtCore.QPointF(X(i), Y(v)), 4, 4)
    p.setPen(QtGui.QPen(QtGui.QColor(31, 119, 180), 2))
    p.setBrush(QtGui.QColor(31, 119, 180))
    p.drawRect(QtCore.QRectF(X(2) - 6, Y(hand2) - 6, 12, 12))
    # legend outside the plot
    x0 = L + pw + 30
    p.setPen(QtGui.QPen(QtGui.QColor(230, 120, 0), 2.6))
    p.drawLine(QtCore.QPointF(x0, T + 20), QtCore.QPointF(x0 + 28, T + 20))
    p.setPen(QtGui.QColor(0, 0, 0))
    p.drawText(QtCore.QPointF(x0 + 38, T + 25), "automatic cuts")
    p.setPen(QtGui.QPen(QtGui.QColor(31, 119, 180), 2))
    p.setBrush(QtGui.QColor(31, 119, 180))
    p.drawRect(QtCore.QRectF(x0 + 8, T + 44, 12, 12))
    p.setPen(QtGui.QColor(0, 0, 0))
    p.drawText(QtCore.QPointF(x0 + 38, T + 55), "hand-made side + front")
    p.drawText(QtCore.QPointF(x0 + 38, T + 73), "profiles (2 cuts)")
    p.end()
    canvas.save(str(path))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--copy-to", default=None, help="also copy every output file here")
    ap.add_argument("--station", default=str(ROOT / "examples" / "studio" / "statue_ur10e.lcs.json"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from lithocam import statue as S, viz
    from lithocam.wirerough import plan as WP
    from lithocam.wirerough.curve import offset_field
    from lithocam.wirerough import _grid as G  # noqa: F811
    from lithocam.wirerough.views import WireStock

    st, part_path, kerf, kerf_src, table_r, table_h = load_station(Path(args.station))
    if not part_path.is_file():
        raise SystemExit("statue mesh not found: {} (run examples/statue_turntable.py first)".format(part_path))
    t0 = time.perf_counter()
    V, F = S.weld(viz.read_stl(part_path))
    sb = st["stock"]
    lo = np.array([sb["xmin"], sb["ymin"], sb["zmin"]])
    hi = np.array([sb["xmax"], sb["ymax"], sb["zmax"]])
    table = disc(table_r, lo[2] - table_h, lo[2])
    print("statue {}: {} triangles; stock {} .. {} mm; kerf {:g} mm from {}; table radius {:.1f} mm".format(
        part_path.name, len(F), lo.round(2).tolist(), hi.round(2).tolist(), kerf, kerf_src, table_r))
    E = EXAMPLE
    common = dict(allowance=E["allowance_mm"], kerf=kerf, min_radius=E["min_radius_mm"],
                  resolution=E["resolution_mm"], cell=E["cell_mm"], turntable_axis=(0, 0, 1),
                  zero_direction=(1, 0, 0), patch_threshold_mm=E["patch_threshold_mm"], fixtures=[table],
                  fixture_clearance=E["fixture_clearance_mm"])
    rep = WP.plan(V, F, (lo, hi), table_angles_deg=E["table_angles_deg"], tilts_deg=E["tilts_deg"],
                  max_cuts=E["max_cuts"], min_gain_mm3=E["min_gain_mm3"], keep_stages=(0,) + STAGES,
                  progress=print, **common)
    t_plan = time.perf_counter() - t0
    # hand-made profiles: wire radius from the same tool (beads / 2), clearance from the statue example's UR10e cell
    import statue_turntable as SE
    clearance = float(SE.CELLS["ur10e"]["wire"]["clearance"])
    # measured, not planned: the hand-made outlines are the stone surface and get no check (evaluate_outlines)
    ev = dict(cell=E["cell_mm"], resolution=E["resolution_mm"])
    hand_built = WP.evaluate_outlines(V, F, (lo, hi), handmade_outlines(V, F, kerf / 2.0, clearance, False), **ev)
    hand = WP.evaluate_outlines(V, F, (lo, hi), handmade_outlines(V, F, kerf / 2.0, clearance, True), **ev)
    th_final = rep["_thickness"]
    cands, _ = rep["_cuts"]
    by_view = {c.view.index: c for c in cands}

    # ---- pictures: one per chosen view, replaying the cuts on a fresh stock
    stock = WireStock(lo, hi, E["cell_mm"])
    files = []
    for cut in rep["cuts"]:
        c = by_view[cut["view"]["index"]]
        fr, con, wc = c.view.frame, c.con, c.wc
        before = stock.projection_mask(fr, con.grid)
        kept_edge = c.score_field <= 0.0
        stock.apply(fr, con.grid, c.score_field)
        off = offset_field(con, E["allowance_mm"]) - E["allowance_mm"]
        off_loops = [L for L in G.iso_loops(off, con.grid) if G.polygon_area(L) > 0]
        bp = fr.to_plane(WP._corners(lo, hi))
        hull = G.hull2d(bp)
        info = {"title": "Wire cut {} of {}: table {:g} deg, tilt {:g} deg".format(
                    cut["index"], len(rep["cuts"]), cut["table_angle_deg"], cut["tilt_deg"]),
                "subtitle": "view along ({:.3f}, {:.3f}, {:.3f}); u right, v up in the view plane".format(
                    *cut["wire_direction"]),
                "allowance": E["allowance_mm"], "kerf": kerf,
                "lines": ["removed: {:.2f} dm3".format(cut["removed_mm3"] / 1e6),
                          "stone left after: {:.2f} dm3".format(cut["stone_left_mm3"] / 1e6),
                          "least distance kerf edge to part:", "  {:.3f} mm (allowance {:g})".format(
                              cut["least_distance_mm"], E["allowance_mm"]),
                          "kerf {:g} mm, min radius {:g} mm".format(kerf, E["min_radius_mm"]),
                          "curve least radius {:.1f} mm".format(cut["curve"]["min_radius_mm"]),
                          "bridged pockets: {}".format(len(cut["curve"]["bridged_pockets"])),
                          "EXAMPLE values (labelled)"]}
        pth = out / "view_{:02d}.png".format(cut["index"])
        view_png(pth, cut, con, wc, fr, before, kept_edge, off_loops, hull, info)
        files.append(pth)
    # ---- thickness pictures
    stg = rep["_stages"]
    vmax = 60.0
    n_cuts = len(rep["cuts"])
    for k in list(STAGES) + ["final"]:
        if k == "final":
            th, lab = th_final, "after all {} cuts".format(n_cuts)
        elif k in stg:
            th, lab = stg[k], "after {} cuts".format(k)
        else:
            continue
        stats = WP.thickness_stats(th, _areas(V, F))
        pth = out / "thickness_after_{}.png".format(k if k == "final" else "{:02d}".format(k))
        thickness_png(pth, V, F, th, vmax, "Stone left on the statue " + lab,
                      "p50 {:.1f} mm, p90 {:.1f} mm, max {:.1f} mm (area weighted, triangle centroids); "
                      "allowance {:g} mm".format(stats["p50_mm"], stats["p90_mm"], stats["max_mm"],
                                                 E["allowance_mm"]), E["allowance_mm"])
        files.append(pth)
    # ---- chart
    v0 = rep["stock_box"]["volume_mm3"] - rep["part"]["volume_mm3"]
    vols = [v0 / 1e6] + [c["stone_left_mm3"] / 1e6 for c in rep["cuts"]]
    hand2 = hand["stone_left_mm3"] / 1e6
    pth = out / "stone_left_chart.png"
    chart_png(pth, vols, hand2, "Stone left over the statue against wire cuts (EXAMPLE values)")
    files.append(pth)
    # ---- comparison
    blank = S.cache_dir() / "si_washington" / "statue_ur10e_wire_blank.stl"
    blank_note = None
    if blank.is_file():
        from lithocam import meshfix
        Vb, Fb = S.weld(viz.read_stl(blank))
        blank_note = round((abs(meshfix.signed_volume(Vb, Fb)) - rep["part"]["volume_mm3"]) / 1e6, 3)
    a2 = rep["cuts"][1] if len(rep["cuts"]) >= 2 else None
    rows = [("hand-made side + front profiles as the example builds its blank (holes of the outline cut too)",
             hand_built["stone_left_mm3"], hand_built["thickness_final"],
             min(o["least_distance_mm"] for o in hand_built["outlines"]), len(hand_built["outlines"])),
            ("hand-made side + front profiles, outer outline only (what the wire can cut)", hand["stone_left_mm3"],
             hand["thickness_final"], min(o["least_distance_mm"] for o in hand["outlines"]),
             len(hand["outlines"]))]
    if a2:
        rows.append(("automatic, first 2 cuts", a2["stone_left_mm3"], a2["thickness_after"],
                     min(c["least_distance_mm"] for c in rep["cuts"][:2]), 2))
    rows.append(("automatic, all {} cuts".format(n_cuts), rep["stone_left_mm3"], rep["thickness_final"],
                 min([c["least_distance_mm"] for c in rep["cuts"]] or [float("nan")]), n_cuts))
    md = ["# Wire roughing of the statue: hand-made profiles against automatic cuts", "",
          "EXAMPLE values (labelled, not recommendations): allowance {:g} mm, minimum radius {:g} mm, resolution "
          "{:g} mm, stock cell {:g} mm, table angles {}, tilts {}; kerf {:g} mm from {}.".format(
              E["allowance_mm"], E["min_radius_mm"], E["resolution_mm"], E["cell_mm"], E["table_angles_deg"],
              E["tilts_deg"], kerf, kerf_src), "",
          "The hand-made outlines are the statue example's (examples/statue_turntable.py wire_blank): silhouette "
          "closed by {:g} mm and offset by {:g} mm, taken as the stone surface (no kerf), evaluated on the same stock "
          "grid and part samples. Its outline also holds hole loops inside the silhouette (gaps the closing did not "
          "fill); the blank cuts them too, which a wire cannot do, so that row's least distance is 0; the second row "
          "keeps the outer outline only.".format(kerf / 2 + 2.0, clearance), "",
          "| cuts | stone left dm3 | thickness p50 mm | p90 mm | max mm | least distance to part mm |",
          "|---|---|---|---|---|---|"]
    for name, left, t, least, n in rows:
        md.append("| {} | {:.3f} | {:.1f} | {:.1f} | {:.1f} | {:.3f} |".format(
            name, left / 1e6, t["p50_mm"], t["p90_mm"], t["max_mm"], least))
    if blank_note is not None:
        md += ["", "Cross-check: the hand-made blank STL in the cache ({}) holds {:.3f} dm3 over the part.".format(
            blank.name, blank_note)]
    md += ["", "Computing time: plan {:.0f} s (views and curves {:.0f} s, greedy {:.0f} s).".format(
        t_plan, rep["timings"]["views_and_curves_s"], rep["timings"]["greedy_s"])]
    (out / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    comp = {"example_values": E, "kerf_mm": kerf, "kerf_source": kerf_src, "hand_made_clearance_mm": clearance,
            "rows": [{"cuts": name, "n": n, "stone_left_mm3": left, "thickness": t, "least_distance_mm": least}
                     for name, left, t, least, n in rows],
            "hand_made_blank_stl_over_part_dm3": blank_note, "plan_seconds": round(t_plan, 1)}
    (out / "comparison.json").write_text(json.dumps(comp, indent=1), encoding="utf-8")
    (out / "wire_rough_plan.json").write_text(json.dumps(WP.strip_private(rep), indent=1), encoding="utf-8")
    (out / "handmade_eval.json").write_text(json.dumps({"outer_only": hand, "as_built": hand_built}, indent=1),
                                            encoding="utf-8")
    files += [out / "comparison.md", out / "comparison.json", out / "wire_rough_plan.json", out / "handmade_eval.json"]
    print("\n".join(md))
    if args.copy_to:
        dst = Path(args.copy_to)
        dst.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copyfile(f, dst / f.name)
        print("copied {} files to {}".format(len(files), dst))


def _areas(V, F):
    T = V[F]
    return 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)


if __name__ == "__main__":
    main()
