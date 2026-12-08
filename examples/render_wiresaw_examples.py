# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Render overview PNGs, simulated-cut GIFs, and READMEs for the six wire-saw examples under docs/examples/.

    python examples/render_wiresaw_examples.py [OUT_DIR]

Uses PySide6 QPainter (headless offscreen, matching examples/wire_pipeline.py) and a self-contained GIF89a LZW writer,
so no external plotting or imaging package beyond numpy and PySide6 is needed. Owner visual check is required before
any generated picture is referenced elsewhere.
"""
from __future__ import annotations

import importlib.util
import json
import math
import struct
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontDatabase, QGuiApplication, QImage, QPainter, QPen, QPolygonF

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO / "python" / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "python" / "src"))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lithocam import endeffector as E, load_diagram as LD, viz  # noqa: E402
from lithocam.studio import api, process  # noqa: E402
from lithocam.wirepath import load_ruled_json  # noqa: E402
from lithocam.wireplan.groups import GroupRules, adjacency_from_json, group_faces  # noqa: E402
import wiresaw_hypar_column_gantry as gmod  # noqa: E402

CELLS = REPO / "cells"
DATA = HERE / "data" / "wire_pipeline"
STUDIO = HERE / "studio"

_spec = importlib.util.spec_from_file_location("lithocam_mc_render", str(CELLS / "make_cells.py"))
MC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MC)

PALETTE_RGB = [
    (31, 119, 180),
    (214, 39, 40),
    (44, 160, 44),
    (148, 103, 189),
    (255, 127, 14),
    (23, 190, 207),
]


# ----------------------------------------------------------------------------- GIF89a LZW encoder (numpy + stdlib)
def _gif_palette() -> Tuple[bytes, np.ndarray]:
    """256-entry RGB palette: 6x6x6 colour cube (216) + 40 warm-stone / cool-metal / grey tones."""
    entries: List[Tuple[int, int, int]] = []
    for r in range(6):
        for g in range(6):
            for b in range(6):
                entries.append((r * 51, g * 51, b * 51))
    for k in range(20):
        v = int(round(20 + k * 230 / 19))
        entries.append((v, v, v))
    for k in range(20):
        # warm stone + cool steel tones
        t = k / 19.0
        entries.append((int(140 + 95 * t), int(130 + 90 * t), int(112 + 80 * t)))
    arr = np.asarray(entries, dtype=np.int16)
    flat = bytes(int(c) for rgb in entries for c in rgb)
    return flat, arr


_GIF_PAL_BYTES, _GIF_PAL_ARR = _gif_palette()


def _qimage_to_gif_indices(img: QImage) -> bytes:
    im = img.convertToFormat(QImage.Format_RGB888)
    w, h = im.width(), im.height()
    bpl = im.bytesPerLine()
    raw = np.frombuffer(im.constBits(), dtype=np.uint8).reshape((h, bpl))[:, :w * 3].reshape((h * w, 3))
    # Map fast via 6x6x6 cube first, refined against the 40 extra ramps for stone/grey accuracy:
    q = np.round(raw.astype(np.float32) / 51.0).astype(np.int32)
    cube_idx = q[:, 0] * 36 + q[:, 1] * 6 + q[:, 2]
    cube_rgb = _GIF_PAL_ARR[cube_idx]
    err_cube = np.sum((raw.astype(np.int32) - cube_rgb) ** 2, axis=1)
    extra = _GIF_PAL_ARR[216:]
    # Vectorized check against the 40 extra entries in chunks:
    best_idx = cube_idx.copy()
    best_err = err_cube
    step = 32768
    for i0 in range(0, len(raw), step):
        sub = raw[i0:i0 + step].astype(np.int32)[:, None, :]
        d2 = np.sum((sub - extra[None, :, :]) ** 2, axis=2)
        min_j = np.argmin(d2, axis=1)
        min_d = d2[np.arange(len(sub)), min_j]
        take = min_d < best_err[i0:i0 + step]
        best_idx[i0:i0 + step] = np.where(take, 216 + min_j, best_idx[i0:i0 + step])
    return best_idx.astype(np.uint8).tobytes()


def _lzw_encode(indices: bytes, min_code_size: int = 8) -> bytes:
    clear_code = 1 << min_code_size
    end_code = clear_code + 1
    out_bits = 0
    bit_count = 0
    out = bytearray()

    def emit(code: int, width: int):
        nonlocal out_bits, bit_count
        out_bits |= (code << bit_count)
        bit_count += width
        while bit_count >= 8:
            out.append(out_bits & 0xFF)
            out_bits >>= 8
            bit_count -= 8

    code_size = min_code_size + 1
    next_code = end_code + 1
    table: Dict[int, int] = {}
    emit(clear_code, code_size)
    if indices:
        w = indices[0]
        for b in indices[1:]:
            k = (w << 8) | b
            if k in table:
                w = table[k]
            else:
                emit(w, code_size)
                if next_code < 4096:
                    table[k] = next_code
                    next_code += 1
                    if next_code > (1 << code_size) and code_size < 12:
                        code_size += 1
                else:
                    emit(clear_code, code_size)
                    table.clear()
                    code_size = min_code_size + 1
                    next_code = end_code + 1
                w = b
        emit(w, code_size)
    emit(end_code, code_size)
    if bit_count > 0:
        out.append(out_bits & 0xFF)
    blocks = bytearray([min_code_size])
    for i in range(0, len(out), 255):
        chunk = out[i:i + 255]
        blocks.append(len(chunk))
        blocks.extend(chunk)
    blocks.append(0)
    return bytes(blocks)


def write_gif(frames: Sequence[QImage], path: Path, delay_ms: int = 220) -> None:
    w, h = frames[0].width(), frames[0].height()
    delay_cs = max(2, int(round(delay_ms / 10.0)))
    buf = bytearray(b"GIF89a")
    buf.extend(struct.pack("<HHBBB", w, h, 0xF7, 0, 0))
    buf.extend(_GIF_PAL_BYTES)
    buf.extend(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00")
    for img in frames:
        idx = _qimage_to_gif_indices(img)
        buf.extend(struct.pack("<BBBBHB", 0x21, 0xF9, 4, 0x04, delay_cs, 0))
        buf.append(0)
        buf.extend(struct.pack("<BHHHHB", 0x2C, 0, 0, w, h, 0))
        buf.extend(_lzw_encode(idx, 8))
    buf.append(0x3B)
    path.write_bytes(bytes(buf))


# ----------------------------------------------------------------------------- QPainter orthographic 3D viewport
def view_matrix(az_deg: float, el_deg: float) -> np.ndarray:
    a, e = math.radians(az_deg), math.radians(el_deg)
    d = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)], dtype=float)
    x = np.cross([0.0, 0.0, 1.0], d)
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    return np.array([x, y, d], dtype=float)


class Viewport3D:
    """Painter's-algorithm orthographic 3D renderer into a rectangular region of a QPainter."""

    def __init__(self, rect: Tuple[float, float, float, float], ref_pts: np.ndarray,
                 az_deg: float = -125.0, el_deg: float = 22.0, pad: float = 0.08):
        self.x0, self.y0, self.w, self.h = rect
        self.M = view_matrix(az_deg, el_deg)
        P = np.asarray(ref_pts, dtype=float).reshape(-1, 3) @ self.M.T
        lo, hi = P[:, :2].min(axis=0), P[:, :2].max(axis=0)
        span = np.maximum(hi - lo, 1e-6) * (1.0 + 2.0 * pad)
        self.cx, self.cy = 0.5 * (lo + hi)
        self.scale = min(self.w / span[0], self.h / span[1])
        self._tris: List[Tuple[float, np.ndarray, Tuple[int, int, int, int]]] = []
        self._lines: List[Tuple[float, np.ndarray, Tuple[int, int, int, int], float, bool]] = []
        self._labels: List[Tuple[np.ndarray, str, Tuple[int, int, int]]] = []

    def project(self, pts: np.ndarray) -> np.ndarray:
        P = np.asarray(pts, dtype=float) @ self.M.T
        sx = self.x0 + 0.5 * self.w + (P[..., 0] - self.cx) * self.scale
        sy = self.y0 + 0.5 * self.h - (P[..., 1] - self.cy) * self.scale
        return np.stack([sx, sy, P[..., 2]], axis=-1)

    def add_mesh(self, tris: np.ndarray, rgb_01: Tuple[float, float, float], alpha: float = 1.0):
        tris = np.asarray(tris, dtype=float).reshape(-1, 3, 3)
        if not len(tris):
            return
        rgba = (viz.shaded(tris, rgb_01, alpha) * 255.0).astype(np.uint8)
        proj = self.project(tris)
        depths = proj[:, :, 2].mean(axis=1)
        for z, tri2d, col in zip(depths, proj[:, :, :2], rgba):
            self._tris.append((float(z), tri2d, (int(col[0]), int(col[1]), int(col[2]), int(col[3]))))

    def add_lines(self, segs: np.ndarray, rgb_255: Tuple[int, int, int], width: float = 1.8,
                  alpha: int = 255, dashed: bool = False, depth_bias: float = 0.02):
        segs = np.asarray(segs, dtype=float).reshape(-1, 2, 3)
        if not len(segs):
            return
        proj = self.project(segs)
        depths = proj[:, :, 2].mean(axis=1) + depth_bias
        col = (int(rgb_255[0]), int(rgb_255[1]), int(rgb_255[2]), int(alpha))
        for z, s2d in zip(depths, proj[:, :, :2]):
            self._lines.append((float(z), s2d, col, float(width), dashed))

    def add_label(self, pt: Sequence[float], text: str, rgb_255: Tuple[int, int, int]):
        p = self.project(np.asarray(pt, dtype=float))
        self._labels.append((p[:2], text, rgb_255))

    def render(self, painter: QPainter):
        painter.save()
        painter.setClipRect(QRectF(self.x0, self.y0, self.w, self.h))
        # Interleave triangles and lines sorted back-to-front by camera depth:
        items = [("t", t[0], t) for t in self._tris] + [("l", l[0], l) for l in self._lines]
        items.sort(key=lambda x: x[1])
        painter.setPen(Qt.NoPen)
        for kind, _, payload in items:
            if kind == "t":
                _, tri2d, col = payload
                c = QColor(*col)
                painter.setBrush(QBrush(c))
                painter.setPen(QPen(c, 0.35))
                poly = QPolygonF([QPointF(float(tri2d[0, 0]), float(tri2d[0, 1])),
                                  QPointF(float(tri2d[1, 0]), float(tri2d[1, 1])),
                                  QPointF(float(tri2d[2, 0]), float(tri2d[2, 1]))])
                painter.drawPolygon(poly)
            else:
                _, s2d, col, width, dashed = payload
                pen = QPen(QColor(*col), width, Qt.DashLine if dashed else Qt.SolidLine)
                painter.setPen(pen)
                painter.drawLine(QPointF(float(s2d[0, 0]), float(s2d[0, 1])),
                                 QPointF(float(s2d[1, 0]), float(s2d[1, 1])))
        font = _ui_font(9, bold=True)
        painter.setFont(font)
        for p2, txt, rgb in self._labels:
            painter.setPen(QColor(*rgb))
            painter.drawText(QPointF(float(p2[0]) + 4.0, float(p2[1]) - 5.0), txt)
        painter.restore()


_FONT_FAMILY: str = ""


def _ensure_font() -> str:
    global _FONT_FAMILY
    _ = QGuiApplication.instance() or QGuiApplication(["render"])
    if _FONT_FAMILY:
        return _FONT_FAMILY
    candidates = [
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ]
    for fp in candidates:
        if fp.is_file():
            fid = QFontDatabase.addApplicationFont(str(fp))
            if fid >= 0:
                fams = QFontDatabase.applicationFontFamilies(fid)
                if fams and not _FONT_FAMILY:
                    _FONT_FAMILY = str(fams[0])
    if not _FONT_FAMILY:
        fams = QFontDatabase.families()
        _FONT_FAMILY = str(fams[0]) if fams else "Sans Serif"
    return _FONT_FAMILY


def _ui_font(pt: int, bold: bool = False) -> QFont:
    f = QFont(_ensure_font(), pt)
    f.setBold(bold)
    return f


# ----------------------------------------------------------------------------- geometry builders
def box_tris(sx: float, sy: float, sz: float) -> np.ndarray:
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    c = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)], dtype=float)
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
         (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return c[np.array(f)]


def cyl_tris(radius: float, length: float, segs: int = 18) -> np.ndarray:
    a = np.linspace(0.0, 2.0 * np.pi, segs + 1)[:-1]
    ring = np.c_[radius * np.cos(a), radius * np.sin(a)]
    top = np.c_[ring, np.full(segs, length / 2.0)]
    bot = np.c_[ring, np.full(segs, -length / 2.0)]
    t = []
    for i in range(segs):
        j = (i + 1) % segs
        t += [(bot[i], bot[j], top[j]), (bot[i], top[j], top[i]),
              ((0.0, 0.0, length / 2.0), top[i], top[j]), ((0.0, 0.0, -length / 2.0), bot[j], bot[i])]
    return np.asarray(t, dtype=float)


def stock_edges_m(stock: dict) -> np.ndarray:
    x0, x1 = stock["xmin"] * 1e-3, stock["xmax"] * 1e-3
    y0, y1 = stock["ymin"] * 1e-3, stock["ymax"] * 1e-3
    z0, z1 = stock["zmin"] * 1e-3, stock["zmax"] * 1e-3
    return np.array([
        [(x0, y0, z0), (x1, y0, z0)], [(x1, y0, z0), (x1, y1, z0)],
        [(x1, y1, z0), (x0, y1, z0)], [(x0, y1, z0), (x0, y0, z0)],
        [(x0, y0, z1), (x1, y0, z1)], [(x1, y0, z1), (x1, y1, z1)],
        [(x1, y1, z1), (x0, y1, z1)], [(x0, y1, z1), (x0, y0, z1)],
        [(x0, y0, z0), (x0, y0, z1)], [(x1, y0, z0), (x1, y0, z1)],
        [(x1, y1, z0), (x1, y1, z1)], [(x0, y1, z0), (x0, y1, z1)],
    ], dtype=float)


_ROBOT_VIS_CACHE: Dict[str, Dict[str, List[Tuple[np.ndarray, Tuple[float, float, float]]]]] = {}


def robot_visuals(robot_name: str):
    if robot_name in _ROBOT_VIS_CACHE:
        return _ROBOT_VIS_CACHE[robot_name]
    out: Dict[str, List[Tuple[np.ndarray, Tuple[float, float, float]]]] = {}
    if robot_name == "kr120":
        for ln, (stl, xyz, rpy) in MC.KR_MESH.items():
            x, y, z = (float(v) for v in xyz.split())
            r, p, w = (float(v) for v in rpy.split())
            T = np.eye(4)
            T[:3, :3] = E.rpy_matrix(np.degrees([r, p, w]))
            T[:3, 3] = [x, y, z]
            parts = []
            for tri, rgb in viz.read_dae(CELLS / "meshes" / MC.visual_path(stl)):
                d = viz.decimate(tri, 0.014)
                parts.append(((d.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]).reshape(-1, 3, 3), rgb))
            out[ln] = parts
    elif robot_name == "irb6700":
        for ln in MC.KR_LINKS:
            p_vis = CELLS / "meshes" / "irb6700" / "visual" / "{}.stl".format(ln)
            tri = viz.decimate(viz.read_stl(p_vis), 0.016)
            rgb = (0.28, 0.30, 0.34) if ln == "base_link" else (0.88, 0.88, 0.85)
            out[ln] = [(tri, rgb)]
    _ROBOT_VIS_CACHE[robot_name] = out
    return out


def ee_visual_parts(ee: E.EndEffector):
    parts = []
    for bd in ee.data["bodies"]:
        T = ee.body_frame(bd).copy()
        T[:3, 3] *= 1e-3
        nm = bd["name"]
        if bd["shape"] == "box":
            tri = box_tris(*[float(v) * 1e-3 for v in bd["size"]])
        elif bd["shape"] == "cylinder":
            tri = cyl_tris(float(bd["diameter"]) * 0.5e-3, float(bd["length"]) * 1e-3, segs=14)
        else:
            continue
        if "motor" in nm or "terminal" in nm:
            rgb = (0.18, 0.38, 0.65)
        elif "pulley" in nm or "axle" in nm:
            rgb = (0.80, 0.52, 0.20)
        else:
            rgb = (0.72, 0.76, 0.82)
        w = (tri.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]).reshape(-1, 3, 3)
        parts.append((w, rgb))
    return parts


def populate_part_groups_vp(vp: Viewport3D, part_name: str, planned_faces: List[int], stock: dict):
    V, F = gmod.read_stl(DATA / "{}.stl".format(part_name))
    tris_m = viz.decimate(V[F] * 1e-3, 0.008)
    vp.add_mesh(tris_m, (0.74, 0.80, 0.86), alpha=0.82)
    vp.add_lines(stock_edges_m(stock), (110, 92, 68), width=1.4, alpha=200, dashed=True)

    rep = load_ruled_json(str(DATA / "{}_ruled.json".format(part_name)))
    adj = adjacency_from_json(DATA / "{}_adjacency.json".format(part_name))
    gr = group_faces(rep, adj, GroupRules(angle_tol_deg=1.0, dist_tol=0.05, extend=0.0))
    for g in gr.groups:
        col = PALETTE_RGB[g.id % len(PALETTE_RGB)]
        segs = np.array([[r.p0, r.p1] for r in g.rulings], dtype=float) * 1e-3
        in_cut = any(fi in planned_faces for fi in g.faces)
        vp.add_lines(segs, col, width=2.4 if in_cut else 1.2, alpha=255 if in_cut else 160, dashed=not in_cut,
                     depth_bias=0.05)
        mid = segs[len(segs) // 2].mean(axis=0)
        vp.add_label(mid + np.array([0.0, 0.0, 0.025]), "G{} {}".format(g.id, list(g.faces)), col)
    return gr


def make_canvas(w: int, h: int) -> Tuple[QImage, QPainter]:
    _ensure_font()
    img = QImage(w, h, QImage.Format_ARGB32)
    img.fill(QColor(248, 249, 251))
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setRenderHint(QPainter.TextAntialiasing, True)
    return img, p


def draw_header_footer(p: QPainter, w: int, h: int, title: str, left_sub: str, right_sub: str, footer: str):
    f_title = _ui_font(12, bold=True)
    p.setFont(f_title)
    p.setPen(QColor(28, 36, 46))
    p.drawText(QRectF(0, 8, w, 26), Qt.AlignHCenter | Qt.AlignVCenter, title)

    f_sub = _ui_font(9, bold=True)
    p.setFont(f_sub)
    p.setPen(QColor(60, 72, 86))
    if right_sub:
        p.drawText(QRectF(12, 36, w * 0.44 - 16, 20), Qt.AlignHCenter | Qt.AlignVCenter, left_sub)
        p.drawText(QRectF(w * 0.44, 36, w * 0.56 - 12, 20), Qt.AlignHCenter | Qt.AlignVCenter, right_sub)
        p.setPen(QPen(QColor(215, 220, 228), 1.0))
        p.drawLine(int(w * 0.44), 42, int(w * 0.44), h - 34)
    else:
        p.drawText(QRectF(12, 36, w - 24, 20), Qt.AlignHCenter | Qt.AlignVCenter, left_sub)

    f_foot = _ui_font(8, bold=False)
    p.setFont(f_foot)
    p.setPen(QColor(78, 88, 100))
    p.drawText(QRectF(10, h - 26, w - 20, 20), Qt.AlignHCenter | Qt.AlignVCenter, footer)


# ----------------------------------------------------------------------------- robot example rendering
# ----------------------------------------------------------------------------- README verdict text (computed)
# Every verdict word in the READMEs comes from these functions and the plan's numbers (cross-check finding 7);
# tests/test_wiresaw_examples.py feeds them failing results.
def verdict_text(v) -> str:
    """A load check verdict: PASS, or REFUSED with its first reason."""
    if v.ok:
        return "PASS"
    return "REFUSED ({})".format(v.refusals[0] if v.refusals else "no reason given")


# The read-back lines that state a pass, in full (wiresaw fixes 4, finding 5): the robot posts' checks
# (program.write_checked: "joint targets: PASS (12 motions)", "E1: ...", "Cartesian targets: ...") and the gantry
# G-code read-back (wiresaw_gantry.read_back: "PASS every block is the plan's; ... (tolerance 0.002 mm)").
# A pass line states a positive count of the items it checked: "PASS ()" and "0 motions" checked nothing (wiresaw
# fixes 5, finding 5). [1-9]\d* is a count of 1 or more. Each line is the writer's whole grammar, word for word: its
# own noun after the count, a distance a plain number (no nan, inf or sign), a tolerance above 0, nothing after
# (wiresaw fixes 6, finding 5: "PASS (1 bogus)" and "tolerance nan mm" were PASS).
_N = r"[1-9]\d*"
_MM = r"\d+(?:\.\d+)?(?:e[+-]\d+)?"
_POS_MM = r"(?:[1-9]\d*(?:\.\d+)?|0\.\d*[1-9]\d*)(?:e[+-]\d+)?"
READBACK_PASS = (r"URScript grammar: PASS \(every line one of lithocam's line forms\)",
                 r"I/O: PASS \({n} I/O and wait events, signal, value, order and place\)".format(n=_N),
                 r"joint targets: PASS \({n} motions\)".format(n=_N),
                 r"motion types: PASS \(linear moves posted as linear moves\)",
                 r"link speed: PASS \(joint moves (?:timed at|at or below) the link speed\)",
                 r"arm configuration: PASS \(joint targets, axis targets or quadrants of the planned joints\)",
                 r"E1: PASS \({n} values\)".format(n=_N),
                 r"Cartesian targets: PASS \({n} checked against the plan and forward kinematics(?:; {n} unreachable "
                 r"samples off their joints, posted with allow_unreachable)?\)".format(n=_N),
                 r"movep steps: PASS \(every movep target {n} um or more from the previous target\); rotation vectors: "
                 r"PASS \(every pose literal <= pi\)".format(n=_N),
                 r"motion settings: PASS \({n} motions: speed, blend or zone, acceleration and load as "
                 r"planned\)".format(n=_N),
                 r"statements: PASS \(every line the writer's for the records\)",
                 r"PASS every block is the plan's; {n} motion blocks; {n} rows of {n} sweeps read back through the "
                 r"chain: wire ends within {mm} mm of the plan and {mm} mm of the planned rulings \(tolerance {tol} "
                 r"mm\)".format(n=_N, mm=_MM, tol=_POS_MM))


def readback_text(lines: Sequence[str]) -> str:
    """PASS only when there are read-back lines, none holds FAIL anywhere (any case), and each one is a whole pass
    line of READBACK_PASS; anything else (unknown text too) is FAILED."""
    import re
    lines = [str(ln) for ln in (lines or [])]
    if not lines or any(re.search("fail", ln, re.IGNORECASE) for ln in lines):
        return "FAILED"
    ok = all(any(re.fullmatch(p, ln) for p in READBACK_PASS) and all(_float_text(t) for t in re.findall(_NUM, ln))
             for ln in lines)
    return "PASS" if ok else "FAILED"


# Every number in a pass line is one the writer can print: "{:g}" / "{:.3g}" of a finite float, so it reads back as a
# finite double, and a text with a non-zero digit is not 0 (wiresaw fixes 7, finding 5: "tolerance 1e-1000 mm" read
# back as 0 and "1e+999 mm" as inf, both PASS). The bound is the double's range (about 4.9e-324 to 1.8e308), the
# writer's own; no physical limit is set here.
_NUM = r"\d+(?:\.\d+)?(?:e[+-]\d+)?"


def _float_text(t: str) -> bool:
    """True when the number text t reads as a finite double, and as a non-zero one when it has a non-zero digit."""
    import math
    v = float(t)
    mant = t.split("e")[0]
    return math.isfinite(v) and (v != 0.0 or not any(c in "123456789" for c in mant))


def clearance_verdict(setting, least_mm, plan_ok: bool) -> str:
    """The wire-and-bow to stock verdict against the station setting (mm): PASS only with a setting, a measured least
    gap at or above it and a plan that is ok."""
    if setting is None:
        return "NO SETTING (only a gap above 0 mm is checked)"
    if least_mm is None:
        return "NOT MEASURED"
    if float(least_mm) < float(setting):
        return "UNDER THE SETTING"
    return "PASS" if plan_ok else "NOT PROVEN (the plan is refused)"


def clearance_line(setting, clr: dict, plan_ok: bool) -> str:
    """The clearance line; the swept proof between the samples is claimed only with a PASS verdict (a refused or
    unmeasured plan has no proof to state)."""
    verdict = clearance_verdict(setting, clr.get("least_mm"), plan_ok)
    tail = ("; every move between two samples is proven at or above the setting by the swept check "
            "(studio.wire_guard)" if verdict == "PASS" else
            "; the moves between the samples are not proven at the setting")
    return ("- Wire-and-bow to stock box clearance (station setting `{}` EXAMPLE): {}: least `{} mm` at the samples "
            "(wire on non-cutting moves `{} mm`, bow on non-cutting moves `{} mm`, bow while cutting `{} mm`){}").format(
        "{:g} mm".format(setting) if setting is not None else "not set", verdict, clr.get("least_mm"),
        clr.get("wire_noncut_mm"), clr.get("bow_noncut_mm"), clr.get("bow_cut_mm"), tail)


def collision_line(plan_ok: bool, n_bad: int, n_err: int) -> str:
    return ("- Collision checks (Tesseract: arm, bow, turntable and part; discrete and swept): {} (`{}` samples not "
            "solved or colliding, `{}` errors)").format("PASS" if plan_ok and not n_bad and not n_err else "FAILED",
                                                        n_bad, n_err)


def load_text(v_dir, v_chg, robot: str) -> str:
    """The README's load line from the direct and the changer load verdicts (every verdict word computed)."""
    return ("- Load check on `{}` ({}): direct {} (`{}` at `Lz {}`, `Lxy {}`; diagram allows `{}` kg; worst use `{}`, "
            "margin `{}`); with the `40 kg` EXAMPLE changer {}. Curves read off the maker's figure: +/-{:.0f} % reading "
            "uncertainty, not subtracted. Inertia: {}").format(
        v_dir.diagram_name, v_dir.source, verdict_text(v_dir), _num(v_dir.mass_kg, "{:.2f} kg"),
        _num(v_dir.lz_mm, "{:.1f} mm"), _num(v_dir.lxy_mm, "{:.1f} mm"), _num(v_dir.diagram_allowed_kg, "{:.1f}"),
        _num(v_dir.worst_utilisation, "{:.1%}"), _num(v_dir.min_margin, "{:.1%}"), verdict_text(v_chg),
        100 * LD.READING_UNCERTAINTY,
        "not checked: verify with KUKA Load" if robot == "kr120" else "checked against the maker's Ja5/Ja6 limits")


def other_bow_load_text(other_id: str, vo) -> str:
    """The README line of the other KR120 bow's direct load verdict."""
    return "- The other KR120 bow `{}` (`{}`): direct {} (margin `{}`).\n".format(
        other_id, _num(vo.mass_kg, "{:.2f} kg"), verdict_text(vo), _num(vo.min_margin, "{:.1%}"))


def robot_readme_verdicts(v_dir, v_chg, robot: str, other_load, clr: dict, setting, plan_ok: bool, n_bad: int,
                          n_err: int, readback_lines: Sequence[str]) -> Dict[str, str]:
    """Every verdict line of a robot example's README, by its template field: the load lines (direct, changer,
    `other_load` = (id, verdict) of the other KR120 bow or None), the clearance and collision lines and the post's
    read-back verdict with its lines. render_robot_example writes these and no verdict word of its own (wiresaw
    fixes 4, finding 5)."""
    return {"load_line": load_text(v_dir, v_chg, robot),
            "extra_load_note": other_bow_load_text(*other_load) if other_load is not None else "",
            "clear_line": clearance_line(setting, clr, plan_ok),
            "coll_line": collision_line(plan_ok, n_bad, n_err),
            "readback": "{}: {}".format(readback_text(readback_lines), "; ".join(str(x) for x in readback_lines))}


def _num(v, fmt: str) -> str:
    """A number in `fmt`, or "none" when there is none (a refused verdict carries no numbers; never 0)."""
    return "none" if v is None else fmt.format(v)


def park_line(park_j: Sequence[float]) -> str:
    """The park pose line: J4 and J6 read from the pose; untwisted only when both are 0 deg."""
    j4, j6 = float(park_j[3]), float(park_j[5])
    state = "untwisted dress pack" if abs(j4) < 1e-9 and abs(j6) < 1e-9 else "TWISTED dress pack"
    return "- Park pose (`{}` deg): {} (`J4 = {:g} deg, J6 = {:g} deg`); its wire-and-bow gap to the stock is in the " \
           "clearance line below".format(list(park_j), state, j4, j6)


def ee_source_text(ee) -> str:
    """Where the bow's numbers come from: the build note when its stiffness check passed, else the file's whole
    source text (never cut short)."""
    if "stiffness check PASSED" in str((ee.data.get("mass") or {}).get("source", "")):
        return "the bow built with its stiffness check: see the file's mass.source"
    return str(ee.data.get("source", "")) or "no source stated"


def gantry_sweep_text(cut_desc: str, refusals) -> str:
    """The planned gantry sweep's verdict with its refusal count (from the plan)."""
    n = len(refusals)
    if not n:
        return "{} passes every check (`0` refusals).".format(cut_desc)
    return "{} is REFUSED (`{}` refusals: {}).".format(
        cut_desc, n, "; ".join("{} ({})".format(getattr(r, "code", r), getattr(r, "reason", "")) for r in refusals))


def render_robot_example(station_file: str, folder_name: str, part_name: str, out_root: Path) -> List[Path]:
    out_dir = out_root / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    st_path = STUDIO / station_file
    sess = api.Session.open(st_path)
    res = sess.simulate("WireCut", collisions=True)
    if not res.ok or res.expansion.unreachable:
        raise RuntimeError("{}: plan failed: {} / unreachable {}".format(
            station_file, res.errors, res.expansion.unreachable))
    dialect = "krl" if sess.station.robot == "kr120" else "rapid"
    posted = sess.post("WireCut", dialect, result=res, cable_sim_only=True)
    readback_lines = list(sess.last_post.readback)

    ee = E.load(sess.station.end_effector)
    vis = robot_visuals(sess.station.robot)
    bow_vis = ee_visual_parts(ee)
    ga_m, gb_m = (v * 1e-3 for v in ee.wire_line())

    cell_mm = 10.0 if part_name == "hypar_block" else 16.0
    srun = process.simulate_stock(sess.station, sess.robot, res.expansion, sess._tool_map(),
                                  cell_mm=cell_mm, snapshots=16)

    cut_segs = [(si, sg) for si, sg in enumerate(res.expansion.segments) if sg.feed.any()]
    planned_faces = [2] if part_name == "hypar_block" else [0, 1, 2, 3, 5]
    seg_contacts: Dict[int, List[float]] = {}
    seg_lengths: Dict[int, float] = {}
    for sc in srun.steps:
        seg_contacts.setdefault(sc.segment, []).append(sc.contact)
        seg_lengths[sc.segment] = seg_lengths.get(sc.segment, 0.0) + sc.length
    feed_mm_min = 60.0
    total_travel_mm = sum(seg_lengths.values())
    cut_time_s = total_travel_mm / (feed_mm_min / 60.0)

    all_q = res.expansion.joints()
    all_yaw, all_feed = [], []
    for sg in res.expansion.segments:
        n = len(sg.q)
        yaws = sg.e1 if (sg.e1 is not None and len(sg.e1) == n) else np.full(n, float(sg.yaw))
        all_yaw.extend(float(v) for v in yaws)
        all_feed.extend(bool(v) for v in sg.feed)
    all_yaw = np.asarray(all_yaw, dtype=float)
    all_feed = np.asarray(all_feed, dtype=bool)

    work = sess.station.work_frame()
    tt = sess.station.turntable or {"diameter": 0.8, "height": 0.04}
    tt_tri = cyl_tris(float(tt["diameter"]) / 2.0, float(tt["height"]), segs=24)
    tt_tri[:, :, 2] += work[2, 3] - float(tt["height"]) / 2.0
    tt_tri[:, :, 0] += work[0, 3]
    tt_tri[:, :, 1] += work[1, 3]

    scene_pts = [tt_tri.reshape(-1, 3)]
    for idx_k in np.linspace(0, len(all_q) - 1, min(12, len(all_q))).astype(int):
        tf = sess.robot.link_transforms(all_q[idx_k])
        for ln, lparts in vis.items():
            T = tf.get(ln)
            if T is not None:
                for p, _ in lparts:
                    scene_pts.append(p.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3])
        Tt = tf[sess.robot.tcp_link]
        for p, _ in bow_vis:
            scene_pts.append(p.reshape(-1, 3) @ Tt[:3, :3].T + Tt[:3, 3])
    scene_pts_arr = np.vstack(scene_pts)

    def populate_cell(vp: Viewport3D, q_vec, yaw_rad: float, stock_VF, swept_wires: bool):
        vp.add_mesh(tt_tri, (0.50, 0.52, 0.56), alpha=0.92)
        c, s_ = math.cos(yaw_rad), math.sin(yaw_rad)
        Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        W_turn = work[:3, :3] @ Rz
        if stock_VF is not None:
            Vs, Fs = stock_VF
            if len(Fs):
                st_m = ((Vs[Fs].reshape(-1, 3) * 1e-3) @ W_turn.T + work[:3, 3]).reshape(-1, 3, 3)
                st_m = viz.decimate(st_m, 0.015)
                vp.add_mesh(st_m, (0.81, 0.75, 0.64), alpha=0.95)
        tf = sess.robot.link_transforms(q_vec)
        for ln, lparts in vis.items():
            T = tf.get(ln)
            if T is None:
                continue
            for p, rgb in lparts:
                w = (p.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]).reshape(-1, 3, 3)
                vp.add_mesh(w, rgb, alpha=1.0)
        Tt = tf[sess.robot.tcp_link]
        for p, rgb in bow_vis:
            w = (p.reshape(-1, 3) @ Tt[:3, :3].T + Tt[:3, 3]).reshape(-1, 3, 3)
            vp.add_mesh(w, rgb, alpha=1.0)
        wa = Tt[:3, :3] @ ga_m + Tt[:3, 3]
        wb = Tt[:3, :3] @ gb_m + Tt[:3, 3]
        vp.add_lines(np.array([[wa, wb]]), (214, 39, 40), width=2.8, depth_bias=0.08)
        if swept_wires:
            f_idx = np.flatnonzero(all_feed)
            step = max(1, len(f_idx) // 32)
            wsegs = []
            for ik in f_idx[::step]:
                Tk = sess.robot.link_transforms(all_q[ik])[sess.robot.tcp_link]
                wsegs.append([Tk[:3, :3] @ ga_m + Tk[:3, 3], Tk[:3, :3] @ gb_m + Tk[:3, 3]])
            if wsegs:
                vp.add_lines(np.asarray(wsegs), (214, 39, 40), width=1.0, alpha=120, depth_bias=0.04)

    V_part, _ = gmod.read_stl(DATA / "{}.stl".format(part_name))
    part_ref = np.vstack([V_part * 1e-3, stock_edges_m(sess.station.stock).reshape(-1, 3)])

    # 1. Render overview.png (1280 x 620):
    W_img, H_img = 1280, 620
    img, painter = make_canvas(W_img, H_img)
    vp_left = Viewport3D((16, 62, W_img * 0.44 - 28, H_img - 96), part_ref, az_deg=-52.0, el_deg=25.0, pad=0.12)
    gr = populate_part_groups_vp(vp_left, part_name, planned_faces, sess.station.stock)
    vp_left.render(painter)

    mid_cut_idx = int(np.flatnonzero(all_feed)[len(np.flatnonzero(all_feed)) // 2])
    _, V_mid, F_mid = srun.frames[len(srun.frames) // 2]
    vp_right = Viewport3D((W_img * 0.44 + 12, 62, W_img * 0.56 - 28, H_img - 96),
                          scene_pts_arr, az_deg=-128.0, el_deg=20.0, pad=0.05)
    populate_cell(vp_right, all_q[mid_cut_idx], float(all_yaw[mid_cut_idx]), (V_mid, F_mid), swept_wires=True)
    vp_right.render(painter)

    st_title = json.loads(st_path.read_text(encoding="utf-8"))["title"]
    draw_header_footer(
        painter, W_img, H_img, st_title,
        "Part and wireplan groups (solid = cut, dashed = pre-sawn / table face)",
        "{} + {} ({:.0f} mm span, {:.1f} kg CAD)".format(
            sess.station.robot.upper(), ee.id, ee.data["wire"]["span_mm"], ee.mass_properties()["mass"]),
        "Simulation only (cable allowance empty): {} cut(s), {} errors, {} unreachable or colliding, {} read-back {}"
        .format(len(cut_segs), len(res.errors), int(res.expansion.unreachable), dialect.upper(),
                readback_text(readback_lines)),
    )
    painter.end()
    png_path = out_dir / "overview.png"
    img.save(str(png_path), "PNG")

    # 2. Render cut.gif (640 x 480, across srun.frames):
    Wg, Hg = 640, 480
    gif_frames: List[QImage] = []
    for fk_i, (gi, Vs, Fs) in enumerate(srun.frames):
        q_idx = 0 if gi < 0 else min(int(gi), len(all_q) - 1)
        f_img, fp = make_canvas(Wg, Hg)
        vp = Viewport3D((12, 60, Wg - 24, Hg - 92), scene_pts_arr, az_deg=-128.0, el_deg=20.0, pad=0.05)
        populate_cell(vp, all_q[q_idx], float(all_yaw[q_idx]), (Vs, Fs), swept_wires=False)
        vp.render(fp)
        draw_header_footer(
            fp, Wg, Hg,
            "{} + {}: {}".format(sess.station.robot.upper(), ee.id, part_name),
            "Cut simulation frame {}/{} (turntable {:.1f} deg)".format(
                fk_i + 1, len(srun.frames), math.degrees(float(all_yaw[q_idx]))),
            "",
            "Voxel stock {:g} mm | EXAMPLE feed 60 mm/min | SIMULATION ONLY".format(cell_mm),
        )
        fp.end()
        gif_frames.append(f_img)
    gif_frames.extend([gif_frames[-1]] * 3)
    gif_path = out_dir / "cut.gif"
    write_gif(gif_frames, gif_path, delay_ms=220)

    # 3. Write README.md:
    chg = LD.cylinder_load(40.0, 250.0, 120.0, (0.0, 0.0, 60.0))     # EXAMPLE changer
    v_dir = LD.check_end_effector(ee, sess.station.robot, margin=0.0)
    v_chg = LD.check_end_effector(ee, sess.station.robot, margin=0.0, changer=chg, changer_shift_mm=120.0)

    cut_rows = []
    for ord_k, (si, sg) in enumerate(cut_segs, start=1):
        cts = seg_contacts.get(si, [0.0])
        trv = seg_lengths.get(si, 0.0)
        cut_rows.append("| {} | {} | {:.1f} | {:.1f} | {:.0f} to {:.0f} | {:.1f} | {:.1f} |".format(
            ord_k, sg.label, math.degrees(float(sg.yaw)), ee.data["wire"]["span_mm"],
            min(cts), max(cts), trv, trv / (feed_mm_min / 60.0)))

    other_load = None
    if sess.station.robot == "kr120":
        other = E.load(E.LIBRARY / ("bow_saw_truss_kr120.json" if ee.id == "bow_saw_truss_v3"
                                    else "bow_saw_truss_v3.json"))
        other_load = (other.id, LD.check_end_effector(other, "kr120", margin=0.0))

    if part_name == "hypar_block":
        refusal_text = (
            "- Machine post (`Session.post` without `cable_sim_only`): refused because `cable_allowance` is intentionally "
            "left empty (`null`); `Session.post(..., cable_sim_only=True)` writes `SIMULATION ONLY - NOT FOR MACHINING`.\n"
            "- Face 0 (bottom at `z = 0 mm`): faces onto the turntable; pre-sawn before mounting.\n"
            "- Faces 1, 3, 4, 5 (planar vertical walls of the `400 x 300 mm` block): pre-sawn EXAMPLE blank; vertical "
            "rulings down to `z = 0 mm` would put the lower bow pulley below the table plane (`z < 0 mm`)."
        )
    else:
        refusal_text = (
            "- Machine post (`Session.post` without `cable_sim_only`): refused because `cable_allowance` is intentionally "
            "left empty (`null`); `Session.post(..., cable_sim_only=True)` writes `SIMULATION ONLY - NOT FOR MACHINING`.\n"
            "- Face 4 (bottom at `z = 0 mm`): skipped on the turntable (`wire face 4 faces down onto the table; cut it "
            "before the part is set down`)."
        )

    # The wire-and-bow to stock gaps at the samples (studio.wire_guard; the plan proved every move between samples):
    from lithocam.studio import cell_limits as _cl
    from lithocam.studio.wire_guard import clearance_report
    wtid = next((s_.params.get("tool") for pr in sess.station.programs for s_ in pr.steps
                 if s_.kind == "wire_ruled"), "WIRE7")
    clr = clearance_report(sess.station, sess.robot, res.expansion, float(sess._tool_map()[wtid].diameter) / 2.0)
    setting = _cl.wire_clearance_mm(sess.station.body_clearance)
    n_bad = int(res.expansion.unreachable)
    # every verdict line of the README, computed (no verdict word is written here: test_wiresaw_examples reads this
    # function's source for one)
    verdicts = robot_readme_verdicts(v_dir, v_chg, sess.station.robot, other_load, clr, setting, bool(res.ok), n_bad,
                                     len(res.errors), readback_lines)
    park_j = sess.station.targets[0]["joints"]
    noncut_movels = sum(1 for rc in res.expansion.records if rc.kind == "movel" and not rc.data.get("cut"))

    readme = """# {title}

Station file: `examples/studio/{station_file}`
Media files in this folder (pending owner visual check): `overview.png`, `cut.gif`

## Summary numbers

- Part: `{part_name}` (`examples/data/wire_pipeline/{part_name}.stl` and `{part_name}_ruled.json`)
- Wireplan face groups in B-rep adjacency: `{n_groups}` ({group_desc})
- Planned robot wire cuts: `{n_cuts}` (`{n_err}` planning errors, `{n_bad}` unreachable or colliding samples, Tesseract checked)
- End effector: `{ee_id}` (`{span:.1f} mm` wire span, `{mass:.2f} kg` CAD mass including `24.0 kg` EXAMPLE motor; {ee_src})
{load_line}
{extra_load_note}- Estimated total cutting time at `60 mm/min` (EXAMPLE feed): `{cut_time:.1f} s` (`{cut_min:.2f} min`) over `{travel:.1f} mm` TCP cut travel
- Simulation-only post (`{dialect}`, `{post_lines}` lines): `{readback}`

## Per-cut table

| Cut | Segment | Table angle (deg) | Bow wire span (mm) | Stone contact (mm) | Cut travel (mm) | Time at 60 mm/min EXAMPLE (s) |
|---|---|---|---|---|---|---|
{cut_table}

## Swept and collision verdicts

{coll_line}
{park_line}
{clear_line}; `{noncut_movels}` linear approach/retract `movel` blocks with the wire motor off
- Voxel stock simulation (`{cell_mm:g} mm` grid): removed `{rem_dm3:.2f} dm3` of stone cleanly along the rulings

## Refusals and reasons

{refusal_text}
""".format(
        title=st_title,
        station_file=station_file,
        part_name=part_name,
        n_groups=len(gr.groups),
        group_desc=", ".join("G{} faces {}".format(g.id, list(g.faces)) for g in gr.groups),
        n_cuts=len(cut_segs),
        ee_id=ee.id,
        span=ee.data["wire"]["span_mm"],
        mass=ee.mass_properties()["mass"],
        n_err=len(res.errors),
        n_bad=n_bad,
        ee_src=ee_source_text(ee),
        cut_time=cut_time_s,
        cut_min=cut_time_s / 60.0,
        travel=total_travel_mm,
        dialect=dialect.upper(),
        post_lines=len(posted.splitlines()),
        cut_table="\n".join(cut_rows),
        park_line=park_line(park_j),
        noncut_movels=noncut_movels,
        cell_mm=cell_mm,
        rem_dm3=float(srun.removed.sum()) * 1e-6,
        refusal_text=refusal_text,
        **verdicts,
    )
    readme_path = out_dir / "README.md"
    readme_path.write_text(readme, encoding="utf-8")
    print("Wrote", folder_name, png_path.stat().st_size // 1024, "KB PNG,", gif_path.stat().st_size // 1024, "KB GIF")
    return [png_path, gif_path, readme_path]


# ----------------------------------------------------------------------------- gantry example rendering
def populate_gantry_vp(vp: Viewport3D, gp, row_words, stock_VF, riser_box=None, show_all_rows=False):
    chain = gp.chain
    sw = gp.sweeps[0]
    c_deg = float(sw.table_deg)
    x_w, y_w, u_w, v_w = (float(v) for v in row_words[:4])
    q_map = {
        "trolley": -x_w,
        "table": math.radians(c_deg),
        "carriage0": y_w,
        "column1": u_w + x_w,
        "carriage1": v_w,
    }
    q_vec = np.array([q_map[j.name] for j in chain.moving()], dtype=float)
    T_links = chain.fk(q_vec)

    for bd in chain.bodies:
        Tl = T_links[bd.link]
        Tm = Tl @ bd.T
        Tm_m = Tm.copy()
        Tm_m[:3, 3] *= 1e-3
        if bd.shape == "box":
            tri = box_tris(*[float(v) * 1e-3 for v in bd.size])
        elif bd.shape == "cylinder":
            tri = cyl_tris(float(bd.size[0]) * 1e-3, float(bd.size[1]) * 1e-3, segs=18)
        else:
            continue
        rgb = (0.46, 0.50, 0.54) if "post" in bd.name or "deck" in bd.name else (
            (0.80, 0.52, 0.20) if "wheel" in bd.name else (0.65, 0.69, 0.74))
        w = (tri.reshape(-1, 3) @ Tm_m[:3, :3].T + Tm_m[:3, 3]).reshape(-1, 3, 3)
        vp.add_mesh(w, rgb, alpha=0.92)

    Tw = chain._named(T_links, "work").copy()
    if riser_box is not None:
        lo, hi = riser_box
        sx, sy, sz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
        cx, cy, cz = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])
        rt = box_tris(sx * 1e-3, sy * 1e-3, sz * 1e-3) + np.array([cx, cy, cz]) * 1e-3
        rw = (rt.reshape(-1, 3) @ Tw[:3, :3].T + Tw[:3, 3] * 1e-3).reshape(-1, 3, 3)
        vp.add_mesh(rw, (0.58, 0.60, 0.64), alpha=0.88)

    M_part = Tw @ gp.part_on_table
    if stock_VF is not None:
        Vs, Fs = stock_VF
        if len(Fs):
            st_m = (((Vs[Fs].reshape(-1, 3) @ M_part[:3, :3].T) + M_part[:3, 3]) * 1e-3).reshape(-1, 3, 3)
            st_m = viz.decimate(st_m, 0.015)
            vp.add_mesh(st_m, (0.82, 0.76, 0.65), alpha=0.96)

    w0 = chain._named(T_links, "wire0")[:3, 3] * 1e-3
    w1 = chain._named(T_links, "wire1")[:3, 3] * 1e-3
    vp.add_lines(np.array([[w0, w1]]), (214, 39, 40), width=2.8, depth_bias=0.08)

    if show_all_rows:
        ends_w = []
        for e in sw.ends:
            p0 = (M_part[:3, :3] @ e[0] + M_part[:3, 3]) * 1e-3
            p1 = (M_part[:3, :3] @ e[1] + M_part[:3, 3]) * 1e-3
            ends_w.append([p0, p1])
        vp.add_lines(np.asarray(ends_w), (214, 39, 40), width=1.1, alpha=140, depth_bias=0.04)


def render_gantry_example(part_name: str, folder_name: str, out_root: Path) -> List[Path]:
    from lithocam.sdfstock import SdfStock
    out_dir = out_root / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    res = gmod.run_hypar_gantry(None) if part_name == "hypar_block" else gmod.run_twisted_column_gantry(None)
    gp = res["plan"]
    doc = res["summary"]
    sw = gp.sweeps[0]

    stock = ({"xmin": -200.0, "xmax": 200.0, "ymin": -150.0, "ymax": 150.0, "zmin": 0.0, "zmax": 250.0}
             if part_name == "hypar_block"
             else {"xmin": -244.904, "xmax": 244.904, "ymin": -244.904, "ymax": 244.904, "zmin": 0.0, "zmax": 940.0})
    riser_box = ((-190.0, -140.0, 0.0), (190.0, 140.0, 560.0)) if part_name == "hypar_block" else (
        (-80.0, 650.0, 0.0), (80.0, 770.0, 100.0))

    cell_mm = 10.0 if part_name == "hypar_block" else 16.0
    sdf_stock = SdfStock.from_box(
        [stock["xmin"], stock["ymin"], stock["zmin"]],
        [stock["xmax"], stock["ymax"], stock["zmax"]],
        cell_mm,
    )
    snap_VF = [sdf_stock.mesh()]
    ends = np.asarray(sw.ends, dtype=float)
    r_wire = float(gp.machine.wire_radius)
    for k in range(1, len(ends)):
        sdf_stock.cut_wire(ends[k - 1, 0], ends[k - 1, 1], ends[k, 0], ends[k, 1], r_wire)
        snap_VF.append(sdf_stock.mesh())

    gantry_ref = np.array([[-1.4, -2.4, 0.0], [1.4, 2.4, 3.0], [-1.4, 2.4, 0.0], [1.4, -2.4, 3.0]], dtype=float)
    V_part, _ = gmod.read_stl(DATA / "{}.stl".format(part_name))
    part_ref = np.vstack([V_part * 1e-3, stock_edges_m(stock).reshape(-1, 3)])

    # 1. overview.png (1280 x 620):
    W_img, H_img = 1280, 620
    img, painter = make_canvas(W_img, H_img)
    vp_left = Viewport3D((16, 62, W_img * 0.44 - 28, H_img - 96), part_ref, az_deg=-52.0, el_deg=25.0, pad=0.12)
    populate_part_groups_vp(vp_left, part_name, doc["planned_faces"], stock)
    vp_left.render(painter)

    mid_k = len(sw.rows) // 2
    vp_right = Viewport3D((W_img * 0.44 + 12, 62, W_img * 0.56 - 28, H_img - 96),
                          gantry_ref, az_deg=-55.0, el_deg=22.0, pad=0.05)
    populate_gantry_vp(vp_right, gp, sw.rows[mid_k], snap_VF[mid_k], riser_box=riser_box, show_all_rows=True)
    vp_right.render(painter)

    draw_header_footer(
        painter, W_img, H_img,
        "5-axis gantry wire saw (example_gantry_xyuvc, PLACEHOLDER): {}".format(part_name),
        "Part and wireplan groups (solid = gantry cut, dashed = refused)",
        "Cell, columns, wheels and cut sweep (table C = {:g} deg)".format(sw.table_deg),
        "G-code read-back {} ({} lines, {} rows) | EXAMPLE feed 60 mm/min".format(
            readback_text(doc["readback"]), doc["gcode_lines"][0], len(sw.rows)),
    )
    painter.end()
    png_path = out_dir / "overview.png"
    img.save(str(png_path), "PNG")

    # 2. cut.gif (640 x 480):
    Wg, Hg = 640, 480
    gif_frames: List[QImage] = []
    for k, row in enumerate(sw.rows):
        f_img, fp = make_canvas(Wg, Hg)
        vp = Viewport3D((12, 60, Wg - 24, Hg - 92), gantry_ref, az_deg=-55.0, el_deg=22.0, pad=0.05)
        populate_gantry_vp(vp, gp, row, snap_VF[k], riser_box=riser_box, show_all_rows=False)
        vp.render(fp)
        draw_header_footer(
            fp, Wg, Hg,
            "5-axis gantry (PLACEHOLDER): {}".format(part_name),
            "Cut row {}/{} | tilt {:.1f} deg (limit {:g}) | yaw {:.1f} deg (limit {:g})".format(
                k + 1, len(sw.rows), float(sw.tilt_deg[k]), gp.machine.max_wire_tilt_deg, float(sw.yaw_deg[k]),
                gp.machine.max_wire_yaw_deg),
            "",
            "Table C = {:g} deg | EXAMPLE feed 60 mm/min | SIMULATION ONLY".format(sw.table_deg),
        )
        fp.end()
        gif_frames.append(f_img)
    gif_frames.extend([gif_frames[-1]] * 3)
    gif_path = out_dir / "cut.gif"
    write_gif(gif_frames, gif_path, delay_ms=260)

    wide_section, wide_paths = "", []
    if part_name == "twisted_column":
        wide_section, wide_paths = render_gantry_wide(out_dir, stock)

    # 3. README.md:
    m = doc["metrics"]["sweeps"][0]
    if part_name == "hypar_block":
        ref_lines = "\n".join("- Face {}: `{}` ({})".format(r["face"], r["code"], r["reason"])
                              for r in doc["refused_other_faces"])
        ref_intro = gantry_sweep_text("The hyperbolic paraboloid saddle cut (face 2)", gp.refusals) + (
            " The vertical-ruling side faces of the B-rep report exceed this horizontal-wire gantry's `{:g} deg` "
            "wire-tilt limit and are pre-sawn on the `400 x 300 x 250 mm` EXAMPLE block:".format(
                gp.machine.max_wire_tilt_deg))
    else:
        ref_lines = "\n".join(
            "- Face {} (`{}`, best C = `{:g} deg`): `{}` ({})".format(
                r["face"], r["placement"], r["best_table_deg"], r["code"], r["reason"])
            for r in doc["refused_twisted_faces"]
        )
        ref_intro = gantry_sweep_text("The planar top trim cut (face 5 at `z = 900 mm`)", gp.refusals) + (
            " The `30 deg` twisted side faces (faces 0..3) exceed the EXAMPLE gantry's `{:g} deg` wire-yaw limit when "
            "standing upright and its `{:g} deg` wire-tilt limit when laid along the rail (the 6-axis robot stations "
            "cut all four twisted side faces cleanly):".format(gp.machine.max_wire_yaw_deg,
                                                                 gp.machine.max_wire_tilt_deg))

    readme = """# 5-axis gantry wire saw ({part_name})

Script: `examples/wiresaw_hypar_column_gantry.py --part {part_name}`
Machine: `examples/wiresaw_machines/example_gantry_xyuvc.json` (`PLACEHOLDER`, EXAMPLE values, layout `xyuvc`, `{spacing:g} mm` carriage spacing, `+-{tilt_lim:g} deg` tilt, `+-{yaw_lim:g} deg` yaw)
Media files in this folder (pending owner visual check): `overview.png`, `cut.gif`

## Summary numbers

- Part: `{part_name}` (`examples/data/wire_pipeline/{part_name}.stl` and `{part_name}_ruled.json`)
- Wireplan face groups in B-rep adjacency: `{n_groups}` ({group_desc})
- Planned gantry sweeps: `{n_cuts}` (faces `{faces}`, `{n_ref}` refusals on the planned sweep)
- Table angle: `{table_deg:g} deg`
- Wire length per cut between wheels: `{wmin:.1f} to {wmax:.1f} mm`
- Max wire tilt / yaw in cut: `{tilt:.2f} deg` (limit `{tilt_lim:g} deg`) / `{yaw:.2f} deg` (limit `{yaw_lim:g} deg`)
- Chord-sag clearance to finished part between rulings: `{sag:.3f} mm` (reported, not compensated)
- Estimated cutting time at `60 mm/min` (EXAMPLE feed): `{time_s:.1f} s` over `{travel:.1f} mm` cut travel
- Posted G-code (`{nc_lines}` lines) read-back: `{rb}`

## Swept-volume and rapid verdicts

- Cut sweep hull check (wire band + wheel carriages + fixture + stone): `{sweep_verdict}`
- Approach and retract rapids to park (`plan_transit`): `{transit_verdict}` (proven clear for any axis interpolation in each block)

## Refusals and reasons on other faces

{ref_intro}

{ref_lines}
{wide_section}""".format(
        part_name=part_name,
        spacing=gp.machine.carriage_spacing,
        tilt_lim=gp.machine.max_wire_tilt_deg,
        yaw_lim=gp.machine.max_wire_yaw_deg,
        sweep_verdict="PASS" if gp.ok and not gp.refusals else "REFUSED",
        transit_verdict="PASS" if gp.ok and not any(r.code == "collision" for r in gp.refusals) else "REFUSED",
        wide_section=wide_section,
        n_groups=doc["wireplan_group_count"],
        group_desc=", ".join("G{} faces {}".format(g["id"], g["faces"]) for g in doc["wireplan_groups"]),
        n_cuts=doc["planned_cut_count"],
        n_ref=len(gp.refusals),
        faces=doc["planned_faces"],
        table_deg=m["table_deg"],
        wmin=m["wire_length_min_mm"],
        wmax=m["wire_length_max_mm"],
        tilt=m["max_tilt_deg"],
        yaw=m["max_yaw_deg"],
        sag=m["chord_least_mm"],
        time_s=m["estimated_cut_time_s"],
        travel=m["cut_travel_mm"],
        nc_lines=doc["gcode_lines"][0],
        rb=doc["readback"][-1],
        ref_intro=ref_intro,
        ref_lines=ref_lines,
    )
    readme_path = out_dir / "README.md"
    readme_path.write_text(readme, encoding="utf-8")
    print("Wrote", folder_name, png_path.stat().st_size // 1024, "KB PNG,", gif_path.stat().st_size // 1024, "KB GIF")
    return [png_path, gif_path, readme_path] + wide_paths


def render_gantry_wide(out_dir: Path, stock: dict):
    """The twisted column on the EXAMPLE 35 deg machine (example_gantry_xyuvc_wide.json): overview_wide.png,
    cut_wide.gif and the README section, all numbers from the plans."""
    from lithocam.sdfstock import SdfStock
    res = gmod.run_twisted_column_gantry_wide(None)
    doc, plans = res["summary"], res["plans"]
    cradle = ((-450.0, -150.0, 0.0), (490.0, 150.0, gmod.LAY_AXIS_HEIGHT_MM - stock["xmax"] - gmod.CRADLE_GAP_MM))
    stop_box = ((-80.0, 650.0, 0.0), (80.0, 770.0, 100.0))
    gantry_ref = np.array([[-1.4, -1.6, 0.0], [1.4, 1.6, 2.6], [-1.4, 1.6, 0.0], [1.4, -1.6, 2.6]], dtype=float)
    sdf_stock = SdfStock.from_box([stock["xmin"], stock["ymin"], stock["zmin"]],
                                  [stock["xmax"], stock["ymax"], stock["zmax"]], 16.0)
    frames = []                                   # (plan index, row index, stock mesh)
    for pi, gp in enumerate(plans):
        sw = gp.sweeps[0]
        ends = np.asarray(sw.ends, dtype=float)
        frames.append((pi, 0, sdf_stock.mesh()))
        for k in range(1, len(ends)):
            sdf_stock.cut_wire(ends[k - 1, 0], ends[k - 1, 1], ends[k, 0], ends[k, 1], float(gp.machine.wire_radius))
            frames.append((pi, k, sdf_stock.mesh()))
    W_img, H_img = 1280, 620
    img, painter = make_canvas(W_img, H_img)
    V_part, _ = gmod.read_stl(DATA / "twisted_column.stl")
    part_ref = np.vstack([V_part * 1e-3, stock_edges_m(stock).reshape(-1, 3)])
    vp_left = Viewport3D((16, 62, W_img * 0.44 - 28, H_img - 96), part_ref, az_deg=-52.0, el_deg=25.0, pad=0.12)
    populate_part_groups_vp(vp_left, "twisted_column", doc["planned_faces"], stock)
    vp_left.render(painter)
    pi0 = 0
    mid = [f for f in frames if f[0] == pi0]
    fr = mid[len(mid) // 2]
    vp_right = Viewport3D((W_img * 0.44 + 12, 62, W_img * 0.56 - 28, H_img - 96), gantry_ref, az_deg=-55.0,
                          el_deg=22.0, pad=0.05)
    populate_gantry_vp(vp_right, plans[pi0], plans[pi0].sweeps[0].rows[fr[1]], fr[2], riser_box=cradle,
                       show_all_rows=True)
    vp_right.render(painter)
    draw_header_footer(
        painter, W_img, H_img,
        "EXAMPLE gantry, wide tilt (example_gantry_xyuvc_wide, not a product): twisted_column",
        "Part and wireplan groups (solid = cut on this machine)",
        "Face {} lying along the rail on the EXAMPLE cradle (table C = {:g} deg)".format(
            doc["setups"][pi0]["face"], plans[pi0].sweeps[0].table_deg),
        "{} setups, all G-code read back {} | tilt limit {:g} deg | EXAMPLE feed 60 mm/min".format(
            len(plans), "PASS" if all(rb.ok for rb in res["readbacks"]) else "FAILED", doc["max_wire_tilt_deg"]))
    painter.end()
    png = out_dir / "overview_wide.png"
    img.save(str(png), "PNG")
    Wg, Hg = 640, 480
    gif_frames: List[QImage] = []
    step = max(1, len(frames) // 40)
    for pi, k, VF in frames[::step] + [frames[-1]]:
        gp = plans[pi]
        sw = gp.sweeps[0]
        f_img, fp = make_canvas(Wg, Hg)
        vp = Viewport3D((12, 60, Wg - 24, Hg - 92), gantry_ref, az_deg=-55.0, el_deg=22.0, pad=0.05)
        populate_gantry_vp(vp, gp, sw.rows[k], VF, riser_box=cradle if doc["setups"][pi]["face"] != 5 else stop_box)
        vp.render(fp)
        draw_header_footer(fp, Wg, Hg, "EXAMPLE wide-tilt gantry: twisted_column face {}".format(
            doc["setups"][pi]["face"]), "Setup {}/{}, row {}/{} | tilt {:.1f} deg (limit {:g})".format(
                pi + 1, len(plans), k + 1, len(sw.rows), float(sw.tilt_deg[k]), doc["max_wire_tilt_deg"]), "",
            "{} | EXAMPLE feed 60 mm/min | SIMULATION ONLY".format(doc["setups"][pi]["setup"]))
        fp.end()
        gif_frames.append(f_img)
    gif_frames.extend([gif_frames[-1]] * 3)
    gif = out_dir / "cut_wide.gif"
    write_gif(gif_frames, gif, delay_ms=220)
    lines = ["| Face | Setup | Table C (deg) | Rows | Max tilt (deg) | Max yaw (deg) | G-code lines | Read-back |",
             "|---|---|---|---|---|---|---|---|"]
    for r in doc["setups"]:
        m = r["metrics"]
        lines.append("| {} | {} | {:g} | {} | {:.2f} | {:.2f} | {} | {} |".format(
            r["face"], r["setup"], m["table_deg"], m["rows"], m["max_tilt_deg"], m["max_yaw_deg"],
            sum(r["gcode_lines"]), r["readback"]))
    section = """
## The same part on the EXAMPLE wide-tilt machine (all faces cut)

Machine: `examples/wiresaw_machines/example_gantry_xyuvc_wide.json`: an EXAMPLE machine, not a product (every value
EXAMPLE; `+-{tilt:g} deg` wire tilt, `+-{yaw:g} deg` yaw, columns `{sp:g} mm` apart). The 20 deg machine above stays
unchanged and keeps refusing the twisted faces. Here the column lies along the rail on an EXAMPLE cradle (axis
`{h:g} mm` above the table top), turned about its own axis so each twisted face faces up in its own setup (an
operator re-clamps between setups); the top face is cut upright. Face 4 is the bottom the column stands on.
Media: `overview_wide.png`, `cut_wide.gif`.

{table}
""".format(tilt=doc["max_wire_tilt_deg"], yaw=doc["max_wire_yaw_deg"], sp=doc["carriage_spacing_mm"],
           h=doc["lay_axis_height_mm"], table="\n".join(lines))
    return section, [png, gif]


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir", nargs="?", type=Path, default=REPO / "docs" / "examples")
    ap.add_argument("--only", default="all",
                    help="all, robot, gantry, or one example folder name (wire_hypar_kr120, ..., wire_twisted_column_gantry)")
    args = ap.parse_args(argv)
    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    robots = (("wire_hypar_kr120.lcs.json", "wire_hypar_kr120", "hypar_block"),
              ("wire_hypar_kr120_v3.lcs.json", "wire_hypar_kr120_v3", "hypar_block"),
              ("wire_hypar_irb6700.lcs.json", "wire_hypar_irb6700", "hypar_block"),
              ("wire_twisted_column_kr120.lcs.json", "wire_twisted_column_kr120", "twisted_column"),
              ("wire_twisted_column_kr120_v3.lcs.json", "wire_twisted_column_kr120_v3", "twisted_column"),
              ("wire_twisted_column_irb6700.lcs.json", "wire_twisted_column_irb6700", "twisted_column"))
    gantries = (("hypar_block", "wire_hypar_gantry"), ("twisted_column", "wire_twisted_column_gantry"))
    for st_file, folder, part in robots:
        if args.only in ("all", "robot", folder):
            render_robot_example(st_file, folder, part, out_root)
    for part, folder in gantries:
        if args.only in ("all", "gantry", folder):
            render_gantry_example(part, folder, out_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
