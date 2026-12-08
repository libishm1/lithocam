# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Operation cards: the palette as cards. See what an operation does before you add it (docs/STUDIO_CHOOSE.md).

Each card shows a small schematic drawn by code from a tiny synthetic example (toolpath lines over a simple shape;
a dot runs along the path while the mouse is over the card), one line on what the operation needs and one line on
what it leaves. A card is greyed, with the reason, when the part, the station or the cell does not allow the
operation now. Every reason repeats a condition the studio already enforces when the step is added or generated
(the place is named beside each rule in `op_state`).

A card is dragged onto a program like an item of the Operations palette (the same drag data); a double click adds
the step after the selected one. A greyed card can still be dragged: the palette does not refuse a step either, and
the reason tells what to fix first.

The panel is added to the main window by `attach(window)` (the contract of studio/panels.py). From the contract it
uses `station`, `part`, `add_tab(widget, title, where="objects")`, `selection_changed` and `station_changed`.
Outside the contract it uses `tool_lib` (the tool library), `_add_step(step_id)` (the palette's double click) and
`objects_tabs` (the tab's tooltip).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QEvent, QMimeData, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QDrag, QFontMetrics, QIcon, QImage, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (QApplication, QCheckBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QToolButton,
                               QScrollArea, QVBoxLayout, QWidget)

from . import cam, catalog, program
from . import theme
from .cards_common import (BADGE, CHECK, CUT, ERROR, FAINT, INK, MIME, SHEET, STONE, FlowLayout, Watcher, badge,
                           bold_font,
                           fixed, hint_label, MARK, num_text, paint_badge, paint_frame, paint_state, role_colour, small_font,
                           wrap)
from .tool_grid_ui import BALL_ONLY, DISC_STEPS, FLAT_OR_BULL, Context, tool_issues, usable

TAB_TITLE = "Operation cards"
CARD_W, CARD_H = 212, 250
TILE_PAD, TILE_GAP = 7.0, 8.0     # the tile form: margin, and the gap between the badge column and the text
TILE_VPAD = 5.0                  # the tile form: the margin above and below the words (Segoe UI 9: 2 lines + 3 in 90 px)
PICTURE_H = 100
# steps outside cam.GENERATORS that produce motion (studio.app.Studio.GENERATING; a test keeps them equal)
GENERATING = {"wire_ruled", "disc_cut", "disc_comb", "disc_ruled", "polish"}
RULED_STEPS = ("wire_ruled", "disc_ruled")
PRINT_NEEDS_PART = ("print_planar", "print_spiral", "print_nonplanar")
PRINT_NEEDS_NOZZLE = ("print_gcode", "print_planar", "print_spiral", "print_nonplanar")
# What the step's own check refuses when the step is added as it comes (its catalogue defaults): the field that must
# be given on the step. Each entry is the error the step gives on the built-in dome (UI journeys D5, 2026-12-05:
# these cards said Ready and Generate ended in "nothing to simulate"). (key, words)
NEEDS_ON_STEP = {
    "set_tool": ("tool", "the tool"), "tool_change": ("tool", "the tool"),
    "chamfer": ("width", "the chamfer width"), "engrave": ("paths", "the paths to engrave"),
    "adaptive_raster": ("scallop", "the scallop height"), "core_drill": ("peck", "the peck depth"),
    "rest": ("previous_tool_radius", "the previous tool"), "cal_frame": ("nominal", "the points to probe"),
    "draw_svg": ("file", "the SVG or DXF file"), "draw_image": ("image", "the image file"),
    "draw_text": ("text", "the text"),
}
# steps whose catalogue tool family is "any": the step carries no tool until one is chosen, and its pen or tool is
# required (program: "needs a part, a stock and a tool")
NEEDS_A_TOOL = ("draw_svg", "draw_image", "draw_text", "dots_conformal")


# ---------------------------------------------------------------- schematics: tiny synthetic examples
@dataclass
class Schematic:
    """A drawing in a 100 x 60 box (x to the right, y up). stone: closed polygons, filled. faint: thin grey lines
    (stock, holes). marks: thin lines in the path colour (wire positions, tool axes). path: the toolpath polylines;
    the dot runs along them in order."""
    caption: str = ""
    stone: List[np.ndarray] = field(default_factory=list)
    faint: List[np.ndarray] = field(default_factory=list)
    marks: List[np.ndarray] = field(default_factory=list)
    path: List[np.ndarray] = field(default_factory=list)

    def length(self) -> float:
        return float(sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in self.path if len(p) > 1))

    def point_at(self, t: float) -> Optional[Tuple[float, float]]:
        """The point at the fraction t of the whole path length."""
        total = self.length()
        if total <= 0:
            return None
        want = (t % 1.0) * total
        for p in self.path:
            if len(p) < 2:
                continue
            d = np.linalg.norm(np.diff(p, axis=0), axis=1)
            if want <= d.sum():
                k = int(np.searchsorted(np.cumsum(d), want))
                k = min(k, len(d) - 1)
                before = float(d[:k].sum())
                f = 0.0 if d[k] <= 0 else (want - before) / d[k]
                q = p[k] + (p[k + 1] - p[k]) * f
                return float(q[0]), float(q[1])
            want -= d.sum()
        q = self.path[-1][-1]
        return float(q[0]), float(q[1])


def _A(pts) -> np.ndarray:
    return np.asarray(pts, dtype=float).reshape(-1, 2)


def _profile(x: np.ndarray, notch: bool = False) -> np.ndarray:
    """A relief seen from the side: a base with a rounded hill, and a V notch for the rest and corner examples."""
    y = 16 + 22 * np.sin(np.pi * np.clip((x - 10) / 80, 0, 1)) ** 2
    if notch:
        y = y - 12 * np.clip(1 - np.abs(x - 50) / 7, 0, 1)
    return y


def _side_stone(notch: bool = False) -> np.ndarray:
    x = np.linspace(4, 96, 93)
    return np.vstack([[4, 4], np.c_[x, _profile(x, notch)], [96, 4]])


def _rect(x0, y0, x1, y1) -> np.ndarray:
    return _A([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])


def _zigzag(x0, y0, x1, y1, ys) -> np.ndarray:
    pts = []
    for k, y in enumerate(ys):
        a, b = (x0, x1) if k % 2 == 0 else (x1, x0)
        pts += [[a, y], [b, y]]
    return _A(pts)


def sch_follow() -> Schematic:
    x = np.linspace(4, 96, 93)
    return Schematic("side view", [_side_stone()], path=[np.c_[x, _profile(x) + 3]])


def sch_zlevel() -> Schematic:
    s = Schematic("side view", [_side_stone()], faint=[_rect(4, 4, 96, 46)])
    x = np.linspace(4, 96, 185)
    for k, z in enumerate(np.arange(42, 18, -6.0)):
        free = z > _profile(x) + 3
        runs, start = [], None
        for i, ok in enumerate(free):
            if ok and start is None:
                start = i
            if (not ok or i == len(x) - 1) and start is not None:
                runs.append((x[start], x[i if ok else i - 1]))
                start = None
        for a, b in (runs if k % 2 == 0 else runs[::-1]):
            if b - a > 1:
                s.path.append(_A([[a, z], [b, z]] if k % 2 == 0 else [[b, z], [a, z]]))
    return s


def sch_contours() -> Schematic:
    s = Schematic("top view", [_rect(6, 6, 94, 54)])
    a = np.linspace(0, 2 * np.pi, 49)
    for r in (1.0, 0.76, 0.52, 0.28):
        s.path.append(np.c_[50 + 38 * r * np.cos(a), 30 + 20 * r * np.sin(a)])
    return s


def sch_zigzag(rows: int = 7, uneven: bool = False) -> Schematic:
    ys = np.linspace(11, 49, rows)
    if uneven:                                   # the spacing follows the curvature: closer in the middle
        t = np.linspace(-1, 1, rows + 2)
        ys = 30 + 19 * np.sign(t) * np.abs(t) ** 1.7
    return Schematic("top view", [_rect(6, 6, 94, 54)], path=[_zigzag(10, 0, 90, 0, ys)])


def sch_outline() -> Schematic:
    part = _A([[20, 14], [80, 14], [80, 34], [56, 34], [56, 46], [20, 46], [20, 14]])
    path = _A([[16, 10], [84, 10], [84, 38], [60, 38], [60, 50], [16, 50], [16, 10]])
    return Schematic("top view", [part], path=[path])


def sch_spiral() -> Schematic:
    pts, x0, y0, x1, y1 = [], 14.0, 12.0, 86.0, 48.0
    while x1 - x0 > 6 and y1 - y0 > 6:
        pts += [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0 + 6]]
        x0, y0, x1, y1 = x0 + 6, y0 + 6, x1 - 6, y1 - 6
    return Schematic("top view", [_rect(6, 6, 94, 54)], faint=[_rect(10, 8, 90, 52)], path=[_A(pts[::-1])])


def sch_holes(pecks: int = 3, helix: bool = False) -> Schematic:
    s = Schematic("side view", [_rect(6, 6, 94, 40)])
    for x in (26, 50, 74):
        s.faint.append(_A([[x - 4, 40], [x - 4, 14], [x + 4, 14], [x + 4, 40]]))
        if helix:
            z = np.linspace(40, 14, 40)
            s.path.append(np.c_[x + 3 * np.sin(np.linspace(0, 10 * np.pi, 40)), z])
            continue
        pts = [[x, 52]]
        for k in range(1, pecks + 1):
            pts += [[x, 40 - 26 * k / pecks], [x, 44]]
        s.path.append(_A(pts + [[x, 52]]))
    return s


def sch_strokes() -> Schematic:
    return Schematic("top view", [_rect(6, 6, 94, 54)],
                     path=[_A([[16, 46], [16, 14], [32, 14]]), _A([[42, 14], [50, 46], [58, 14]]),
                           _A([[45, 26], [55, 26]]), _A([[68, 46], [68, 14]]), _A([[68, 46], [84, 46]]),
                           _A([[68, 30], [80, 30]])])


def sch_ruled(count: int = 9) -> Schematic:
    """A twisted face: straight lines between two edge curves; the wire or the blade lies on each in turn."""
    t = np.linspace(0, 1, 33)
    low = np.c_[10 + 62 * t, 8 + 10 * np.sin(np.pi * t)]
    top = np.c_[28 + 62 * t, 50 - 10 * np.sin(np.pi * t)]
    s = Schematic("ruled face", [np.vstack([low, top[::-1]])])
    for k in np.linspace(0, 32, count).astype(int):
        s.marks.append(_A([low[k], top[k]]))
    s.path.append((low + top) / 2)
    return s


def sch_kerfs(cross: bool = False) -> Schematic:
    s = Schematic("top view", [_rect(6, 6, 94, 54)])
    for k, x in enumerate(np.arange(16, 90, 10.0)):
        s.path.append(_A([[x, 8], [x, 52]] if k % 2 == 0 else [[x, 52], [x, 8]]))
    return s


def sch_saw_outline() -> Schematic:
    part = _A([[24, 14], [76, 14], [84, 44], [30, 48], [24, 14]])
    s = Schematic("top view", [_rect(6, 6, 94, 54)], faint=[part])
    for a, b in zip(part[:-1], part[1:]):
        d = (b - a) / np.linalg.norm(b - a)
        s.path.append(_A([a - 5 * d, b + 5 * d]))           # each cut runs past the corner: the blade is round
    return s


def sch_five_axis() -> Schematic:
    x = np.linspace(4, 96, 93)
    y = _profile(x)
    s = Schematic("side view", [_side_stone()], path=[np.c_[x, y + 3]])
    for k in range(6, 93, 10):
        n = np.array([-(y[min(k + 1, 92)] - y[k - 1]) / 2.0, 1.0])
        n /= np.linalg.norm(n)
        a = np.array([x[k], y[k] + 3])
        s.marks.append(_A([a, a + 13 * n]))                   # the tool axis follows the surface
    return s


def sch_rest() -> Schematic:
    x = np.linspace(42, 58, 33)
    return Schematic("side view", [_side_stone(True)], path=[np.c_[x, _profile(x, True) + 2]])


def sch_layers() -> Schematic:
    s = Schematic("side view")
    for k, z in enumerate(np.arange(8, 50, 5.0)):
        half = 22 + 8 * math.sin(k * 0.8)
        s.path.append(_A([[50 - half, z], [50 + half, z]] if k % 2 == 0 else [[50 + half, z], [50 - half, z]]))
    s.faint.append(_A([[10, 5], [90, 5]]))
    return s


def sch_move(joint: bool) -> Schematic:
    a, b = np.array([16.0, 16.0]), np.array([84.0, 40.0])
    if joint:
        t = np.linspace(0, 1, 25)[:, None]
        path = a + (b - a) * t + np.c_[np.zeros(25), 14 * np.sin(np.pi * t[:, 0])]
    else:
        path = _A([a, b])
    cross = [_A([[p[0] - 3, p[1]], [p[0] + 3, p[1]]]) for p in (a, b)] + \
            [_A([[p[0], p[1] - 3], [p[0], p[1] + 3]]) for p in (a, b)]
    return Schematic("joint move" if joint else "straight line", faint=cross, path=[path])


def sch_dots() -> Schematic:
    s = Schematic("top view", [_rect(6, 6, 94, 54)])
    for i, x in enumerate(np.arange(16, 90, 12.0)):
        for y in np.arange(14, 50, 12.0) + (6 if i % 2 else 0):
            if y < 50:
                s.marks.append(_A([[x - 1.5, y], [x + 1.5, y]]))
    s.path.append(_A([[16, 14], [88, 44]]))
    return s


SCHEMATICS = {
    "movej": lambda: sch_move(True), "movel": lambda: sch_move(False),
    "wire_ruled": sch_ruled, "wire_planar": lambda: sch_ruled(5), "guillotine_plan": lambda: sch_ruled(5),
    "disc_cut": sch_saw_outline, "disc_comb": sch_kerfs, "disc_ruled": lambda: sch_ruled(13),
    "slab_plan": sch_kerfs, "calibrate": sch_zigzag, "edge_profile": sch_outline,
    "face": lambda: sch_zigzag(5), "profile": sch_outline, "pocket": sch_spiral, "adaptive": sch_spiral,
    "slot": sch_kerfs, "chamfer": sch_outline, "engrave": sch_strokes, "flat_land": lambda: sch_zigzag(6),
    "rough_plane": sch_zlevel, "raster": sch_follow, "waterline": sch_contours, "steep_shallow": sch_contours,
    "rest": sch_rest, "pencil": sch_rest, "adaptive_raster": lambda: sch_zigzag(7, True), "spiral": sch_contours,
    "indexed": sch_five_axis, "flank": lambda: sch_ruled(13), "surfacing5": sch_five_axis, "rotary4": sch_five_axis,
    "statue_rough": sch_zlevel, "statue_rest_rough": sch_rest, "statue_finish5": sch_five_axis, "statue_rest": sch_rest, "statue_trace": sch_strokes,
    "drill": sch_holes, "core_drill": sch_holes, "tap": lambda: sch_holes(1), "bore": lambda: sch_holes(1, True),
    "thread_mill": lambda: sch_holes(1, True),
    "polish": lambda: sch_zigzag(9), "slice_passes": sch_five_axis, "sand": lambda: sch_zigzag(9),
    "print_gcode": sch_layers, "print_planar": sch_layers, "print_spiral": sch_layers, "print_nonplanar": sch_layers,
    "draw_svg": sch_strokes, "draw_image": sch_dots, "draw_text": sch_strokes, "dots_conformal": sch_dots,
    "chisel": lambda: sch_zigzag(6), "bush_hammer": sch_dots, "pointing": sch_holes, "print_trim": sch_outline,
}


def schematic(step_id: str) -> Optional[Schematic]:
    """The schematic of a step, or None for a step that draws no motion (the card then shows its glyph)."""
    f = SCHEMATICS.get(step_id)
    return f() if f else None


def paint_schematic(p: QPainter, rect: QRectF, sch: Optional[Schematic], glyph: str = "", colour: str = "",
                    t: Optional[float] = 0.3, dim: bool = False, pal: Optional[QPalette] = None,
                    status: str = "done"):
    """Paint the path sketch into `rect`: the sheet and the stone in the palette's colours, the path in `colour`
    (the category colour of the operation) and the dot at the fraction t of the path. A step with no motion to
    show gets its lettered badge, large. `dim`: an operation that is off (washed out, the path dashed, no dot)."""
    pal = pal or QApplication.palette()
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setPen(Qt.NoPen)
    p.setBrush(role_colour(pal, SHEET))
    p.drawRoundedRect(rect, 3, 3)
    if dim:
        p.setOpacity(0.45)
    if sch is None:
        side = int(min(rect.height() - 20, 56.0))
        p.drawPixmap(QPointF(rect.center().x() - side / 2, rect.center().y() - side / 2),
                     badge(glyph, colour, side, status))
        p.restore()
        return
    sc = min((rect.width() - 8) / 100.0, (rect.height() - 8) / 60.0)
    ox = rect.center().x() - 50 * sc
    oy = rect.center().y() + 30 * sc

    def path_of(pts, close=False):
        q = QPainterPath()
        q.moveTo(ox + pts[0][0] * sc, oy - pts[0][1] * sc)
        for x, y in pts[1:]:
            q.lineTo(ox + x * sc, oy - y * sc)
        if close:
            q.closeSubpath()
        return q
    p.setPen(QPen(role_colour(pal, FAINT), 1.0))
    p.setBrush(role_colour(pal, STONE))
    for poly in sch.stone:
        p.drawPath(path_of(poly, True))
    p.setBrush(Qt.NoBrush)
    pen = QPen(role_colour(pal, FAINT), 0.9)
    pen.setStyle(Qt.DashLine)
    p.setPen(pen)
    for ln in sch.faint:
        p.drawPath(path_of(ln))
    line = QColor(colour)
    pen = QPen(line, 1.0)
    if dim:
        pen.setStyle(Qt.DashLine)
    p.setPen(pen)
    for ln in sch.marks:
        p.drawPath(path_of(ln))
    pen = QPen(line, 1.5 if dim else 2.0)
    pen.setJoinStyle(Qt.RoundJoin)
    if dim:
        pen.setStyle(Qt.DashLine)
    p.setPen(pen)
    for ln in sch.path:
        if len(ln) > 1:
            p.drawPath(path_of(ln))
    at = sch.point_at(t) if t is not None and not dim else None
    if at is not None:                                   # the tool: a dot in the text colour with a light rim
        p.setPen(QPen(role_colour(pal, CUT), 1.5))
        p.setBrush(role_colour(pal, INK))
        p.drawEllipse(QPointF(ox + at[0] * sc, oy - at[1] * sc), 4.0, 4.0)
    p.setOpacity(1.0)
    p.setFont(small_font(p.font()))
    p.setPen(role_colour(pal, FAINT))
    p.drawText(rect.adjusted(4, 2, -4, -2), Qt.AlignRight | Qt.AlignBottom, sch.caption)
    p.restore()


def render_schematic(step_id: str, width: int = 196, height: int = PICTURE_H, t: float = 0.3) -> QImage:
    spec = catalog.BY_ID[step_id]
    img = QImage(width, height, QImage.Format_ARGB32)
    img.fill(role_colour(QApplication.palette(), SHEET))
    p = QPainter(img)
    paint_schematic(p, QRectF(0, 0, width, height), schematic(step_id), spec.glyph,
                    theme.category(spec.category), t, status=spec.status)
    p.end()
    return img


# ---------------------------------------------------------------- what it needs, what it leaves
# (needs, leaves) per step. {name} is the default of the step's parameter of that name (studio.catalog).
TEXT: Dict[str, Tuple[str, str]] = {
    "movej": ("A saved target, or joint angles.", "No cut. The robot moves joint by joint."),
    "movel": ("A saved target, or a tool pose.", "No cut. The tool tip moves on a straight line."),
    "set_tool": ("A tool from the library.", "The tool is mounted. Its tip is the point the robot guides."),
    "tool_change": ("A tool from the library.", "The drives stop and the tool is changed."),
    "speed": ("Nothing.", "The speed of the moves after it."),
    "pause": ("Nothing.", "The program waits."),
    "io": ("A port of the controller.", "An output is set, or the program waits for an input."),
    "comment": ("Nothing.", "A line of text in the posted program."),
    "setup": ("A part. A turntable for the table angle.",
              "A stock box around the part, the table angle and the tool tilt for the steps after it."),
    "wire_ruled": ("Ruled faces of the part. A diamond wire.",
                   "A sawn face and a freed piece. The cut is as wide as the wire."),
    "disc_cut": ("A stock. An outline, or the stock edge. A disc saw.",
                 "A cut as wide as the blade. Inside corners keep an uncut wedge."),
    "disc_comb": ("A stock and a region. A disc saw.", "Saw cuts {pitch} mm apart. The fins between them break out."),
    "disc_ruled": ("Ruled faces of the part. A disc saw.", "At most {tol} mm of stone left on each face."),
    "face": ("A mesh part and a stock. A flat tool.", "A flat top, {depth} mm below the stock top."),
    "chamfer": ("A mesh part with a flat top, or edges as points. A V tool.", "A chamfer of the width you set."),
    "engrave": ("Paths as points. A V tool.", "A V groove of the width or depth you set."),
    "flat_land": ("A mesh part with flat areas. A flat or bull nose end mill.", "Finished flat areas."),
    "rough_plane": ("A mesh part and a stock. An end mill.",
                    "Steps of {stepdown} mm, with stone left on for finishing."),
    "raster": ("A mesh part and a stock. An end mill, a ball for a smooth finish.",
               "Small ridges set by the spacing ({stepover} mm)."),
    "waterline": ("A mesh part and a stock. An end mill.",
                  "Level lines {stepdown} mm apart on steep faces."),
    "steep_shallow": ("A mesh part and a stock. An end mill.",
                      "Small ridges set by the spacing ({stepover} mm), on steep and flat ground alike."),
    "rest": ("A mesh part and a stock. A smaller tool than the step before.",
             "Only what the larger tool left is cut, down to {threshold} mm."),
    "pencil": ("A mesh part and a stock. A ball end mill.", "Clean inside corners, as round as the ball."),
    "adaptive_raster": ("A mesh part and a stock. A ball end mill. A ridge height limit.",
                        "Small ridges at or below the height you set."),
    "surfacing5": ("A mesh part and a stock. A ball end mill.",
                   "Small ridges set by the spacing ({stepover} mm). The ball never cuts on its tip."),
    "statue_rough": ("A mesh part, a stock and a list of setups. An end mill.",
                     "{allowance} mm of stone left on. Undercuts of the setup stay."),
    "statue_finish5": ("A mesh part and a stock. A ball end mill.",
                       "Small ridges set by the spacing ({stepover} mm) or by a ridge height."),
    "statue_rest": ("A mesh part and a stock. A tapered ball tool.",
                    "The hollows the larger ball could not reach are cut."),
    "statue_trace": ("A mesh part and a stock. A V tool.", "V grooves along the valley lines."),
    "drill": ("Hole points, or holes found in the part. A drill.", "Holes as wide as the drill, {depth} mm deep."),
    "core_drill": ("Hole points, or holes found in the part. A core bit. A peck depth.",
                   "Holes as wide as the bit and a loose core in each."),
    "tap": ("Drilled holes. A tap. A pitch and a spindle speed.", "A thread of the pitch you set."),
    "bore": ("Hole points, or holes found in the part. An end mill smaller than the hole.",
             "Holes of the diameter you set."),
    "polish": ("A mesh part and a stock. A pad. A pressure and a feed.", "The finish of the last grit."),
    "slice_passes": ("A mesh part and a stock. A pad or a wheel.", "Passes {stepover} mm apart on walls and overhangs."),
    "print_gcode": ("A G-code file from a slicer.", "Printed beads, as the file says."),
    "print_planar": ("A mesh part. A print speed.", "Printed beads in flat layers."),
    "print_spiral": ("A mesh part. A print speed.", "One printed bead that climbs without a seam."),
    "print_nonplanar": ("A mesh part. A print speed.", "Printed beads in curved layers."),
    "draw_svg": ("A drawing file. A surface to draw on.", "Pen lines. No stone is cut."),
    "draw_image": ("An image. A surface to draw on.", "Pen dots or hatch lines. No stone is cut."),
    "draw_text": ("A text. A surface to draw on.", "Pen lines. No stone is cut."),
    "dots_conformal": ("A surface to draw on.", "Dots evenly spaced on the surface."),
    "chisel": ("A surface. A chisel.", "A chiselled texture."),
    "pointing": ("A mesh part and a stock. A tool that plunges.", "Holes down to {allowance} mm above the part."),
}


def _fmt(text: str, spec) -> str:
    vals = {k: (num_text(v, 3) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v))
            for k, v in catalog.default_params(spec).items()}
    try:
        return text.format(**vals)
    except (KeyError, IndexError, ValueError):
        return text


def op_needs(spec) -> str:
    """One line on what the operation needs."""
    if spec.id in TEXT:
        return _fmt(TEXT[spec.id][0], spec)
    if spec.tool_family and spec.tool_family != "any":
        return "A tool for {}.".format(spec.tool_family.replace("_", " "))
    return "A tool from the library." if spec.tool_family == "any" else "No tool."


def op_leaves(spec) -> str:
    """One line on what the operation leaves."""
    if spec.id in TEXT:
        return _fmt(TEXT[spec.id][1], spec)
    keys = [k for k, *_ in spec.params]
    if "allowance" in keys:
        return "The stone you choose to leave on."
    if spec.doc:
        return spec.doc.split(". ")[0].rstrip(".") + "."
    return "See the step's properties."


# ---------------------------------------------------------------- can this operation run now: the reasons
@dataclass
class OpState:
    blockers: List[str] = field(default_factory=list)     # the card is greyed
    notes: List[str] = field(default_factory=list)        # the card stays; something to know

    @property
    def ok(self) -> bool:
        return not self.blockers


def is_ready(spec) -> bool:
    """The operation produces motion or a real record, not only a comment (studio.app.Studio._ready)."""
    if spec.status == "done":
        return True
    return spec.status == "partial" and (spec.id in cam.GENERATORS or spec.id in GENERATING)


def no_external_axis(station) -> bool:
    """The robot cannot drive the table as an external axis E1 (the condition of studio.program.check_table)."""
    dialect = program.ROBOTS.get(station.robot, ("", "", ""))[2]
    return station.robot == "ur10e" or dialect not in program.E1_DIALECTS


def uses_table(spec) -> bool:
    """The step turns or follows the turntable: the setup, the wire step and every step with a table choice."""
    return spec.id in ("setup", "wire_ruled") or spec.id.startswith("statue_") or any(
        k == "table" for k, *_ in spec.params)


def _tool_words(spec) -> str:
    if spec.id in BALL_ONLY:
        return "ball tool"
    if spec.id in FLAT_OR_BULL:
        return "flat or bull nose tool"
    if spec.id == "chamfer":
        return "V tool with a tip angle"
    if spec.id in DISC_STEPS:
        return "disc saw with a diameter and a cut width"
    return "tool for {}".format(spec.tool_family.replace("_", " "))


def fitting_tools(spec, station, tools: List) -> List:
    """The library tools the step could run with: none of the blocking reasons of the tool grid applies."""
    step = program.Step(spec.id, catalog.default_params(spec))
    ctx = Context(station, {t.id: t for t in tools}, step, None, {})
    return [t for t in tools if usable(tool_issues(t, ctx, blocks_only=True))]


def op_state(spec, station, tools: List, part_loaded: bool) -> OpState:
    """Why the operation cannot run now (blockers) and what to know (notes). Each rule names the check it repeats."""
    s = OpState()
    # studio.program._expand, last branch: "no generator yet", posted as a comment
    if not is_ready(spec):
        s.blockers.append("Not built yet. It is kept in the program as a note.")
        return s
    # studio.program.check_table: the table driven as E1 on a robot without an external axis is an error
    tt = station.turntable or {}
    if uses_table(spec) and str(tt.get("driven", "operator")) == "e1" and no_external_axis(station):
        s.blockers.append("The table is set to turn with the robot, and this robot has no such axis.")
    # studio.program._wire_step, _disc_ruled_step: the ruled-face file of the part
    if spec.id in RULED_STEPS and not station.ruled_path:
        s.blockers.append("The part changed. Its ruled faces must be made again."
                          if getattr(station, "ruled_cleared", None) else "This part has no ruled faces.")
    generator = spec.id in cam.GENERATORS or spec.id == "polish"
    # studio.program._expand: "needs a part, a stock and a tool"; print_ops: "needs a part"
    if (generator or spec.id in PRINT_NEEDS_PART) and not part_loaded:
        s.blockers.append("No part is loaded.")
    # the same line, and studio.program._disc_step: "the disc saw needs a stock"
    if (generator or spec.id in ("disc_cut", "disc_comb")) and station.stock is None:
        s.blockers.append("No stock is set. Load a part or add a setup step.")
    # the tool: studio.app.Studio._new_step picks a fitting tool; the disc steps refuse without a disc tool
    if generator or spec.id in DISC_STEPS:
        if spec.tool_family in ("", "any"):
            if not tools:
                s.blockers.append("The tool library is empty.")
        elif not fitting_tools(spec, station, tools):
            s.blockers.append("The tool library has no {}.".format(_tool_words(spec)))
    # notes: what must be given before the step makes motion (never "Ready" while a required input is missing)
    if spec.id in NEEDS_A_TOOL:
        if not tools:
            s.blockers.append("The tool library is empty.")
        else:
            s.notes.append("Choose its tool on the step.")
    if spec.id in NEEDS_ON_STEP:
        s.notes.append("Give {} on the step.".format(NEEDS_ON_STEP[spec.id][1]))
    if spec.id in PRINT_NEEDS_NOZZLE:
        from .print_ops import EXTRUDER_NOZZLE_MM
        sp = getattr(station, "spindle", None)          # the key print_ops reads the preset nozzle with
        try:
            key = sp if isinstance(sp, str) else getattr(station.spindle_model(), "id", "")
        except Exception:   # noqa: BLE001
            key = ""
        if key not in EXTRUDER_NOZZLE_MM:
            s.notes.append("No extruder: choose one, or give the nozzle.")
    if spec.id == "print_trim":
        s.notes.append("Add a print step before it.")
    if any(k == "table" for k, *_ in spec.params) and no_external_axis(station):
        s.notes.append("The table cannot turn with this robot. Use the table index.")
    if spec.id == "polish":
        try:
            from .. import polish
            if not polish.sourced_bands(station.material):
                s.notes.append("No grit sequence is known for {}. Give the grits on the step.".format(
                    station.material))
        except Exception:   # noqa: BLE001
            pass
    return s


# ---------------------------------------------------------------- the card
class OpCard(QFrame):
    activated = Signal(str)          # double click: add the step
    hovered = Signal(object)         # this card, or None when the mouse leaves

    def __init__(self, spec, state: OpState, parent=None):
        super().__init__(parent)
        fixed(self, CARD_W, CARD_H)
        self.spec = spec
        self.sch = schematic(spec.id)
        self.needs, self.leaves = op_needs(spec), op_leaves(spec)
        self.state = OpState()
        self.t = 0.3                 # where the dot is on the path
        self.compact = False
        self._press = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.set_state(state)

    @property
    def step_id(self) -> str:
        return self.spec.id

    def reason(self) -> str:
        """The reason shown on the card: the first blocker, else the first note, else nothing."""
        return (self.state.blockers or self.state.notes or [""])[0]

    def status(self) -> Tuple[str, str]:
        """(mark, words) of the card's state line: Off with the reason, Check with the note, or Ready. The words
        are on the card, not only in the tooltip."""
        if self.state.blockers:
            why = self.state.blockers[0]
            return "blocked", "Off: " + why[0].lower() + why[1:]
        if self.state.notes:
            return "check", "Check. " + self.state.notes[0]
        return "ready", "Ready"

    def set_state(self, state: OpState):
        self.state = state
        tip = ["<b>{}</b> ({})".format(self.spec.label, self.spec.category), "Needs: " + self.needs,
               "Leaves: " + self.leaves]
        if self.spec.doc:
            tip.append(self.spec.doc)
        tip += ["Off: " + b for b in state.blockers]
        tip += ["<span style='color:{}'>Check. {}</span>".format(theme.c("state_check"), n) for n in state.notes]
        tip.append("Drag it onto the program, or double click to add it after the selected step.")
        self.setToolTip("<br>".join(tip))
        self.setAccessibleName("{}. Needs: {} Leaves: {} {}".format(self.spec.label, self.needs, self.leaves,
                                                                    self.status()[1]))
        if self.compact:                     # the words changed: the tile's height too
            self.set_compact(True, self.width())
        self.update()

    def _tile_text(self, width: float):
        """The tile's text wrapped to the text column `width`: (title in at most three lines, the state, its words,
        the body in as many lines as it needs, title lines, body lines). The body is the whole Needs line, or the
        reason in words: a beginner reads it on the card, not only in the tooltip."""
        fm, fm2 = QFontMetrics(bold_font(self.font())), QFontMetrics(small_font(self.font()))
        title = wrap(fm, self.spec.label, width, 3)
        kind, words = self.status()
        if kind == "ready":
            body = wrap(fm2, "Needs: " + self.needs, width, 99)
        else:
            body = wrap(fm2, words, width - MARK - 6, 99)
        return title, kind, words, body, title.count("\n") + 1, body.count("\n") + 1

    def set_compact(self, on: bool, width: int = 0):
        """The tile form for a narrow dock: the badge in its own column; the name (three lines at most) and the
        whole Needs line, or why it is off, in the column to its right. The card grows to hold them. The path
        sketch is then in the panel's detail area."""
        if on:
            fm, fm2 = QFontMetrics(bold_font(self.font())), QFontMetrics(small_font(self.font()))
            wd = max(int(width), 150)
            *_, nt, nb = self._tile_text(wd - (TILE_PAD + BADGE + TILE_GAP) - TILE_PAD)
            text_h = TILE_VPAD - 1 + nt * fm.height() + 2 + nb * fm2.height() + TILE_VPAD
            natural = int(max(2 * TILE_PAD + BADGE, text_h))
            size = (wd, max(natural, self.row_height))      # one height a grid row (left_ui evens the rows)
        else:
            natural = CARD_H
            size = (CARD_W, CARD_H)
        grew = natural != self._natural
        self._natural = natural
        if on != self.compact or (self.width(), self.height()) != size:
            self.compact = on
            fixed(self, *size)
            self.update()
        if grew and self.row_changed is not None:
            self.row_changed()

    row_height = 0          # the height of the grid row the card is in: the tile is at least this tall
    row_changed = None      # called when the tile's own height changes (the grid evens its row again)
    _natural = 0

    def natural_height(self) -> int:
        """The height the tile needs for its words (without the row's evening)."""
        return self._natural or self.height()

    def text_rects(self) -> Tuple[QRectF, List[QRectF]]:
        """(badge rectangle, the rectangles text is drawn in) of the form shown. In the tile form the badge has
        its own column and every line of text is in the column to its right; in the card form the badge sits on
        the picture and the text is below it."""
        f, f2 = bold_font(self.font()), small_font(self.font())
        fm, fm2 = QFontMetrics(f), QFontMetrics(f2)
        if self.compact:
            badge = QRectF(TILE_PAD, TILE_PAD, BADGE, BADGE)
            x = TILE_PAD + BADGE + TILE_GAP
            w = max(self.width() - x - TILE_PAD, 20.0)
            *_, nt, nb = self._tile_text(w)
            title = QRectF(x, TILE_VPAD - 1, w, nt * fm.height())
            body = QRectF(x, title.bottom() + 2, w, nb * fm2.height())
            return badge, [title, body]
        x, w = 9.0, CARD_W - 18.0
        y = 8 + PICTURE_H + 5
        rects = [QRectF(x, y, w, fm.height())]
        y += fm.height() + 3
        for _ in range(2):
            rects.append(QRectF(x, y, w, 2 * fm2.height()))
            y += 2 * fm2.height() + 2
        rects.append(QRectF(x, CARD_H - 2 * fm2.height() - 8, w, 2 * fm2.height()))
        return QRectF(10, 10, BADGE, BADGE), rects

    def _paint_tile(self, p: QPainter):
        pal = self.palette()
        ok = self.state.ok
        colour = theme.category(self.spec.category)
        paint_frame(p, QRectF(self.rect()), pal, not ok, False, self.hasFocus())
        badge, (title, body) = self.text_rects()
        paint_badge(p, badge.x(), badge.y(), self.spec.glyph, colour, off=not ok, status=self.spec.status)
        text = pal.color(QPalette.Text) if ok else pal.color(QPalette.Disabled, QPalette.Text)
        f, f2 = bold_font(self.font()), small_font(self.font())
        title_text, kind, words, body_text, _nt, nb = self._tile_text(title.width())
        p.setFont(f)
        p.setPen(text)
        p.drawText(title, Qt.AlignLeft | Qt.AlignTop, title_text)
        if kind == "ready":
            p.setFont(f2)
            p.drawText(body, Qt.AlignLeft | Qt.AlignTop, body_text)
        else:
            paint_state(p, body, kind, words, f2, pal, nb)

    def mime_data(self) -> QMimeData:
        """The drag data: the same as an item of the Operations palette (studio.app.PaletteList.mimeData)."""
        md = QMimeData()
        md.setData(MIME, self.spec.id.encode())
        return md

    def advance(self, dt: float = 0.02):
        self.t = (self.t + dt) % 1.0
        self.update()

    def enterEvent(self, e):
        self.hovered.emit(self)
        super().enterEvent(e)

    def leaveEvent(self, e):
        self.hovered.emit(None)
        super().leaveEvent(e)

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self.hovered.emit(self)          # the tool runs along the path for a keyboard user too
        self.update()

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.hovered.emit(None)
        self.update()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.activated.emit(self.spec.id)
        else:
            super().keyPressEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._press = e.position().toPoint()
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._press is not None and (e.buttons() & Qt.LeftButton) and \
                (e.position().toPoint() - self._press).manhattanLength() >= QApplication.startDragDistance():
            self._press = None
            drag = QDrag(self)
            drag.setMimeData(self.mime_data())
            drag.setPixmap(self.grab().scaledToWidth(120, Qt.SmoothTransformation))
            drag.exec(Qt.CopyAction)
        super().mouseMoveEvent(e)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._press = None
            self.activated.emit(self.spec.id)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        if self.compact:
            self._paint_tile(p)
            p.end()
            return
        pal = self.palette()
        ok = self.state.ok
        colour = theme.category(self.spec.category)
        paint_frame(p, QRectF(self.rect()), pal, not ok, False, self.hasFocus())
        pic = QRectF(8, 8, CARD_W - 16, PICTURE_H)
        paint_schematic(p, pic, self.sch, self.spec.glyph, colour, self.t, dim=not ok, pal=pal,
                        status=self.spec.status)
        if self.sch is not None:                             # the operation's badge, top left, as on the palette
            paint_badge(p, 10, 10, self.spec.glyph, colour, off=not ok, status=self.spec.status)
        text = pal.color(QPalette.Text) if ok else pal.color(QPalette.Disabled, QPalette.Text)
        x, w = 9.0, CARD_W - 18.0
        y = pic.bottom() + 5
        f = bold_font(self.font())
        fm = QFontMetrics(f)
        p.setFont(f)
        p.setPen(text)
        p.drawText(QRectF(x, y, w, fm.height()), Qt.AlignLeft | Qt.AlignVCenter,
                   fm.elidedText(self.spec.label, Qt.ElideRight, int(w)))
        y += fm.height() + 3
        f2 = small_font(self.font())
        fm2 = QFontMetrics(f2)
        p.setFont(f2)
        for head, body in (("Needs: ", self.needs), ("Leaves: ", self.leaves)):
            r = QRectF(x, y, w, 2 * fm2.height())
            p.drawText(r, Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap, wrap(fm2, head + body, w, 2))
            y += 2 * fm2.height() + 2
        kind, words = self.status()
        h3 = fm2.height()
        paint_state(p, QRectF(x, CARD_H - 2 * h3 - 8, w, 2 * h3), kind, words, f2, pal, 2)
        p.end()


# ---------------------------------------------------------------- the panel
# Letters of the category badges in the filter row (the set of the Machining toolbar)
CATEGORY_LETTERS = {"Robot": "Rb", "Setup": "S", "Stone": "St", "2.5-axis": "2", "3-axis": "3", "5-axis": "5",
                    "Holes": "Ho", "Finishing": "Fi", "Printing": "Pr", "Drawing": "Dr"}


class OpPicture(QWidget):
    """The path sketch of one operation, in the detail area of the tile form."""

    def __init__(self, parent=None):
        super().__init__(parent)
        fixed(self, 150, 96)
        self.card: Optional[OpCard] = None

    def set_card(self, card):
        self.card = card
        self.setAccessibleName("Path sketch of " + card.spec.label if card is not None else "No operation chosen")
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        c = self.card
        if c is None:
            p.fillRect(self.rect(), role_colour(self.palette(), SHEET))
        else:
            paint_schematic(p, QRectF(self.rect()), c.sch, c.spec.glyph,
                            theme.category(c.spec.category), c.t, dim=not c.state.ok,
                            pal=self.palette(), status=c.spec.status)
        p.end()


class OpCards(QWidget):
    """The operations the studio can run, as cards in one grid. The filter model: a row of the category badges (one
    at a time, none = all), a search text and "Fits this part". An operation that is off stays visible, dashed,
    with its reason; "Fits this part" hides those and states how many it hid. An operation with no toolpath yet has
    no card."""
    add = Signal(str)                # step id: add after the selected step (the palette's double click)

    def __init__(self, window=None, parent=None):
        super().__init__(parent)
        self.window_ = window
        self.cards: Dict[str, OpCard] = {}
        self._hover: Optional[OpCard] = None
        self._family = ""
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        row.setSpacing(2)
        self.family_buttons: Dict[str, QToolButton] = {}
        for cat, colour in catalog.CATEGORIES:
            b = QToolButton()
            b.setIcon(QIcon(badge(CATEGORY_LETTERS.get(cat, cat[:2]), colour, 22)))
            b.setIconSize(QSize(22, 22))
            b.setCheckable(True)
            b.setAutoRaise(True)
            b.setToolTip("Show only: " + cat)
            b.setAccessibleName("Show only " + cat)
            b.clicked.connect(lambda on, c=cat: self.set_family(c if on else ""))
            self.family_buttons[cat] = b
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        h = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search")
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName("Search operations")
        self.fits = QCheckBox("Fits this part")
        self.fits.setToolTip("Hide the operations that are off for this part and station")
        h.addWidget(self.search, 1)
        h.addWidget(self.fits)
        v.addLayout(h)
        self.banner = QLabel("")
        self.banner.setWordWrap(True)
        theme.css(self.banner, "color: {state_error}; font-weight: bold")
        self.banner.setVisible(False)
        v.addWidget(self.banner)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.holder = QWidget()
        self.flow = FlowLayout(self.holder)
        self.area.setWidget(self.holder)
        self._form = (None, 0)                           # (list or tile form, view width) last laid out
        self.area.viewport().installEventFilter(self)
        v.addWidget(self.area, 1)
        self.picture = OpPicture()                      # shown in the tile form (a narrow dock)
        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        d = QHBoxLayout()
        d.addWidget(self.picture)
        d.addWidget(self.detail, 1)
        v.addLayout(d)
        self.count_label = QLabel("")
        self.count_label.setWordWrap(True)
        v.addWidget(self.count_label)
        v.addWidget(hint_label("Drag a card onto the program. The picture shows the tool's path."))
        self.search.textChanged.connect(self._apply)
        self.fits.toggled.connect(self._apply)
        self.anim = QTimer(self)             # runs only while the mouse is over a card with a path
        self.anim.setInterval(60)
        self.anim.timeout.connect(self._tick)
        self.watch = Watcher(self, self._signature, self.refresh)
        for spec in catalog.STEPS:
            if not is_ready(spec):           # a card promises only what is built
                continue
            c = OpCard(spec, OpState(), self.holder)
            c.activated.connect(self.add.emit)
            c.hovered.connect(self._hovered)
            c.hide()
            self.cards[spec.id] = c

    # ------------------------------------------------------------ the filter model
    def family(self) -> str:
        """The category shown, "" for all."""
        return self._family

    def set_family(self, category: str):
        """Show one category ("" = all). The badge row follows; the toolbar's badges may call this too."""
        self._family = category if category in self.family_buttons else ""
        for cat, b in self.family_buttons.items():
            b.setChecked(cat == self._family)
        self._apply()

    def _signature(self):
        w = self.window_
        st = w.station
        return (id(st), st.robot, st.material, st.ruled_path, bool(getattr(st, "ruled_cleared", None)),
                st.stock is None, repr(st.turntable), w.part is None, id(w.tool_lib), len(w.tool_lib),
                tuple(t.id for t in w.tool_lib))

    def refresh(self):
        """Read the window again: the station, the part and the tool library."""
        if self.window_ is None:
            return
        w = self.window_
        self.set_context(w.station, list(w.tool_lib), w.part is not None)

    def set_context(self, station, tools: List, part_loaded: bool):
        for sid, c in self.cards.items():
            c.set_state(op_state(c.spec, station, tools, part_loaded))
        _mode, errors, _warn = program.check_table(station)
        self.banner.setVisible(bool(errors))
        if errors:
            self.banner.setText("Blocked. Nothing can be generated on this station now: the table is set to turn "
                                "with the robot, and this robot has no such axis. Change who turns the table on "
                                "the Station page." if no_external_axis(station) else
                                "Blocked. The table settings of the station are not valid: " + errors[0])
        self._apply()

    def passes(self, spec, ignore_fits: bool = False) -> bool:
        c = self.cards.get(spec.id)
        if c is None:
            return False
        if self._family and spec.category != self._family:
            return False
        text = self.search.text().strip().lower()
        if text:
            hay = " ".join([spec.id, spec.label, spec.category, c.needs, c.leaves]).lower()
            if any(wd not in hay for wd in text.split()):
                return False
        if self.fits.isChecked() and not ignore_fits and not c.state.ok:
            return False
        return True

    def visible(self) -> List:
        """The step specs shown, in the order shown (the catalogue's family order)."""
        order = {cat: i for i, (cat, _) in enumerate(catalog.CATEGORIES)}
        vis = [s for s in catalog.STEPS if self.passes(s)]
        vis.sort(key=lambda s: order.get(s.category, 99))
        return vis

    def hidden_off(self) -> List:
        """The operations "Fits this part" hides: they pass the other filters and are off."""
        if not self.fits.isChecked():
            return []
        return [s for s in catalog.STEPS if self.passes(s, ignore_fits=True) and not self.cards[s.id].state.ok]

    def compact(self) -> bool:
        """The tile form: the view is too narrow for three cards in a row (a docked panel)."""
        return self.area.viewport().width() < 3 * (CARD_W + self.flow.spacing()) + 12

    def _apply(self, *_):
        vis = self.visible()
        compact = self.compact()
        self._form = (compact, self.area.viewport().width())
        tile_w = max((self.area.viewport().width() - 14 - self.flow.spacing()) // 2, 150)
        while self.flow.count():
            self.flow.takeAt(0)
        shown = set()
        for s in vis:
            c = self.cards[s.id]
            c.set_compact(compact, tile_w)
            self.flow.addWidget(c)
            c.show()
            shown.add(s.id)
        for sid, c in self.cards.items():
            if sid not in shown:
                c.hide()
        hid = self.hidden_off()
        text = "{:,} operations shown.".format(len(vis))
        if hid:
            text += " {} hidden: ".format("1 card" if len(hid) == 1 else "{} cards".format(len(hid)))
            text += "; ".join("{}, {}".format(s.label, _lower(self.cards[s.id].state.blockers[0]).rstrip("."))
                              for s in hid[:2]) + ("; and more." if len(hid) > 2 else ".")
        self.count_label.setText(text)
        self.picture.setVisible(compact)
        self.detail.setVisible(compact)
        self.flow.invalidate()
        self.holder.adjustSize()
        self._show_detail()

    def eventFilter(self, obj, e):
        # the view changed its width (the dock was resized, a scroll bar came or went): choose the form again
        if obj is self.area.viewport() and e.type() == QEvent.Resize and \
                (self.compact(), self.area.viewport().width()) != self._form:
            self._apply()
        return False

    def _show_detail(self):
        """The detail area of the tile form: the card under the mouse or with the keyboard focus."""
        c = self._detail_card if getattr(self, "_detail_card", None) in self.cards.values() else None
        self.picture.set_card(c)
        if c is None:
            self.detail.setText("Point at an operation to see its path, what it needs and what it leaves.")
            return
        bits = ["<b>{}</b>".format(c.spec.label), "Needs: " + c.needs, "Leaves: " + c.leaves]
        bits += ["Off: " + _lower(b) for b in c.state.blockers]
        bits += ["<span style='color:{}'>Check. {}</span>".format(theme.c("state_check"), n) for n in c.state.notes]
        self.detail.setText("<br>".join(bits))

    def _hovered(self, card):
        if card is not None:
            self._detail_card = card
            self._show_detail()
        self._hover = card if card is not None and card.sch is not None else None
        if self._hover is not None:
            self.anim.start()
        else:
            self.anim.stop()

    def _tick(self):
        if self._hover is None or not self._hover.isVisible():
            self.anim.stop()
            return
        self._hover.advance()
        if self.picture.isVisible():
            self.picture.update()

    def showEvent(self, e):
        super().showEvent(e)
        if self.window_ is not None:
            self.watch.start()

    def hideEvent(self, e):
        super().hideEvent(e)
        self.watch.stop()
        self.anim.stop()

    def sizeHint(self):
        return QSize(380, 520)


def _lower(text: str) -> str:
    return text[:1].lower() + text[1:]


def card_hooks(window):
    """(make_card, fits) for a window whose Operations tab is one grid that takes its cards from a card module
    (`window.operations_panel.set_cards(make_card, fits)`). That grid keeps its own badge row, search and "Fits this
    part"; this module supplies the cards and the reasons.

      fits(spec)                -> (ok, reason)   the first reason the operation is off, from op_state
      make_card(spec, ok, why)  -> OpCard          a card with the sketch, Needs, Leaves and the state line; a double
                                                   click or Enter adds the step (window._add_step); the drag data
                                                   equals the palette's
    """
    def state(spec):
        return op_state(spec, window.station, list(getattr(window, "tool_lib", []) or []),
                        getattr(window, "part", None) is not None)

    def fits(spec):
        s = state(spec)
        return s.ok, (_lower(s.blockers[0]).rstrip(".") if s.blockers else "")

    def make_card(spec, _ok=True, _why=""):
        card = OpCard(spec, state(spec))
        card.activated.connect(window._add_step)
        # two cards a row: a docked grid too narrow for two full cards gets the tile form (badge, name, Needs or
        # the reason); the path sketch is then not shown, the words and the state stay
        area = getattr(getattr(window, "operations_panel", None), "area", None)
        width = area.viewport().width() if area is not None else 0
        if 0 < width < 2 * CARD_W + 24:
            card.set_compact(True, (width - 24) // 2)
        return card

    return make_card, fits


def attach(window):
    """Add the operation cards to the main window and return the panel. Calling it again returns the same panel.

    When the window's Operations tab is one grid with the hook `operations_panel.set_cards`, the cards go into that
    grid (one structure for the Operations tab) and no tab is added. Otherwise they are a tab beside the Objects
    tabs, with their own filter row, and the Operations palette stays."""
    if getattr(window, "op_cards", None) is not None:
        return window.op_cards
    grid = getattr(window, "operations_panel", None)
    if grid is not None and callable(getattr(grid, "set_cards", None)):
        grid.set_cards(*card_hooks(window))
        window.op_cards = grid
        return grid
    panel = OpCards(window)
    panel.add.connect(window._add_step)                    # the palette's double click
    window.selection_changed.connect(panel.watch.check)
    window.station_changed.connect(panel.watch.check)
    window.add_tab(panel, TAB_TITLE, where="objects")
    window.objects_tabs.setTabToolTip(window.objects_tabs.indexOf(panel),
                                      "The operations as cards: what each one does, what it needs and what it "
                                      "leaves, and why one cannot run now")
    window.op_cards = panel
    panel.refresh()
    return panel
