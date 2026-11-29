# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Tool grid: the station's tool library as cards. See the tool before you choose it (docs/STUDIO_CHOOSE.md).

Each card shows a picture drawn from the tool's own data, to scale inside the card, with a scale bar: the cutter
profile (flat, ball, bull nose, tapered ball, V, drill point, core bit, disc, wire), the flute length, the reach
(the tool's stickout), the shank and the holder. No photograph and no bundled image is used. A value the tool
table does not state is not invented: the part is drawn dashed and the card says so.

A badge gives a plain reason when a tool cannot be used for the selected step, or needs a look. Every reason
repeats a check the studio already runs (the place is named beside each rule in `tool_issues`), or follows from
the tool and part geometry (the reach against the depth of the step's region).

The panel is added to the main window by `attach(window)` (the contract of studio/panels.py). From the contract
it uses `station`, `current_step()`, `add_tab(widget, title, where="objects")`, `selection_changed` and
`station_changed`. Outside the contract it uses `tool_lib` (the tool library, a list), `part_tris` (the part's
triangles, for the depth of a region), `_assign_tool(tool_id)` (the tool library's own "use for selected step"),
`objects_tabs` (the tab's tooltip), `tree` (a card dropped on a step) and, when present, `tools_panel.table`. The
window has no signal for a changed tool library, so the panel compares a cheap signature once a second while it
is visible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QEvent, QMimeData, QObject, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QDrag, QFontMetrics, QImage, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QLineEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget)

from . import cam, catalog, program
from . import theme
from .cards_common import (BADGE, CHECK, CUT, FAINT, HOLDER, INK, MARK, SHEET, STEEL, TOOL_BADGE, TOOL_MIME,
                           FlowLayout, Watcher, state_colour,
                           bold_font, fixed, hint_label, mm_text, nice_length, paint_badge, paint_frame, paint_state,
                           role_colour, small_font, wrap)
from .core import lc

TAB_TITLE = "Tool cards"
CARD_W, CARD_H = 190, 276
PICTURE_H = 124
ROW_H = 44                               # height of a tool in the list form, without a reason line

# ---------------------------------------------------------------- the picture: geometry from the tool's data
# Steps whose generator takes one tool kind only (the generator raises otherwise; the step then fails at Generate):
#   studio/ops.py pencil, adaptive_raster and studio/cam.py surfacing5: "needs a ball-end mill"
#   studio/ops.py flat_land: "needs a flat or bull end mill"
BALL_ONLY = ("pencil", "adaptive_raster", "surfacing5")
FLAT_OR_BULL = ("flat_land",)
# Vertical-axis steps whose depth below the stock top is known from the step and the part (region_depth)
HOLE_STEPS = ("drill", "core_drill", "tap", "bore")
VERTICAL_MILLING = ("raster", "rough_plane", "waterline", "steep_shallow", "rest", "pencil", "adaptive_raster",
                    "flat_land")
DISC_STEPS = ("disc_cut", "disc_comb", "disc_ruled")


@dataclass
class ToolShape:
    """What the picture of a tool shows, in mm. Side view: the axis is vertical, the tip at z = 0, z grows towards
    the spindle; `outline` is the half profile of the cutting part as (radius, z) from the tip up."""
    view: str = "none"                      # "side", "disc", "wire" or "none" (no size in the data)
    outline: List[Tuple[float, float]] = field(default_factory=list)
    cut_length: float = 0.0                 # axial length of the cutting part as drawn
    cut_stated: bool = False                # False: the data gives no length, the top is drawn open
    shank: Optional[Tuple[float, float, float, bool]] = None    # (diameter, z0, z1, diameter stated)
    holder: Optional[Tuple[float, float, float]] = None         # (diameter, z0, z1)
    reach: float = 0.0                      # the tool's stickout, 0 = not stated
    bore: float = 0.0                       # core bit or blade bore
    hollow: bool = False                    # a core bit or cup wheel: the bore is drawn inside the cutter
    kerf: float = 0.0                       # blade or wire cut width
    diameter: float = 0.0
    width: float = 0.0                      # extent of the drawing, mm
    height: float = 0.0
    notes: List[str] = field(default_factory=list)


def _f(tool, name: str) -> float:
    try:
        return float(getattr(tool, name, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _arc(cx: float, cz: float, r: float, a0: float, a1: float, n: int = 14) -> List[Tuple[float, float]]:
    """Points of a circle about (cx, cz): angle from the -z direction, turning towards +r."""
    return [(cx + r * math.sin(a), cz - r * math.cos(a)) for a in np.linspace(a0, a1, n)]


def tool_shape(tool) -> ToolShape:
    """The drawing of `tool` from its own data. Nothing is assumed about a missing length: the note says what is
    missing and the drawing marks it."""
    K = lc.ToolKind
    s = ToolShape()
    D, fl, so = _f(tool, "diameter"), _f(tool, "flute_length"), _f(tool, "stickout")
    s.diameter, s.reach, s.bore = D, so, _f(tool, "bore_diameter")
    s.hollow = tool.kind in (K.CoreDrill, K.CupWheel)
    s.kerf = _f(tool, "kerf") or (_f(tool, "segment_height") if tool.kind == K.DiscSaw else 0.0)
    if D <= 0:
        s.notes.append("No diameter in the tool data.")
        return s
    R = D / 2
    if tool.kind in (K.DiamondWire, K.MultiWireSaw):
        s.view, s.width, s.height = "wire", 6 * D, 3 * D
        return s
    if tool.kind == K.DiscSaw:
        s.view = "disc"
        s.width = D + (0.1 * D + s.kerf if s.kerf > 0 else 0.0)
        s.height = D
        if s.kerf <= 0:
            s.notes.append("No kerf in the tool data.")
        return s
    s.view = "side"
    if fl > 0:
        L = min(fl, so) if so > 0 else fl
        s.cut_stated = True
    elif so > 0:
        L = so
        s.cut_stated = True
        s.notes.append("No flute length in the tool data. The whole reach is drawn as cutting part.")
    else:
        L = D
        s.notes.append("No flute length and no reach in the tool data. The length is not drawn to scale.")
    cr, tip_a, tip_d, tap = _f(tool, "corner_radius"), _f(tool, "tip_angle"), _f(tool, "tip_diameter"), \
        _f(tool, "taper_angle")
    pts: List[Tuple[float, float]]
    if tool.kind == K.BallEndMill:
        if L >= R:
            pts = _arc(0, R, R, 0, math.pi / 2) + [(R, L)]
        else:
            pts = _arc(0, R, R, 0, math.acos(max(-1.0, min(1.0, (R - L) / R))))
    elif tool.kind == K.BullNoseMill and 0 < cr < R:
        pts = [(0.0, 0.0), (R - cr, 0.0)] + _arc(R - cr, cr, cr, 0, math.pi / 2)[1:] + [(R, max(L, cr))]
    elif tool.kind == K.TaperedBallMill and cr > 0:
        a = math.radians(tap) if 0 < tap < 89 else 0.0
        rt = min(cr, R)
        pts = _arc(0, rt, rt, 0, math.pi / 2 - a)             # the ball tip to the tangent point
        r0, z0 = pts[-1]
        if a > 0 and r0 < R:
            zc = z0 + (R - r0) / math.tan(a)                   # the cone reaches the full diameter here
            if zc <= L:
                pts += [(R, zc), (R, L)]
            else:
                pts += [(r0 + (L - z0) * math.tan(a), L)]
        else:
            pts += [(r0, max(L, z0))]
    elif tool.kind in (K.Engraver, K.ChamferMill, K.Drill, K.StepDrill) and 0 < tip_a < 180:
        half = math.radians(tip_a / 2)
        tr = min(tip_d / 2, R) if tool.kind in (K.Engraver, K.ChamferMill) else 0.0
        h = (R - tr) / math.tan(half)
        pts = [(0.0, 0.0)] + ([(tr, 0.0)] if tr > 0 else [])
        if h <= L:
            pts += [(R, h), (R, L)]
        else:
            pts += [(tr + L * math.tan(half), L)]
    else:
        pts = [(0.0, 0.0), (R, 0.0), (R, L)]
    s.outline = [(float(r), float(z)) for r, z in pts]
    s.cut_length = max(z for _, z in s.outline)
    top = s.cut_length
    sd = _f(tool, "shank_diameter")
    if so > s.cut_length + 1e-9:
        # the studio's own rule for a missing shank diameter (spindles.cutter_parts): min(D, 12) mm, drawn dashed
        s.shank = (sd if sd > 0 else (min(D, 12.0) or D), s.cut_length, so, sd > 0)
        top = so
        if sd <= 0:
            s.notes.append("No shank diameter in the tool data. The shank is drawn dashed.")
    elif so <= 0:
        s.notes.append("No reach (stickout) in the tool data.")
    hd, hl = _f(tool, "holder_diameter"), _f(tool, "holder_length")
    if hd > 0 and hl > 0:
        s.holder = (hd, top, top + hl)
        top += hl
    s.width = max(D, s.shank[0] if s.shank else 0.0, s.holder[0] if s.holder else 0.0)
    s.height = top
    return s


@dataclass
class ToolLayout:
    """A ToolShape placed in a rectangle: `scale` px per mm, and the painted primitives. `spans` holds, per name of
    a tool data field, the painted length in px, so a test can compare px / scale with the data."""
    shape: ToolShape
    scale: float = 0.0
    parts: List[tuple] = field(default_factory=list)        # (name, QPainterPath, fill or None, pen style, colour)
    spans: Dict[str, float] = field(default_factory=dict)
    bar_mm: float = 0.0
    bar: Optional[QRectF] = None
    axis_x: float = 0.0
    tip_y: float = 0.0


def layout_tool(shape: ToolShape, rect: QRectF, margin: float = 10.0, bar_room: float = 16.0) -> ToolLayout:
    """Place the shape in `rect` at one scale for both directions, leaving room for the scale bar below."""
    lay = ToolLayout(shape)
    if shape.view == "none" or shape.width <= 0 or shape.height <= 0:
        return lay
    w = rect.width() - 2 * margin
    h = rect.height() - 2 * margin - bar_room
    sc = min(w / shape.width, h / shape.height)
    lay.scale = sc
    cx = rect.center().x()
    y0 = rect.top() + margin + (h - shape.height * sc) / 2      # top of the drawing

    def rect_path(xc, ytop, wid_mm, hgt_mm):
        p = QPainterPath()
        p.addRect(QRectF(xc - wid_mm * sc / 2, ytop, wid_mm * sc, hgt_mm * sc))
        return p

    if shape.view == "side":
        tip_y = y0 + shape.height * sc                           # z = 0 at the bottom
        lay.axis_x, lay.tip_y = cx, tip_y
        poly = QPainterPath()
        right = [QPointF(cx + r * sc, tip_y - z * sc) for r, z in shape.outline]
        left = [QPointF(cx - r * sc, tip_y - z * sc) for r, z in reversed(shape.outline)]
        poly.moveTo(right[0])
        for q in right[1:] + left:
            poly.lineTo(q)
        poly.closeSubpath()
        lay.parts.append(("cut", poly, CUT, Qt.SolidLine if shape.cut_stated else Qt.DashLine, INK))
        b = poly.boundingRect()
        lay.spans["diameter_drawn"] = b.width()                  # the widest point of the cutting part
        if shape.cut_stated:
            lay.spans["cut_length"] = b.height()
        if shape.hollow and 0 < shape.bore < shape.diameter:     # a core bit: the bore as two inner lines
            for sgn in (-1, 1):
                ln = QPainterPath()
                ln.moveTo(cx + sgn * shape.bore * sc / 2, tip_y)
                ln.lineTo(cx + sgn * shape.bore * sc / 2, tip_y - shape.cut_length * sc)
                lay.parts.append(("bore", ln, None, Qt.DashLine, INK))
            lay.spans["bore_diameter"] = shape.bore * sc
        if shape.shank:
            d, z0, z1, stated = shape.shank
            p = rect_path(cx, tip_y - z1 * sc, d, z1 - z0)
            lay.parts.append(("shank", p, STEEL, Qt.SolidLine if stated else Qt.DashLine, INK))
            if stated:
                lay.spans["shank_diameter"] = p.boundingRect().width()
        if shape.reach > 0:
            lay.spans["stickout"] = (tip_y - (tip_y - shape.reach * sc))
            half = max(shape.width * sc / 2 + 6, 12)
            ln = QPainterPath()                                   # the collet face: where the reach is measured from
            ln.moveTo(cx - half, tip_y - shape.reach * sc)
            ln.lineTo(cx + half, tip_y - shape.reach * sc)
            lay.parts.append(("collet", ln, None, Qt.DotLine, FAINT))
        if shape.holder:
            d, z0, z1 = shape.holder
            p = rect_path(cx, tip_y - z1 * sc, d, z1 - z0)
            lay.parts.append(("holder", p, HOLDER, Qt.SolidLine, INK))
            lay.spans["holder_diameter"] = p.boundingRect().width()
            lay.spans["holder_length"] = p.boundingRect().height()
    elif shape.view == "disc":
        D = shape.diameter
        x_left = cx - shape.width * sc / 2
        c = QPointF(x_left + D * sc / 2, y0 + D * sc / 2)
        lay.axis_x, lay.tip_y = c.x(), c.y()
        p = QPainterPath()
        p.addEllipse(c, D * sc / 2, D * sc / 2)
        lay.parts.append(("cut", p, CUT, Qt.SolidLine, INK))
        lay.spans["diameter_drawn"] = p.boundingRect().width()
        if 0 < shape.bore < D:
            b = QPainterPath()
            b.addEllipse(c, shape.bore * sc / 2, shape.bore * sc / 2)
            lay.parts.append(("bore", b, SHEET, Qt.SolidLine, INK))
            lay.spans["bore_diameter"] = b.boundingRect().width()
        if shape.kerf > 0:                                       # the blade seen edge on, its kerf wide
            e = QPainterPath()
            e.addRect(QRectF(x_left + (D + 0.1 * D) * sc, y0, shape.kerf * sc, D * sc))
            lay.parts.append(("edge", e, CUT, Qt.SolidLine, INK))
            lay.spans["kerf"] = e.boundingRect().width()
    elif shape.view == "wire":
        D = shape.diameter
        yc = y0 + shape.height * sc / 2
        lay.axis_x, lay.tip_y = cx, yc
        p = QPainterPath()                                       # a length of wire, its bead diameter wide
        p.addRect(QRectF(cx - shape.width * sc / 2, yc - D * sc / 2, shape.width * sc * 0.62, D * sc))
        lay.parts.append(("cut", p, CUT, Qt.SolidLine, INK))
        lay.spans["diameter_drawn"] = p.boundingRect().height()
        c = QPainterPath()                                       # and its cross-section
        c.addEllipse(QPointF(cx + shape.width * sc / 2 - D * sc / 2, yc), D * sc / 2, D * sc / 2)
        lay.parts.append(("section", c, CUT, Qt.SolidLine, INK))
    lay.bar_mm = nice_length(0.45 * w / sc)
    by = rect.bottom() - margin - 3
    lay.bar = QRectF(rect.left() + margin, by, lay.bar_mm * sc, 3)
    return lay


def paint_tool(p: QPainter, rect: QRectF, shape: ToolShape, dim: bool = False, pal: Optional[QPalette] = None
               ) -> ToolLayout:
    """Paint the picture into `rect`: the sheet, the tool to scale and the scale bar, in the palette's colours.
    `dim`: washed out (a tool that cannot be used)."""
    pal = pal or QApplication.palette()
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setPen(Qt.NoPen)
    p.setBrush(role_colour(pal, SHEET))
    p.drawRoundedRect(rect, 3, 3)
    lay = layout_tool(shape, rect)
    p.setFont(small_font(p.font()))
    if not lay.parts:
        p.setPen(role_colour(pal, FAINT))
        p.drawText(rect, Qt.AlignCenter | Qt.TextWordWrap, "No size in the tool data")
        p.restore()
        return lay
    if dim:
        p.setOpacity(0.45)
    for name, path, fill, style, _colour in lay.parts:
        cutting = name in ("cut", "section", "edge")
        pen = QPen(role_colour(pal, INK if cutting else FAINT), 1.5 if cutting else 1.0)
        pen.setStyle(style)
        p.setPen(pen)
        p.setBrush(QBrush(role_colour(pal, fill)) if fill else Qt.NoBrush)
        p.drawPath(path)
    if shape.view == "side":                                     # the axis
        pen = QPen(role_colour(pal, FAINT), 0.8)
        pen.setStyle(Qt.DashDotLine)
        p.setPen(pen)
        p.drawLine(QPointF(lay.axis_x, lay.tip_y + 3), QPointF(lay.axis_x, lay.tip_y - shape.height * lay.scale - 3))
    p.setOpacity(1.0)
    p.setPen(Qt.NoPen)
    p.setBrush(role_colour(pal, INK))
    p.drawRect(lay.bar)
    p.setPen(role_colour(pal, INK))
    p.drawText(QPointF(lay.bar.right() + 5, lay.bar.bottom() + 2), "{} mm".format(mm_text(lay.bar_mm)))
    p.restore()
    return lay


def render_tool(tool, width: int = 160, height: int = PICTURE_H) -> Tuple[QImage, ToolLayout]:
    """The picture of `tool` as an image (tests and the screenshots use it)."""
    img = QImage(width, height, QImage.Format_ARGB32)
    img.fill(role_colour(QApplication.palette(), SHEET))
    p = QPainter(img)
    lay = paint_tool(p, QRectF(0, 0, width, height), tool_shape(tool))
    p.end()
    return img, lay


# Letters of a tool card's badge, by tool kind name (the studio's lettered badge style); other kinds take the first
# two letters of their name.
KIND_LETTERS = {"flat_end_mill": "Fl", "ball_end_mill": "Ba", "bull_nose_mill": "Bu", "tapered_ball_mill": "TB",
                "engraver": "V", "chamfer_mill": "Ch", "face_mill": "Fa", "drill": "Dr", "core_drill": "Co",
                "tap": "Tp", "disc_saw": "D", "diamond_wire": "W", "multi_wire_saw": "W", "polishing_pad": "Po"}


def kind_letters(tool) -> str:
    name = lc.tool_kind_name(tool.kind)
    return KIND_LETTERS.get(name) or "".join(w[0] for w in name.split("_")[:2]).upper()


# ---------------------------------------------------------------- can this tool be used: the reasons
@dataclass
class Badge:
    level: str        # "block": the tool cannot be used for the step; "warn": usable, look at this
    code: str
    text: str


@dataclass
class Context:
    """What the reasons are judged against: the station, its tool library and the selected step (or none)."""
    station: object
    tools: Dict[str, object]
    step: Optional[object] = None
    part_tris: Optional[np.ndarray] = None
    wet: Optional[Dict[str, bool]] = None       # program.tool_wet_only(station, tools), read once per refresh

    @staticmethod
    def of_window(window) -> "Context":
        tools = {t.id: t for t in window.tool_lib}
        try:
            wet = program.tool_wet_only(window.station, tools)
        except Exception:   # noqa: BLE001  (an unreadable tool file: no wet-only knowledge, so no badge)
            wet = {}
        return Context(window.station, tools, window.current_step(), getattr(window, "part_tris", None), wet)


def _step_params(step) -> Dict[str, object]:
    return dict(catalog.default_params(step.spec), **step.params)


def _setup_tilt(station, step) -> float:
    """Tilt (deg) of the last setup step before `step` in its program; 0 when there is none."""
    for prog in station.programs:
        if step in prog.steps:
            tilt = 0.0
            for s in prog.steps:
                if s is step:
                    return tilt
                if s.kind == "setup":
                    tilt = float(s.params.get("tilt", 0.0) or 0.0)
    return 0.0


def region_depth(ctx: Context) -> Optional[Tuple[float, str]]:
    """(depth mm, what it is) the selected step asks the tool to go below the stock top, or None when the existing
    data does not say. Hole steps: their depth. Vertical-axis milling steps in an untilted setup: from the stock top
    to the lowest point of the part inside the step's boundary (the whole part without one), not below the stock.
    Tilted setups, 5-axis steps, saws and wires: None (the depth along the tool is not this number)."""
    step, st = ctx.step, ctx.station
    if step is None or st.stock is None:
        return None
    p = _step_params(step)
    if step.kind in HOLE_STEPS:
        d = float(p.get("depth") or 0.0)
        return (d, "hole depth") if d > 0 else None
    if step.kind not in VERTICAL_MILLING or ctx.part_tris is None or _setup_tilt(st, step):
        return None
    P = np.asarray(ctx.part_tris, dtype=float).reshape(-1, 3)
    what = "part depth"
    text = str(p.get("boundary") or "").strip()
    if text:
        try:
            poly = cam.parse_boundary(text)
            x0, y0, x1, y1 = poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max()
            keep = (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)
            if keep.any():
                P, what = P[keep], "depth inside the boundary"
        except Exception:   # noqa: BLE001  (a boundary the step itself will refuse: fall back to the whole part)
            pass
    if not len(P):
        return None
    low = max(float(P[:, 2].min()), float(st.stock["zmin"]))
    d = float(st.stock["zmax"]) - low
    return (d, what) if d > 0 else None


def tool_reach(tool, station) -> float:
    """The stated reach: the tool's stickout plus the station's extension holder for it; 0 when the tool table
    gives no stickout (the planning default of flute + 15 mm is not a measured length)."""
    so = _f(tool, "stickout")
    if so <= 0:
        return 0.0
    return so + float((getattr(station, "tool_extensions", None) or {}).get(str(tool.id), 0.0) or 0.0)


def has_cutting_data(tool, station, stepdown: float = 0.0) -> bool:
    """A feed exists without the step: the tool's own, or the cutting data for the station material (the rule of
    studio.app.Studio._feed_missing)."""
    if _f(tool, "feed") > 0:
        return True
    try:
        from .. import cutting_data
        sp = station.spindle_model()
        return cutting_data.suggest(tool, station.material, float(stepdown or 0.0), sp.max_rpm,
                                    station.robot_factor).feed > 0
    except Exception:   # noqa: BLE001  (as _feed_missing: no data counts as none)
        return False


def tool_issues(tool, ctx: Context, blocks_only: bool = False) -> List[Badge]:
    """Why `tool` cannot be used for the selected step ("block"), or what needs a look ("warn"). Each rule names
    the existing check it repeats. With no step selected only the station checks apply."""
    out: List[Badge] = []
    st, step = ctx.station, ctx.step
    K = lc.ToolKind
    spec = step.spec if step is not None else None
    fam = spec.tool_family if spec is not None else ""
    takes_tool = spec is not None and bool(fam)
    if takes_tool:
        p = _step_params(step)
        ops = lc.tool_operations(tool.kind)
        # studio.app.Studio._assign_tool: the family of the step must be among the tool's operations
        if fam != "any" and fam not in ops:
            out.append(Badge("block", "WRONG_TYPE", "Not for this step: it needs a tool for {}.".format(
                fam.replace("_", " "))))
        else:
            if step.kind in BALL_ONLY and tool.kind != K.BallEndMill:
                out.append(Badge("block", "WRONG_KIND", "Not for this step: it needs a ball tool."))
            if step.kind in FLAT_OR_BULL and tool.kind not in (K.FlatEndMill, K.BullNoseMill):
                out.append(Badge("block", "WRONG_KIND", "Not for this step: it needs a flat or bull nose tool."))
            # studio/ops.py _cone: chamfer, and engrave by groove width, need a tip angle
            if (step.kind == "chamfer" or (step.kind == "engrave" and float(p.get("width") or 0) > 0)) and \
                    not 0 < _f(tool, "tip_angle") < 180:
                out.append(Badge("block", "NO_TIP_ANGLE", "Not for this step: it needs a V tool with a tip angle in "
                                 "its data."))
            # studio.app.Studio._new_step: a generator step takes a tool with a cutter model
            if step.kind in cam.GENERATORS and step.kind not in catalog.NO_CUTTER_MODEL and \
                    not lc.has_cutter(tool) and not out:
                out.append(Badge("block", "NO_CUTTER_MODEL", "Not for this step: the tool has no cutter shape the "
                                 "path can be worked out from."))
            # studio.program._disc_step, _disc_ruled_step: "needs a diameter and a kerf"
            if step.kind in DISC_STEPS and (_f(tool, "diameter") <= 0 or
                                            (_f(tool, "kerf") or _f(tool, "segment_height")) <= 0):
                out.append(Badge("block", "NO_KERF", "The saw data lacks a diameter or a cut width."))
    if blocks_only:                      # the operation cards ask only: could this tool run the step at all
        return out
    # studio.program mount(): the collet check (a message on the step)
    try:
        sp = st.spindle_model()
    except Exception:   # noqa: BLE001
        sp = None
    shank = _f(tool, "shank_diameter") or _f(tool, "diameter")
    if sp is not None and sp.max_collet_mm and shank > sp.max_collet_mm + 1e-9 and \
            tool.kind not in program.lc_kinds_without_shank():
        out.append(Badge("warn", "COLLET", "Shank {} mm does not fit the {} collet ({} mm).".format(
            mm_text(shank), sp.collet, mm_text(sp.max_collet_mm))))
    blocked = any(b.level == "block" for b in out)
    # geometry: the stated reach against the depth of the step's region
    if takes_tool and not blocked:
        dep, reach = region_depth(ctx), tool_reach(tool, st)
        if dep is not None and reach > 0 and reach + 1e-9 < dep[0]:
            out.append(Badge("warn", "REACH", "Too short: this {} is {} mm deep.".format(
                "hole" if dep[1] == "hole depth" else "region", mm_text(dep[0]))))
    # studio.app.Studio._feed_missing: the step, the tool and the cutting data give no feed
    cutting = spec is None or ((step.kind in cam.GENERATORS or step.kind in DISC_STEPS) and step.kind != "tap")
    step_feed = float(step.params.get("feed") or 0) > 0 if step is not None else False
    if cutting and not blocked and not step_feed and (spec is None or takes_tool) and \
            not has_cutting_data(tool, st, float(step.params.get("stepdown", 0) or 0) if step is not None else 0.0):
        out.append(Badge("warn", "NO_CUTTING_DATA", "No feed data for {}. Set the feed on the step.".format(
            st.material)))
    # studio.program.water_gate: a wet-only tool on stone needs a water output; without a cell I/O there is none
    if (ctx.wet or {}).get(str(tool.id)) and st.material in program.STONE_MATERIALS and not st.cell_io:
        out.append(Badge("warn", "WET_ONLY", "Needs water. This station has no water output, so posting is "
                         "refused."))
    return out


def usable(badges: List[Badge]) -> bool:
    return not any(b.level == "block" for b in badges)


# ---------------------------------------------------------------- the card
def tool_lines(tool, station=None) -> Dict[str, str]:
    """The texts of a card, from the tool's data."""
    D, fl, sd = _f(tool, "diameter"), _f(tool, "flute_length"), _f(tool, "shank_diameter")
    reach = _f(tool, "stickout")
    size = "D {} mm. ".format(mm_text(D)) if D > 0 else "No diameter. "
    size += "Reach {} mm.".format(mm_text(reach)) if reach > 0 else "Reach not stated."
    more = []
    if fl > 0:
        more.append("Flute {} mm.".format(mm_text(fl)))
    if sd > 0:
        more.append("Shank {} mm.".format(mm_text(sd)))
    if _f(tool, "kerf") > 0:
        more.append("Cut width {} mm.".format(mm_text(_f(tool, "kerf"))))
    if _f(tool, "tip_angle") > 0:
        more.append("Tip {} deg.".format(mm_text(_f(tool, "tip_angle"))))
    if _f(tool, "holder_diameter") > 0:
        more.append("Holder {} mm wide.".format(mm_text(_f(tool, "holder_diameter"))))
    ops = [o.replace("_", " ") for o in lc.tool_operations(tool.kind)]
    return {"title": "{}  {}".format(tool.id, tool.name), "kind": lc.tool_kind_label(tool.kind), "size": size,
            "more": " ".join(more), "ops": "For: " + (", ".join(ops) if ops else "no operation listed")}


def tools_in_use(station) -> Dict[str, str]:
    """Tool id -> where the station's programs use it first: "step 3", or "Rough, step 3" with several programs."""
    out: Dict[str, str] = {}
    many = len(station.programs) > 1
    for prog in station.programs:
        for k, s in enumerate(prog.steps):
            tid = str(s.params.get("tool") or "")
            if tid and tid not in out:
                out[tid] = "{}step {}".format(prog.name + ", " if many else "", k + 1)
    return out


class ToolCard(QFrame):
    clicked = Signal(str)
    activated = Signal(str)          # double click or Enter: use for the selected step
    hovered = Signal(str)            # the tool id under the mouse, "" when it leaves

    def __init__(self, tool, badges: List[Badge], station=None, parent=None, in_use: str = "",
                 step_selected: bool = False):
        super().__init__(parent)
        fixed(self, CARD_W, CARD_H)
        self.setFocusPolicy(Qt.StrongFocus)
        self.tool = tool
        self.shape = tool_shape(tool)
        self.lines = tool_lines(tool, station)
        self.in_use = in_use
        self.step_selected = step_selected
        self.badges: List[Badge] = []
        self.selected = False
        self.compact = False
        self.layout_: Optional[ToolLayout] = None
        self._press = None
        self.set_badges(badges)

    @property
    def tool_id(self) -> str:
        return str(self.tool.id)

    def usable(self) -> bool:
        return usable(self.badges)

    def state(self) -> Tuple[str, str]:
        """(mark, words) of the card's state line: Blocked with the reason, Check with the reason, In use, or
        Fits this step / Ready. The words are on the card, not only in the tooltip."""
        b = next((b for b in self.badges if b.level == "block"), None)
        if b is not None:
            return "blocked", "Blocked. " + b.text
        if self.badges:
            return "check", "Check. " + self.badges[0].text
        if self.in_use:
            return "use", "In use: " + self.in_use
        return "ready", "Fits this step" if self.step_selected else "Ready"

    def badge_text(self) -> str:
        """The reason shown: the first blocking one, else the first to check, else nothing."""
        b = next((b for b in self.badges if b.level == "block"), None) or (self.badges[0] if self.badges else None)
        return b.text if b else ""

    def set_badges(self, badges: List[Badge]):
        self.badges = list(badges)
        tip = ["<b>{}</b>".format(self.lines["title"]), self.lines["kind"], self.lines["size"]]
        if self.lines["more"]:
            tip.append(self.lines["more"])
        tip.append(self.lines["ops"])
        for k in ("material", "bond", "grit"):
            v = str(getattr(self.tool, k, "") or "")
            if v:
                tip.append("{}: {}".format(k, v))
        if self.in_use:
            tip.append("In use: " + self.in_use)
        tip += ["<i>{}</i>".format(n) for n in self.shape.notes]
        tip += ["{} {}".format("Blocked." if b.level == "block" else
                               "<span style='color:{}'>Check.</span>".format(theme.c("state_check")), b.text) for b in self.badges]
        self.setToolTip("<br>".join(tip))
        self.setAccessibleName("{}. {} {}".format(self.lines["title"], self.lines["size"], self.state()[1]))
        self.update()

    def set_selected(self, on: bool):
        if on != self.selected:
            self.selected = on
            self.update()

    def set_compact(self, on: bool, width: int = 0):
        """The list form for a narrow dock: one row with the badge, the name, diameter and reach and the state
        word; a reason gets a second line. The picture is then in the panel's detail area."""
        fm = QFontMetrics(small_font(self.font()))
        if on:
            h = ROW_H + (fm.height() + 2 if self.badges else 0)
            size = (max(int(width), 200), h)
        else:
            size = (CARD_W, CARD_H)
        if on != self.compact or (self.width(), self.height()) != size:
            self.compact = on
            fixed(self, *size)
            self.update()

    def state_word(self) -> str:
        """The state in one word, for the list row."""
        return {"blocked": "Blocked", "check": "Check", "use": "In use"}.get(
            self.state()[0], "Fits" if self.step_selected else "Ready")

    def enterEvent(self, e):
        self.hovered.emit(self.tool_id)
        super().enterEvent(e)

    def leaveEvent(self, e):
        self.hovered.emit("")
        super().leaveEvent(e)

    def text_rects(self):
        """(badge rectangle, the rectangles text is drawn in) of the form shown, as _paint_row and paintEvent
        draw them: the row form keeps the badge in its own column, the card form puts it on the picture."""
        fm, fm2 = QFontMetrics(bold_font(self.font())), QFontMetrics(small_font(self.font()))
        if self.compact:
            x = 8.0 + BADGE + 8
            w = self.width() - x - 8
            y2 = 5 + fm.height() + 1
            rects = [QRectF(x, 5, w, fm.height()), QRectF(x, y2, w, fm2.height())]
            if self.badges:
                rects.append(QRectF(x, y2 + fm2.height() + 1, w, fm2.height()))
            return QRectF(8, (ROW_H - BADGE) / 2.0, BADGE, BADGE), rects
        x, w = 9.0, CARD_W - 18.0
        y = 8 + PICTURE_H + 5
        rects = [QRectF(x, y, w, 2 * fm.height())]
        y += 2 * fm.height() + 3
        for _ in range(3):
            rects.append(QRectF(x, y, w, fm2.height()))
            y += fm2.height() + 1
        rects.append(QRectF(x, CARD_H - 3 * fm2.height() - 8, w, 3 * fm2.height()))
        return QRectF(10, 10, BADGE, BADGE), rects

    def _paint_row(self, p: QPainter):
        pal = self.palette()
        ok = self.usable()
        paint_frame(p, QRectF(self.rect()), pal, not ok, self.selected, self.hasFocus())
        paint_badge(p, 8, (ROW_H - BADGE) / 2.0, kind_letters(self.tool), theme.c("badge_tools"), off=not ok)
        text = pal.color(QPalette.Text) if ok else pal.color(QPalette.Disabled, QPalette.Text)
        f, f2 = bold_font(self.font()), small_font(self.font())
        fm, fm2 = QFontMetrics(f), QFontMetrics(f2)
        x = 8.0 + BADGE + 8
        w = self.width() - x - 8
        kind = self.state()[0]
        word = self.state_word()
        ww = fm2.horizontalAdvance(word) + MARK + 8
        p.setFont(f)
        p.setPen(text)
        p.drawText(QRectF(x, 5, w, fm.height()), Qt.AlignLeft | Qt.AlignVCenter,
                   fm.elidedText(self.lines["title"], Qt.ElideRight, int(w)))
        y2 = 5 + fm.height() + 1
        p.setFont(f2)
        p.drawText(QRectF(x, y2, w - ww - 6, fm2.height()), Qt.AlignLeft | Qt.AlignVCenter,
                   fm2.elidedText(self.lines["size"], Qt.ElideRight, int(w - ww - 6)))
        paint_state(p, QRectF(x + w - ww, y2, ww, fm2.height()), kind, word, f2, pal, 1)
        if self.badges:                                      # the reason in words, on the row
            p.setFont(f2)
            p.setPen(state_colour(pal, kind))
            p.drawText(QRectF(x, y2 + fm2.height() + 1, w, fm2.height()), Qt.AlignLeft | Qt.AlignVCenter,
                       fm2.elidedText(self.badge_text(), Qt.ElideRight, int(w)))

    def mime_data(self) -> QMimeData:
        """The drag data of a tool card: the tool id (cards_common.TOOL_MIME)."""
        md = QMimeData()
        md.setData(TOOL_MIME, self.tool_id.encode())
        return md

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._press = e.position().toPoint()
            self.clicked.emit(self.tool_id)
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._press is not None and (e.buttons() & Qt.LeftButton) and \
                (e.position().toPoint() - self._press).manhattanLength() >= QApplication.startDragDistance():
            self._press = None
            drag = QDrag(self)
            drag.setMimeData(self.mime_data())
            drag.setPixmap(self.grab().scaledToWidth(110, Qt.SmoothTransformation))
            drag.exec(Qt.CopyAction)
        super().mouseMoveEvent(e)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._press = None
            self.activated.emit(self.tool_id)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Space:
            self.clicked.emit(self.tool_id)
        elif e.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.clicked.emit(self.tool_id)
            self.activated.emit(self.tool_id)
        else:
            super().keyPressEvent(e)

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self.update()

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        if self.compact:
            self._paint_row(p)
            p.end()
            return
        pal = self.palette()
        ok = self.usable()
        paint_frame(p, QRectF(self.rect()), pal, not ok, self.selected, self.hasFocus())
        pic = QRectF(8, 8, CARD_W - 16, PICTURE_H)
        self.layout_ = paint_tool(p, pic, self.shape, dim=not ok, pal=pal)
        paint_badge(p, 10, 10, kind_letters(self.tool), theme.c("badge_tools"), off=not ok)       # the tool's type, top left
        text = pal.color(QPalette.Text) if ok else pal.color(QPalette.Disabled, QPalette.Text)
        x, w = 9.0, CARD_W - 18.0
        y = pic.bottom() + 5
        f = bold_font(self.font())
        fm = QFontMetrics(f)
        p.setFont(f)
        p.setPen(text)
        p.drawText(QRectF(x, y, w, 2 * fm.height()), Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap,
                   wrap(fm, self.lines["title"], w, 2))
        y += 2 * fm.height() + 3
        f2 = small_font(self.font())
        fm2 = QFontMetrics(f2)
        p.setFont(f2)
        for ln in (self.lines["size"], self.lines["more"], self.lines["ops"]):
            p.drawText(QRectF(x, y, w, fm2.height()), Qt.AlignLeft | Qt.AlignVCenter,
                       fm2.elidedText(ln, Qt.ElideRight, int(w)))
            y += fm2.height() + 1
        kind, words = self.state()
        h3 = fm2.height()
        paint_state(p, QRectF(x, CARD_H - 3 * h3 - 8, w, 3 * h3), kind, words, f2, pal, 3)
        p.end()


# ---------------------------------------------------------------- the panel
SORTS = (("Usable first", "usable"), ("Name", "name"), ("Id", "id"), ("Diameter, small first", "d_up"),
         ("Diameter, large first", "d_down"), ("Reach, long first", "reach"), ("Kind", "kind"))


class ToolGrid(QWidget):
    """The tool library of the station as a grid of cards, with filters, search and sort."""
    assign = Signal(str)             # tool id: use for the selected step (the library's own route)
    selected = Signal(str)

    def __init__(self, window=None, parent=None):
        super().__init__(parent)
        self.window_ = window
        self.tools: List = []
        self.ctx: Optional[Context] = None
        self.cards: Dict[str, ToolCard] = {}
        self._current: Optional[str] = None
        self._hover: Optional[str] = None
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.addWidget(hint_label("Pictures are drawn to scale from each tool's data. Each card has its own scale bar."))
        g = QGridLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search name, id, kind or material")
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName("Search tools")
        self.fits = QCheckBox("Fits this step")          # on = the blocked tools are hidden, and counted
        self.fits.setToolTip("Hide the tools that are blocked for the step selected in the work tree")
        self.op = QComboBox()
        self.op.addItem("Any operation", "")
        for o in lc.tool_operation_names():
            self.op.addItem(o.replace("_", " "), o)
        self.material = QComboBox()
        self.dmin = QDoubleSpinBox()
        self.dmax = QDoubleSpinBox()
        for s, tip in ((self.dmin, "Smallest diameter shown, mm (0 = no limit)"),
                       (self.dmax, "Largest diameter shown, mm (0 = no limit)")):
            s.setRange(0, 5000)
            s.setDecimals(1)
            s.setSuffix(" mm")
            s.setSpecialValueText("any")
            s.setToolTip(tip)
        self.sort = QComboBox()
        for label, key in SORTS:
            self.sort.addItem(label, key)
        g.addWidget(self.search, 0, 0, 1, 3)
        g.addWidget(self.fits, 0, 3)
        g.addWidget(QLabel("Operation"), 1, 0)
        g.addWidget(self.op, 1, 1)
        g.addWidget(QLabel("Material"), 1, 2)
        g.addWidget(self.material, 1, 3)
        g.addWidget(QLabel("Diameter from"), 2, 0)
        g.addWidget(self.dmin, 2, 1)
        g.addWidget(QLabel("to"), 2, 2)
        g.addWidget(self.dmax, 2, 3)
        g.addWidget(QLabel("Sort"), 3, 0)
        g.addWidget(self.sort, 3, 1)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        v.addLayout(g)
        self.context_label = QLabel("")
        self.context_label.setWordWrap(True)
        v.addWidget(self.context_label)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.holder = QWidget()
        self.flow = FlowLayout(self.holder)
        self.area.setWidget(self.holder)
        self._form = (None, 0)                           # (list or tile form, view width) last laid out
        self.area.viewport().installEventFilter(self)
        v.addWidget(self.area, 1)
        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.picture = ToolPicture()                     # shown in the list form (a narrow dock)
        d = QHBoxLayout()
        d.addWidget(self.picture)
        d.addWidget(self.detail, 1)
        v.addLayout(d)
        h = QHBoxLayout()
        self.btn_assign = QPushButton("Use for selected step")
        self.fits.toggled.connect(self._apply)
        self.btn_assign.setToolTip("Sets this tool on the step selected in the work tree. A double click on a card "
                                   "does the same.")
        self.assign_reason = QLabel("")                  # why the button is off, in words
        self.count_label = QLabel("")
        h.addWidget(self.btn_assign)
        h.addWidget(self.assign_reason)
        h.addWidget(self.count_label, 1)
        v.addLayout(h)
        self.search.textChanged.connect(self._apply)
        for wdg in (self.op, self.material, self.sort):
            wdg.currentIndexChanged.connect(self._apply)
        for wdg in (self.dmin, self.dmax):
            wdg.valueChanged.connect(self._apply)
        self.btn_assign.clicked.connect(lambda: self._current and self.assign.emit(self._current))
        self.watch = Watcher(self, self._signature, self.refresh)
        # the choice boxes take the width of 8 characters, not of their longest item (a long material name):
        # the tab then fits a narrow dock in the system font; the list of a box shows the names whole
        for cb in self.findChildren(QComboBox):
            cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(8)

    # ------------------------------------------------------------ data
    def _signature(self):
        w = self.window_
        st = w.station
        step = w.current_step()
        return (id(w.tool_lib), len(w.tool_lib), tuple(t.id for t in w.tool_lib), id(st), st.material, st.robot,
                st.cell_io, repr(st.spindle), repr(st.stock), repr(st.tool_extensions), repr(tools_in_use(st)),
                None if getattr(w, "part_tris", None) is None else id(w.part_tris),
                None if step is None else (id(step), step.kind, repr(sorted(step.params.items(), key=str))))

    def refresh(self):
        """Read the window again: the tool library, the station and the selected step."""
        if self.window_ is None:
            return
        self.set_tools(self.window_.tool_lib, Context.of_window(self.window_))

    def set_tools(self, tools, ctx: Context):
        self.tools = list(tools)
        self.ctx = ctx
        self._fill_materials()
        while self.flow.count():
            self.flow.takeAt(0)
        for old in self.cards.values():
            old.setParent(None)
            old.deleteLater()
        self.cards = {}
        used = tools_in_use(ctx.station)
        fits_step = ctx.step is not None and bool(ctx.step.spec.tool_family)
        for t in self.tools:
            c = ToolCard(t, tool_issues(t, ctx), ctx.station, in_use=used.get(str(t.id), ""), step_selected=fits_step)
            c.clicked.connect(self.select)
            c.activated.connect(self._activate)
            c.hovered.connect(self._hovered)
            self.cards[str(t.id)] = c
        if self._current not in self.cards:
            self._current = None
        else:
            self.cards[self._current].set_selected(True)
        self._context_text()
        self._apply()

    def _fill_materials(self):
        keep = self.material.currentData()
        self.material.blockSignals(True)
        self.material.clear()
        self.material.addItem("Any material", "")
        self.material.addItem("Tools for stone", "domain:stone")
        self.material.addItem("Tools for wood", "domain:wood")
        for m in sorted({str(t.material).strip().lower() for t in self.tools if str(t.material).strip()}):
            self.material.addItem("Cutting material: " + m, "cut:" + m)
        i = self.material.findData(keep) if keep else 0
        self.material.setCurrentIndex(max(i, 0))
        self.material.blockSignals(False)

    def _context_text(self):
        ctx = self.ctx
        if ctx is None or ctx.step is None:
            self.context_label.setText("No step is selected. Select a step in the program to see which tools fit it.")
            return
        spec = ctx.step.spec
        if not spec.tool_family:
            self.context_label.setText("Selected step: {}. It takes no tool.".format(spec.label))
            return
        dep = region_depth(ctx)
        self.context_label.setText("Selected step: {}.{}".format(
            ctx.step.title(), "" if dep is None else " It goes {} mm deep ({}).".format(mm_text(dep[0]), dep[1])))

    # ------------------------------------------------------------ filters, sort
    def passes(self, t, ignore_fits: bool = False) -> bool:
        """The filters, as the cards are shown."""
        text = self.search.text().strip().lower()
        if text:
            hay = " ".join([str(t.id), str(t.name), lc.tool_kind_label(t.kind), lc.tool_kind_name(t.kind),
                            str(t.material), str(t.bond)]).lower()
            if any(wd not in hay for wd in text.split()):
                return False
        op = self.op.currentData()
        if op and op not in lc.tool_operations(t.kind):
            return False
        mat = self.material.currentData()
        if mat:
            how, val = str(mat).split(":", 1)
            if how == "domain":
                d = lc.tool_kind_domain(t.kind)
                if d != val and d != "both":
                    return False
            elif str(t.material).strip().lower() != val:
                return False
        D = _f(t, "diameter")
        if self.dmin.value() > 0 and D < self.dmin.value() - 1e-9:
            return False
        if self.dmax.value() > 0 and D > self.dmax.value() + 1e-9:
            return False
        if self.fits.isChecked() and not ignore_fits and not self.cards[str(t.id)].usable():
            return False                     # "Fits this step": the blocked tools are hidden, and counted
        return True

    def visible(self) -> List:
        """The tools shown, in the order shown."""
        vis = [t for t in self.tools if self.passes(t)]
        key = self.sort.currentData()
        if key == "usable":
            vis.sort(key=lambda t: (not self.cards[str(t.id)].usable(), 0))      # stable: library order within
        elif key == "name":
            vis.sort(key=lambda t: str(t.name).lower())
        elif key == "id":
            vis.sort(key=lambda t: str(t.id).lower())
        elif key == "d_up":
            vis.sort(key=lambda t: _f(t, "diameter"))
        elif key == "d_down":
            vis.sort(key=lambda t: -_f(t, "diameter"))
        elif key == "reach":
            vis.sort(key=lambda t: -_f(t, "stickout"))
        elif key == "kind":
            vis.sort(key=lambda t: (lc.tool_kind_label(t.kind), _f(t, "diameter")))
        return vis

    def hidden_blocked(self) -> List:
        """The tools "Fits this step" hides: they pass the other filters and are blocked for the step."""
        if not self.fits.isChecked():
            return []
        return [t for t in self.tools if self.passes(t, ignore_fits=True) and not self.cards[str(t.id)].usable()]

    def compact(self) -> bool:
        """The list form: the view is too narrow for three cards in a row (a docked panel)."""
        return self.area.viewport().width() < 3 * (CARD_W + self.flow.spacing()) + 12

    def _apply(self, *_):
        if self.ctx is None:
            return
        vis = self.visible()
        compact = self.compact()
        self._form = (compact, self.area.viewport().width())
        row_w = max(self.area.viewport().width() - 14, 220)
        while self.flow.count():
            self.flow.takeAt(0)
        shown = set()
        for t in vis:
            c = self.cards[str(t.id)]
            c.set_compact(compact, row_w)
            self.flow.addWidget(c)
            c.show()
            shown.add(str(t.id))
        for tid, c in self.cards.items():
            if tid not in shown:
                c.setParent(self.holder)
                c.hide()
        hid = self.hidden_blocked()
        text = "{:,} of {:,} tools shown.".format(len(vis), len(self.tools))
        if hid:
            text += " {} hidden: {} not fit this step.".format(len(hid), "it does" if len(hid) == 1 else "they do")
        self.count_label.setText(text)
        self.flow.invalidate()
        self.holder.adjustSize()
        self._show_detail()

    def eventFilter(self, obj, e):
        # the view changed its width (the dock was resized, a scroll bar came or went): choose the form again
        if obj is self.area.viewport() and e.type() == QEvent.Resize and \
                (self.compact(), self.area.viewport().width()) != self._form:
            self._apply()
        return False

    # ------------------------------------------------------------ selection and use
    def current(self):
        """The selected tool, or None (the same call as the tool library panel)."""
        return self.cards[self._current].tool if self._current in self.cards else None

    def select(self, tid: str):
        if tid not in self.cards:
            return
        self._current = tid
        for k, c in self.cards.items():
            c.set_selected(k == tid)
        self._show_detail()
        self._sync_library(tid)
        self.selected.emit(tid)

    def _sync_library(self, tid: str):
        """Select the same tool in the tool library table, when it is shown there."""
        panel = getattr(self.window_, "tools_panel", None)
        table = getattr(panel, "table", None)
        if table is None:
            return
        for r in range(table.rowCount()):
            it = table.item(r, 0)
            if it is not None and it.data(Qt.UserRole) == tid:
                table.selectRow(r)
                return

    def _activate(self, tid: str):
        self.select(tid)
        self.assign.emit(tid)

    def _hovered(self, tid):
        self._hover = tid if tid in self.cards else None
        self._show_detail()

    def _show_detail(self):
        """The detail area: the tool under the mouse, else the selected one. In the list form it carries the
        drawn picture."""
        sel = self.cards.get(self._current) if self._current else None
        step = self.window_.current_step() if self.window_ is not None else None
        if sel is None:
            off = "Off: select a tool first."
        elif self.window_ is not None and step is None:
            off = "Off: select a step in the work tree."
        else:
            off = ""
        self.btn_assign.setEnabled(not off)
        self.assign_reason.setText(off)
        self.assign_reason.setVisible(bool(off))
        c = self.cards.get(self._hover) if self._hover else sel
        self.picture.set_card(c)
        # the picture box shows once a tool is selected; it does not come and go with the mouse, so the list
        # above it keeps still
        self.picture.setVisible(bool(self._form[0]) and sel is not None)
        if c is None:
            self.detail.setText("Select a tool to see its picture here." if self._form[0] else "")
            return
        bits = ["<b>{}</b>".format(c.lines["title"]), "{}. {} {}".format(c.lines["kind"], c.lines["size"],
                                                                        c.lines["more"]), c.lines["ops"]]
        bits += [n for n in c.shape.notes]
        bits += [("Blocked. " + b.text) if b.level == "block" else
                 "<span style='color:{}'>Check. {}</span>".format(theme.c("state_check"), b.text) for b in c.badges]
        self.detail.setText("<br>".join(bits))

    def showEvent(self, e):
        super().showEvent(e)
        if self.window_ is not None:
            self.watch.start()

    def hideEvent(self, e):
        super().hideEvent(e)
        self.watch.stop()

    def sizeHint(self):
        return QSize(380, 520)


class ToolPicture(QWidget):
    """The drawn picture of one tool, in the detail area of the list form."""

    def __init__(self, parent=None):
        super().__init__(parent)
        fixed(self, 150, 116)
        self.card: Optional[ToolCard] = None

    def set_card(self, card):
        self.card = card
        self.setAccessibleName("Picture of " + card.lines["title"] if card is not None else "No tool chosen")
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        if self.card is None:
            p.fillRect(self.rect(), role_colour(self.palette(), SHEET))
        else:
            paint_tool(p, QRectF(self.rect()), self.card.shape, dim=not self.card.usable(), pal=self.palette())
        p.end()


def drop_tool_on_item(window, item, tool_id: str) -> bool:
    """A tool card dropped on a work tree item: when the item is a program step, select it and set the tool by the
    tool library's own route (window._assign_tool, which refuses a tool that does not fit). True when the step
    took the tool."""
    step = item.data(0, Qt.UserRole) if item is not None else None
    if not isinstance(step, program.Step):
        return False
    window.tree.setCurrentItem(item)
    window._assign_tool(tool_id)
    return step.params.get("tool") == tool_id


class ToolDrop(QObject):
    """Lets the work tree take a tool card: an event filter on the tree's viewport that handles only drags carrying
    TOOL_MIME and leaves every other drag (palette items, step reordering) to the tree."""

    def __init__(self, window, grid):
        super().__init__(grid)
        self.window_, self.grid = window, grid

    def eventFilter(self, obj, e):
        if e.type() in (QEvent.DragEnter, QEvent.DragMove, QEvent.Drop) and e.mimeData().hasFormat(TOOL_MIME):
            item = self.window_.tree.itemAt(e.position().toPoint())
            on_step = item is not None and isinstance(item.data(0, Qt.UserRole), program.Step)
            if e.type() == QEvent.Drop and on_step:
                drop_tool_on_item(self.window_, item, bytes(e.mimeData().data(TOOL_MIME)).decode())
                self.grid.refresh()
            if on_step or e.type() == QEvent.DragEnter:
                e.setDropAction(Qt.CopyAction)
                e.accept()
            else:
                e.ignore()
            return True
        return False


def attach(window):
    """Add the tool grid to the main window as a tab beside the Objects tabs and return it. The tool library tab
    stays. Calling it again returns the same panel."""
    if getattr(window, "tool_grid", None) is not None:
        return window.tool_grid
    grid = ToolGrid(window)
    grid.drop = ToolDrop(window, grid)                       # a card dragged onto a step assigns the tool
    window.tree.viewport().installEventFilter(grid.drop)
    grid.assign.connect(window._assign_tool)                 # the route of the tool library's own button
    grid.assign.connect(lambda *_: grid.refresh())           # the step changed: judge the tools again
    window.selection_changed.connect(grid.watch.check)
    window.station_changed.connect(grid.watch.check)
    window.add_tab(grid, TAB_TITLE, where="objects")
    window.objects_tabs.setTabToolTip(window.objects_tabs.indexOf(grid),
                                      "The tool library as cards: a picture of each tool from its data, and why a "
                                      "tool does not suit the selected step")
    window.tool_grid = grid
    grid.refresh()
    return grid
