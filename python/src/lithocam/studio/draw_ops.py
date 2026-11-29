# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Studio steps for pen drawing and chiselling on a surface (docs/DRAWING.md, docs/CHISEL.md):

  draw_svg        SVG or DXF line work (lithocam.drawing.svg, .dxf)
  draw_image      an image as stipple dots (weighted Voronoi) or hatching
  draw_text       single-stroke text in a Hershey font
  dots_conformal  dots evenly spaced in 3D (the conformal map's area change divided out), optionally image weighted
  chisel          pneumatic chisel strokes (point, tooth, flat) at an attack angle

Every generator follows the cam.py contract f(tris, mesh, tool, stock, **params) -> moves (kind, tip point mm in the
part frame, tool axis) and registers itself in cam.GENERATORS (cam.py imports this module last). The surface is the
part's faces that look up (normal within max_slope_deg of +z) inside the plan region, mapped to the plane by LSCM
(lithocam.conformal; the C++ core when the module has it, else numpy). The map is cached per part and region.
Placement: x, y are the drawing centre in plan mm (taken to uv through the face under the point); the uv plane is
turned and moved to match the plan, so the drawing reads in plan directions.

STEP_DRIVE tells studio.program which process each step runs: a pen has no spindle and no water; a pneumatic chisel
posts its air valve as a comment (no cell I/O output is defined for it yet). REPORTS holds the numbers of the last
call per step: dots placed and requested, 3D spacing statistics, map distortion, strokes, off-surface samples.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, List

import numpy as np

from .. import chisel as CH
from .. import conformal as CF
from ..drawing import Drawing
from ..drawing import surface as DS
from . import cam

REPORTS: Dict[str, dict] = {}
_CACHE: Dict[str, object] = {}
_CACHE_MAX = 8
STEP_DRIVE = {"draw_svg": "pen", "draw_image": "pen", "draw_text": "pen", "dots_conformal": "pen",
              "chisel": "chisel"}
REPO = Path(__file__).resolve().parents[4]


def _key(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(np.ascontiguousarray(p).tobytes())
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


def _cached(key, fn):
    if key not in _CACHE:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = fn()
    return _CACHE[key]


def resolve_path(p) -> Path:
    """A file named by a step: ${LITHOCAM_EXAMPLES} (the repo's examples folder) and ${LITHOCAM_DATA} (the statue
    data cache) are expanded; a relative path is tried in the working directory, then examples/data."""
    s = str(p or "").strip()
    if not s:
        raise ValueError("no file given")
    s = s.replace("${LITHOCAM_EXAMPLES}", str(REPO / "examples"))
    if "${LITHOCAM_DATA}" in s:
        from ..statue import expand_data_path
        s = expand_data_path(s)
    q = Path(os.path.expanduser(s))
    for c in (q, REPO / "examples" / "data" / q, REPO / "examples" / q):
        if c.exists():
            return c
    raise ValueError("file not found: {}".format(s))


def parse_region(text):
    """'xmin,ymin,xmax,ymax' (mm, plan) or empty -> None."""
    if text is None or not str(text).strip():
        return None
    v = [float(x) for x in str(text).replace(";", ",").split(",") if x.strip()]
    if len(v) != 4 or v[2] <= v[0] or v[3] <= v[1]:
        raise ValueError("region is 'xmin,ymin,xmax,ymax' mm with min < max")
    return v


def surface_map(tris, region=None, max_slope_deg: float = 80.0, backend: str = "auto") -> CF.ConformalMap:
    """Conformal map of the part's upward faces in the plan region (cached)."""
    T = np.asarray(tris, float).reshape(-1, 3, 3)
    reg = parse_region(region) if isinstance(region, (str, type(None))) else list(region)
    k = _key("map", T, reg, float(max_slope_deg), backend)

    def run():
        nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        ln = np.linalg.norm(nrm, axis=1)
        up = nrm[:, 2] >= math.cos(math.radians(float(max_slope_deg))) * np.where(ln > 0, ln, 1) - 1e-12
        up &= ln > 0
        if reg is not None:
            c = T.mean(1)
            up &= (c[:, 0] >= reg[0]) & (c[:, 0] <= reg[2]) & (c[:, 1] >= reg[1]) & (c[:, 1] <= reg[3])
        if not up.any():
            raise ValueError("no upward faces in the region")
        return CF.ConformalMap.from_tris(T, up, backend=backend, tol=1e-8)
    return _cached(k, run)


def _centre_uv(cmap, x, y, region):
    if x is None or y is None or str(x).strip() == "" or str(y).strip() == "":
        reg = parse_region(region)
        if reg is None:
            return cmap.uv[cmap.F].reshape(-1, 2).mean(0)
        x, y = (reg[0] + reg[2]) / 2, (reg[1] + reg[3]) / 2
    uv = cmap.uv_of_plan([[float(x), float(y)]])[0]
    if not np.all(np.isfinite(uv)):
        raise ValueError("the drawing centre ({:g}, {:g}) mm is not over the mapped surface".format(float(x),
                                                                                                    float(y)))
    return uv


def _skim(cmap, p):
    return DS.HeightSkim(cmap.V, cmap.F, max(float(p.get("step", 1.0)) * 2, 2.0),
                         float(p.get("holder_radius", 0.0) or 0.0))


def _pen(kind, tris, stock, drawing: Drawing, p, dots=None) -> List[tuple]:
    """Moves of a drawing laid out in plan-aligned uv around the step's centre."""
    cmap = surface_map(tris, p.get("region", ""), float(p.get("max_slope_deg", 80.0)))
    c = _centre_uv(cmap, p.get("x"), p.get("y"), p.get("region", ""))
    placed, s = DS.place(cmap, drawing, c, float(p.get("width", 0.0) or 0.0), float(p.get("height_mm", 0.0) or 0.0),
                         float(p.get("rotation_deg", 0.0) or 0.0), bool(p.get("keep_size", True)))
    step = max(float(p.get("step", 1.0) or 1.0), 0.05)
    m = DS.map_drawing(cmap, placed, step)
    if dots is not None:
        m["dots"] = dots
    clear_z = float(stock["zmax"]) + float(p.get("clearance", 20.0)) if p.get("link", "skim") == "clearance" else 0.0
    moves, rep = DS.pen_moves(m["strokes"], m["dots"], float(p.get("press", 1.0)), float(p.get("lift", 5.0)),
                              _skim(cmap, p), clear_z)
    face, _ = cmap.locate(np.concatenate([q for q in placed.paths] + [placed.dots]) if (placed.paths or
                                                                                          len(placed.dots)) else
                          np.zeros((0, 2)))
    sc = cmap.scale[face[face >= 0]] if len(face) else np.zeros(0)
    REPORTS[kind] = dict(REPORTS.get(kind, {}), strokes=rep.strokes, dots=rep.dots, draw_mm=round(rep.draw_mm, 1),
                         link_mm=round(rep.link_mm, 1), raised_links=rep.raised_links, off_chart_samples=m["off_chart"],
                         scale_at_centre=round(s, 4),
                         scale_range=[round(float(sc.min()), 4), round(float(sc.max()), 4)] if len(sc) else None,
                         map=cmap.summary(), notes=list(drawing.notes), moves=len(moves))
    return moves


# ---------------------------------------------------------------- generators

def draw_svg(tris, mesh, tool, stock, file="", tolerance=0.05, **p):
    """Line work of an SVG or DXF file drawn on the surface with the pen."""
    from ..drawing import dxf, svg
    f = resolve_path(file)
    tol = max(float(tolerance or 0.05), 0.005)
    d = dxf.read_dxf(f, tol) if f.suffix.lower() == ".dxf" else svg.read_svg(f, tol)
    if not d.paths:
        raise ValueError("{}: nothing to draw ({})".format(f.name, "; ".join(d.notes) or "no shapes"))
    return _pen("draw_svg", tris, stock, d, p)


def image_darkness(path, invert=False, max_side=400) -> np.ndarray:
    """Darkness raster (rows from the bottom up) of an image file, or of a height-field .npz (lithocam.studio.cam
    format): there the darkness is the slope magnitude, normalised, so the carving's edges come out dark."""
    f = resolve_path(path)
    if f.suffix.lower() == ".npz":
        H, meta = cam.load_heightfield(f)
        st = max(int(math.ceil(max(H.shape) / max_side)), 1)
        H = H[::st, ::st]
        px = float(meta["width_mm"]) / max(H.shape[1] - 1, 1)
        gy, gx = np.gradient(H, px)
        D = np.hypot(gx, gy)
        D = D / max(float(np.percentile(D, 99)), 1e-12)
        D = np.clip(D, 0, 1)
        return 1 - D if invert else D
    from ..drawing.stipple import load_image
    return load_image(f, invert, max_side)


def draw_image(tris, mesh, tool, stock, image="", mode="stipple", dots=2000, hatch_spacing=2.0, levels="0.2,0.4,0.6,0.8",
               invert=False, gamma=1.0, iterations=30, seed=0, **p):
    """An image (or a height-field .npz) as stipple dots or hatching, `width` mm wide on the surface."""
    from ..drawing import hatch, stipple
    D = image_darkness(image, bool(invert))
    width = float(p.get("width", 0.0) or 0.0) or 100.0
    if mode == "stipple":
        P, info = stipple.stipple(D, int(dots), width, int(iterations), int(seed), gamma=float(gamma))
        d = Drawing([], P, ["stipple: {} dots, {} Lloyd iterations".format(len(P), info["iterations"])])
    elif mode == "hatch":
        lv = [float(x) for x in str(levels).split(",") if x.strip()]
        d = Drawing(hatch.hatch_image(np.clip(D, 0, 1) ** float(gamma), width, float(hatch_spacing), lv), np.zeros((0, 2)),
                    ["hatch: {} levels".format(len(lv))])
    else:
        raise ValueError("mode is stipple or hatch")
    # the image is laid out at `width` already: keep that scale (place() scales it to the same width again)
    return _pen("draw_image", tris, stock, d, dict(p, width=width))


def draw_text(tris, mesh, tool, stock, text="", font="futural", height_mm=10.0, align="centre", tracking=0.0, **p):
    """Single-stroke text (Hershey font) drawn on the surface; height_mm is the cap height."""
    from ..drawing.text import text_strokes
    if not str(text).strip():
        raise ValueError("draw_text needs text")
    d = Drawing(text_strokes(str(text), float(height_mm), str(font), float(tracking), align=str(align)))
    q = dict(p)
    q.pop("width", None)
    return _pen("draw_text", tris, stock, d, dict(q, width=0.0, height_mm=0.0))


def dots_conformal(tris, mesh, tool, stock, spacing=8.0, count=0, image="", invert=False, corrected=True,
                   iterations=40, seed=0, **p):
    """Dots evenly spaced in 3D over the region (the map's area change divided out), weighted by an image when one
    is given; the report has the requested and placed counts and the 3D spacing statistics."""
    cmap = surface_map(tris, p.get("region", ""), float(p.get("max_slope_deg", 80.0)))
    dens = None
    if str(image or "").strip():
        D = image_darkness(image, bool(invert))
        lo, hi = cmap.uv.min(0), cmap.uv.max(0)

        def dens(C, D=D, lo=lo, hi=hi):
            ri = np.clip(((C[:, 1] - lo[1]) / (hi[1] - lo[1]) * D.shape[0]).astype(int), 0, D.shape[0] - 1)
            ci = np.clip(((C[:, 0] - lo[0]) / (hi[0] - lo[0]) * D.shape[1]).astype(int), 0, D.shape[1] - 1)
            return D[ri, ci]
    r = DS.dots_on_surface(cmap, float(spacing), None, dens, int(count), bool(corrected), int(iterations), int(seed))
    st = DS.dot_spacing_stats(r["X"])
    REPORTS["dots_conformal"] = {"requested": r["requested"], "placed": r["placed"], "area_mm2": round(r["area_mm2"], 1),
                                 "spacing_mm": float(spacing), "nn_mean_mm": round(st.get("mean", 0.0), 3),
                                 "nn_cv": round(st.get("cv", 0.0), 4), "corrected": bool(corrected)}
    return _pen("dots_conformal", tris, stock, Drawing(), p, dots=(r["X"], r["N"]))


def chisel(tris, mesh, tool, stock, chisel_type="tool", blade_width=0.0, teeth=0, half_angle_deg=0.0,
           stroke_length=25.0, spacing=10.0, gap=5.0, direction_deg=90.0, stagger=True, attack_deg=30.0, depth=2.0,
           lift=5.0, step=1.0, region="", max_slope_deg=30.0, margin=0.0, **p):
    """Pneumatic chisel strokes over the region of the surface (lithocam.chisel)."""
    spec = CH.spec_from_tool(tool, "" if chisel_type in ("", "tool") else str(chisel_type), float(blade_width),
                             int(teeth), float(half_angle_deg))
    cmap = surface_map(tris, region, float(max_slope_deg))
    lo, hi = cmap.uv.min(0), cmap.uv.max(0)
    strokes, info = CH.strokes_on_map(cmap, (lo[0], lo[1], hi[0], hi[1]), float(stroke_length), float(spacing),
                                      float(gap), float(direction_deg), bool(stagger), float(attack_deg),
                                      float(depth), float(step), float(margin))
    clear_z = float(stock["zmax"]) + float(p.get("clearance", 20.0)) if p.get("link", "skim") == "clearance" else 0.0
    moves = CH.stroke_moves(strokes, float(lift), DS.HeightSkim(cmap.V, cmap.F, max(2 * float(step), 2.0)), clear_z)
    warn = ""
    if spec.kind != "point" and abs(math.remainder(float(direction_deg) - 90.0, 180.0)) > 1.0:
        warn = ("the blade follows the tool x axis of the posted pose (spin 0 lies along the work x axis); strokes "
                "along the work y axis (direction 90 deg) keep it across the stroke")
    REPORTS["chisel"] = dict(info, chisel=spec.kind, width_mm=spec.width, teeth=spec.teeth,
                             half_angle_deg=spec.half_angle_deg, spec_source=spec.source, map=cmap.summary(),
                             moves=len(moves), warning=warn)
    return moves


GENERATORS = {"draw_svg": draw_svg, "draw_image": draw_image, "draw_text": draw_text,
              "dots_conformal": dots_conformal, "chisel": chisel}

cam.GENERATORS.update(GENERATORS)


def pen_tool(lc, tid: str = "PEN1", line_width: float = 0.5, stickout: float = 60.0, travel: float = 0.0):
    """A pen as a library tool. lithocam's tool kinds have no pen: it is stored as a drag tool (kind knife) with
    profile 'pen'; kerf = line width, stickout = the pen tip out of the holder, stroke = the spring travel (0 = not
    stated). The stock simulation has no removal model for it, so a pen removes nothing."""
    t = lc.Tool()
    t.id, t.name, t.kind = tid, "Spring-loaded pen, {:g} mm line (example)".format(line_width), lc.ToolKind.Knife
    t.profile, t.kerf, t.stickout, t.stroke = "pen", float(line_width), float(stickout), float(travel)
    t.source = "example"
    return t


def chisel_tool(lc, tid: str, kind: str, width: float = 0.0, teeth: int = 0, included_deg: float = 0.0,
                length: float = 0.0, stickout: float = 120.0):
    """A pneumatic chisel as a library tool (kind chisel): profile point / tooth / flat, kerf = edge width, flutes =
    teeth, tip_angle = included angle, flute_length = cutting length. Example values unless given."""
    ex = CH.example_spec(kind)
    t = lc.Tool()
    t.id, t.kind, t.profile = tid, lc.ToolKind.Chisel, kind
    t.name = "Pneumatic {} chisel (example)".format(kind)
    t.kerf = float(width or ex.width)
    t.flutes = int(teeth or ex.teeth)
    t.tip_angle = float(included_deg or 2 * ex.half_angle_deg)
    t.flute_length = float(length or ex.length)
    t.stickout = float(stickout)
    t.source = "example"
    return t
