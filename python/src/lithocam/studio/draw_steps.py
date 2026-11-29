# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Catalogue entries of the drawing and chiselling steps (generators in studio/draw_ops.py; docs/DRAWING.md and
docs/CHISEL.md). Kept apart from draw_ops so the catalogue loads without the compiled core.

Pen and chisel numbers in the defaults (press depth, lift, stroke length, attack angle, depth) are EXAMPLE values to
set for the pen, the chisel, the stone and the robot; feeds are 0 (= set on the step: there is no sourced drawing or
chiselling feed in lithocam)."""
from __future__ import annotations

DRAW_IDS = ("draw_svg", "draw_image", "draw_text", "dots_conformal", "chisel")

_SURF = (("region", "Region", "text", "", "xmin,ymin,xmax,ymax mm in plan (empty = every upward face)"),
         ("max_slope_deg", "Faces up within", "float", 80.0, "deg of +z (the surface that is mapped)"))
_PLACE = (("x", "Centre x", "text", "", "mm in plan (empty = the centre of the region or surface)"),
          ("y", "Centre y", "text", "", "mm in plan (empty = the centre of the region or surface)"),
          ("width", "Width", "float", 100.0, "mm on the surface at the centre (0 = as drawn)"),
          ("rotation_deg", "Rotation", "float", 0.0, "deg"),
          ("keep_size", "Size in 3D at the centre", "bool", True, "divide out the map's scale at the centre"))
_PEN = (("press", "Press depth", "float", 1.0, "mm below the surface along the normal (spring-loaded pen; example)"),
        ("lift", "Pen-up height", "float", 5.0, "mm above the surface (example)"),
        ("step", "Sample spacing", "float", 1.0, "mm in 3D"),
        ("link", "Links", "choice:skim|clearance", "skim", "skim: just over the surface; clearance: the plane"),
        ("feed", "Feed", "float", 0.0, "mm/min, required (no sourced drawing feed)"),
        ("spins", "Pen spins tried", "int", 8, "per point (planner; a pen is round)"),
        ("clearance", "Clearance height", "float", 20.0, "mm above stock"),
        ("tolerance", "Path tolerance", "float", 0.02, "mm"))


def draw_steps(StepSpec):
    """The StepSpec entries (category "Drawing" for the pen, "Stone" for the chisel)."""
    return [
        StepSpec("draw_svg", "Draw SVG / DXF (pen)", "Drawing", "Dv", "done", "any",
                 (("file", "File", "text", "", ".svg or .dxf (${LITHOCAM_EXAMPLES} allowed)"),) + _PLACE + _SURF + _PEN,
                 doc="Line work of an SVG (paths, arcs, Beziers, transforms) or a DXF (LINE, LWPOLYLINE, ARC, CIRCLE, "
                     "ELLIPSE, SPLINE) drawn on the surface through its conformal map, the pen along the normal."),
        StepSpec("draw_image", "Draw image: stipple or hatch (pen)", "Drawing", "Di", "done", "any",
                 (("image", "Image", "text", "", "image file, or a height-field .npz (its slope is drawn)"),
                  ("mode", "Mode", "choice:stipple|hatch", "stipple", ""),
                  ("dots", "Dots", "int", 2000, "stipple"), ("iterations", "Lloyd iterations", "int", 30, "stipple"),
                  ("hatch_spacing", "Hatch spacing", "float", 2.0, "mm"),
                  ("levels", "Hatch levels", "text", "0.2,0.4,0.6,0.8", "darkness thresholds, one family each"),
                  ("invert", "Invert", "bool", False, "light = dense"), ("gamma", "Gamma", "float", 1.0, ""),
                  ("seed", "Seed", "int", 0, "")) + _PLACE + _SURF + _PEN,
                 doc="An image as weighted Voronoi stipple dots (Secord 2002) or as cross-hatching, drawn on the "
                     "surface."),
        StepSpec("draw_text", "Draw text (single-stroke font)", "Drawing", "Dt", "done", "any",
                 (("text", "Text", "text", "", "use \\n for a new line"),
                  ("height_mm", "Cap height", "float", 10.0, "mm"),
                  ("font", "Font", "choice:futural|rowmans", "futural", "Hershey (drawing/data/HERSHEY_NOTICE.txt)"),
                  ("align", "Align", "choice:centre|left|right", "centre", ""),
                  ("tracking", "Letter spacing", "float", 0.0, "x cap height")) +
                 tuple(q for q in _PLACE if q[0] not in ("width",)) + _SURF + _PEN,
                 doc="Single-stroke Hershey lettering drawn on the surface."),
        StepSpec("dots_conformal", "Dots evenly spaced on the surface", "Drawing", "D:", "done", "any",
                 (("spacing", "Dot spacing", "float", 8.0, "mm in 3D"),
                  ("count", "Dots", "int", 0, "0 = from the area and the spacing"),
                  ("image", "Density image", "text", "", "optional image or height-field .npz"),
                  ("invert", "Invert", "bool", False, ""),
                  ("corrected", "Correct the map's area change", "bool", True, "off only to compare"),
                  ("iterations", "Lloyd iterations", "int", 40, ""), ("seed", "Seed", "int", 0, "")) +
                 _SURF + _PEN,
                 doc="A dot pattern spread by weighted Lloyd relaxation in the conformal map's plane with the density "
                     "times the map's area factor, so the dots are evenly spaced in 3D; each dot is a pen dab."),
        StepSpec("chisel", "Pneumatic chisel texture", "Stone", "Ch", "done", "texture",
                 (("chisel_type", "Chisel", "choice:tool|point|tooth|flat", "tool", "tool = the tool's profile"),
                  ("blade_width", "Blade width", "float", 0.0, "mm (0 = the tool's kerf, else an example value)"),
                  ("teeth", "Teeth", "int", 0, "tooth chisel (0 = the tool's, else an example value)"),
                  ("half_angle_deg", "Half wedge angle", "float", 0.0, "deg (0 = the tool's tip angle / 2)"),
                  ("stroke_length", "Stroke length", "float", 25.0, "mm (example)"),
                  ("spacing", "Row spacing", "float", 10.0, "mm (example)"),
                  ("gap", "Gap between strokes", "float", 5.0, "mm (example)"),
                  ("direction_deg", "Stroke direction", "float", 90.0, "deg in plan (90 = along y)"),
                  ("stagger", "Stagger rows", "bool", True, ""),
                  ("attack_deg", "Attack angle", "float", 30.0, "deg between the chisel and the surface (example)"),
                  ("depth", "Depth", "float", 2.0, "mm below the surface (example)"),
                  ("lift", "Retract", "float", 5.0, "mm clear of the surface"),
                  ("step", "Sample spacing", "float", 1.0, "mm"),
                  ("margin", "Margin", "float", 0.0, "mm inside the region"),
                  ("region", "Region", "text", "", "xmin,ymin,xmax,ymax mm in plan (empty = every upward face)"),
                  ("max_slope_deg", "Faces up within", "float", 30.0, "deg of +z"),
                  ("link", "Links", "choice:skim|clearance", "skim", ""),
                  ("feed", "Feed", "float", 0.0, "mm/min, required (no sourced chiselling feed)"),
                  ("spins", "Spins tried", "int", 1, "1 keeps the blade on the tool x axis (spin 0)"),
                  ("clearance", "Clearance height", "float", 20.0, "mm above stock"),
                  ("tolerance", "Path tolerance", "float", 0.02, "mm")),
                 doc="Strokes of a point, tooth or flat chisel driven by a pneumatic hammer, at an attack angle to the "
                     "surface, in staggered rows (lithocam.chisel). The stock simulation sweeps the chisel solid "
                     "stroke by stroke; forces are not computed (no sourced constants)."),
    ]
