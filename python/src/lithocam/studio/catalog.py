# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Catalogue of program steps for the studio palette: robot instructions and machining operations,
stone operations first. Status follows docs/OPERATIONS.md:

  done      the studio generates a path for it now;
  partial   the kernel exists, the studio keeps the step and posts a comment until its generator lands;
  planned   listed so programs can be laid out now; posts a comment.

`tool_family` is the operation family used to filter the tool library (lithocam tool_operations).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from . import theme

# (key, label, kind, default, unit). kind: "float", "int", "bool", "text", "choice:a|b|c", "tool", "joints", "pose",
# "selection" (the name of a saved selection of the station)
Param = Tuple[str, str, str, object, str]


@dataclass(frozen=True)
class StepSpec:
    id: str
    label: str
    category: str
    glyph: str                    # short text drawn on the icon
    status: str = "planned"
    tool_family: str = ""         # "" = no tool
    params: Tuple[Param, ...] = field(default_factory=tuple)
    doc: str = ""


CATEGORIES: List[Tuple[str, str]] = [   # (name, colour of the light look; studio.theme holds both looks)
    (name, theme.TOKENS[theme.CATEGORY_TOKEN[name]][0])
    for name in ("Robot", "Setup", "Stone", "2.5-axis", "3-axis", "5-axis", "Holes", "Finishing",
                 "Printing",      # robot extrusion printing (studio/print_ops.py, docs/PRINTING.md)
                 "Drawing")       # pen drawing on a surface (studio/draw_ops.py, docs/DRAWING.md)
]

_CUT = (("stepdown", "Step-down", "float", 5.0, "mm"), ("stepover", "Stepover", "float", 4.0, "mm"),
        ("allowance", "Stock to leave", "float", 0.0, "mm"), ("feed", "Feed", "float", 0.0, "mm/min (0 = tool)"),
        ("rpm", "Spindle", "float", 0.0, "rev/min (0 = tool)"))
_LINK = (("clearance", "Clearance height", "float", 20.0, "mm above stock"),
         ("tolerance", "Path tolerance", "float", 0.01, "mm"))
# how a pass enters the stone (cam.Entry): plunge, a ramp along the pass, or a helix; the ramp angle, helix radius and
# helix pitch are example values, to be set for the tool and the stone
_ENTRY = (("entry", "Entry", "choice:plunge|ramp|helix", "plunge", "plunge: vertical; ramp: along the pass; helix: a circle"),
          ("ramp_angle", "Ramp angle", "float", 3.0, "deg (ramp entry; an example value)"),
          ("helix_radius", "Helix radius", "float", 0.0, "mm, 0 = the tool radius (helix entry)"),
          ("helix_pitch", "Helix pitch", "float", 1.0, "mm per turn at most (helix entry; an example value)"))

STEPS: List[StepSpec] = [
    # ---------------------------------------------------------------- robot instructions
    StepSpec("movej", "Joint move", "Robot", "J", "done",
             params=(("target", "Target", "target", "", "name; overrides joints"),
                     ("joints", "Joints", "joints", None, "deg"), ("speed", "Speed", "float", 50.0, "% of max"))),
    StepSpec("movel", "Linear move", "Robot", "L", "done",
             params=(("target", "Target", "target", "", "name; overrides pose"),
                     ("pose", "TCP pose", "pose", None, "mm, deg"), ("speed", "Speed", "float", 100.0, "mm/s"),
                     ("blend", "Blend radius", "float", 0.0, "mm"))),
    StepSpec("set_tool", "Set tool", "Robot", "T", "done", "any", params=(("tool", "Tool", "tool", "", ""),)),
    StepSpec("set_frame", "Set reference", "Robot", "F", "partial",
             params=(("frame", "Frame", "choice:work|base", "work", ""),)),
    StepSpec("speed", "Set speed", "Robot", "v", "done",
             params=(("linear", "Linear", "float", 100.0, "mm/s"), ("joint", "Joint", "float", 50.0, "%"))),
    StepSpec("pause", "Pause", "Robot", "||", "done", params=(("seconds", "Seconds (-1 = wait)", "float", -1.0, "s"),)),
    StepSpec("io", "Set / wait I/O", "Robot", "IO", "done",
             params=(("mode", "Mode", "choice:set|wait", "set", ""), ("port", "Port", "int", 0, ""),
                     ("value", "Value", "bool", True, ""))),
    StepSpec("gripper", "Gripper", "Robot", "G", "partial",
             params=(("width", "Width", "float", 80.0, "mm"), ("force", "Force", "float", 40.0, "N"))),
    StepSpec("call", "Program call", "Robot", "()", "partial", params=(("name", "Program", "text", "", ""),)),
    StepSpec("comment", "Comment", "Robot", "#", "done", params=(("text", "Text", "text", "", ""),)),
    # ---------------------------------------------------------------- setup
    StepSpec("setup", "Setup: work frame and stock", "Setup", "S", "done",
             params=(("stock_margin", "Stock margin", "float", 5.0, "mm"), ("yaw", "Turntable", "float", 0.0, "deg"),
                     ("tilt", "Tool tilt (3+2)", "float", 0.0, "deg about the table x axis"))),
    StepSpec("tool_change", "Tool change", "Setup", "TC", "done", "any", params=(("tool", "Tool", "tool", "", ""),)),
    # ---------------------------------------------------------------- stone (the niche, first)
    StepSpec("wire_ruled", "Diamond wire: ruled surface", "Stone", "W", "done", "wire_cut",
             params=(("feed", "Feed", "float", 0.0, "mm/min across the stone (0 = tool)"),
                     ("faces", "Faces", "text", "all", "all, or face indices 1,4,7"),
                     ("rolls", "Wire rolls tried", "text", ",".join(str(a) for a in range(-90, 91, 10)), "deg"),
                     ("max_step_deg", "Largest joint step between rulings", "float", 30.0, "deg"),
                     ("lead", "Lead-in and lead-out rulings", "bool", True, ""),
                     ("lead_clearance_mm", "Lead-in/out outside the stock", "float", 0.0,
                      "mm; a wire_saw end-effector station only (0 = not set: the step is refused, no default)"),
                     ("retract_mm", "Approach and retract distance", "float", 0.0,
                      "mm; a wire_saw end-effector station only (0 = not set: the step is refused, no default)"),
                     ("auto_table", "Turn the table to face each face", "bool", True, ""),
                     ("table_window_deg", "Table window (E1)", "float", 30.0,
                      "deg either side of the facing angle; the table driven as E1 only"),
                     ("table_step_deg", "Table angle step (E1)", "float", 10.0,
                      "deg between candidate table angles; E1 only"),
                     ("table_weight", "Table step weight (E1)", "float", 0.1,
                      "cost of a table step relative to an arm joint step of the same angle; E1 only"),
                     ("secure_pieces", "Freed-piece stops", "choice:auto|always|never", "auto",
                      "auto: stops where a freed piece tips, falls, closes the kerf or meets the robot (lithocam.offcut)"),
                     ("wedge_at", "Wedge stop at", "float", 70.0, "% of the cut length (0 = off)"),
                     ("piece_mass_limit_kg", "Piece mass limit", "float", 0.0,
                      "kg; a heavier freed piece refuses posting (0 = no limit; there is no sourced default)"),
                     ("remove_pieces", "Stop to remove freed pieces", "bool", True, "after the cut that frees them")),
             doc="Sweeps the diamond wire over the part's ruled faces (Station.ruled_path, from lithocam.ruled). "
                 "Freed pieces are checked (lithocam.offcut) and get operator stops: wedges, securing, removal."),
    StepSpec("wire_planar", "Diamond wire: planar cut", "Stone", "W|", "partial", "wire_cut"),
    StepSpec("disc_cut", "Disc saw: profile with kerf", "Stone", "D", "done", "disc_cut",
             (("outline", "Outline", "text", "", "x,y; x,y; ... mm, CCW, work frame (empty = stock box)"),
              ("depth", "Depth", "float", 0.0, "mm along the blade (0 = through)"),
              ("stepdown", "Step-down", "float", 10.0, "mm"),
              ("bevel", "Bevel", "text", "0", "deg, one value or one per edge"),
              ("flange_diameter", "Flange diameter", "float", 100.0, "mm"),
              ("feed", "Feed", "float", 0.0, "mm/min (0 = tool / cutting data)"),
              ("rpm", "Spindle", "float", 0.0, "rev/min (0 = tool / cutting data)"),
              ("spins", "Blade spins tried", "int", 8, "per point (planner)"),
              ("approach_deg", "Arm approach from vertical", "float", 45.0, "deg (angle head only)")),
             doc="Kerf-compensated saw cuts around a part outline (lithocam.discsaw): the blade's part-side face on "
                 "each edge, full depth into convex corners, stops short of reflex corners and reports the uncut "
                 "wedge."),
    StepSpec("disc_comb", "Disc saw: comb roughing", "Stone", "Dc", "done", "disc_cut",
             (("region", "Region", "text", "", "x,y; x,y; ... mm, CCW, work frame"),
              ("pitch", "Pitch", "float", 15.0, "mm"), ("depth", "Depth", "float", 10.0, "mm"),
              ("stepdown", "Step-down", "float", 5.0, "mm"), ("angle", "Angle", "float", 0.0, "deg"),
              ("cross_angle", "Cross angle", "text", "", "deg, empty = none"),
              ("flange_diameter", "Flange diameter", "float", 40.0, "mm"),
              ("feed", "Feed", "float", 0.0, "mm/min (0 = tool / cutting data)"),
              ("rpm", "Spindle", "float", 0.0, "rev/min (0 = tool / cutting data)"),
              ("spins", "Blade spins tried", "int", 8, "per point (planner)"),
              ("approach_deg", "Arm approach from vertical", "float", 45.0, "deg (angle head only)")),
             doc="Parallel saw kerfs across a region (and an optional cross pass) to break out stone before "
                 "finishing."),
    StepSpec("disc_ruled", "Disc saw: ruled faces", "Stone", "Dr", "done", "disc_cut",
             (("faces", "Faces", "text", "all", "all, or face indices 1,4,7 of Station.ruled_path"),
              ("labels", "Face labels", "text", "", "labels of the faces to cut, e.g. wire, flank (empty = all)"),
              ("tol", "Left-over stock allowed", "float", 0.5, "mm between the flat blade and the face"),
              ("intrusion_tol", "Intrusion allowed", "float", 0.0, "mm into the part (0 = none)"),
              ("depth", "Depth", "float", 0.0, "mm along the blade (0 = the deepest safe pass of each ruling)"),
              ("stepdown", "Step-down", "float", 10.0, "mm"),
              ("flange_diameter", "Flange diameter", "float", 100.0, "mm"),
              ("feed", "Feed", "float", 0.0, "mm/min (0 = tool / cutting data)"),
              ("rpm", "Spindle", "float", 0.0, "rev/min (0 = tool / cutting data)"),
              ("spins", "Blade spins tried", "int", 8, "per point (planner)"),
              ("approach_deg", "Arm approach from vertical", "float", 45.0, "deg (angle head only)")),
             doc="Saw cuts along the rulings of the part's ruled faces (lithocam.discsaw.ruled_disc_cuts). The log "
                 "says per face how many rulings can be cut, the depth, the twist and the tilt; a ruling that cannot "
                 "be cut is left out with its reason. The blade spin is chosen by the planner."),
    StepSpec("edge_profile", "Edge profile wheel", "Stone", "E", "planned", "edge_profile", _LINK),
    StepSpec("bush_hammer", "Bush-hammer texture", "Stone", "BH", "planned", "texture"),
    StepSpec("split", "Split (plug and feather)", "Stone", "Sp", "planned", "split"),
    StepSpec("waterjet", "Waterjet cut", "Stone", "WJ", "planned", "jet_cut"),
    StepSpec("calibrate", "Calibrate slab", "Stone", "Ca", "planned", "calibrate", _CUT + _LINK),
    # ---------------------------------------------------------------- 2.5-axis
    StepSpec("face", "Face", "2.5-axis", "Fa", "done", "face",
             # stepover 0 is cam.face's automatic value (0.7 x the tool diameter; the example stations use it)
             (("depth", "Depth", "float", 1.0, "mm"),) + tuple(
                 ("stepover", "Stepover", "float", 4.0, "mm, 0 = 0.7 x the tool diameter") if p[0] == "stepover" else p
                 for p in _CUT) + _ENTRY + _LINK,
             doc="Zig-zag at the stock top minus the depth. The entry is a plunge, a ramp or a helix."),
    StepSpec("profile", "Profile (2D contour)", "2.5-axis", "Pr", "partial", "profile", _CUT + _LINK),
    StepSpec("pocket", "Pocket", "2.5-axis", "Pk", "partial", "pocket", _CUT + _LINK),
    StepSpec("slot", "Slot", "2.5-axis", "Sl", "planned", "slot", _CUT + _LINK),
    StepSpec("chamfer", "Chamfer", "2.5-axis", "Ch", "done", "chamfer",
             (("width", "Chamfer width", "float", 0.0, "mm on the top face, required; at most the tool radius"),
              ("paths", "Edges", "text", "", "x,y; x,y | x,y; ... mm (empty = the outline of the part's highest flat top; "
                                            "auto = every detected top edge, lithocam.edgedetect)"),
              ("max_slope_deg", "Flat top within", "float", 1.0, "deg of +z (the outline search)"),
              ("step", "Sample spacing", "float", 0.5, "mm"),
              ("feed", "Feed", "float", 0.0, "mm/min (0 = tool / cutting data)"),
              ("rpm", "Spindle", "float", 0.0, "rev/min (0 = tool / cutting data)")) + _LINK,
             doc="A V-bit or chamfer bit runs along the top edge of the part (or the edges you give) at the chamfer "
                 "width; the tip sits on the wall below the edge. Given edges follow a non-flat top."),
    StepSpec("engrave", "Engrave / lettering", "2.5-axis", "En", "done", "engrave",
             (("paths", "Paths", "text", "", "x,y; x,y | x,y; ... mm, polylines separated by |"),
              ("width", "Groove width", "float", 0.0, "mm at the surface; sets the depth from the V angle (0 = use depth)"),
              ("depth", "Depth", "float", 0.0, "mm below the top surface (used when the width is 0)"),
              ("text", "Text", "text", "", "not read by the step: Session.engrave_text(TEXT, height) gives the paths (Hershey single-stroke fonts)"),
              ("step", "Sample spacing", "float", 0.5, "mm"),
              ("feed", "Feed", "float", 0.0, "mm/min (0 = tool / cutting data)"),
              ("rpm", "Spindle", "float", 0.0, "rev/min (0 = tool / cutting data)")) + _LINK,
             doc="V-bit engraving along polylines. The tip follows the part's top surface at the depth, or at the "
                 "depth that gives the groove width. Letters: Session.engrave_text gives the strokes of a Hershey "
                 "single-stroke font as paths."),
    StepSpec("flat_land", "Flat lands (horizontal areas)", "2.5-axis", "FL", "done", "pocket",
             (("max_slope_deg", "Flat within", "float", 1.0, "deg of +z"),
              ("stepover", "Stepover", "float", 0.0, "mm, 0 = 0.7 x the tool diameter"),
              ("allowance", "Stock to leave", "float", 0.0, "mm"),
              ("cell", "Grid cell", "float", 0.0, "mm, 0 = from the tool"),
              ("feed", "Feed", "float", 0.0, "mm/min (0 = tool / cutting data)"),
              ("rpm", "Spindle", "float", 0.0, "rev/min (0 = tool / cutting data)")) + _ENTRY + _LINK,
             doc="Finishes the horizontal faces of the part with a flat or bull end mill: a zig-zag at the height of "
                 "each land, highest first. The tool stays a radius from walls that rise above the land and may "
                 "overhang an open edge."),
    StepSpec("adaptive", "Adaptive clearing", "2.5-axis", "Ad", "planned", "pocket", _CUT + _LINK),
    # ---------------------------------------------------------------- 3-axis
    StepSpec("rough_plane", "Plane roughing (z-level)", "3-axis", "R", "done", "raster", _CUT + _ENTRY + _LINK,
             doc="Z-level roughing over the stock. The entry is a plunge, a ramp or a helix."),
    StepSpec("raster", "Raster finishing", "3-axis", "Ra", "done", "raster",
             (("stepover", "Stepover", "float", 2.0, "mm"), ("scallop", "Scallop (ball)", "float", 0.0, "mm, 0 = off"),
              ("allowance", "Stock to leave", "float", 0.0, "mm"), ("feed", "Feed", "float", 0.0, "mm/min"),
              ("rpm", "Spindle", "float", 0.0, "rev/min"), ("boundary", "Boundary", "text", "", "xmin,ymin,xmax,ymax mm, or a polygon x,y; x,y; x,y (empty = whole part)")) + _LINK),
    StepSpec("waterline", "Waterline", "3-axis", "Wl", "done", "waterline",
             (("stepdown", "Step-down", "float", 1.0, "mm between levels"),
              ("allowance", "Stock to leave", "float", 0.0, "mm"),
              ("direction", "Direction", "choice:climb|conventional", "climb", "clockwise spindle (M3)"),
              ("feed", "Feed", "float", 0.0, "mm/min (0 = tool)"), ("rpm", "Spindle", "float", 0.0,
                                                                     "rev/min (0 = tool)"), ("boundary", "Boundary", "text", "", "xmin,ymin,xmax,ymax mm, or a polygon x,y; x,y; x,y (empty = whole part)")) + _LINK,
             doc="Constant-Z finishing loops on the drop-cutter contour of each level, from the part's top down to "
                 "its floor; every point is within the path tolerance of the contour and never below the "
                 "drop-cutter height."),
    StepSpec("steep_shallow", "Steep and shallow finishing", "3-axis", "SS", "done", "waterline",
             (("threshold_deg", "Steep from", "float", 40.0, "deg of slope"),
              ("overlap", "Overlap", "float", 1.0, "mm, each region grown by this"),
              ("stepover", "Stepover", "float", 2.0, "mm (raster; waterline gap on the shallowest steep slope)"),
              ("stepdown", "Step-down", "float", 0.0, "mm, 0 = stepover x tan(threshold)"),
              ("allowance", "Stock to leave", "float", 0.0, "mm"),
              ("feed", "Feed", "float", 0.0, "mm/min (0 = tool)"),
              ("rpm", "Spindle", "float", 0.0, "rev/min (0 = tool)"), ("boundary", "Boundary", "text", "", "xmin,ymin,xmax,ymax mm, or a polygon x,y; x,y; x,y (empty = whole part)")) + _LINK,
             doc="Splits the part by the slope of the drop-cutter height field: waterline loops on steep ground, "
                 "raster along x on shallow ground, with an overlap band cut by both."),
    StepSpec("rest", "Rest machining", "3-axis", "Re", "done", "rest",
             (("previous_tool_radius", "Previous tool radius", "float", 0.0,
               "mm, 0 = the stock simulation, else a Z-map of the earlier milling steps"),
              ("threshold", "Leftover threshold", "float", 0.05, "mm the previous tool left"),
              ("mode", "Mode", "choice:raster|waterline", "raster", ""),
              ("stepover", "Stepover", "float", 1.0, "mm (raster)"),
              ("stepdown", "Step-down", "float", 1.0, "mm (waterline)"),
              ("overlap", "Overlap", "float", 0.5, "mm, the region is grown by this"),
              ("allowance", "Stock to leave", "float", 0.0, "mm"),
              ("direction", "Direction", "choice:climb|conventional", "climb", "clockwise spindle (M3)"),
              ("cell", "Grid cell", "float", 0.0, "mm, 0 = from the tool"),
              ("leftover_cell", "Z-map cell", "float", 1.0, "mm, the Z-map of the earlier milling steps"),
              ("low_links", "Low links", "bool", True, "nearest run first; links 2 mm above the stone left, "
                                                        "not at the clearance plane"),
              ("feed", "Feed", "float", 0.0, "mm/min (0 = tool / cutting data)"),
              ("rpm", "Spindle", "float", 0.0, "rev/min (0 = tool / cutting data)")) + _LINK,
             doc="Cuts only where the earlier steps left more than the threshold (docs/OPERATIONS_HOLES_REST.md). "
                 "The material comes from the last stock simulation (the state before this step), else from a "
                 "Z-map of the earlier milling steps, else from the previous tool radius; the log says which."),
    StepSpec("pencil", "Pencil / corners", "3-axis", "Pe", "done", "raster",
             (("min_angle_deg", "Crease angle", "float", 15.0, "deg of slope change that counts as a crease"),
              ("min_length", "Shortest path", "float", 0.0, "mm"),
              ("allowance", "Stock to leave", "float", 0.0, "mm"),
              ("cell", "Grid cell", "float", 0.0, "mm, 0 = from the tool"),
              ("feed", "Feed", "float", 0.0, "mm/min (0 = tool / cutting data)"),
              ("rpm", "Spindle", "float", 0.0, "rev/min (0 = tool / cutting data)")) + _LINK,
             doc="Traces the concave creases a ball-end mill touches at two or more points (ball tools only)."),
    StepSpec("adaptive_raster", "Raster, curvature-adaptive stepover", "3-axis", "Ar", "done", "raster",
             (("scallop", "Scallop", "float", 0.0, "mm, required: the largest scallop height"),
              ("adaptive", "Adapt to curvature", "bool", True, ""),
              ("stepover", "Constant stepover", "float", 0.0, "mm, 0 = from the scallop"),
              ("window", "Rim window", "float", 0.0, "mm, 0 = the tool radius"),
              ("min_stepover", "Smallest stepover", "float", 0.0, "mm, 0 = the tool radius / 20"),
              ("allowance", "Stock to leave", "float", 0.0, "mm"),
              ("cell", "Grid cell", "float", 0.0, "mm, 0 = from the tool"),
              ("feed", "Feed", "float", 0.0, "mm/min (0 = tool / cutting data)"),
              ("rpm", "Spindle", "float", 0.0, "rev/min (0 = tool / cutting data)")) + _LINK,
             doc="Raster along x with the cross-feed spacing set from the local curvature so the scallop stays at "
                 "or below the limit (ball-end mills only)."),
    StepSpec("spiral", "Spiral / radial finishing", "3-axis", "Sp", "planned", "raster", _LINK),
    # ---------------------------------------------------------------- 5-axis and robot
    StepSpec("indexed", "3+2 indexed setup", "5-axis", "3+2", "partial", "raster",
             (("tilt", "Tilt", "float", 0.0, "deg"), ("yaw", "Turntable", "float", 0.0, "deg"))),
    StepSpec("flank", "Flank (swarf)", "5-axis", "Fl", "partial", "flank",
             doc="lithocam.flank; needs a STEP part with ruled faces (OCP)"),
    StepSpec("surfacing5", "5-axis surfacing (ball, lead angle)", "5-axis", "5D", "done", "raster",
             (("stepover", "Stepover", "float", 2.0, "mm"), ("lead", "Lead angle", "float", 15.0,
                                                              "deg, tool leans back from the surface normal"),
              ("max_tilt", "Largest tilt from the setup axis", "float", 45.0, "deg"),
              ("smooth", "Axis smoothing", "int", 7, "points"),
              ("axis_rate", "Largest axis turn", "float", 2.0, "deg per mm of travel"),
              ("allowance", "Stock to leave", "float", 0.0, "mm"),
              ("spins", "Spindle spins tried", "int", 12, "per point (planner)"),
              ("feed", "Feed", "float", 0.0, "mm/min"), ("rpm", "Spindle", "float", 0.0, "rev/min"),
              ("boundary", "Boundary", "text", "", "xmin,ymin,xmax,ymax mm, or a polygon x,y; x,y; x,y (empty = whole part)")) + _LINK,
             doc="Simultaneous 5-axis ball finishing: the ball centre follows the drop-cutter offset surface (gouge "
                 "free whatever the axis); the axis is the surface normal leaned back by the lead angle so the ball "
                 "never cuts on its zero-speed tip; the planner picks the spin about the axis per point."),
    StepSpec("rotary4", "4-axis rotary", "5-axis", "4D", "planned", "raster", _LINK),
    # statue on a turntable (studio/statue_ops.py, lithocam.statue, docs/STATUE_MILLING.md)
    StepSpec("statue_rough", "Statue: rough a setup (any tilt)", "5-axis", "SR", "done", "raster",
             (("setups", "Setups", "text", "", "table,tilt; table,tilt; ... deg, in roughing order"),
              ("index", "This setup", "int", 0, "0-based index into the setups"),
              ("blank", "Blank after the wire", "text", "", "STL of the stock the wire cuts left (empty = the stock box)"),
              ("stepdown", "Step-down", "float", 10.0, "mm along the setup axis"),
              ("stepover", "Stepover", "float", 8.0, "mm"), ("allowance", "Stock to leave", "float", 2.0, "mm"),
              ("stock_cell", "Stock voxel", "float", 0.0, "mm, 0 = a quarter of the tool diameter (min 2)"),
              ("facing_deg", "Robot direction", "float", 180.0, "deg, from the table axis to the robot base"),
              ("facing_offset", "Facing offset", "float", 0.0, "deg added to the table angle of the setup (wrist off its singularity)"),
              ("spindle", "Spindle preset", "text", "", "for the holder check (empty = shank only)"),
              ("table_radius", "Table radius", "float", 0.0, "mm (an obstacle; 0 = none)"),
              ("table_height", "Table thickness", "float", 40.0, "mm"),
              ("spins", "Spindle spins tried", "int", 8, "per point (planner)"),
              ("feed", "Feed", "float", 0.0, "mm/min"), ("rpm", "Spindle", "float", 0.0, "rev/min")) + _LINK,
             doc="Z-level roughing in the frame of one setup (table angle and tool tilt) on the stock the setups before "
                 "it left; undercuts of the setup stay; the collet and spindle body must clear the standing stock, "
                 "else the position is refused and the stickout that would reach it is reported. Put a setup step "
                 "with the setup's table angle before it."),
    StepSpec("statue_rest_rough", "Statue: rest roughing with a long-reach tool", "5-axis", "SRR", "done", "raster",
             (("rough_tool", "Roughing tool", "text", "", "id of the roughing chain's tool whose stone beyond reach is cut"),
              ("setups", "Setups", "text", "", "the roughing chain's setups (table,tilt; ...)"),
              ("index", "This setup", "int", 0, "0-based index into the setups (the axis cut along)"),
              ("rest_order", "Rest setups", "text", "", "setup indexes in rest order (empty = all, in order)"),
              ("rest_setups", "Rest floors", "text", "",
               "the same setups as the roughing chain's, each with the long tool's own floor=<file>#<sha256> (empty = "
               "no floor; the roughing chain's floors are not read)"),
              ("rest_stepdown", "Rest step-down", "float", 0.0,
               "mm per pass of the long tool, from job data (0 = not set: refused)"),
              ("blank", "Blank after the wire", "text", "", "the roughing chain's blank"),
              ("stepdown", "Roughing step-down", "float", 10.0, "mm, the roughing chain's"),
              ("stepover", "Stepover", "float", 8.0, "mm"), ("allowance", "Stock to leave", "float", 2.0, "mm"),
              ("stock_cell", "Stock voxel", "float", 0.0, "mm, the roughing chain's"),
              ("facing_deg", "Robot direction", "float", 180.0, "deg"),
              ("facing_offset", "Facing offset", "float", 0.0, "deg"),
              ("spindle", "Spindle preset", "text", "", ""),
              ("table_radius", "Table radius", "float", 0.0, "mm"),
              ("table_height", "Table thickness", "float", 40.0, "mm"),
              ("spins", "Spindle spins tried", "int", 8, "per point (planner)"),
              ("feed", "Feed", "float", 0.0, "mm/min"), ("rpm", "Spindle", "float", 0.0, "rev/min")) + _LINK,
             doc="After the roughing chain: cuts only the stone its tool left beyond reach (beyond_tool_reach), with a "
                 "long-reach tool, from the stone the model holds after the chain; the long tool's bodies get the "
                 "same reach check, and the stone it cannot reach either is reported. Floors belong to a tool: the "
                 "roughing chain keeps its own (they define the stone after it) and this step takes its own from "
                 "rest_setups (default none). Put a set_tool for the long tool "
                 "and a setup step with the setup's table angle before it."),
    StepSpec("statue_finish5", "Statue: 5-axis ball finishing on the mesh", "5-axis", "SF", "done", "raster",
             (("stepover", "Stepover", "float", 4.0, "mm between slices"), ("scallop", "Cusp target", "float", 0.0,
               "mm; > 0 spaces the slices from the scallop formula of the ball and each face's slope "
               "(Stepover is then unused)"),
              ("step", "Point spacing", "float", 2.0, "mm"),
              ("chord_tol", "Chord tolerance", "float", 0.05,
               "mm the ball on the straight move between two points may enter or leave the surface (points are added; 0 = off)"),
              ("threshold_deg", "Contours from", "float", 45.0, "deg of slope (steeper: horizontal slices)"),
              ("allowance", "Stock to leave", "float", 0.0, "mm"),
              ("tilt_max_deg", "Largest tilt", "float", 110.0, "deg from vertical"),
              ("axis_rate", "Largest axis turn", "float", 2.0, "deg per mm"), ("smooth", "Axis smoothing", "int", 7, "points"),
              ("region", "Region", "text", "", "zmin,zmax or xmin,ymin,zmin,xmax,ymax,zmax mm (empty = all)"),
              ("reference", "Reference mesh", "text", "",
               "STL of the part as scanned (same frame, mm): the cutter guard, the chord check and the leftover areas "
               "refer to it; empty = the planning mesh"),
              ("table", "Table", "choice:index|e1", "index", "index: a sector per step; e1: the angle per move"),
              ("table_deg", "Table index", "float", 0.0, "deg (index)"), ("sector_deg", "Sector", "float", 360.0, "deg (index)"),
              ("e1_rate", "Table turn rate", "float", 1.0, "deg per mm (e1)"),
              ("facing_deg", "Robot direction", "float", 180.0, "deg"),
              ("facing_offset", "Facing offset", "float", 0.0, "deg the tool axis is turned off the robot direction (keeps the wrist off its singularity)"), ("spindle", "Spindle preset", "text", "", ""),
              ("extension", "Extension holder", "text", "",
               "diameter,length; ... mm, tool collet face back to the spindle nut; empty = none"),
              ("table_radius", "Table radius", "float", 0.0, "mm"), ("table_height", "Table thickness", "float", 40.0, "mm"),
              ("field_cell", "Clearance voxel", "float", 4.0, "mm"),
              ("spins", "Spindle spins tried", "int", 8, "per point (planner)"),
              ("feed", "Feed", "float", 0.0, "mm/min"), ("rpm", "Spindle", "float", 0.0, "rev/min")) + _LINK,
             doc="Ball finishing on the mesh in any direction: horizontal slices on steep faces, vertical slices on "
                 "shallow ones; the ball pushed off the mesh until it touches; the axis in the collision-free cone "
                 "about the normal, smoothed and rate limited."),
    StepSpec("statue_rest", "Statue: rest and pencil (tapered ball)", "5-axis", "SRe", "done", "rest",
             (("previous_radius", "Previous ball radius", "float", 0.0, "mm (0 = the smallest ball of Earlier tools)"),
              ("previous", "Earlier tools", "text", "",
               "JSON [{kind, tool, params}] of earlier steps: their leftover sets the region (empty = concave map)"),
              ("leftover_tol", "Leftover limit", "float", 0.0,
               "mm left above which a face is worked (0 = the cusp target, else 1 mm)"),
              ("scallop", "Cusp target", "float", 0.0,
               "mm; > 0 spaces the slices from the scallop formula of the ball and each face's slope "
               "(Stepover is then unused)"),
              ("mode", "Mode", "choice:both|rest|pencil", "both", ""),
              ("stepover", "Stepover", "float", 1.0, "mm"), ("step", "Point spacing", "float", 1.0, "mm"),
              ("chord_tol", "Chord tolerance", "float", 0.05,
               "mm the ball on the straight move between two points may enter or leave the surface (points are added; 0 = off)"),
              ("region", "Region", "text", "", "zmin,zmax or a box mm (empty = all)"),
              ("reference", "Reference mesh", "text", "",
               "STL of the part as scanned (same frame, mm): the cutter guard, the chord check and the leftover areas "
               "refer to it; empty = the planning mesh"),
              ("table", "Table", "choice:index|e1", "index", ""), ("table_deg", "Table index", "float", 0.0, "deg"),
              ("sector_deg", "Sector", "float", 360.0, "deg"), ("e1_rate", "Table turn rate", "float", 1.0, "deg per mm"),
              ("facing_deg", "Robot direction", "float", 180.0, "deg"),
              ("facing_offset", "Facing offset", "float", 0.0, "deg the tool axis is turned off the robot direction (keeps the wrist off its singularity)"), ("spindle", "Spindle preset", "text", "", ""),
              ("extension", "Extension holder", "text", "",
               "diameter,length; ... mm, tool collet face back to the spindle nut; empty = none"),
              ("table_radius", "Table radius", "float", 0.0, "mm"), ("table_height", "Table thickness", "float", 40.0, "mm"),
              ("field_cell", "Clearance voxel", "float", 4.0, "mm"),
              ("spins", "Spindle spins tried", "int", 8, "per point (planner)"),
              ("feed", "Feed", "float", 0.0, "mm/min"), ("rpm", "Spindle", "float", 0.0, "rev/min")) + _LINK,
             doc="Where the concave-radius map says the previous ball could not reach: slices with the small tool, and "
                 "pencil passes along the valley lines with the ball touching both sides."),
    StepSpec("statue_trace", "Statue: V-tool feature tracing", "5-axis", "SV", "done", "engrave",
             (("min_curvature", "Valley curvature", "float", 0.3, "1/mm across the line"),
              ("previous", "Earlier tools", "text", "",
               "JSON [{kind, tool, params}] of earlier steps: their leftover sets the region (empty = concave map)"),
              ("leftover_tol", "Leftover limit", "float", 0.0,
               "mm left above which a face is worked (0 = the cusp target, else 1 mm)"),
              ("min_length", "Shortest line", "float", 6.0, "mm"), ("step", "Point spacing", "float", 1.0, "mm"),
              ("previous_radius", "Previous ball radius", "float", 0.0, "mm (for the depth report)"),
              ("gouge_lift", "Gouge lift", "bool", True,
               "lift cut samples the link guard refuses (0.3 mm) along the tool axis until it passes"),
              ("region", "Region", "text", "", "zmin,zmax or a box mm (empty = all)"),
              ("reference", "Reference mesh", "text", "",
               "STL of the part as scanned (same frame, mm): the cutter guard, the chord check and the leftover areas "
               "refer to it; empty = the planning mesh"),
              ("table", "Table", "choice:index|e1", "index", ""), ("table_deg", "Table index", "float", 0.0, "deg"),
              ("sector_deg", "Sector", "float", 360.0, "deg"), ("e1_rate", "Table turn rate", "float", 1.0, "deg per mm"),
              ("facing_deg", "Robot direction", "float", 180.0, "deg"),
              ("facing_offset", "Facing offset", "float", 0.0, "deg the tool axis is turned off the robot direction (keeps the wrist off its singularity)"), ("spindle", "Spindle preset", "text", "", ""),
              ("extension", "Extension holder", "text", "",
               "diameter,length; ... mm, tool collet face back to the spindle nut; empty = none"),
              ("table_radius", "Table radius", "float", 0.0, "mm"), ("table_height", "Table thickness", "float", 40.0, "mm"),
              ("field_cell", "Clearance voxel", "float", 4.0, "mm"),
              ("spins", "Spindle spins tried", "int", 8, "per point (planner)"),
              ("feed", "Feed", "float", 0.0, "mm/min"), ("rpm", "Spindle", "float", 0.0, "rev/min")) + _LINK,
             doc="A V tool along the valley lines of the mesh (curvature extrema): the tip on the line, the axis along "
                 "the normal, lifted until the flanks clear, so the depth follows from the cone angle."),
    # ---------------------------------------------------------------- holes
    StepSpec("drill", "Drill", "Holes", "Dr", "done", "drill",
             (("points", "Hole points", "text", "", "x,y[,z_top]; ... mm (empty = the vertical holes found in the part)"),
              ("depth", "Depth", "float", 10.0, "mm below each hole top (0 = the detected depth)"),
              ("peck", "Peck", "float", 0.0, "mm, 0 = one plunge"),
              ("peck_mode", "Peck mode", "choice:full|chip", "full", "full: out to the R plane; chip: a short break"),
              ("chip_retract", "Chip-break retract", "float", 0.0, "mm (chip mode)"),
              ("retract_height", "R plane above the stock", "float", 2.0, "mm"),
              ("dwell", "Dwell at the bottom", "float", 0.0, "s"), ("diameter_range", "Hole diameters", "text", "", "min,max mm of the holes found in the part (empty = any)"),
              ("feed", "Feed", "float", 0.0, "mm/min (0 = tool / cutting data)"), ("rpm", "Spindle", "float", 0.0,
                                                                  "rev/min (0 = tool / cutting data)"),
              ("clearance", "Clearance height", "float", 20.0, "mm above stock")),
             doc="Drill cycle with pecks (docs/OPERATIONS_HOLES_REST.md). Peck, dwell and speeds are yours to set; "
                 "none is built in."),
    StepSpec("core_drill", "Core drill", "Holes", "Co", "done", "drill",
             (("points", "Hole points", "text", "", "x,y[,z_top]; ... mm (empty = the vertical holes found in the part)"),
              ("depth", "Depth", "float", 10.0, "mm below each hole top (0 = the detected depth)"),
              ("peck", "Peck", "float", 0.0, "mm, required: every peck ends in a clearing retract"),
              ("retract_height", "R plane above the stock", "float", 2.0, "mm"),
              ("dwell", "Dwell at the bottom", "float", 0.0, "s"),
              ("orbit_radius", "Entry orbit radius", "float", 0.0, "mm, 0 = off (a helix on the first peck)"),
              ("orbit_turns", "Entry orbit turns", "float", 1.0, ""),
              ("tolerance", "Path tolerance", "float", 0.01, "mm"), ("diameter_range", "Hole diameters", "text", "", "min,max mm of the holes found in the part (empty = any)"),
              ("feed", "Feed", "float", 0.0, "mm/min (0 = tool / cutting data)"), ("rpm", "Spindle", "float", 0.0,
                                                                  "rev/min (0 = tool / cutting data)"),
              ("clearance", "Clearance height", "float", 20.0, "mm above stock")),
             doc="Stone core drilling: a clearing retract per peck, optional entry orbit."),
    StepSpec("tap", "Tap", "Holes", "Tp", "done", "tap",
             (("points", "Hole points", "text", "", "x,y[,z_top]; ... mm (empty = the vertical holes found in the part)"),
              ("depth", "Depth", "float", 10.0, "mm below each hole top (0 = the detected depth)"),
              ("pitch", "Pitch", "float", 0.0, "mm per revolution, required"),
              ("rpm", "Spindle", "float", 0.0, "rev/min, required; the feed is pitch x rpm"),
              ("dwell", "Dwell at the bottom", "float", 0.0, "s"),
              ("retract_height", "R plane above the stock", "float", 2.0, "mm"), ("diameter_range", "Hole diameters", "text", "", "min,max mm of the holes found in the part (empty = any)"),
              ("clearance", "Clearance height", "float", 20.0, "mm above stock")),
             doc="Rigid tapping: in at pitch x rpm, then out with the spindle reversed. A robot cell needs a spindle "
                 "reverse output in its cell I/O; G-code posts M4 and M3."),
    StepSpec("bore", "Bore (helical)", "Holes", "Bo", "done", "pocket",
             (("points", "Hole points", "text", "", "x,y[,z_top]; ... mm (empty = the vertical holes found in the part)"),
              ("diameter", "Hole diameter", "float", 0.0, "mm (0 = the detected diameter)"),
              ("depth", "Depth", "float", 10.0, "mm below each hole top (0 = the detected depth)"),
              ("pitch", "Descent per turn", "float", 1.0, "mm"),
              ("tolerance", "Path tolerance", "float", 0.01, "mm chord sag"),
              ("retract_height", "R plane above the stock", "float", 2.0, "mm"), ("diameter_range", "Hole diameters", "text", "", "min,max mm of the holes found in the part (empty = any)"),
              ("feed", "Feed", "float", 0.0, "mm/min (0 = tool / cutting data)"), ("rpm", "Spindle", "float", 0.0,
                                                                  "rev/min (0 = tool / cutting data)"),
              ("clearance", "Clearance height", "float", 20.0, "mm above stock")),
             doc="An end mill bores a hole larger than itself on a helix, then one full circle at the bottom."),
    StepSpec("thread_mill", "Thread mill", "Holes", "Th", "planned", "thread", _LINK),
    # ---------------------------------------------------------------- finishing
    StepSpec("polish", "Polish (grit sequence)", "Finishing", "Po", "done", "polish",
             (("grits", "Grit sequence", "text", "",
               "e.g. 50-100, 200-400, 800-1500 (empty = the sourced sequence of the material)"),
              ("pressure", "Pad pressure", "float", 0.0, "MPa (N/mm2), required; a simulation attribute, no force "
                                                          "command is sent"),
              ("feed", "Feed", "float", 0.0, "mm/min, required (no sourced polishing feed)"),
              ("rpm", "Pad speed", "float", 0.0, "rev/min (0 = the sourced band of each grit)"),
              ("rpm_pick", "Place in the band", "float", 0.5, "0 = low end, 1 = high end of a sourced rpm band"),
              ("water", "Water", "text", "", "text posted per grit, e.g. flood (empty = from a sourced row)"),
              ("overlap", "Pad overlap", "float", 0.5, "ratio"),
              ("stepover", "Stepover", "float", 0.0, "mm, 0 = from the pad radius and the overlap"),
              ("pattern", "Pattern", "choice:zigzag|spiral", "zigzag", ""),
              ("angle_deg", "Lane angle", "float", 0.0, "deg"),
              ("cross", "Cross every second grit", "bool", False, ""),
              ("cross_angle_deg", "Cross angle", "float", 90.0, "deg"),
              ("grit_tools", "Pad per grit", "text", "", "grit=tool; grit=tool (empty = the step's tool for all)"),
              ("region", "Region", "text", "", "umin,umax,vmin,vmax mm in plan (empty = the whole part)"),
              ("spins", "Spindle spins tried", "int", 12, "per point (planner)"),
              ("clearance", "Clearance height", "float", 20.0, "mm above stock"),
              ("tolerance", "Path tolerance", "float", 0.01, "mm")),
             doc="One pad pass per grit with a pad change before each (lithocam.polish). The pad axis follows the "
                 "surface normal like 5-axis surfacing; the planner chooses the spin. Pressure and grit go to the "
                 "program as comments; force control stays off."),
    StepSpec("slice_passes", "Plane-slice passes (any mesh)", "Finishing", "Sl", "done", "polish",
             (("stepover", "Stepover", "float", 10.0, "mm between slicing planes"),
              ("step", "Point spacing", "float", 0.0, "mm, 0 = a quarter of the stepover"),
              ("direction", "Slicing direction", "text", "auto", "auto, x, y, z or a,b,c (the planes' normal)"),
              ("lead", "Lead angle", "float", 0.0, "deg the axis leans back from the normal against the feed"),
              ("zigzag", "Zigzag", "bool", True, "alternate the travel plane to plane"),
              ("axis_rate", "Largest axis turn", "float", 2.0, "deg per mm of travel"),
              ("allowance", "Stock to leave", "float", 0.0, "mm along the normal"),
              ("flip_normals", "Flip normals", "bool", False, "the mesh winding points into the stone"),
              ("region", "Region", "text", "", "xmin,ymin,zmin,xmax,ymax,zmax mm (empty = the whole part)"),
              ("spins", "Spindle spins tried", "int", 12, "per point (planner)"),
              ("feed", "Feed", "float", 0.0, "mm/min"), ("rpm", "Spindle", "float", 0.0, "rev/min")) + _LINK,
             doc="Passes on any mesh, walls and overhangs included, by slicing it with parallel planes "
                 "(lithocam.meshslice; the plane-slice idea of the ROS-Industrial bezier planner, reimplemented). "
                 "The tool axis is the surface normal leaned back by the lead angle, for polishing, grinding and "
                 "sanding pads or wheels. Links go up to the clearance height; the planner checks collisions."),
    StepSpec("sand", "Sand / brush", "Finishing", "Sa", "planned", "polish"),
    StepSpec("flame", "Flame finish", "Finishing", "Fl", "planned", "flame"),
]

from .print_ops import print_steps as _print_steps  # noqa: E402  (robot printing steps)
STEPS += _print_steps(StepSpec)
from .draw_steps import DRAW_IDS as _DRAW_IDS, draw_steps as _draw_steps  # noqa: E402  (pen drawing, chisel)
STEPS += _draw_steps(StepSpec)
from .stone_steps import stone_steps as _stone_steps  # noqa: E402  (pointing step, edge rules: docs/POINTING.md)
STEPS[:] = _stone_steps(StepSpec, STEPS)
from .calib_ops import calib_steps as _calib_steps  # noqa: E402  (cell calibration, scan poses: docs/CALIBRATION.md)
STEPS += _calib_steps(StepSpec)
from .stoneplan_steps import stoneplan_steps as _stoneplan_steps  # noqa: E402  (stone planning: docs/STONE_PLANNING.md)
STEPS += _stoneplan_steps(StepSpec)


def _with_selection(steps: List[StepSpec]) -> List[StepSpec]:
    """Every step that takes a selection (lithocam.edgeselect.OP_TABLE) gets the optional parameter `selection`: the
    name of a saved selection of the station. Before a simulation the selection is resolved on the part again and
    fills the step's own parameter (studio.model_api); one that does not resolve is an error."""
    from dataclasses import replace
    from ..edgeselect import OP_TABLE
    out = []
    for s in steps:
        acc = OP_TABLE[s.id].accepts if s.id in OP_TABLE else {}
        if acc and s.status == "done" and "selection" not in [p[0] for p in s.params]:
            fills = sorted({par for par, _ in acc.values()})
            s = replace(s, params=s.params + ((
                "selection", "Selection", "selection", "",
                "name of a saved selection ({}); fills {}".format(", ".join(k.replace("_", " ") for k in acc),
                                                                 " / ".join(fills))),))
        out.append(s)
    return out


STEPS[:] = _with_selection(STEPS)
BY_ID: Dict[str, StepSpec] = {s.id: s for s in STEPS}
# generator steps whose tool needs no drop-cutter model (drills, taps, pads): any library tool of the family fits
NO_CUTTER_MODEL = {"drill", "core_drill", "tap", "polish", "slice_passes"} | set(_DRAW_IDS)
CATEGORY_COLOUR: Dict[str, str] = dict(CATEGORIES)


# Step parameters: the distance or angle between passes, levels, points or candidates. Zero or negative never ends
# the passes (verify campaign 2026-12-06: irb6700, relief, surfacing5 at stepover 0 did not return in 600 s), so each
# must be finite and over 0. Zero stays accepted only where the parameter's text states what 0 means ("0 = ...") and
# that is not a refusal ("0 = not set: refused"); a default of 0 alone is not enough (tap pitch "required").
STEP_PARAMS = frozenset({"stepover", "stepdown", "step", "pitch", "helix_pitch", "spacing", "hatch_spacing",
                         "infill_spacing", "min_stepover", "rest_stepdown", "psi_step", "shift_step",
                         "table_step_deg", "max_step_deg"})


def step_zero_ok(unit) -> bool:
    """True where a step parameter's unit text states its value at 0 (an automatic or off value)."""
    u = str(unit or "")
    return "0 =" in u and "refused" not in u.split("0 =", 1)[1]


def step_param_error(spec: StepSpec, name: str, value) -> str:
    """'' for a sound value of a step parameter (STEP_PARAMS) of this step, else the refusal naming the step and the
    field. Names that are not step parameters of the step pass ('')."""
    import math
    import numbers
    if name not in STEP_PARAMS:
        return ""
    unit = next((u for k, _, kind, _, u in spec.params if k == name and kind in ("float", "int")), None)
    if unit is None:
        return ""
    zero = step_zero_ok(unit)
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return "step '{}': {} must be a number (got {!r})".format(spec.id, name, value)
    v = float(value)
    if math.isfinite(v) and (v > 0 or (v == 0 and zero)):
        return ""
    return "step '{}': {} must be finite and greater than 0{} (got {!r}): a step of {} never ends the passes".format(
        spec.id, name, " (or 0: {})".format(unit) if zero else "", value, value)


def default_params(spec: StepSpec) -> Dict[str, object]:
    return {k: d for k, _, kind, d, _ in spec.params if kind != "selection"}   # a selection is set by picking


def steps_in(category: str) -> List[StepSpec]:
    return [s for s in STEPS if s.category == category]
