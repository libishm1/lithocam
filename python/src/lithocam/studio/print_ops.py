# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Robot printing steps of the studio: print_gcode (slicer G-code to robot motion), print_planar, print_spiral and
print_nonplanar (lithocam's own slicer). Method, sources and limits: docs/PRINTING.md.

Each step builds a PrintJob (lithocam.printing.slicer, or the G-code reader), solves the robot joints point by point
(the nozzle tip is the TCP of the extruder preset, the nozzle axis the TCP z), and posts
  * the extruder records (extruder on with its flow, flow changes, extruder off) mapped through the cell I/O
    "extruder" section (analog value, register, routine call, or a coordinated axis E2 carried by every move);
  * every print point as a linear move at the print speed with a blend radius (constant TCP speed, so the flow
    command holds the bead size), travels as linear moves at the cell's rapid speed with a lift of z_hop;
  * comments with the bead, the flow, the material sources and the layer times; a dwell when a layer is faster than
    the minimum layer time.
After the motion it simulates the deposition (lithocam.printing.deposit), the overhangs, the nozzle and arm against
the part printed so far, and the wall buildability (lithocam.printing.buildability) when the material has sourced
constants. The result is in Expansion.ops[k]["print"] (a summary) and ["result"] (PrintResult).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .. import post
from ..realnum import real_array

KINDS = ("print_gcode", "print_planar", "print_spiral", "print_nonplanar")
MATERIALS = ("plastic", "clay", "earth_cob", "concrete")
# rated payloads by the robot model name (kg). UR20 and UR30: "Maximum Payload" of the UR20-1750 and UR30-1300
# Technical Data Sheets (updated November 2026, page 1; the 25 / 35 kg values need the manual's boundary conditions
# and are not used), https://www.universal-robots.com/manuals/EN/DataSheets/UR20-1750_techsheet_pdf_online/
# UR20-1750_techsheet_en.pdf and .../UR30-1300_techsheet_pdf_online/UR30-1300_techsheet_en.pdf
PAYLOAD_KG = {"ur10e": 12.5, "kr120": 120.0, "irb6700": 200.0, "ur20": 20.0, "ur30": 30.0}
# nozzle bore of the printing end effectors in studio/spindles.py (example sizes)
WRIST_MIN_DEG = 15.0                 # tilted nozzle: the least wrist angle from its singularity (|q5|)
WRIST_MIN = math.sin(math.radians(WRIST_MIN_DEG))
EXTRUDER_NOZZLE_MM = {"ur10e_pellet_extruder": 4.0, "kr120_clay_extruder": 10.0, "irb6700_clay_extruder": 10.0,
                      "ur10e_concrete_nozzle": 50.0}

_BEAD = (("nozzle", "Nozzle diameter", "float", 0.0, "mm (0 = the extruder preset's)"),
         ("width", "Bead width", "float", 0.0, "mm (0 = nozzle x width ratio)"),
         ("height", "Layer height", "float", 0.0, "mm (0 = nozzle x height ratio)"),
         ("width_ratio", "Width ratio", "float", 1.0, "x nozzle (a geometric choice)"),
         ("height_ratio", "Height ratio", "float", 0.5, "x nozzle (a geometric choice)"),
         ("bead_shape", "Bead section", "choice:stadium|rectangle", "stadium", "for the flow"),
         ("speed", "Print speed", "float", 0.0, "mm/s TCP, required (0 = the G-code feed for print_gcode)"))
_COMMON = (("material", "Material", "choice:plastic|clay|earth_cob|concrete", "plastic", "print material class"),
           ("mix", "Concrete mix", "text", "default", "default or EX-A..EX-D, EXAMPLE mixes (lithocam.printing.materials)"),
           ("build_up", "Build-up law", "choice:linear|perrot|refloc", "linear", "concrete"),
           ("temperature", "Barrel temperature", "float", 0.0, "deg C, required for plastic (no sourced value)"),
           ("yield_stress", "Yield stress", "float", 0.0, "Pa (clay: required for the wall check)"),
           ("density", "Density", "float", 0.0, "kg/m3 (clay, plastic: required for mass and the wall check)"),
           ("material_source", "Material source", "text", "", "where yield stress / density / temperature come from"),
           ("min_layer_time", "Minimum layer time", "float", 0.0, "s (0 = no limit; a dwell is added below it)"),
           ("max_overhang_deg", "Overhang limit", "float", 0.0, "deg from vertical (0 = report only)"),
           ("z_hop", "Lift between paths", "float", 0.0, "mm (0 = the layer height)"),
           ("blend", "Blend radius", "float", 0.0, "mm on print moves (0 = a quarter of the bead width)"),
           ("prime_s", "Prime dwell", "float", 0.0, "s after each extruder start (plus the cell I/O prime_s)"),
           ("flow_tol", "Flow update", "float", 0.05, "relative flow change that posts a new flow command"),
           ("step", "Point spacing", "float", 0.0, "mm along paths (0 = automatic)"),
           ("hose_bore", "Hose bore", "float", 0.0, "mm (concrete pumping pressure; 0 = not computed)"),
           ("hose_length", "Hose length", "float", 0.0, "m (0 = 10 m, the EXAMPLE printer hose)"),
           ("deposit", "Simulate deposition", "bool", True, "voxel print stock and checks"),
           ("voxel", "Deposition voxel", "float", 0.0, "mm (0 = automatic)"),
           ("check_samples", "Arm checks", "int", 60, "robot samples checked against the printed part"))


def print_steps(StepSpec) -> list:
    """Step specs for catalog.STEPS (catalog passes its StepSpec class)."""
    return [
        StepSpec("print_gcode", "Print: import slicer G-code", "Printing", "PG", "done", "",
                 (("path", "G-code file", "text", "", ".gcode, .gcode.3mf or an A-axis .ngc"),
                  ("arcs", "Arcs", "choice:arc|chord", "arc", "G2/G3: sampled arcs (chord only to compare)"),
                  ("chord_tol", "Arc tolerance", "float", 0.05, "mm chord sag of sampled arcs"),
                  ("plate", "Plate", "int", 1, "plate of a .gcode.3mf"),
                  ("scale", "Scale", "float", 1.0, "x (xy and z; the bead is the step's)"),
                  ("offset", "Placement", "text", "", "x,y,z mm of the G-code origin in the work frame "
                                                      "(empty = centred, lowest point on the bed)"),
                  ("filament", "Filament diameter", "float", 0.0, "mm (0 = the file's; E to bead area)"),
                  ("layers", "Layers", "text", "", "first,last (empty = all)"),
                  ("speed_factor", "Speed factor", "float", 1.0, "x the file's feeds")) + _BEAD + _COMMON,
                 doc="Reads slicer G-code (arcs, G90/G91, M82/M83, G92, layers, retractions, temperatures, fans) and "
                     "posts it as robot motion with the extruder through the cell I/O."),
        StepSpec("print_planar", "Print: planar layers", "Printing", "PP", "done", "",
                 (("perimeters", "Perimeters", "int", 2, ""),
                  ("infill", "Infill", "choice:lines|grid|honeycomb|none", "lines", ""),
                  ("infill_spacing", "Infill spacing", "float", 0.0, "mm (0 = solid)"),
                  ("infill_angle", "Infill angle", "float", 45.0, "deg"),
                  ("seam", "Seam", "choice:back|angle|nearest|random", "back", ""),
                  ("seam_angle", "Seam angle", "float", 90.0, "deg (seam angle)"),
                  ("solid_bottom", "Solid bottom layers", "int", 0, ""), ("solid_top", "Solid top layers", "int", 0, ""),
                  ("z_max", "Stop at height", "float", 0.0, "mm (0 = the whole part)")) + _BEAD + _COMMON,
                 doc="Planar layers of the part: perimeters, infill, seam control."),
        StepSpec("print_spiral", "Print: spiral vase (no seam)", "Printing", "PS", "done", "",
                 (("seam_angle", "Start angle", "float", 90.0, "deg"),
                  ("z_max", "Stop at height", "float", 0.0, "mm (0 = the whole part)")) + _BEAD + _COMMON,
                 doc="One continuous rising path along the outer wall: no seam, no travel. For clay and concrete "
                     "walls."),
        StepSpec("print_nonplanar", "Print: curved layers (tilted nozzle)", "Printing", "PN", "done", "",
                 (("curved_layers", "Curved layers", "int", 4, "top shells that follow the surface"),
                  ("max_tilt_deg", "Largest tilt", "float", 30.0, "deg of the nozzle from vertical"),
                  ("perimeters", "Perimeters", "int", 1, ""),
                  ("infill", "Infill", "choice:lines|grid|honeycomb|none", "lines", ""),
                  ("infill_spacing", "Infill spacing", "float", 0.0, "mm (0 = solid)"),
                  ("infill_angle", "Infill angle", "float", 45.0, "deg"),
                  ("nozzle_body_d", "Nozzle body diameter", "float", 0.0, "mm (0 = 3 x nozzle)"),
                  ("nozzle_cone", "Nozzle cone length", "float", 0.0, "mm (0 = 2 x nozzle)"),
                  ("nozzle_length", "Nozzle length checked", "float", 0.0, "mm (0 = 12 x nozzle)")) + _BEAD + _COMMON,
                 doc="Planar layers under curved shells parallel to the top surface; the nozzle leans toward the "
                     "surface normal within the largest tilt and is checked against the printed layers."),
    ] + _trim_steps(StepSpec)


def _trim_steps(StepSpec) -> list:
    """print_trim: green-state trimming after a print step (studio/trim_ops.py)."""
    from .trim_ops import trim_steps
    return trim_steps(StepSpec)


@dataclass
class PrintResult:
    step: int
    kind: str
    job: object
    layers: int
    print_mm: float
    travel_mm: float
    print_s: float
    total_s: float
    flow_mm3_s: float
    unreachable: int
    points: int
    layer_times_s: List[float]
    deposit: object = None
    build: object = None
    pump: Dict[str, object] = field(default_factory=dict)
    gcode: Dict[str, object] = field(default_factory=dict)
    payload: Dict[str, object] = field(default_factory=dict)
    messages: List[str] = field(default_factory=list)
    # per robot point: time (s), kind (travel, start, print), tip (mm, work frame), joints (rad), reachable
    trace: Dict[str, object] = field(default_factory=dict)

    def summary(self) -> Dict[str, object]:
        d = {"step": self.step, "kind": self.kind, "layers": self.layers, "print_mm": self.print_mm,
             "travel_mm": self.travel_mm, "print_s": self.print_s, "total_s": self.total_s,
             "flow_mm3_s": self.flow_mm3_s, "unreachable": self.unreachable, "points": self.points,
             "layer_time_s": [min(self.layer_times_s), float(np.median(self.layer_times_s)), max(self.layer_times_s)]
             if self.layer_times_s else None, "payload": self.payload, "pump": self.pump}
        if self.deposit is not None:
            d["deposit"] = self.deposit.summary()
        if self.build is not None:
            d["buildability"] = self.build.summary()
        if self.gcode:
            d["gcode"] = {k: v for k, v in self.gcode.items() if k != "features"}
        return d


def _f(p, k, default=0.0) -> float:
    v = p.get(k, default)
    return float(v) if v not in (None, "") else float(default)


def _bead(p, sp_key: str):
    from ..printing.extrusion import bead
    noz = _f(p, "nozzle") or EXTRUDER_NOZZLE_MM.get(sp_key, 0.0)
    if noz <= 0:
        raise ValueError("no nozzle diameter: set 'nozzle' on the step or use an extruder preset")
    return bead(noz, _f(p, "width"), _f(p, "height"), _f(p, "width_ratio", 1.0) or 1.0,
                _f(p, "height_ratio", 0.5) or 0.5, str(p.get("bead_shape") or "stadium"))


def _job(st_kind: str, p: dict, part, sp_key: str, msgs: List[str], i: int):
    """The PrintJob of a step (mm, work frame) and the G-code summary for print_gcode."""
    from ..printing import slicer
    b = _bead(p, sp_key)
    speed = _f(p, "speed")
    step = _f(p, "step")
    if st_kind == "print_gcode":
        return _gcode_job(p, b, speed, step, msgs, i)
    if part is None:
        raise ValueError("needs a part (load_part)")
    tris = np.asarray(part[0], float)
    if speed <= 0:
        raise ValueError("needs a print speed (mm/s): no default speed is built in")
    zmax = _f(p, "z_max") or None
    if st_kind == "print_planar":
        return slicer.planar(tris, b, speed, int(p.get("perimeters", 2)), str(p.get("infill", "lines")),
                             _f(p, "infill_spacing"), _f(p, "infill_angle", 45.0), str(p.get("seam", "back")),
                             _f(p, "seam_angle", 90.0), int(p.get("solid_bottom", 0)), int(p.get("solid_top", 0)),
                             step=step or max(b.width, 1.0) * 2, z_max=zmax), {}
    if st_kind == "print_spiral":
        return slicer.spiral(tris, b, speed, _f(p, "seam_angle", 90.0), step, z_max=zmax), {}
    noz = slicer.Nozzle(b.nozzle, _f(p, "nozzle_body_d") or 3 * b.nozzle, _f(p, "nozzle_cone") or 2 * b.nozzle,
                        _f(p, "nozzle_length") or 12 * b.nozzle)
    return slicer.nonplanar(tris, b, speed, int(p.get("curved_layers", 4)), _f(p, "max_tilt_deg", 30.0), noz,
                            int(p.get("perimeters", 1)), str(p.get("infill", "lines")), _f(p, "infill_spacing"),
                            _f(p, "infill_angle", 45.0), step=step), {}


def _gcode_job(p, b, speed, step, msgs, i):
    from pathlib import Path
    from ..printing import gcode as gc
    from ..printing.extrusion import area_from_e
    from ..printing.slicer import PrintJob, PrintLayer, PrintPath
    path = str(p.get("path") or "")
    if not path or not Path(path).exists():
        raise ValueError("G-code file not found: '{}'".format(path))
    tp = gc.parse(path, arcs=str(p.get("arcs") or "arc"), plate=int(p.get("plate") or 1),
                  chord_tol=_f(p, "chord_tol", 0.05) or 0.05)
    summ = tp.summary()
    for s in tp.issues:
        msgs.append("step {}: G-code: {}".format(i + 1, s))
    scale = _f(p, "scale", 1.0) or 1.0
    fil = _f(p, "filament") or float((tp.setting("filament_diameter") or "0").split(",")[0] or 0)
    runs = gc.runs(tp)
    rng = str(p.get("layers") or "").strip()
    if rng:
        a, _, bb = rng.partition(",")
        lo, hi = int(a), int(bb or a)
        runs = [r for r in runs if lo <= r["layer"] <= hi]
    if not runs:
        raise ValueError("the G-code has no extruding moves{}".format(" in layers " + rng if rng else ""))
    P = np.vstack([r["points"] for r in runs]) * scale
    off = str(p.get("offset") or "").strip()
    if off:
        o = np.array([float(v) for v in off.split(",")])
        shift = o
    else:
        c = (P[:, :2].min(0) + P[:, :2].max(0)) / 2
        shift = np.array([-c[0], -c[1], -P[:, 2].min() + 0.0])
    layers: Dict[int, PrintLayer] = {}
    zs = tp.layer_z
    sf = _f(p, "speed_factor", 1.0) or 1.0
    use_e = fil > 0 and tp.e_axis == "E"      # the slicer's E gives the area; the step's width gives the height
    for r in runs:
        pts = r["points"] * scale + shift
        L = layers.setdefault(r["layer"], PrintLayer(len(layers), float(zs[r["layer"]]) * scale + shift[2]
                                                      if 0 <= r["layer"] < len(zs) else float(pts[:, 2].max())))
        v = speed if speed > 0 else float(np.median(r["feed"])) / 60.0 * sf
        flow = None
        if use_e and tp.e_axis == "E":
            # the slicer's bead area: E per mm x filament area, scaled by scale^2 with the geometry
            flow = np.array([area_from_e(e, fil) for e in r["e_per_mm"]]) * scale ** 2
        L.paths.append(PrintPath(pts, r["feature"] or "gcode", b.width, b.height, speed=v, flow=flow))
    lay = [layers[k] for k in sorted(layers)]
    for k, L in enumerate(lay):
        L.index = k
    fspeed = speed if speed > 0 else float(np.median(tp.feed[tp.extruding])) / 60.0 * sf
    job = PrintJob("gcode", lay, b, fspeed, [], {"scale": scale, "shift_mm": shift.tolist(), "filament_mm": fil,
                                                 "bead_from": "E per mm x filament area" if use_e and tp.e_axis == "E"
                                                 else "step bead (width x height)"})
    summ["settings"] = {k: tp.settings[k] for k in ("layer_height", "nozzle_diameter", "line_width",
                                                    "filament_density", "nozzle_temperature", "filament_diameter",
                                                    "filament_type") if k in tp.settings}
    return job, summ


def run(i, st, p, station, robot, backend, q, add, recs, msgs, errors, proc, part, ops_log, motion_hits=None):
    """Expand one print step (called from program.expand). Returns the joints at the end. `motion_hits(Q)`: the
    expansion's collision check of a motion (samples, the motion between them, the guards), bool per sample."""
    if st.kind == "print_trim":           # green-state trimming of the previous print (studio/trim_ops.py)
        from . import trim_ops
        return trim_ops.run(i, st, p, station, robot, backend, q, add, recs, msgs, errors, proc, part, ops_log,
                            motion_hits=motion_hits)
    from . import program, spindles
    from ..printing import buildability, deposit, materials
    from ..printing.extrusion import bead_area
    sp = station.spindle_model()
    sp_key = station.spindle if isinstance(station.spindle, str) else getattr(sp, "id", "")
    mat = str(p.get("material") or "plastic")
    try:
        job, gsum = _job(st.kind, p, part, sp_key, msgs, i)
    except (ValueError, OSError) as e:
        msgs.append("step {}: {}: {}".format(i + 1, st.kind, e))
        errors.append("step {}: {}: {}".format(i + 1, st.kind, e))
        return q
    for m in job.messages:
        msgs.append("step {}: {}".format(i + 1, m))
    if not job.layers:
        errors.append("step {}: {}: nothing to print".format(i + 1, st.kind))
        return q
    b = job.bead
    # ---- material inputs: sourced rows or required inputs
    if mat == "plastic" and _f(p, "temperature") <= 0:
        t_file = (gsum.get("settings") or {}).get("nozzle_temperature")
        if t_file:
            p = dict(p, temperature=float(str(t_file).split(",")[0]), material_source=(
                p.get("material_source") or "the slicer profile of {}".format(gsum.get("source"))))
        else:
            errors.append("step {}: plastic needs the barrel temperature ('temperature', deg C): lithocam has no "
                          "sourced value".format(i + 1))
    if mat == "plastic" and _f(p, "density") <= 0 and (gsum.get("settings") or {}).get("filament_density"):
        p = dict(p, density=1000.0 * float(str(gsum["settings"]["filament_density"]).split(",")[0]))
    # ---- the extruder on the flange
    robot.tcp_offset = sp.tcp(0.0)
    pay = {"robot_payload_kg": PAYLOAD_KG.get(station.robot), "extruder_kg": sp.mass_kg,
           "extruder_source": sp.source}
    if mat == "concrete":
        rho = float(materials.concrete_prior(str(p.get("mix") or "default"))["rho_kg_m3"])
        bore = EXTRUDER_NOZZLE_MM.get(sp_key, b.nozzle)
        vol = math.pi * (bore / 2000) ** 2 * (sp.body_length + sp.nose_length) / 1000
        pay["material_in_head_kg"] = rho * vol
        pay["note"] = "the hose drag on the flange is not modelled"
    tot = float(pay["extruder_kg"] or 0) + float(pay.get("material_in_head_kg", 0.0))
    pay["total_kg"] = tot
    if not sp.mass_kg:
        msgs.append("step {}: the end effector has no mass: the payload is not checked".format(i + 1))
    elif pay["robot_payload_kg"] and tot > pay["robot_payload_kg"]:
        errors.append("step {}: extruder {:.1f} kg (with material) exceeds the {} payload {:.1f} kg".format(
            i + 1, tot, station.robot, pay["robot_payload_kg"]))
    trec = {"id": sp_key or "extruder", "tcp": robot.tcp_offset.tolist(), "mass": tot,
            "upright": False}                               # a nozzle: not a milling tool (studio.upright)
    # the extruder's stated centre of gravity (Spindle.cog_mm, three finite numbers) goes on the tool record, as for a
    # spindle (studio.cog, case "stated"): until 2026-12-07 it was dropped, and the robot load diagram (KUKA) refused
    # the program as "cannot be checked" with the centre of gravity entered. Not with material in the head: the
    # combined centre of gravity is not known then (no cog, the load check refuses as before)
    sc = getattr(sp, "cog_mm", None)
    if sc is not None and not pay.get("material_in_head_kg"):
        cv, _why = real_array(sc, (3,))
        if cv is not None:
            trec.update(cog=[float(v) for v in cv], cog_case="stated",
                        cog_text="the extruder states its centre of gravity [{:g}, {:g}, {:g}] mm".format(*cv))
    recs.append(post.Rec("tool", trec))
    io = proc.io
    flow_kind = io.flow_kind() if io is not None else ""
    if flow_kind == "axis" and program.ROBOTS[station.robot][2] == "urscript":
        errors.append("step {}: the extruder as an external axis needs KRL or RAPID".format(i + 1))
    if flow_kind == "axis":       # E2 carries the extruder only where the station declares that role (never guessed)
        try:
            role = program.station_axes(station).get("e2")
        except ValueError as e:
            role, why = None, str(e)
        else:
            why = "it declares {}".format("no role for E2" if role is None else "E2 the {!r} axis".format(role))
        if role != "extruder":
            errors.append("step {}: the cell I/O drives the extruder as the external axis E2, but the station does not "
                          "declare E2 the extruder ({}): set Station.axes.e2 = \"extruder\"".format(i + 1, why))
    per_mm3 = float(((io.data.get("extruder") or {}).get("flow") or {}).get("per_mm3") or 1.0) if io else 1.0
    if io is None:
        msgs.append("WARNING: no cell I/O definition loaded: the extruder posts as comments")
    elif "extruder" not in io.data:
        msgs.append("WARNING: the cell I/O {} has no extruder section: the extruder posts as comments".format(io.name))
    area = bead_area(b.width, b.height, b.shape)
    recs.append(post.Rec("comment", {"text": "print {} ({}): nozzle {:g} mm, bead {:g} x {:g} mm ({}), area {:.4g} "
                                             "mm2, {} layers".format(st.kind, mat, b.nozzle, b.width, b.height,
                                                                     b.shape, area, len(job.layers))}))
    if mat == "plastic" and _f(p, "temperature") > 0:
        recs.append(post.Rec("comment", {"text": "barrel temperature {:g} C (source: {}); set it on the extruder "
                                                 "controller and wait until it is reached".format(
                                                     _f(p, "temperature"), p.get("material_source") or "user")}))
        recs.append(post.Rec("pause", {"seconds": -1, "text": "Barrel at {:g} C? Continue to print".format(
            _f(p, "temperature"))}))
    # ---- robot moves
    W = station.work_frame()
    zhop = _f(p, "z_hop") or b.height
    blend = (_f(p, "blend") or b.width / 4) / 1000.0
    rapid = float(station.rapid_speed)
    ftol = _f(p, "flow_tol", 0.05)
    prime = _f(p, "prime_s")
    moves = []            # (kind "travel"|"print", p mm, axis, path id, layer, flow mm3/s, v mm/s)
    end = None
    cur_layer_paths = []
    max_seg = _f(p, "step") or max(10.0, 2.0 * b.width)      # longest posted print segment, mm
    layer_top = {L.index: max((float(pth.points[:, 2].max()) for pth in L.paths), default=0.0) for L in job.layers}

    def travel(a, b_, ax_, li_, lay_, kind="travel", ax0=None):
        """Straight travel from a to b in pieces of at most 10 mm, so the simulation follows the linear move the
        controller makes; the nozzle axis turns from ax0 to ax_ along it (at most 2 deg per piece)."""
        a0 = ax_ if ax0 is None else ax0
        turn = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a0, ax_))))))
        n_ = max(1, int(math.ceil(float(np.linalg.norm(b_ - a)) / 10.0)), int(math.ceil(turn / 2.0)))
        for s_ in np.linspace(0, 1, n_ + 1)[1:]:
            v_ = a0 * (1 - s_) + ax_ * s_
            moves.append((kind if s_ == 1.0 else "travel", a + (b_ - a) * s_, v_ / np.linalg.norm(v_), li_, lay_,
                          0.0, rapid))

    for li, (L, path) in enumerate([(L, pth) for L in job.layers for pth in L.paths]):
        pts = path.points
        ax = path.axis if path.axis is not None else np.tile([0.0, 0.0, 1.0], (len(pts), 1))
        v = path.speed or job.speed
        hh = path.heights()
        if path.flow is not None:
            segA = np.r_[path.flow[:1], path.flow]
        else:
            segA = np.array([bead_area(b.width, max(h, 1e-6), b.shape) for h in hh])
        cont = end is not None and (np.linalg.norm(end - pts[0]) < 1e-6 or path.continues)
        if cont and np.linalg.norm(end - pts[0]) >= 1e-6:
            moves.append(("print", pts[0], ax[0], li, L.index, float(segA[0] * v), v))
        if not cont:
            if end is not None:
                up = end + np.array([0, 0, zhop])
                a_prev = moves[-1][2]
                travel(end, up, a_prev, li, L.index)
                # over the highest point of this layer and the last one, so the nozzle never drags on the print;
                # the nozzle turns to the next axis on the way across, not near the part
                zt = max(up[2], pts[0][2] + zhop, layer_top.get(L.index, 0.0) + zhop,
                         layer_top.get(L.index - 1, 0.0) + zhop)
                travel(up, np.r_[up[:2], zt], a_prev, li, L.index)
                travel(np.r_[up[:2], zt], np.r_[pts[0][:2], zt], ax[0], li, L.index, ax0=a_prev)
                travel(np.r_[pts[0][:2], zt], pts[0], ax[0], li, L.index, "start")
            else:
                moves.append(("travel", pts[0] + np.array([0, 0, zhop]), ax[0], li, L.index, 0.0, rapid))
                moves.append(("start", pts[0], ax[0], li, L.index, float(segA[0] * v), v))
        for k in range(1, len(pts)):
            # a long line is posted in pieces, so the simulated joints follow the straight line the robot draws
            n_ = max(1, int(math.ceil(float(np.linalg.norm(pts[k] - pts[k - 1])) / max_seg)))
            for s_ in np.linspace(0, 1, n_ + 1)[1:]:
                a_ = ax[k - 1] * (1 - s_) + ax[k] * s_
                moves.append(("print", pts[k - 1] + (pts[k] - pts[k - 1]) * s_, a_ / np.linalg.norm(a_), li,
                              L.index, float(segA[k] * v), v))
        end = pts[-1]
    moves.append(("travel", end + np.array([0, 0, max(zhop, 10.0)]), np.array([0, 0, 1.0]), -1, -1, 0.0, rapid))
    del cur_layer_paths
    # ---- inverse kinematics, point by point
    from .program import solve_start, tool_pose
    q_in = np.asarray(q, float).copy()

    def solve_all(mv):
        first = tool_pose(W, mv[0][1], mv[0][2])
        qq_, ok0 = solve_start(robot, first, q_in)
        if not ok0:
            msgs.append("step {}: the start of the print is out of reach".format(i + 1))
        qs_, oks_, poses_ = [], [], []
        for m in mv:
            T = tool_pose(W, m[1], m[2])
            qq_, ok = robot.solve_pose(T, qq_)
            qs_.append(qq_.copy())
            oks_.append(bool(ok))
            poses_.append(T)
        return qs_, oks_, poses_

    qs, oks, poses = solve_all(moves)
    # tilted nozzle: keep the wrist away from its singularity (|sin q5| >= sin 15 deg) by leaning the nozzle back
    # toward vertical where needed, then smooth the lean along the path so the wrist does not flip point to point
    tilted = np.array([float(m[2][2]) < 1 - 1e-9 for m in moves])
    if tilted.any():
        zax = np.array([0.0, 0.0, 1.0])
        scale = np.ones(len(moves))
        for k in np.where(tilted)[0]:
            if abs(math.sin(qs[k][4])) >= WRIST_MIN:
                continue
            for s_ in (0.75, 0.5, 0.25, 0.0):
                a_ = moves[k][2] * s_ + zax * (1 - s_)
                qk, okk = robot.solve_pose(tool_pose(W, moves[k][1], a_ / np.linalg.norm(a_)), qs[k])
                if okk and abs(math.sin(qk[4])) >= WRIST_MIN:
                    break
            scale[k] = s_
        if (scale < 1).any():
            win = 9
            sm = np.array([scale[max(0, k - win):k + win + 1].min() for k in range(len(scale))])
            # then averaged: a ramp into the reduced lean, never above what each point needs (the average of a
            # min-filtered signal over the same window stays below every point's own value)
            sm = np.convolve(np.pad(sm, win, mode="edge"), np.ones(2 * win + 1) / (2 * win + 1), mode="valid")
            n_red = int((sm < 1 - 1e-9).sum())
            new = []
            for k, m in enumerate(moves):
                if sm[k] < 1:
                    a_ = m[2] * sm[k] + zax * (1 - sm[k])
                    m = m[:2] + (a_ / np.linalg.norm(a_),) + m[3:]
                new.append(m)
            moves = new
            qs, oks, poses = solve_all(moves)
            msgs.append("step {}: nozzle tilt reduced at {} points to keep the wrist {:g} deg from its "
                        "singularity".format(i + 1, n_red, WRIST_MIN_DEG))
    q = qs[-1] if qs else q
    if backend is not None and getattr(backend, "checks_collision", False):
        # the samples and the motion between them (swept; program.motion_hits when the expansion passes it, with the
        # guards; until 2026-12-05 the samples only)
        if motion_hits is not None:
            mh = np.asarray(motion_hits(np.asarray(qs, float)), bool) if len(qs) else np.zeros(0, bool)
        else:
            # without the expansion's motion check (its table angle E1 and the guards) nothing here proves the moves:
            # every sample is marked (fail closed). Until 2026-12-06 a fallback checked the samples and the swept
            # motion without the table angle and without the guards (handoffs/tool_upright_fix4_audit.md, focus 5)
            mh = np.ones(len(qs), bool)
            msgs.append("step {}: no motion check was given for the print moves (the table angle and the guards): "
                        "every sample marked not proven".format(i + 1))
        hits = [int(k) for k in np.nonzero(mh)[0]]
        for k in hits:
            oks[k] = False
        msgs.append("step {}: collision check ({}): {} of {} samples in contact (samples or the motion into them)"
                    .format(i + 1, getattr(backend, "name", "cell"), len(hits), len(qs)))
    feeds = [m[0] in ("print",) for m in moves]
    add(i, st.title(), qs, feeds, oks)
    # ---- records and timing
    t = 0.0
    times = np.zeros(len(moves))
    on = False
    flow_now = 0.0
    vol = 0.0
    lay_start: Dict[int, float] = {}
    lay_end: Dict[int, float] = {}
    print_mm = travel_mm = 0.0
    prev_p = None
    dwell_total = 0.0
    last_speed = None
    cur_layer = None
    min_lt = _f(p, "min_layer_time")
    for k, m in enumerate(moves):
        kind, pm, ax, pid, lay, flow, v = m
        seg = float(np.linalg.norm(pm - prev_p)) if prev_p is not None else 0.0
        qq, T = qs[k], poses[k]
        if kind == "print":
            dt = seg / v if v > 0 else 0.0
            vol += seg * flow / v if v > 0 else 0.0
            print_mm += seg
        else:
            dt = seg / rapid if rapid > 0 else 0.0
            travel_mm += seg
        if kind != "print" and on:
            recs.append(post.Rec("extruder", {"on": False}))
            on = False
        if kind == "travel" and cur_layer is not None and lay != cur_layer and cur_layer in lay_start:
            lt = lay_end[cur_layer] - lay_start[cur_layer]
            if min_lt > 0 and lt < min_lt:
                recs.append(post.Rec("comment", {"text": "layer {} took {:.1f} s: wait {:.1f} s for the minimum layer "
                                                         "time".format(cur_layer + 1, lt, min_lt - lt)}))
                recs.append(post.Rec("dwell", {"seconds": min_lt - lt}))
                t += min_lt - lt
                dwell_total += min_lt - lt
        t += dt
        times[k] = t
        data = {"q": np.asarray(qq).tolist(), "pose": np.asarray(T).tolist()}
        if flow_kind == "axis":
            data["e2"] = vol * per_mm3
        if k == 0:
            recs.append(post.Rec("movej", {"q": data["q"]}))
        elif kind == "print":
            if not on or (flow_now > 0 and abs(flow - flow_now) / flow_now > ftol):
                recs.append(post.Rec("extruder", {"on": True, "flow": flow}))
                if not on and prime > 0:
                    recs.append(post.Rec("dwell", {"seconds": prime}))
                    t += prime
                    dwell_total += prime
                on, flow_now = True, flow
            if v != last_speed:
                recs.append(post.Rec("speed", {"linear": v}))
                last_speed = v
            data.update(cut=True, v=v, r=blend)
            recs.append(post.Rec("movel", data))
            lay_start.setdefault(lay, t - dt)
            lay_end[lay] = t
            cur_layer = lay
        else:
            if kind == "start":
                data.update(v=rapid)
                recs.append(post.Rec("movel", data))
            else:
                data.update(v=rapid)
                recs.append(post.Rec("movel", data))
        prev_p = pm
    if on:
        recs.append(post.Rec("extruder", {"on": False}))
    unreachable = len(oks) - sum(oks)
    if unreachable:
        msgs.append("step {}: {} of {} print points unreachable or colliding".format(i + 1, unreachable, len(oks)))
    nl = len(job.layers)
    layer_times = [lay_end[k] - lay_start[k] for k in sorted(lay_start)]
    v0 = job.speed
    flow0 = area * v0
    res = PrintResult(i, st.kind, job, nl, print_mm, travel_mm, sum(layer_times), t, flow0, unreachable,
                      len(moves), layer_times, gcode=gsum, payload=pay,
                      trace={"t": times.copy(), "kind": [m[0] for m in moves], "tip": np.array([m[1] for m in moves]),
                             "layer": np.array([m[4] for m in moves]), "q": np.asarray(qs), "ok": np.asarray(oks),
                             "work": station.work_frame()})
    msgs.append("step {}: {}: {} layers, print {:.0f} mm, travel {:.0f} mm, {:.0f} s ({:.1f} min) with {:.0f} s of "
                "dwell; flow {:.4g} mm3/s at {:g} mm/s; {} points".format(
                    i + 1, st.kind, nl, print_mm, travel_mm, t, t / 60, dwell_total, flow0, v0, len(moves)))
    # ---- pump (concrete)
    if mat == "concrete" and _f(p, "hose_bore") > 0:
        pr = materials.PRIORS["bingham_mortar_cfd"]
        Lh = _f(p, "hose_length") or materials.EXAMPLE_PRINTER["hose_length_m"]
        dP = buildability.dp_for_flow(flow0 * 1e-9, _f(p, "hose_bore") / 2000, Lh, pr["tau0_Pa"], pr["mu_p_Pa_s"])
        res.pump = {"dp_bar": dP / 1e5, "hose_bore_mm": _f(p, "hose_bore"), "hose_length_m": Lh,
                    "Q_l_min": flow0 * 6e-5, "rheology": pr["source"], "note": "Buckingham-Reiner, no lubrication "
                                                                                 "layer: an upper bound"}
        msgs.append("step {}: hose pressure {:.2f} bar (upper bound) for {:.2f} l/min".format(
            i + 1, dP / 1e5, flow0 * 6e-5))
    # ---- deposition and checks
    if p.get("deposit", True):
        try:
            res.deposit = _deposit(job, moves, times, qs, oks, robot, station, sp, p, b)
            msgs.append("step {}: {}".format(i + 1, res.deposit.summary()))
        except MemoryError:
            msgs.append("step {}: deposition skipped (the voxel grid is too large; set 'voxel')".format(i + 1))
    # ---- buildability (walls)
    if mat in ("concrete", "earth_cob", "clay"):
        lay_xy = [[pth.points[:, :2] for pth in L.paths] for L in job.layers]
        ts_ = [lay_start.get(k, 0.0) for k in range(nl)]
        te_ = [lay_end.get(k, 0.0) for k in range(nl)]
        hs = [float(np.median(L.paths[0].heights())) if L.paths else b.height for L in job.layers]
        sched = buildability.schedule_from_job_times(lay_xy, ts_, te_, hs, b.width)
        bu = buildability.law(str(p.get("build_up") or "linear"))
        res.build = buildability.check(sched, mat, str(p.get("mix") or "default"), bu, _f(p, "yield_stress"),
                                       _f(p, "density"), str(p.get("material_source") or ""))
        msgs.append("step {}: {}".format(i + 1, res.build.summary() if res.build.rows else "; ".join(res.build.notes)))
        for nte in res.build.notes:
            if res.build.rows:
                msgs.append("step {}: buildability: {}".format(i + 1, nte))
    elif mat == "plastic":
        msgs.append("step {}: wall stability is not checked for thermoplastics (no model in lithocam)".format(i + 1))
    ops_log.append({"step": i, "label": st.title(), "tool": sp_key, "feed": v0 * 60.0, "plunge_feed": 0.0,
                    "rpm": 0.0, "feed_mm": print_mm, "rapid_mm": travel_mm, "dwell_s": dwell_total, "seconds": t,
                    "points": len(moves), "print": res.summary(), "result": res})
    del spindles
    return q


def _deposit(job, moves, times, qs, oks, robot, station, sp, p, b):
    from ..printing import deposit
    from ..printing.extrusion import height_from_area
    from .program import CELLS, ROBOTS
    pts = np.array([m[1] for m in moves])
    cell = _f(p, "voxel") or max(min(b.width, b.height) / 2, 0.05)
    # keep the grid below ~25 M voxels
    ext = pts.max(0) - pts.min(0) + 2 * b.width
    while np.prod(np.ceil(ext / cell) + 1) > 2.5e7:
        cell *= 1.25
    stock = deposit.PrintStock.around(pts, cell, b.width)
    segs = []
    bead_vol = 0.0
    hs_by_layer: Dict[int, List[float]] = {}
    layer_pts: Dict[int, List[np.ndarray]] = {}
    for k in range(1, len(moves)):
        if moves[k][0] != "print":
            continue
        a, c = moves[k - 1][1], moves[k][1]
        lay = moves[k][4]
        flow, v = moves[k][5], moves[k][6]
        A = flow / v if v > 0 else 0.0
        h = max(height_from_area(A, b.width, b.shape), 1e-3)      # the bead height of this point from its area
        segs.append((a, c, b.width, h, times[k - 1], times[k]))
        bead_vol += float(np.linalg.norm(c - a)) * A
        hs_by_layer.setdefault(lay, []).append(h)
        layer_pts.setdefault(lay, []).append(c)
    keys = sorted(layer_pts)
    lpts = [np.asarray(layer_pts[k]) for k in keys]
    lh = [float(np.median(hs_by_layer[k])) for k in keys]
    # the layer times from the robot timing
    lt = []
    for k in keys:
        idx = [n for n, m in enumerate(moves) if m[0] == "print" and m[4] == k]
        lt.append(float(times[idx[-1]] - times[idx[0] - 1]) if idx else 0.0)
    # robot samples for the nozzle and arm checks (printing moves only, spread over the job)
    n = int(p.get("check_samples", 60) or 0)
    pr = [k for k, m in enumerate(moves) if m[0] == "print" and oks[k]]
    samples = []
    if n > 0 and pr:
        Ti = np.linalg.inv(robot.tcp_offset)
        for k in np.linspace(0, len(pr) - 1, min(n, len(pr))).astype(int):
            qq = qs[pr[k]]
            Tt = robot.tcp(qq)
            samples.append((float(times[pr[k]]), qq, Tt, Tt @ Ti))
    rm = None
    try:
        from ..offcut import RobotModel
        rm = RobotModel(robot, CELLS / ROBOTS[station.robot][1])
    except Exception as e:   # noqa: BLE001 - a cell without collision meshes: the arm check is skipped
        rm = None
        note = "arm check skipped: {}".format(e)
    else:
        note = "arm: capsules around the URDF collision geometry (wire saw links left out)"
    sol = sp.solids()
    gauge = sp.gauge()
    tcp_mm = sp.tcp(0.0)[:3, 3] * 1000
    body = deposit.body_points(sol, free_mm=sp.nose_length + 2 * b.height, tcp_mm=tcp_mm)
    del gauge
    return deposit.run(stock, segs, lpts, lh, b.width, bead_vol, lt, _f(p, "min_layer_time"),
                       _f(p, "max_overhang_deg"), samples, rm, body, station.work_frame(),
                       notes=[note, "nozzle: the extruder body except the last {:.0f} mm above the tip (where the bead "
                                    "is laid)".format(sp.nose_length + 2 * b.height)], shape=b.shape)


def cli(a: List[str]) -> Dict[str, object]:
    """api CLI: `gcode FILE [FEATURE]` (summary and the arc check) or `print STATION PROGRAM` (print results)."""
    from ..printing import gcode as gc
    from . import api
    if a[0] == "gcode":
        if len(a) < 2:
            raise api.ApiError("gcode needs FILE [FEATURE]")
        try:
            tp = gc.parse(a[1])
            return {"summary": tp.summary(), "arc_check": gc.arc_loss(a[1], a[2] if len(a) > 2 else None)}
        except (OSError, ValueError) as e:
            raise api.ApiError(str(e)) from None
    if len(a) < 3:
        raise api.ApiError("print needs STATION PROGRAM")
    s = api.Session.open(a[1])
    r = s.simulate(a[2])
    return {"summary": r.summary(), "errors": r.errors, "steps": [x.summary() for x in results(r.expansion)]}


def results(expansion) -> List[PrintResult]:
    """The PrintResults of an expansion, in step order."""
    return [o["result"] for o in getattr(expansion, "ops", []) if isinstance(o, dict) and "result" in o]
