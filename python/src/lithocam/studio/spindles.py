# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Spindles and tool drives on the robot flange, holding the cutter.

The stack along the flange z axis, from the flange face outwards:

    adapter plate  ->  spindle body  ->  nose / collet nut  ->  cutter (shank in the collet, then the flutes)

The TCP is the cutter tip: plate + body + nose + the cutter's stickout from the collet face. The spindle axis may be
offset sideways from the flange axis (side-mounted spindles); the TCP keeps the spindle axis as its z.

Presets marked "example" are placeholder geometry to edit; presets from a datasheet name their source. lithocam
does not invent speeds or powers: those fields are 0 (= not stated) unless a source gives them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Spindle:
    id: str
    name: str
    plate_thickness: float = 10.0     # mm, adapter plate on the flange
    plate_diameter: float = 90.0
    body_diameter: float = 80.0       # mm
    body_length: float = 180.0
    nose_diameter: float = 40.0       # collet nut
    nose_length: float = 30.0
    axis_offset: Tuple[float, float] = (0.0, 0.0)   # mm, spindle axis from the flange axis (x, y)
    collet: str = "ER20"
    max_collet_mm: float = 13.0       # largest shank the collet takes
    max_rpm: float = 0.0              # 0 = not stated
    power_w: float = 0.0
    mass_kg: float = 0.0
    control: str = ""                 # how the robot program commands it (I/O, analog, URCap, VFD)
    source: str = "example"
    # Side-mounted spindle whose end-effector TCP is given in the flange frame (x y z mm, a b c degrees): the cutter
    # axis is the TCP frame z axis, not the flange axis. None = the coaxial stack above.
    tcp_flange: Optional[Tuple[float, ...]] = None
    # Angle head: a column of `head_drop` mm along the flange z axis, then the spindle turned by `head_angle_deg` about
    # the flange y axis (90 = a right-angle head: the cutter axis along the flange x axis, as on the side-mounted stone
    # spindles of the Q-LAB cells). 0 = the coaxial stack. The body, nose and cutter follow the turned axis.
    head_angle_deg: float = 0.0
    head_drop: float = 0.0
    # Optional load data, empty by default (lithocam invents no mass): the centre of gravity of the spindle unit in the
    # flange frame (x y z mm) when a datasheet states it, and the mass of each body ("plate", "body", "nose", "column")
    # in kg. studio.cog uses them for the load data of KRL and RAPID programs.
    cog_mm: Optional[Tuple[float, float, float]] = None
    body_masses_kg: Optional[Dict[str, float]] = None
    # Body of a side-mounted spindle (tcp_flange): cylinders (name, diameter mm, length mm, base frame as x y z mm,
    # a b c deg in the flange frame, the cylinder running from the base along its z), from geometry data only (the
    # Q-LAB presets: an enclosing cylinder of the end effector's own mesh, read at run time). None = no body sizes:
    # the spindle is not collision geometry and the plan says so.
    body_cylinders: Optional[List[Tuple[str, float, float, Tuple[float, ...]]]] = None

    def gauge(self) -> float:
        """Flange face to collet face, mm (an angle head: column end to collet face along the cutter axis)."""
        return self.plate_thickness + self.body_length + self.nose_length

    def head_frame(self) -> np.ndarray:
        """Start of the spindle body in the flange frame (mm): z along the cutter axis."""
        a = np.radians(self.head_angle_deg)
        T = np.eye(4)
        T[:3, :3] = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])
        T[:3, 3] = [self.axis_offset[0], self.axis_offset[1], self.head_drop]
        return T

    def is_angle_head(self) -> bool:
        return self.tcp_flange is None and abs(self.head_angle_deg) > 1e-9

    def tcp(self, tool_stickout_mm: float) -> np.ndarray:
        """TCP (cutter tip) in the flange frame, metres."""
        T = np.eye(4)
        if self.is_angle_head():
            H = self.head_frame()
            T[:3, :3] = H[:3, :3]
            T[:3, 3] = (H[:3, 3] + H[:3, 2] * (self.gauge() + tool_stickout_mm)) / 1000
            return T
        if self.tcp_flange is not None:
            from lithocam.robomove import rpy_matrix
            x, y, z, a, b, c = self.tcp_flange[:6]
            T[:3, :3] = rpy_matrix(a, b, c)
            T[:3, 3] = np.array([x, y, z]) / 1000 + T[:3, 2] * tool_stickout_mm / 1000
            return T
        T[0, 3], T[1, 3] = self.axis_offset[0] / 1000, self.axis_offset[1] / 1000
        T[2, 3] = (self.gauge() + tool_stickout_mm) / 1000
        return T

    def parts(self) -> List[Tuple[str, float, float, float]]:
        """(name, diameter mm, z0 mm, length mm) of the coaxial cylinders, in the flange frame along z."""
        if self.tcp_flange is not None or self.is_angle_head():
            return []   # side-mounted or angle head: see solids(); the coaxial stack does not describe it
        z = 0.0
        out = [("plate", self.plate_diameter, z, self.plate_thickness)]
        z += self.plate_thickness
        out.append(("body", self.body_diameter, z, self.body_length))
        z += self.body_length
        out.append(("nose", self.nose_diameter, z, self.nose_length))
        return out

    def collet_frame(self) -> np.ndarray:
        """The spindle's collet face in the flange frame (mm): z along the cutter axis, towards the tip. The cutter
        and everything the tool table adds to it (studio.spindles.collision_cutter) are placed from this frame."""
        if self.tcp_flange is not None:
            B = self.tcp(0.0).copy()
            B[:3, 3] *= 1000                    # collet face = the TCP with no stickout
            return B
        if self.is_angle_head():
            H = self.head_frame()
            B = H.copy()
            B[:3, 3] += H[:3, 2] * self.gauge()
            return B
        B = np.eye(4)
        B[:3, 3] = [self.axis_offset[0], self.axis_offset[1], self.gauge()]
        return B

    def solids(self, cutter=()) -> List[Tuple[str, float, float, np.ndarray]]:
        """Every cylinder of the spindle and the cutter as (name, diameter mm, length mm, base frame in the flange
        frame, mm; the cylinder runs from the base along its z). `cutter`: cutter_parts(...) measured from the collet
        face. Covers the coaxial stack, the angle head and (cutter only) a side-mounted tcp_flange spindle."""
        out = []
        if self.tcp_flange is not None:
            from lithocam.robomove import rpy_matrix
            for name, d, ln, f in (self.body_cylinders or ()):
                F = np.eye(4)
                F[:3, :3] = rpy_matrix(*f[3:6])
                F[:3, 3] = f[:3]
                out.append((name, float(d), float(ln), F))
            B = self.collet_frame()
        else:
            if self.is_angle_head():
                col = np.eye(4)
                col[:3, 3] = [self.axis_offset[0], self.axis_offset[1], 0.0]
                out.append(("plate", self.plate_diameter, self.plate_thickness, col))
                c2 = col.copy()
                c2[2, 3] = self.plate_thickness
                out.append(("column", self.nose_diameter * 2, max(self.head_drop - self.plate_thickness, 0.0), c2))
                H = self.head_frame()
                z, parts = 0.0, [("body", self.body_diameter, self.plate_thickness + self.body_length),
                                 ("nose", self.nose_diameter, self.nose_length)]
                H0 = H.copy()
                H0[:3, 3] -= H[:3, 2] * self.body_diameter / 2   # the body starts behind the column axis
                for name, d, ln in parts:
                    F = H0.copy()
                    F[:3, 3] += H[:3, 2] * z
                    out.append((name, d, ln + (self.body_diameter / 2 if name == "body" else 0.0), F))
                    z += ln + (self.body_diameter / 2 if name == "body" else 0.0)
                B = self.collet_frame()
            else:
                for name, d, z0, ln in self.parts():
                    F = np.eye(4)
                    F[:3, 3] = [self.axis_offset[0], self.axis_offset[1], z0]
                    out.append((name, d, ln, F))
                B = self.collet_frame()
        for name, d, z0, ln in cutter:
            F = B.copy()
            F[:3, 3] += B[:3, 2] * z0
            out.append((name, d, ln, F))
        return [s for s in out if s[1] > 0 and s[2] > 0]


def cutter_parts(tool, stickout_mm: float) -> List[Tuple[str, float, float, float]]:
    """(name, diameter mm, z0 mm from the collet face, length mm): the shank, then the cutting part to the tip.
    A saw blade (a tool with a kerf and an arbor bore) is an arbor to the blade, then the blade, its kerf thick and
    centred on the TCP."""
    D = float(getattr(tool, "diameter", 0.0) or 0.0)
    kerf = float(getattr(tool, "kerf", 0.0) or 0.0)
    bore = float(getattr(tool, "bore_diameter", 0.0) or 0.0)
    if kerf > 0 and bore > 0 and "disc" in str(getattr(tool, "kind", "")).lower():
        arbor = max(stickout_mm - kerf / 2, 0.0)
        out = [("shank", bore, 0.0, arbor)] if arbor > 0 else []
        return out + [("flutes", D, arbor, kerf)]
    flute = float(getattr(tool, "flute_length", 0.0) or 0.0)
    flute = min(flute if flute > 0 else stickout_mm, stickout_mm)
    shank_d = float(getattr(tool, "shank_diameter", 0.0) or 0.0) or min(D, 12.0) or D
    shank_len = max(stickout_mm - flute, 0.0)
    out = []
    if shank_len > 0:
        out.append(("shank", shank_d, 0.0, shank_len))
    out.append(("flutes", D, shank_len, flute))
    return out


def stickout(tool, default: float = 40.0) -> float:
    """Cutter length out of the collet, mm: the tool's stickout, else flute length + 15 mm, else `default`."""
    s = float(getattr(tool, "stickout", 0.0) or 0.0)
    if s > 0:
        return s
    f = float(getattr(tool, "flute_length", 0.0) or 0.0)
    return f + 15.0 if f > 0 else default


# Tool kinds that do not sit in a collet (arbor-mounted or not rotary): no cutter collision bodies for them
# (program.lc_kinds_without_shank reads this list).
NO_COLLET_KINDS = ("DiscSaw", "DiamondWire", "MultiWireSaw", "GangSaw", "ChainSaw", "ChainMortiser", "BandSaw",
                   "PlanerHead", "Waterjet", "Knife", "BushHammer", "Chisel", "Splitter", "FlameTorch",
                   "AggregateHead", "FaceMill", "CupWheel", "ProfileWheel", "PolishingPad", "AbrasiveBrush",
                   "GrindingDisc")
NECK_KINDS = ("TSlotMill", "KeyholeMill", "DovetailMill")    # a neck of unstated length between the head and shank
# Arbor-mounted rotary tools of NO_COLLET_KINDS (2026-11-17, decision 6): their head is collision geometry. A saw blade
# is a disc of the tool's diameter and kerf centred on the TCP; another arbor head is a cylinder of its diameter and
# length ending at the TCP. Both are cutting bodies (allowed against the part, checked against everything else).
SAW_KINDS = ("DiscSaw", "GangSaw")
ARBOR_KINDS = SAW_KINDS + ("PlanerHead", "AggregateHead", "FaceMill", "CupWheel", "ProfileWheel", "PolishingPad",
                           "AbrasiveBrush", "GrindingDisc")
EXTENSION_TOL_MM = 0.01


@dataclass
class CutterBodies:
    """Collision bodies of a mounted tool, measured along the cutter axis from the spindle collet face (z = 0, +z
    towards the tip), mm.

    rigid:   (name, diameter, z0, length) cylinders that must never touch anything: the shank above the flutes, the
             tool's holder, the extension holder. They are checked against the part, the table and the cell.
    cutting: (name, shape, diameter, z0, length) the cutting part: "cylinder" from z0 over length, or "sphere" of
             that diameter centred at z0 (length 0). The CAM kernel and the stock simulation own it against the
             part; the collision check pairs it with everything else (table, fixtures, the robot).
    notes:   why a body the tool would have is not modelled (missing tool data; no length is invented)."""
    rigid: List[Tuple[str, float, float, float]] = field(default_factory=list)
    cutting: List[Tuple[str, str, float, float, float]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def key(self) -> tuple:
        return (tuple((n, round(d, 6), round(z, 6), round(ln, 6)) for n, d, z, ln in self.rigid),
                tuple((n, s, round(d, 6), round(z, 6), round(ln, 6)) for n, s, d, z, ln in self.cutting))


def collision_cutter(tool, stickout_mm: Optional[float] = None, extension_mm: float = 0.0,
                     extension=()) -> CutterBodies:
    """The collision bodies of `tool` in its spindle (CutterBodies), from the tool table only.

    stickout_mm: the stickout the TCP uses (studio.spindles.stickout, the default when None); the tip is at
    extension_mm + stickout_mm. extension_mm: the extension holder's projection out of the spindle collet face
    (Station.tool_extensions); extension: its segments [(diameter, length), ...] from the tool side back (a statue
    step's 'extension' field, statue.parse_extension). They must add up to extension_mm.

    Shank (above the flutes, from the flute length to the gauge line): needs flute_length, shank_diameter and the
    tool's own stickout; any of them missing, no shank body and a note (the TCP's default stickout of flute + 15 mm
    is a planning default, not a measured length). Cutting part: the flutes (a ball end mill: a ball at the tip and
    the flutes above it); without a flute length the whole stickout counts as cutting part when the tool states it.
    Holder: holder_diameter x holder_length behind the tool's collet face (where the stickout is measured from)."""
    kind = str(getattr(tool, "kind", "")).split(".")[-1]
    tid = str(getattr(tool, "id", "") or "?")
    out = CutterBodies()
    if kind in ARBOR_KINDS:
        return _arbor_bodies(tool, kind, tid, stickout_mm)
    if kind in NO_COLLET_KINDS:
        return out                       # not rotary on a spindle (wire, chain, knife, ...): not modelled here
    D = float(getattr(tool, "diameter", 0.0) or 0.0)
    fl = float(getattr(tool, "flute_length", 0.0) or 0.0)
    so_tool = float(getattr(tool, "stickout", 0.0) or 0.0)
    sd = float(getattr(tool, "shank_diameter", 0.0) or 0.0)
    so = float(stickout(tool) if stickout_mm is None else stickout_mm)
    e = max(float(extension_mm or 0.0), 0.0)
    tip = e + so
    # extension holder: segments from the tool side back, ending at the tool's collet face z = e
    segs = [(float(d), float(ln)) for d, ln in (extension or ()) if float(ln) > 0]
    if segs:
        total = sum(ln for _, ln in segs)
        if e <= 0:
            out.notes.append("tool {}: the extension holder {} is not in the station's tool extensions (the TCP "
                             "does not include it): not collision geometry".format(tid, "; ".join(
                                 "{:g} x {:g} mm".format(d, ln) for d, ln in segs)))
        elif abs(total - e) > EXTENSION_TOL_MM:
            out.notes.append("tool {}: the extension segments add up to {:g} mm, the station's projection is {:g} "
                             "mm: extension not collision geometry".format(tid, total, e))
        else:
            z = e
            for d, ln in segs:
                if d > 0:
                    out.rigid.append(("extension", d, z - ln, ln))
                z -= ln
    elif e > 0:
        out.notes.append("tool {}: the extension holder ({:g} mm projection) has no diameters in the tool data: not "
                         "collision geometry".format(tid, e))
    hd = float(getattr(tool, "holder_diameter", 0.0) or 0.0)
    hl = float(getattr(tool, "holder_length", 0.0) or 0.0)
    if hd > 0 and hl > 0:
        out.rigid.append(("holder", hd, e - hl, hl))
    elif hd > 0 or hl > 0:
        out.notes.append("tool {}: holder {} without its {}: holder not collision geometry".format(
            tid, "diameter" if hd > 0 else "length", "length" if hd > 0 else "diameter"))
    if D <= 0:
        out.notes.append("tool {}: no diameter: the cutter is not collision geometry".format(tid))
        return out
    # cutting part
    if fl > 0:
        L = min(fl, so)
        if kind == "BallEndMill" and L >= D / 2:
            out.cutting.append(("ball", "sphere", D, tip - D / 2, 0.0))
            if L > D / 2:
                out.cutting.append(("flutes", "cylinder", D, tip - L, L - D / 2))
        else:
            out.cutting.append(("flutes", "cylinder", D, tip - L, L))
    elif so_tool > 0:
        out.cutting.append(("flutes", "cylinder", D, e, so_tool))
        out.notes.append("tool {}: no flute length: the shank above the flutes is not collision geometry (the whole "
                         "{:g} mm stickout is treated as cutting part)".format(tid, so_tool))
        return out
    else:
        out.notes.append("tool {}: no flute length and no stickout: the cutter is not collision geometry".format(tid))
        return out
    # shank: from the flutes to the gauge line (the tool's collet face)
    if so_tool <= 0:
        out.notes.append("tool {}: no stickout in the tool data (the TCP uses flute + 15 mm): the shank above the "
                         "flutes is not collision geometry".format(tid))
    elif sd <= 0:
        out.notes.append("tool {}: no shank diameter: the shank above the flutes is not collision geometry".format(
            tid))
    elif kind in NECK_KINDS and float(getattr(tool, "neck_diameter", 0.0) or 0.0) > 0:
        out.notes.append("tool {}: the neck length is not in the tool data: the shank above the head is not "
                         "collision geometry".format(tid))
    elif so_tool > fl:
        out.rigid.append(("shank", sd, e, so_tool - fl))
    return out


def _arbor_bodies(tool, kind: str, tid: str, stickout_mm: Optional[float]) -> CutterBodies:
    """The head of an arbor tool (ARBOR_KINDS) as a cutting body, from the tool table only: a saw blade of the tool's
    diameter, kerf thick, centred on the TCP; another head of its diameter over its length up to the TCP. A missing
    dimension leaves the body out with a note (the plan carries it as a WARNING: the tool is not checked). The arbor
    shaft (bore diameter, from the collet face to the head) when the tool states its bore and its own stickout."""
    out = CutterBodies()
    D = float(getattr(tool, "diameter", 0.0) or 0.0)
    saw = kind in SAW_KINDS
    t = float(getattr(tool, "kerf" if saw else "length", 0.0) or 0.0)
    so = float(stickout(tool) if stickout_mm is None else stickout_mm)
    if D <= 0 or t <= 0:
        miss = " and ".join(w for w, v in (("diameter", D), ("kerf" if saw else "length", t)) if v <= 0)
        out.notes.append("tool {}: {} without its {} in the tool data: the {} is not collision geometry, the plan "
                         "does not check it against the table, the turntable or the robot".format(
                             tid, kind, miss, "blade" if saw else "head"))
        return out
    z0 = so - t / 2 if saw else so - t
    out.cutting.append(("blade" if saw else "head", "cylinder", D, z0, t))
    bore = float(getattr(tool, "bore_diameter", 0.0) or 0.0)
    so_tool = float(getattr(tool, "stickout", 0.0) or 0.0)
    if bore > 0 and so_tool > 0 and z0 > 0:
        out.rigid.append(("arbor", bore, 0.0, z0))
    elif z0 > 0:
        out.notes.append("tool {}: no {} in the tool data: the arbor between the collet face and the {} is not "
                         "collision geometry".format(tid, "bore diameter" if bore <= 0 else "stickout",
                                                     "blade" if saw else "head"))
    return out


PRESETS: Dict[str, Spindle] = {
    # Datasheet values where the source states them; body geometry is estimated (sources give no dimensions).
    "cm_pds": Spindle("cm_pds", "Compact Modul CM-PDS, ER20 (UR URCap spindle)",
                      plate_thickness=12, plate_diameter=80, body_diameter=70, body_length=190, nose_diameter=35,
                      nose_length=28, collet="ER20", max_collet_mm=13.0, max_rpm=12000, power_w=1250,
                      control="URCap program node (speed, start/stop); ISO 9409-1-50-4-M6 flange; 230 VAC drive",
                      source="UR marketplace listing CM-PDS (power, speed, ER20 2-13 mm, flange); body size "
                             "estimated (EXAMPLE sizes: the sources give no dimensions)"),
    "hx3c": Spindle("hx3c", "Hiteco Robotech HX 3C, HSK63F (robot electrospindle)",
                    plate_thickness=30, plate_diameter=220, body_diameter=160, body_length=360, nose_diameter=63,
                    nose_length=60, collet="HSK63F", max_collet_mm=25.0, max_rpm=24000, power_w=20000, mass_kg=25.0,
                    control="VFD and EtherCAT; automatic pneumatic tool change; sensors S1/S2/S3",
                    source="EtherCAT product listing Hiteco HX 3C (20 kW S1, 24,000 rpm, HSK63F, 25 kg, liquid "
                           "cooled); body size estimated (EXAMPLE sizes: the sources give no dimensions)"),
    "ur10e_example":Spindle("ur10e_example", "Light electrospindle, ER11 (example size, UR10e)",
                             plate_thickness=12, plate_diameter=80, body_diameter=62, body_length=170,
                             nose_diameter=22, nose_length=20, collet="ER11", max_collet_mm=7.0,
                             control="digital out on / analog speed (set per cell)"),
    "kr120_example": Spindle("kr120_example", "Milling electrospindle, ER32 (example size, KR120)",
                             plate_thickness=25, plate_diameter=200, body_diameter=150, body_length=330,
                             nose_diameter=50, nose_length=45, collet="ER32", max_collet_mm=20.0,
                             control="VFD: $OUT start, $ANOUT speed (set per cell)"),
    "irb6700_example": Spindle("irb6700_example", "Milling electrospindle, ER32 (example size, IRB 6700)",
                               plate_thickness=25, plate_diameter=200, body_diameter=150, body_length=330,
                               nose_diameter=50, nose_length=45, collet="ER32", max_collet_mm=20.0,
                               control="VFD: SetDO start, SetAO speed (set per cell)"),
    # Right-angle saw heads: the blade axis 90 degrees from the flange axis, so the blade stays vertical while the arm
    # comes in from above. The layout follows the side-mounted spindles of the Quarra Stone Q-LAB cells (the cutter
    # axis along the flange x axis, the same head carrying mills and 632-840 mm blades). Sizes are examples.
    "kr120_saw_head": Spindle("kr120_saw_head", "Right-angle saw head, 50 mm arbor (example size, KR120)",
                              plate_thickness=25, plate_diameter=200, body_diameter=150, body_length=180,
                              nose_diameter=60, nose_length=40, collet="arbor 50", max_collet_mm=50.0,
                              head_angle_deg=90.0, head_drop=180.0,
                              control="VFD: $OUT start, $ANOUT speed (set per cell)",
                              source="example size; side-mounted layout as in the Quarra Stone Q-LAB end effectors"),
    "ur10e_saw_head": Spindle("ur10e_saw_head", "Right-angle saw head, 22.23 mm arbor (example size, UR10e)",
                              plate_thickness=12, plate_diameter=80, body_diameter=70, body_length=110,
                              nose_diameter=35, nose_length=25, collet="arbor 22.23", max_collet_mm=22.23,
                              head_angle_deg=90.0, head_drop=90.0,
                              control="digital out on / analog speed (set per cell)",
                              source="example size; side-mounted layout as in the Quarra Stone Q-LAB end effectors"),
    # Printing end effectors (studio/print_ops.py, docs/PRINTING.md): the TCP is the nozzle tip; body = barrel or
    # cartridge, nose = nozzle. Every size and mass is an EXAMPLE to replace with the extruder's datasheet.
    "ur10e_pellet_extruder": Spindle("ur10e_pellet_extruder", "Pellet screw extruder, 4 mm nozzle (example size, "
                                     "UR10e)", plate_thickness=12, plate_diameter=90, body_diameter=90,
                                     body_length=240, nose_diameter=16, nose_length=25, collet="nozzle 4 mm",
                                     max_collet_mm=0.0, mass_kg=6.0,
                                     control="digital out: heaters and screw on; analog out: screw speed (set per "
                                             "cell)", source="example size and mass"),
    "kr120_clay_extruder": Spindle("kr120_clay_extruder", "Clay ram/screw extruder, 10 mm nozzle (example size, "
                                   "KR120)", plate_thickness=25, plate_diameter=200, body_diameter=160,
                                   body_length=420, nose_diameter=30, nose_length=60, collet="nozzle 10 mm",
                                   max_collet_mm=0.0, mass_kg=35.0,
                                   control="$OUT start, $ANOUT screw speed or E2 axis (set per cell)",
                                   source="example size and mass"),
    "irb6700_clay_extruder": Spindle("irb6700_clay_extruder", "Clay ram/screw extruder, 10 mm nozzle (example "
                                     "size, IRB 6700)", plate_thickness=25, plate_diameter=200, body_diameter=160,
                                     body_length=420, nose_diameter=30, nose_length=60, collet="nozzle 10 mm",
                                     max_collet_mm=0.0, mass_kg=35.0,
                                     control="SetDO start, SetAO screw speed or eax_b axis (set per cell)",
                                     source="example size and mass"),
    "ur10e_concrete_nozzle": Spindle("ur10e_concrete_nozzle", "Concrete nozzle head, 50 mm bore (example size, "
                                     "UR10e; pump and hose off the robot)", plate_thickness=12, plate_diameter=90,
                                     body_diameter=76, body_length=200, nose_diameter=60, nose_length=80,
                                     collet="nozzle 50 mm", max_collet_mm=0.0, mass_kg=4.0,
                                     control="pump start/stop and speed from the pump controller through the cell "
                                             "I/O; the hose drag on the flange is not modelled",
                                     source="example size and mass; 50 mm bore, an EXAMPLE nozzle size"
                                            ""),
    # Drawing and chiselling end effectors (studio/draw_ops.py, docs/DRAWING.md, docs/CHISEL.md). Pen: body = the
    # spring-loaded pen holder, nose = the pen guide; the TCP is the pen tip at rest (the tool's stickout). Chisel:
    # body = the pneumatic hammer, nose = the chisel retainer; the TCP is the chisel tip. Every size and mass is an
    # EXAMPLE to replace with the real holder or hammer.
    "ur10e_pen_example": Spindle("ur10e_pen_example", "Spring-loaded pen holder (example size, UR10e)",
                                 plate_thickness=12, plate_diameter=80, body_diameter=40, body_length=90,
                                 nose_diameter=16, nose_length=20, collet="pen guide 12 mm", max_collet_mm=0.0,
                                 mass_kg=0.6, control="none (no drive); pen down and up are robot moves",
                                 source="example size and mass"),
    "kr120_pen_example": Spindle("kr120_pen_example", "Spring-loaded pen holder (example size, KR120)",
                                 plate_thickness=25, plate_diameter=200, body_diameter=60, body_length=150,
                                 nose_diameter=20, nose_length=30, collet="pen guide 16 mm", max_collet_mm=0.0,
                                 mass_kg=2.0, control="none (no drive); pen down and up are robot moves",
                                 source="example size and mass"),
    "ur10e_chisel_example": Spindle("ur10e_chisel_example", "Pneumatic chisel hammer (example size, UR10e)",
                                    plate_thickness=12, plate_diameter=80, body_diameter=45, body_length=180,
                                    nose_diameter=30, nose_length=40, collet="chisel retainer (example)",
                                    max_collet_mm=0.0, mass_kg=2.5,
                                    control="digital out: air valve on / off (set per cell)",
                                    source="example size and mass"),
    "kr120_chisel_example": Spindle("kr120_chisel_example", "Pneumatic chisel hammer (example size, KR120)",
                                    plate_thickness=25, plate_diameter=200, body_diameter=60, body_length=260,
                                    nose_diameter=40, nose_length=50, collet="chisel retainer (example)",
                                    max_collet_mm=0.0, mass_kg=8.0,
                                    control="$OUT air valve on / off (set per cell)", source="example size and mass"),
}
DEFAULT_FOR_ROBOT = {"ur10e": "cm_pds", "kr120": "hx3c", "irb6700": "irb6700_example"}


def preset(key: str) -> Spindle:
    """A preset by key; ValueError names the valid keys."""
    if key not in PRESETS:
        raise ValueError("unknown spindle preset '{}'; valid: {}".format(key, ", ".join(sorted(PRESETS))))
    return PRESETS[key]


def to_dict(s: Spindle) -> Dict:
    return asdict(s)


def from_dict(d: Dict) -> Spindle:
    d = dict(d)
    d["axis_offset"] = tuple(d.get("axis_offset", (0.0, 0.0)))
    if d.get("tcp_flange") is not None:
        d["tcp_flange"] = tuple(d["tcp_flange"])
    if isinstance(d.get("cog_mm"), (list, tuple)):
        # anything else is kept as written (123 raised a raw TypeError at reload: wiresaw fixes 9, finding 4); the
        # load data then refuse it with the reason (studio.cog.tool_payload: the payload is not known, ruling D10)
        d["cog_mm"] = tuple(d["cog_mm"])
    if d.get("body_cylinders") is not None:
        d["body_cylinders"] = [(str(n), float(dd), float(ln), tuple(f)) for n, dd, ln, f in d["body_cylinders"]]
    return Spindle(**d)


def has_body(sp: "Spindle") -> bool:
    """True when the spindle's own body is collision geometry (Spindle.solids() holds more than the cutter)."""
    return bool(sp.solids())


def enclosing_cylinder(V_mm: np.ndarray, tcp: np.ndarray, name: str = "body"):
    """The cylinder along the TCP z axis that holds every vertex V (n, 3) mm, flange frame: its axis through the
    vertices' mean across that axis, its ends at their extreme heights. (name, diameter, length, base frame x y z a b
    c) for Spindle.body_cylinders, or None when the TCP's collet face lies outside it (the mesh is not in the flange
    frame the TCP assumes)."""
    from lithocam.robomove import rpy_matrix
    V = np.asarray(V_mm, float).reshape(-1, 3)
    R = np.asarray(tcp, float)[:3, :3]
    o = np.asarray(tcp, float)[:3, 3] * 1000.0
    L = (V - o) @ R                       # vertices in the TCP frame
    c = L[:, :2].mean(axis=0)
    r = float(np.max(np.hypot(L[:, 0] - c[0], L[:, 1] - c[1])))
    z0, z1 = float(L[:, 2].min()), float(L[:, 2].max())
    if not (z0 - 1.0 <= 0.0 <= z1 + 1.0) or float(np.hypot(*c)) > r:
        return None
    base = o + R @ np.array([c[0], c[1], z0])
    T = np.eye(4)
    T[:3, :3] = R
    # a b c of R (KUKA Rz Ry Rx, as tcp_flange)
    b = float(np.degrees(np.arcsin(-max(-1.0, min(1.0, R[2, 0])))))
    a = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    cc = float(np.degrees(np.arctan2(R[2, 1], R[2, 2])))
    assert np.allclose(rpy_matrix(a, b, cc), R, atol=1e-9)
    return (name, 2.0 * r, z1 - z0, (float(base[0]), float(base[1]), float(base[2]), a, b, cc))


def _qlab_body(folder, ee):
    """The enclosing cylinder (enclosing_cylinder) of a Q-LAB end effector's own mesh when the backup holds it, read
    at run time (nothing of it is stored here); None otherwise."""
    from pathlib import Path, PureWindowsPath
    from lithocam import robomove as rm
    name = PureWindowsPath(ee.file).name
    hits = sorted(Path(folder).rglob(name))
    if not hits or not name.lower().endswith(".iv"):
        return None
    V = np.vstack([sh.vertices for sh in rm.read_iv(hits[0])]) * 1000.0      # read_iv returns metres
    sp = Spindle("probe", "probe", tcp_flange=tuple(ee.tcp[:6]))
    return enclosing_cylinder(V, sp.tcp(0.0), "body")


def register_qlab(root=None) -> List[str]:
    """Add one preset per Quarra Stone Q-LAB spindle end effector (KR480MT-D, KR480MT-M, KR500), read at run time
    from the local clone (LITHOCAM_QLAB or the default path; see lithocam.robomove). Nothing from the clone is
    stored in this repository. Returns the keys added (empty when the clone is absent)."""
    from lithocam import robomove as rm
    added = []
    for folder in rm.find_backups(root):
        if folder.name.endswith("_Good"):
            continue   # same spindle end effector in the _Good copy of the KR500 cell
        cb = rm.read_cell_backup(folder)
        ee = rm.spindle_end_effector(cb)
        if ee is None or len(ee.tcp) < 6:
            continue
        key = "qlab_" + folder.name.lower().replace("-", "_").replace("cellkr500_quarrastone_00", "kr500")
        body = _qlab_body(folder, ee)
        words = ""
        if cb.lang and cb.lang.apt:
            words = "KRL words {} (Q-LAB L_ file); ".format(
                ", ".join(v[0] + v[1] for v in cb.lang.apt.values() if v[0]))
        PRESETS[key] = Spindle(
            key, "Quarra Stone spindle, {} cell (Q-LAB end effector, side-mounted)".format(folder.name),
            control=words + "start/stop and speed as the cell program sets them",
            tcp_flange=tuple(ee.tcp[:6]), body_cylinders=None if body is None else [body],
            source="{}, {}/{}: end effector '{}' TCP; {}; collet and speeds not stated".format(
                rm.CREDIT, folder.parent.name, folder.name, ee.name,
                "body: the cylinder enclosing its mesh, read at run time" if body is not None
                else "body size not stated (no mesh in the backup)"))
        added.append(key)
    for robot, key in (("kr480_r3330_mt", "qlab_kr480mt_d"), ("kr500_r2830_mt", "qlab_kr500")):
        if key in PRESETS:
            DEFAULT_FOR_ROBOT[robot] = key
    return added


try:
    register_qlab()
except Exception:   # noqa: BLE001  (a missing or odd clone must never break the studio)
    pass
