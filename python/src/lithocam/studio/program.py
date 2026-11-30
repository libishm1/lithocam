# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Station and program model of the studio, and its expansion into a joint trajectory and post records.

A station holds one robot cell, a work frame with a part and a stock, the tool library and programs. A program is
an ordered list of steps (catalog.StepSpec ids with parameters). Expansion walks the steps:

  movej        joint interpolation to the stored joints;
  movel        TCP pose interpolation (straight line, rotation about a fixed axis), damped least-squares IK;
  machining    the generator's CL path (mm, work frame), tool axis along -z of the work frame, IK point by point
               seeded with the previous solution; the approach comes in from the clearance plane;
  others       post records only (tool, speed, I/O, pause, comment).

Everything is pure Python (numpy + the C++ core) so it is testable without Qt.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import post
from . import catalog, cell_limits as _cell_limits, cog, spindles
from . import progress_events as _progress_events   # PROGRESS: stage reports for the progress panel (no Qt)
from .kinematics import Robot, axis_angle, load_urdf, rotation_error, transform

def _cells_dir() -> Path:
    """LITHOCAM_CELLS, else the bundle's cells/ in a frozen executable, else the repo's cells/."""
    import os
    import sys
    if os.environ.get("LITHOCAM_CELLS"):
        return Path(os.environ["LITHOCAM_CELLS"])
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "cells"
    repo = Path(__file__).resolve().parents[4] / "cells"
    return repo if repo.is_dir() else Path(__file__).resolve().parents[1] / "cells"     # a wheel bundles cells/


CELLS = _cells_dir()
ROBOTS = {"ur10e": ("UR10e", "ur10e.urdf", "urscript"), "kr120": ("KUKA KR120 R2500 PRO", "kr120.urdf", "krl"),
          # dimensions from the public KUKA KR 500 FORTEC manual (cells/make_cells.py); KRL post
          "kr480_r3330_mt": ("KUKA KR 480 R3330 MT", "kr480_r3330_mt.urdf", "krl"),
          "kr500_r2830_mt": ("KUKA KR 500 R2830 MT", "kr500_r2830_mt.urdf", "krl"),
          # ROS-Industrial abb_irb6700_support (Apache-2.0), cells/meshes/irb6700; RAPID post
          "irb6700": ("ABB IRB 6700-200/2.60", "irb6700.urdf", "rapid")}
# Controller base frame in the URDF base_link frame. UR controllers' "base" is base_link turned by pi about z
# (ur_description); KUKA and ABB writers post joint targets only, so their base frame is not needed yet.
CONTROLLER_BASE = {"ur10e": np.diag([-1.0, -1.0, 1.0, 1.0])}
POST_OPTIONS = {"ur10e": {"cut_motion": "movep", "blend_mm": 0.5}, "kr120": {}, "kr480_r3330_mt": {},
                "kr500_r2830_mt": {}, "irb6700": {}}
def post_options(robot: str, dialect: str) -> Dict[str, object]:
    """Writer options for a cell: cutting motion, blend and the controller base frame (URScript only)."""
    if dialect != "urscript" or robot not in CONTROLLER_BASE:
        return {}
    return dict(POST_OPTIONS.get(robot, {}), base_frame=CONTROLLER_BASE[robot])


HOME = {"ur10e": [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0], "kr120": [0.0, -1.5708, 1.5708, 0.0, 0.5, 0.0],
        "kr480_r3330_mt": [0.0, -1.5708, 1.5708, 0.0, 0.5, 0.0], "kr500_r2830_mt": [0.0, -1.5708, 1.5708, 0.0, 0.5, 0.0],
        # IRB 6700 zero pose: upper arm vertical, forearm horizontal; wrist bent 30 degrees (flange 2.1 m up)
        "irb6700": [0.0, 0.0, 0.0, 0.0, 0.5236, 0.0]}


@dataclass
class Step:
    kind: str
    params: Dict[str, object] = field(default_factory=dict)
    label: str = ""

    @property
    def spec(self) -> catalog.StepSpec:
        return catalog.BY_ID[self.kind]

    def title(self) -> str:
        if self.label:
            return self.label
        t = self.spec.label
        tool = self.params.get("tool")
        return "{} [{}]".format(t, tool) if tool else t


@dataclass
class Program:
    name: str = "Main"
    steps: List[Step] = field(default_factory=list)


@dataclass
class Station:
    robot: str = "ur10e"
    work_xyz: List[float] = field(default_factory=lambda: [0.7, 0.0, 0.0])   # m, robot base frame
    work_rpy: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])   # deg
    part_path: str = ""
    stock: Optional[Dict[str, float]] = None                                  # mm, work frame
    tool_library: str = ""                                                    # CSV; "" = built-in survey tools
    tool_length: float = 0.0                                                  # mm; 0 = from the tool
    spindle: Optional[object] = None    # None = the cell's default preset; a preset key; or a Spindle as a dict
    material: str = "granite"     # workpiece material class (lithocam.cutting_data.MATERIALS)
    rapid_speed: float = 100.0    # mm/s for links and retracts near the stone (a cell setting; set it for your cell)
    robot_factor: float = 1.0     # feed factor for robot stiffness (user-set; no published value)
    ruled_path: str = ""          # ruled-face JSON of the part (python -m lithocam.ruled part.step --json)
    # {"diameter": m, "height": m}: the part sits on a rotary table. "driven" says who turns it: "operator" (default:
    # the program stops and asks), "e1" (a coordinated external axis E1 of a KUKA or ABB controller; with it
    # "e1_limits_deg", "e1_speed_deg_s" and "e1_max_step_deg", placeholders until set for the cell) or "io" (a PLC
    # turns it on an output request and reports done on an input: "io" holds the actions, see table_io_ops)
    turntable: Optional[Dict[str, object]] = None
    # cell I/O definition (lithocam.cell_io JSON): "" = none (process records post as comments, with a warning);
    # "default" = the cell's shipped placeholder file cells/<robot>_io.json; else a path
    cell_io: str = ""
    programs: List[Program] = field(default_factory=lambda: [Program()])
    # named robot positions: {"name", "joints" (deg), "pose" (4x4 tool pose, m, robot base), "tool" (id or "")}
    targets: List[Dict[str, object]] = field(default_factory=list)
    # link planning between cuts (lithocam.linkplan): None = LINK_PLANNING_DEFAULTS; keys as there
    link_planning: Optional[Dict[str, object]] = None
    # collision geometry of an STL part: None or {"mode": "mesh"} = the triangle mesh; {"mode": "pieces", "cell_mm",
    # "max_pieces", "max_points"} = conservative convex voxel-cell hulls (planner.mesh_collision_pieces), far faster
    collision_part: Optional[Dict[str, object]] = None
    # the least gap each rigid body class keeps from the stone, the table and the pedestal, mm (studio.cell_limits,
    # 2026-11-24): {class: mm} or {class: {obstacle: mm}}. None = not set: 0 mm (contact only) and a warning
    body_clearance: Optional[Dict[str, object]] = None
    # True: a finishing step posts against the roughing as generated when no record of the roughing as planned is
    # available (studio.stock_guard.rough_refusal; recorded in the header). None = refused then
    rough_unchecked_ok: Optional[bool] = None
    # the engagement limit of a finishing tool against the stone present, per tool id: {id: mm} or {id: {"mm": mm,
    # "source": text}}, mm = the most stone above the finished part its cutting part may meet (finishing allowance
    # plus tolerance; studio.stock_guard, O69). Job data: no default; a finishing step whose tool has none posts no
    # cut (an error)
    stone_engagement_mm: Optional[Dict[str, object]] = None
    # the most the tool's true path may lie from a posted move, mm (the controller's path accuracy for this cell, job
    # data). The stone model's joined credit of the roughing erodes the tool by it, or by the roughing step's own
    # stated `tolerance` (studio.stock_guard._path_tol). None = not stated: no default; a roughing step that states
    # no tolerance then earns no joined credit
    path_accuracy_mm: Optional[float] = None
    # how far the cable and hose dressing lets axis 4, axis 6, their sum and the turntable turn (studio.cell_limits):
    # per entry a measured value with its date, or the data to derive one. None = the suggested value, flagged
    cable_allowance: Optional[Dict[str, object]] = None
    # extension holders: {tool id: projection mm}, the extension's length out of the spindle collet face (the tool's
    # collet face moves that far out; statue.tooling_options). The TCP of that tool grows by it
    tool_extensions: Optional[Dict[str, float]] = None
    # largest corner deviation (mm) approximate positioning may cut off the programmed path: KUKA $APO.CDIS with
    # C_DIS, ABB zone data, UR blend radius on linear moves along cuts and links; plunges, tool changes, I/O and
    # dwells stop exactly. 0 = exact stop at every point
    path_tolerance_mm: float = 0.5
    # True: path_tolerance_mm is the cell's stated value, not the code default above. Only then does the stone
    # model's joined credit of the roughing take it (studio.stock_guard._corner_tol, owner decision 2026-11-30);
    # None = only the default exists: no joined credit. Nothing else reads this field
    path_tolerance_stated: Optional[bool] = None
    # joint acceleration limit (rad/s2, one value or one per joint) for the rate check (lithocam.ratecheck); None =
    # ratecheck.EXAMPLE_JOINT_ACCEL, an example value reported as such, not the controller's
    joint_accel: Optional[object] = None
    # controller profile (lithocam.controller): the program size limits of the robot's controller, its state and
    # history. None = the suggested default of the robot (controller_profiles.json), untouched
    controller: Optional[Dict[str, object]] = None
    # fixed obstacles of the cell (lithocam.cellscene, 2026-11-17). table: a fixed work table {"size_mm": [x, y, z],
    # "origin": {"xyz": mm, "rpy": deg}} (box centre, work frame); None = the stock footprint when there is a stock and
    # no turntable. floor_z_mm: the floor plane (robot base frame, mm); None = no floor body. fixtures: [{"name",
    # "size_mm" or "mesh" (+ "scale"), "origin" (work frame), "on_turntable", "touches_part"}]
    table: Optional[Dict[str, object]] = None
    floor_z_mm: Optional[float] = None
    fixtures: Optional[List[Dict[str, object]]] = None
    # a user-defined end-effector file (lithocam.endeffector JSON), relative to the station file like part_path; its
    # bodies go into the collision cell (planner.make_backend). "" = the spindle model alone
    end_effector: str = ""
    # the part as a model stack (lithocam.modelstack): {"version", "units": "mm", "source", "modifiers"}; None = the
    # part is the file part_path. Evaluated by studio.api.Session.model() and the studio's Model panel
    part_model: Optional[Dict[str, object]] = None
    # named selections of edges and face groups (lithocam.edgeselect.Selection records by name); a step refers to one
    # by its `selection` parameter and is refilled from it before every simulation (studio.model_api)
    selections: Optional[Dict[str, object]] = None
    # the geometry (lithocam.modelstack.geometry_hash) the ruled-face JSON was made for, when a caller bound it
    # (studio.api.Session.set_ruled_path); None: the file belongs to the model stack's source, or no stack
    ruled_for: Optional[str] = None
    # set when a model stack changed the part and ruled_path was cleared for it: {"path", "ruled_for", "reason",
    # ...}; the wire and disc ruled steps are errors until the faces are made again (studio.model_api)
    ruled_cleared: Optional[Dict[str, object]] = None

    def target(self, name: str) -> Optional[Dict[str, object]]:
        return next((t for t in self.targets if t.get("name") == name), None)

    def add_target(self, joints_rad, pose, tool: str = "", name: str = "") -> Dict[str, object]:
        """Store a position under a new or given name (an existing name is overwritten)."""
        if not name:
            k = len(self.targets) + 1
            while self.target("T{}".format(k)) is not None:
                k += 1
            name = "T{}".format(k)
        t = {"name": name, "joints": [math.degrees(v) for v in joints_rad],
             "pose": np.asarray(pose, dtype=float).tolist(), "tool": tool}
        old = self.target(name)
        if old is not None:
            old.update(t)
            return old
        self.targets.append(t)
        return t

    def work_frame(self) -> np.ndarray:
        return transform(self.work_xyz, [math.radians(a) for a in self.work_rpy])

    def spindle_model(self) -> "spindles.Spindle":
        if isinstance(self.spindle, str):
            return spindles.preset(self.spindle)               # a preset by key, e.g. "kr120_saw_head"
        if self.spindle:
            return spindles.from_dict(self.spindle)
        return spindles.PRESETS[spindles.DEFAULT_FOR_ROBOT.get(self.robot, "ur10e_example")]

    def tool_tcp(self, tool) -> np.ndarray:
        """Cutter tip in the flange frame (metres): the spindle stack plus the cutter's stickout, or the tool
        length override measured from the flange."""
        if self.tool_length > 0:
            T = np.eye(4)
            T[2, 3] = self.tool_length / 1000
            return T
        ext = float((self.tool_extensions or {}).get(str(getattr(tool, "id", "")), 0.0) or 0.0)
        return self.spindle_model().tcp(spindles.stickout(tool) + ext)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @staticmethod
    def load(path) -> "Station":
        """Read a station file; relative part, ruled, tool-library and cell I/O paths are relative to the file."""
        path = Path(path)
        st = Station.from_json(path.read_text(encoding="utf-8"))
        for k in ("part_path", "ruled_path", "tool_library", "cell_io", "end_effector"):
            v = getattr(st, k)
            if v and "${LITHOCAM_DATA}" in v:          # the user data cache (lithocam.statue.cache_dir)
                from ..statue import expand_data_path
                v = expand_data_path(v)
                setattr(st, k, v)
            if v and v != "default" and not Path(v).is_absolute():
                setattr(st, k, str((path.parent / v).resolve()))
        return st

    @staticmethod
    def from_json(text: str) -> "Station":
        d = json.loads(text)
        progs = [Program(p["name"], [Step(**s) for s in p["steps"]]) for p in d.pop("programs", [])]
        from dataclasses import fields as _fields
        known = {f.name for f in _fields(Station)}
        st = Station(**{k: v for k, v in d.items() if k in known})   # extra keys (a title for menus) are kept out
        st.programs = progs or [Program()]
        return st


def load_robot(name: str) -> Robot:
    return load_urdf(CELLS / ROBOTS[name][1])


# ---------------------------------------------------------------- turntable modes
TABLE_MODES = ("operator", "e1", "io")
# E1 axis values used when the station does not set them. PLACEHOLDERS: no value comes from a real table; set the
# travel, speed and the largest table step per wire ruling for your cell.
TABLE_E1_DEFAULTS = {"e1_limits_deg": [-360.0, 360.0], "e1_speed_deg_s": 30.0, "e1_max_step_deg": 10.0}
# dialects that post a coordinated external axis E1 (KRL E6AXIS/E6POS, RAPID extax eax_a)
E1_DIALECTS = ("krl", "rapid")


def table_settings(turntable: Optional[Dict[str, object]]) -> Dict[str, object]:
    """The turntable's mode and E1 axis values with the placeholder defaults filled in; "placeholders" lists the
    E1 keys the station did not set."""
    tt = dict(turntable or {})
    out = {"driven": str(tt.get("driven", "operator") or "operator")}
    out["placeholders"] = [k for k in TABLE_E1_DEFAULTS if tt.get(k) is None]
    for k, v in TABLE_E1_DEFAULTS.items():
        out[k] = tt[k] if tt.get(k) is not None else v
    out["e1_limits_deg"] = [float(v) for v in out["e1_limits_deg"]]
    out["e1_speed_deg_s"] = float(out["e1_speed_deg_s"])
    out["e1_max_step_deg"] = float(out["e1_max_step_deg"])
    out["io"] = tt.get("io")
    return out


def table_angle_in_range(deg: float, lo: float, hi: float) -> Optional[float]:
    """The table angle equal to `deg` up to whole turns that lies inside [lo, hi] (deg): `deg` itself when it does,
    else the one nearest to it; None when no whole turn brings it inside. The part stands the same at both."""
    deg, lo, hi = float(deg), float(lo), float(hi)
    if lo - 1e-9 <= deg <= hi + 1e-9:
        return deg
    k0 = int(math.floor((deg - hi) / 360.0))
    cands = [deg - 360.0 * k for k in range(k0 - 1, k0 + 3) if lo - 1e-9 <= deg - 360.0 * k <= hi + 1e-9]
    return min(cands, key=lambda v: abs(v - deg)) if cands else None


def check_table(station: "Station") -> Tuple[str, List[str], List[str]]:
    """(mode used, errors, warnings) for the station's turntable. The mode used is "" without a turntable. A mode the
    cell cannot run is an error (posting is refused) and the expansion goes on in operator mode."""
    if station.turntable is None:
        return "", [], []
    ts = table_settings(station.turntable)
    mode = ts["driven"]
    errors: List[str] = []
    warns: List[str] = []
    dialect = ROBOTS.get(station.robot, ("", "", ""))[2]
    if mode not in TABLE_MODES:
        errors.append("turntable driven '{}' is not one of {}".format(mode, ", ".join(TABLE_MODES)))
        return "operator", errors, warns
    if mode == "e1":
        if station.robot == "ur10e" or dialect not in E1_DIALECTS:
            errors.append("the {} has no external axis: its {} program cannot drive the turntable as a coordinated "
                          "axis E1. Set the turntable to driven 'operator' (the program stops for the operator) or "
                          "'io' (a PLC turns it through the cell I/O).".format(
                              ROBOTS.get(station.robot, (station.robot,))[0], dialect or "controller"))
            return "operator", errors, warns
        lo, hi = ts["e1_limits_deg"]
        if not lo < hi or ts["e1_speed_deg_s"] <= 0 or ts["e1_max_step_deg"] <= 0:
            errors.append("turntable E1: limits must be [lo, hi] with lo < hi, speed and max step > 0")
            return "operator", errors, warns
        if ts["placeholders"]:
            warns.append("WARNING: turntable E1 {} are PLACEHOLDER values ({}): set them for your cell".format(
                ", ".join(ts["placeholders"]), ", ".join("{} {}".format(k, ts[k]) for k in ts["placeholders"])))
        warns.append("WARNING: E1 = the turntable angle about +z of the work frame, 0 = the part as loaded; the "
                     "controller's external-axis configuration (KUKA $EX_AX_NUM and $ETx machine data, ABB mechanical "
                     "unit) is not written by lithocam and must match it")
    if mode == "io":
        try:
            table_io_ops(station, 0.0)
        except ValueError as e:
            errors.append(str(e))
            return "operator", errors, warns
    return mode, errors, warns


def table_io_ops(station: "Station", deg: float) -> List[list]:
    """Neutral I/O operations (lithocam.cell_io) that ask the cell PLC to turn the table to `deg` and wait for it.

    turntable["io"] = {"angle": {"register": name|index, "type": "float"|"int", "per_deg": 1.0} (optional: the target
    angle written to a register or group output), "request": [actions] (cell I/O actions, e.g. a digital output
    pulse), "done": {"di": port, "value": true} (the PLC's in-position input), "release": [actions] (optional, after
    done)}. Ports are checked for the station's controller like a cell I/O file. No value comes from a real cell."""
    from .. import cell_io
    io = (station.turntable or {}).get("io")
    dialect = ROBOTS.get(station.robot, ("", "", "urscript"))[2]
    if not isinstance(io, dict) or not io.get("request") or not isinstance(io.get("done"), dict):
        raise ValueError("turntable driven 'io' needs turntable.io with 'request' actions and a 'done' input "
                         "(cell I/O action syntax), set for your cell")
    bad = set(io) - {"angle", "request", "done", "release", "note"}
    if bad:
        raise ValueError("turntable.io: unknown key(s) {}".format(sorted(bad)))
    ops: List[list] = [["comment", "turntable to {:.3f} deg by the cell PLC".format(float(deg))]]
    a = io.get("angle")
    if a is not None:
        if not isinstance(a, dict) or "register" not in a or set(a) - {"register", "type", "per_deg", "note"}:
            raise ValueError("turntable.io.angle needs {'register': ..., 'type': 'float'|'int', 'per_deg': ...}")
        typ = a.get("type", "float")
        v = float(deg) * float(a.get("per_deg", 1.0))
        cell_io._check_action("turntable.io.angle", {"register": a["register"], "value": v, "type": typ}, dialect)
        ops.append(["register", a["register"], int(round(v)) if typ == "int" else v, typ])
    cell_io._check_actions("turntable.io.request", io["request"], dialect)
    cell_io._check_input("turntable.io.done", io["done"], dialect)
    cell_io._check_actions("turntable.io.release", io.get("release", []), dialect)
    acts = cell_io.CellIO({"controller": dialect})
    fmt = {"rpm": "0", "tool": "", "pocket": ""}
    ops += [list(o) for o in acts._acts(io["request"], fmt)]
    ops.append(["wait_di", io["done"]["di"], bool(io["done"].get("value", True))])
    ops += [list(o) for o in acts._acts(io.get("release", []), fmt)]
    return ops


def table_record(station: "Station", mode: str, deg: float) -> post.Rec:
    """The table record of a setup or face change: operator mode keeps the plain {"deg"} record."""
    if mode == "e1":
        return post.Rec("table", {"deg": float(deg), "driven": "e1"})
    if mode == "io":
        return post.Rec("table", {"deg": float(deg), "driven": "io", "ops": table_io_ops(station, deg)})
    return post.Rec("table", {"deg": float(deg)})


def down_pose(work: np.ndarray, p_mm: Sequence[float]) -> np.ndarray:
    """TCP pose with the tool axis along -z of the work frame (x kept), at a work-frame point in mm."""
    T = np.eye(4)
    T[:3, :3] = work[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = work[:3, :3] @ (np.asarray(p_mm, dtype=float) / 1000) + work[:3, 3]
    return T


def tool_pose(work: np.ndarray, p_mm: Sequence[float], axis=None, spin: float = 0.0) -> np.ndarray:
    """TCP pose at a work-frame point (mm). `axis`: unit tool axis in the work frame, from the tip to the holder
    (None = the work z axis, as down_pose). `spin` (rad) turns the tool about its axis; a spindle tool cuts the
    same at every spin, so the robot planner chooses it."""
    if axis is None:
        T = down_pose(work, p_mm)
    else:
        a = np.asarray(axis, dtype=float)
        a = a / np.linalg.norm(a)
        z = -(work[:3, :3] @ a)                              # tool z points from the flange to the tip
        xr = work[:3, 0] - z * (work[:3, 0] @ z)
        if np.linalg.norm(xr) < 1e-6:
            xr = work[:3, 1] - z * (work[:3, 1] @ z)
        x = xr / np.linalg.norm(xr)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
        T[:3, 3] = work[:3, :3] @ (np.asarray(p_mm, dtype=float) / 1000) + work[:3, 3]
    if spin:
        T = T.copy()
        T[:3, :3] = T[:3, :3] @ axis_angle(np.array([0.0, 0.0, 1.0]), spin)
    return T


def tool_poses(work: np.ndarray, P_mm, A, S) -> np.ndarray:
    """tool_pose of many points at once: P_mm (n, 3), A (n, 3) tool axes with NaN rows for None, S (n,) spins.
    Same construction as tool_pose (to rounding)."""
    P = np.asarray(P_mm, dtype=float).reshape(-1, 3)
    A = np.asarray(A, dtype=float).reshape(-1, 3)
    S = np.asarray(S, dtype=float).reshape(-1)
    n = len(P)
    Rw = work[:3, :3]
    R = np.broadcast_to(Rw @ np.diag([1.0, -1.0, -1.0]), (n, 3, 3)).copy()
    has = ~np.isnan(A[:, 0])
    if has.any():
        a = A[has] / np.linalg.norm(A[has], axis=1)[:, None]
        z = -(a @ Rw.T)
        xr = Rw[:, 0] - z * (z @ Rw[:, 0])[:, None]
        small = np.linalg.norm(xr, axis=1) < 1e-6
        if small.any():
            xr[small] = Rw[:, 1] - z[small] * (z[small] @ Rw[:, 1])[:, None]
        x = xr / np.linalg.norm(xr, axis=1)[:, None]
        R[has] = np.stack([x, np.cross(z, x), z], axis=2)
    spin = S != 0
    if spin.any():
        s, c = np.sin(S[spin]), np.cos(S[spin])
        Rz = np.zeros((int(spin.sum()), 3, 3))
        Rz[:, 0, 0] = Rz[:, 1, 1] = 1.0 - (1.0 - c)
        Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 2, 2] = -s, s, 1.0
        R[spin] = R[spin] @ Rz
    T = np.zeros((n, 4, 4))
    T[:, :3, :3] = R
    T[:, :3, 3] = (P / 1000) @ Rw.T + work[:3, 3]
    T[:, 3, 3] = 1.0
    return T


def _move_bank(robot, wk, rmoves, spins_of):
    """A closed-form PoseBank (studio.analytic_ik) over the moves x candidate spins, or None without a closed form.
    spins_of(k0, k1) -> (k1 - k0, C) spins of the candidates of moves k0..k1-1."""
    from .analytic_ik import PoseBank, for_robot
    if robot.dof != 6 or for_robot(robot) is None:
        return None
    P = np.array([m[1] for m in rmoves], dtype=float).reshape(-1, 3)
    A = np.array([m[2] if len(m) > 2 and m[2] is not None else (np.nan, np.nan, np.nan) for m in rmoves],
                 dtype=float).reshape(-1, 3)

    def poses(k0, k1):
        S = np.asarray(spins_of(k0, k1), dtype=float)
        C = S.shape[1]
        return tool_poses(wk, np.repeat(P[k0:k1], C, axis=0), np.repeat(A[k0:k1], C, axis=0),
                          S.reshape(-1)).reshape(k1 - k0, C, 4, 4)
    return PoseBank(robot, len(rmoves), poses)


WRIST_MARGIN = 0.5      # |sin q5| below this (q5 within 30 deg of the wrist singularity) is penalised on linear links
WRIST_WEIGHT = 1.0      # rad^2 at the singularity itself: far above a 10 deg joint step (0.03 rad^2)


def _solve_five_axis(robot: Robot, backend, wk, rmoves, q, spins, linear_links: bool = False):
    """Joints per move with the spin about the tool axis left to the planner.

    With a collision backend: a ladder graph (studio.planner) over spins x IK branches, collision checks lazy on
    the cell meshes (robot links, spindle, part). Without one: damped least squares, trying the spins nearest the
    previous one first. Returns (joints, ok flags, chosen spin per move).

    `linear_links`: every move after the first posts as a linear move, so it must stay in one arm configuration.
    A move that needs a jump (a wrist unwind, another IK branch) is marked not ok instead of being joined by a joint
    move the controller would not run. The spin candidates are then tracks (`_spin_tracks`): each keeps the tool's
    orientation continuous from move to move, as a linear move does, so an axis turn never reads as a spin jump."""
    from .planner import ladder
    track = _spin_tracks(wk, rmoves, spins) if linear_links else [list(spins)] * len(rmoves)
    if backend is not None and getattr(backend, "checks_collision", False):
        inv_tcp = np.linalg.inv(robot.tcp_offset)
        from .core import _flag
        if _flag("LITHOCAM_SP2_VECTOR") and rmoves and len({len(t) for t in track}) == 1 and len(track[0]):
            # SP2: every candidate pose in one batch (tool_poses: the construction of tool_pose, equal to rounding,
            # about 1e-16; LITHOCAM_SP2_VECTOR=0 builds them one by one)
            C = len(track[0])
            P = np.array([m[1] for m in rmoves], dtype=float).reshape(-1, 3)
            A = np.array([m[2] if len(m) > 2 and m[2] is not None else (np.nan, np.nan, np.nan) for m in rmoves],
                         dtype=float).reshape(-1, 3)
            TT = tool_poses(wk, np.repeat(P, C, axis=0), np.repeat(A, C, axis=0),
                            np.asarray(track, dtype=float).reshape(-1)) @ inv_tcp
            rungs = list(TT.reshape(len(rmoves), C, 4, 4))
        else:
            rungs = [[tool_pose(wk, m[1], m[2] if len(m) > 2 else None, s) @ inv_tcp for s in track[j]]
                     for j, m in enumerate(rmoves)]
        # linear links: a node with the wrist inside WRIST_MARGIN of its singularity (|sin q5| small) costs extra, so
        # the ladder keeps a disc step on the side of the blade the wrist can follow
        nc = (lambda Q: WRIST_WEIGHT * np.maximum(0.0, WRIST_MARGIN - np.abs(np.sin(Q[:, 4]))) ** 2) \
            if linear_links else None
        res = ladder(rungs, backend, seed=q, max_step=math.radians(10), node_cost=nc)
        by = {r: (qq, c) for r, qq, c in zip(res.rungs, res.joints, res.choice)}
        jumps = set(b for b in getattr(res, "breaks", []) if b > 0) if linear_links else set()
        qs, oks, chosen = [], [], []
        last = np.asarray(q, dtype=float)
        for k in range(len(rmoves)):
            if k in by:
                last, c = np.asarray(by[k][0]), by[k][1]
                qs.append(last)
                oks.append(k not in jumps)
                chosen.append(track[k][c])
            else:
                qs.append(last)
                oks.append(False)
                chosen.append(chosen[-1] if chosen else 0.0)
        return qs, oks, chosen
    if linear_links:
        return _solve_tracks_dls(robot, wk, rmoves, q, track)
    qs, oks, chosen = [], [], []
    s_prev = 0.0
    m0 = rmoves[0]
    q, ok = solve_start(robot, tool_pose(wk, m0[1], m0[2] if len(m0) > 2 else None, 0.0), q)
    prev_kind = "rapid"
    # with a closed form every (move, spin) pose is solved in batches up front; bank.solve(k, c, q) is then
    # solve_pose of that pose from q (and solve_start adds nothing: the closed form already searched every branch)
    sidx = {s: c for c, s in enumerate(spins)}
    bank = _move_bank(robot, wk, rmoves, lambda k0, k1: np.tile(np.asarray(spins, float), (k1 - k0, 1)))
    for km, m in enumerate(rmoves):
        order = sorted(spins, key=lambda s: abs(math.remainder(s - s_prev, 2 * math.pi)))
        free = m[0] != "feed" or prev_kind != "feed"       # moves into or out of a cut are joint moves
        best = None
        for s in order[:4]:
            if bank is not None:
                qq, ok = bank.solve(km, sidx[s], q)
            else:
                T = tool_pose(wk, m[1], m[2] if len(m) > 2 else None, s)
                qq, ok = robot.solve_pose(T, q)
                if not ok and free:
                    qq, ok = solve_start(robot, T, q, tries=8)
            if ok and (free or float(np.max(np.abs(qq - q))) < math.radians(20)):
                best = (qq, s)
                break
        prev_kind = m[0]
        if best is None:
            # no continuous solution: mark the point, but move on with the nearest solution so the next points
            # are judged from where the robot would be, not from a stale configuration
            cands = [bank.solve(km, sidx[s], q) if bank is not None else
                     robot.solve_pose(tool_pose(wk, m[1], m[2] if len(m) > 2 else None, s), q) for s in order[:4]]
            cands = [c for c, ok in cands if ok]
            if cands:
                q = min(cands, key=lambda c: float(np.max(np.abs(c - q))))
            qs.append(q)
            oks.append(False)
            chosen.append(s_prev)
        else:
            q, s_prev = best
            qs.append(q)
            oks.append(True)
            chosen.append(s_prev)
    return qs, oks, chosen


def _spin_tracks(wk, rmoves, spins):
    """Per move, one spin per candidate track. Track k starts at spins[k] on the first move; on each later move it
    takes the spin whose tool x axis is nearest the track's x axis on the move before (parallel transport about the
    turning tool axis). `tool_pose` measures spin from the work x axis projected across the tool axis, which flips
    when a horizontal tool axis turns through x; the tracks do not."""
    ax = [m[2] if len(m) > 2 else None for m in rmoves]
    rows = [np.asarray(spins, dtype=float)]
    R0 = tool_pose(wk, rmoves[0][1], ax[0], 0.0)[:3, :3]
    for j in range(1, len(rmoves)):
        R1 = tool_pose(wk, rmoves[j][1], ax[j], 0.0)[:3, :3]
        s = rows[-1]
        xp = np.outer(R0[:, 0], np.cos(s)) + np.outer(R0[:, 1], np.sin(s))   # 3 x ns: previous x axes
        z = R1[:, 2]
        d = xp - np.outer(z, z @ xp)
        new = np.arctan2(R1[:, 1] @ d, R1[:, 0] @ d)
        keep = np.linalg.norm(d, axis=0) < 1e-9                              # tool axis along the old x: keep
        rows.append(np.where(keep, s, new))
        R0 = R1
    return [r.tolist() for r in rows]


def _centre_winds(robot: Robot, q) -> np.ndarray:
    """The same pose with each joint whose range spans more than one turn (the UR wrists, +-360 degrees) moved by
    whole turns to the wind nearest the middle of its range, so a long path that keeps turning the wrist one way
    has the most travel left before a limit."""
    q = np.asarray(q, dtype=float).copy()
    lo, hi = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
    for j in range(len(q)):
        if hi[j] - lo[j] > 2 * math.pi + 1e-9:
            mid = 0.5 * (lo[j] + hi[j])
            v = mid + math.remainder(q[j] - mid, 2 * math.pi)
            if lo[j] <= v <= hi[j]:
                q[j] = v
    return q


def _solve_tracks_dls(robot: Robot, wk, rmoves, q, track):
    """Damped least squares along spin tracks for moves posted as linear moves: only the first move may pick any
    configuration; every later move must follow from the one before within 20 degrees per joint, else it is marked
    not ok (the joints move on with the nearest solution so the next points are judged from there)."""
    ns = len(track[0])
    qs, oks, chosen = [], [], []
    c_prev = 0
    m0 = rmoves[0]
    q, ok = solve_start(robot, tool_pose(wk, m0[1], m0[2] if len(m0) > 2 else None, track[0][0]), q)
    q = _centre_winds(robot, q)
    bank = _move_bank(robot, wk, rmoves, lambda k0, k1: np.asarray(track[k0:k1], dtype=float))
    for k_, m in enumerate(rmoves):
        order = sorted(range(ns), key=lambda c: min((c - c_prev) % ns, (c_prev - c) % ns))[:4]
        ax = m[2] if len(m) > 2 else None
        best = None
        for c in order:
            if bank is not None:                          # solve_pose from q, solved in batches up front
                qq, ok = bank.solve(k_, c, q)
            else:
                T = tool_pose(wk, m[1], ax, track[k_][c])
                qq, ok = robot.solve_pose(T, q)
                if not ok and k_ == 0:
                    qq, ok = solve_start(robot, T, q, tries=8)
            if ok and k_ == 0:
                qq = _centre_winds(robot, qq)
            if ok and (k_ == 0 or float(np.max(np.abs(qq - q))) < math.radians(20)):
                best = (qq, c)
                break
        if best is None:
            cands = [bank.solve(k_, c, q) if bank is not None else
                     robot.solve_pose(tool_pose(wk, m[1], ax, track[k_][c]), q) for c in order]
            cands = [cc for cc, ok in cands if ok]
            if cands:
                q = min(cands, key=lambda cc: float(np.max(np.abs(cc - q))))
            qs.append(q)
            oks.append(False)
            chosen.append(track[k_][c_prev])
        else:
            q, c_prev = best
            qs.append(q)
            oks.append(True)
            chosen.append(track[k_][c_prev])
    return qs, oks, chosen


def interp_pose(A: np.ndarray, B: np.ndarray, t: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = (1 - t) * A[:3, 3] + t * B[:3, 3]
    w = rotation_error(A[:3, :3], B[:3, :3])
    a = np.linalg.norm(w)
    T[:3, :3] = (axis_angle(w, a * t) if a > 1e-12 else np.eye(3)) @ A[:3, :3]
    return T


@dataclass
class Segment:
    step: int                       # index of the program step
    label: str
    q: np.ndarray                   # (n, dof) joint samples
    feed: np.ndarray                # (n,) bool: cutting move
    ok: np.ndarray                  # (n,) bool: IK converged
    tcp: np.ndarray                 # (n, 3) TCP positions, metres, robot base frame
    tcp_offset: np.ndarray = field(default_factory=lambda: np.eye(4))   # active tool TCP in the flange frame
    tool: str = ""                  # active tool id
    yaw: float = 0.0                # turntable angle (radians) at the start of this segment
    e1: Optional[np.ndarray] = None   # (n,) turntable angle per sample (radians); it changes within a segment only
    #                                   when the table is driven as E1
    guard: Optional[np.ndarray] = None   # (k, 3) tool0-frame points (m) the below-stock guard checks (a wire step:
    #                                      the wire's ends and the bow, wire_guard_points); None = the TCP


SEVERITIES = ("error", "warning", "info")


@dataclass
class Issue:
    """One finding of an expansion, used by the studio's Issues list, the API and the post gate.
    code: a stable id (GEN_FAILED, STEP_NOT_READY, RATE_SKIPPED, ERROR for an untyped error, WARNING for an untyped
    warning). severity: "error" blocks posting; "warning" is shown; "info". step: the 0-based step index, None for the
    program as a whole. value and limit: the measured number and the bound it broke, when there is one."""
    code: str
    severity: str
    step: Optional[int]
    message: str
    value: Optional[float] = None
    limit: Optional[float] = None

    def text(self) -> str:
        return self.message

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _step_of(text: str) -> Optional[int]:
    """The 0-based step index a message names with its "step N:" prefix, else None."""
    import re
    m = re.match(r"\s*step (\d+)\b", text)
    return int(m.group(1)) - 1 if m else None


@dataclass
class Expansion:
    segments: List[Segment]
    records: List[post.Rec]
    messages: List[str]
    errors: List[str] = field(default_factory=list)    # posting is refused while any error stands
    key: str = ""                                       # hash of the station and program it was made from
    ops: List[dict] = field(default_factory=list)       # per cutting step: feed, rpm, time (studio.sheet reads it)
    pieces: List[dict] = field(default_factory=list)    # pieces freed by wire cuts (lithocam.offcut, WireGuard.face)
    # "" = expanded in this session; else where it came from: "result FILE" (studio.result) or "posted FILE"
    # (studio.replay). A replayed program and a stale result have key "", so they are never posted
    origin: str = ""
    # issues with a code; every error is also in `errors`. E.g. GEN_FAILED, STEP_NOT_READY, CHORD_GOUGE (a posted
    # statue cut into the part, studio.statue_ops.posted_chord_check, with value and limit)
    typed_issues: List[Issue] = field(default_factory=list)
    # True = planned with collision checks (a Tesseract backend); False = without; None = not known (an old result)
    collisions: Optional[bool] = None
    # measurements of this run that are not part of the plan (they differ between two runs of one station):
    # links_planned, link_plan_s (summed link planning wall time, s)
    stats: Dict[str, object] = field(default_factory=dict)
    # which collision path produced the plan (CellBackend.collision_path; "" = no collision checks)
    collision: str = ""
    # per posted sample: the least rigid-body gaps (studio.stock_guard.measure), None = not measured
    body_gaps: Optional[Dict[str, object]] = None
    # the roughing as planned, when the program holds roughing steps (studio.stock_guard.record_rough)
    rough_record: Optional[Dict[str, object]] = None
    # the cable report of the program (studio.cell_limits.cable_report) and the cell warnings (flags)
    cable: Optional[Dict[str, object]] = None
    cell_warnings: List[str] = field(default_factory=list)
    # the left-out cut samples of the statue steps, one first cause each (studio.causes.ledger); None = no such step
    left_out_causes: Optional[Dict[str, object]] = None

    def joints(self) -> np.ndarray:
        qs = [s.q for s in self.segments if len(s.q)]
        return np.vstack(qs) if qs else np.zeros((0, 6))

    @property
    def unreachable(self) -> int:
        return int(sum((~s.ok).sum() for s in self.segments))

    @property
    def issues(self) -> List[Issue]:
        """Every issue: the typed ones, then each error without a typed issue (code ERROR), then the "WARNING"
        messages (code WARNING). Errors block posting (Session.post, the studio's Post)."""
        out = list(self.typed_issues)
        seen = {i.message for i in out}
        for e in self.errors:
            if e not in seen:
                out.append(Issue("ERROR", "error", _step_of(e), e))
                seen.add(e)
        for m in self.messages:
            if m.startswith("WARNING") and m not in seen:
                t = m[len("WARNING"):].lstrip(": ")
                out.append(Issue("WARNING", "warning", _step_of(t), m))
                seen.add(m)
        return out

    @property
    def has_errors(self) -> bool:
        return bool(self.errors) or any(i.severity == "error" for i in self.typed_issues)


def is_wire_tool(tool) -> bool:
    """A diamond wire or multi-wire saw: it runs on the cell's bow saw, its TCP is tool0."""
    from .core import lc
    return getattr(tool, "kind", None) in (lc.ToolKind.DiamondWire, lc.ToolKind.MultiWireSaw)


def lc_kinds_without_shank():
    """Tool kinds that do not sit in a collet (arbor-mounted or not rotary)."""
    from .core import lc
    return tuple(getattr(lc.ToolKind, k) for k in spindles.NO_COLLET_KINDS)


def solve_start(robot: Robot, target: np.ndarray, q_now: Sequence[float], tries: int = 24,
                seed: int = 7) -> Tuple[np.ndarray, bool]:
    """The solution of `target` closest to q_now. With a closed form (studio.analytic_ik) every IK branch is known
    at once, so the nearest is exact and an out-of-reach pose is known without restarts. Otherwise: pose solve from
    the current joints, then from home and random seeds, keeping the solution closest to q_now."""
    from . import analytic_ik
    ik = analytic_ik.for_robot(robot) if robot.dof == 6 else None
    if ik is not None:
        q_now = np.asarray(q_now, dtype=float)
        q, ok = ik.nearest(analytic_ik.tool0_targets(robot, target)[None], q_now[None])
        return (q[0], True) if ok[0] else (q_now, False)
    rng = np.random.default_rng(seed)
    best, best_d = None, np.inf
    q_now = np.asarray(q_now, dtype=float)
    seeds = [q_now] + [np.asarray(h, dtype=float) for h in HOME.values() if len(h) == robot.dof]
    seeds += [rng.uniform(robot.lower / 2, robot.upper / 2) for _ in range(tries)]
    for s in seeds:
        q, ok = robot.solve_pose(target, s)
        if ok:
            d = float(np.linalg.norm(q - q_now))
            if d < best_d:
                best, best_d = q, d
                if d < 0.5:
                    break
    return (best, True) if best is not None else (q_now, False)


class ProcessState:
    """Spindle, wire motor, water and tool-change records of one expansion, mapped at post time through the
    station's cell I/O definition (lithocam.cell_io; the expansion carries it in an io_map record).

    The spindle (disc and milling steps) or the wire motor (wire steps) and the water go on before the first cut of
    a step; a changed spindle speed posts as a new spindle record; drives and water go off before a tool change,
    before an operator turns the table, and before the program end. A tool_change record (the cell's mode, manual
    without a cell I/O) is emitted whenever the mounted tool changes, the first tool included."""

    def __init__(self, station: "Station", recs: List[post.Rec], msgs: List[str], errors: List[str]):
        from .. import cell_io
        self.recs, self.msgs, self.robot = recs, msgs, station.robot
        self.io = None
        self.warned = False
        self.tool: Optional[str] = None
        self.on = {"spindle": False, "wire": False, "water": False}
        self.rpm = 0.0
        self.reverse = False          # the spindle runs in reverse (tapping)
        src = (station.cell_io or "").strip()
        if not src:
            return
        path = cell_io.default_path(station.robot, CELLS) if src == "default" else Path(src)
        try:
            self.io = cell_io.load(path)
        except (OSError, ValueError) as e:
            errors.append("cell I/O {}: {}".format(path, e))
            return
        native = ROBOTS.get(station.robot, ("", "", ""))[2]
        if self.io.controller != native:
            msgs.append("WARNING: cell I/O {} is for {} programs; the {} posts {}: its process records post as "
                        "comments".format(path, self.io.controller, station.robot, native))
        recs.append(post.Rec("io_map", {"path": str(path), "io": self.io.data}))
        msgs.extend("WARNING: " + w for w in self.io.warnings)

    def _warn(self):
        if self.io is None and not self.warned:
            self.warned = True
            self.msgs.append("WARNING: no cell I/O definition loaded (Station.cell_io): spindle, water and tool "
                             "change post as comments and operator pauses. Select cells/{}_io.json (placeholder "
                             "values) and set it for your cell.".format(self.robot))

    def tool_change(self, tid: str, force: bool = False):
        """A tool change record when the mounted tool changes. `force`: also for the same tool id (a new pad of the
        same kind per grit)."""
        if not tid or (tid == self.tool and not force):
            return
        self.all_off()
        self._warn()
        mode = self.io.tool_mode() if self.io is not None else "manual"
        self.recs.append(post.Rec("tool_change", {"id": tid, "mode": mode}))
        self.tool = tid

    def drive_on(self, drive: str, rpm: float = 0.0, step: int = -1):
        """`drive`: "spindle" or "wire"."""
        self._warn()
        other = "wire" if drive == "spindle" else "spindle"
        if self.on[other]:
            self.recs.append(post.Rec(other, {"rpm": 0.0, "on": False}))
            self.on[other] = False
        rpm = float(rpm or 0.0)
        if not self.on[drive] or (drive == "spindle" and ((rpm and abs(rpm - self.rpm) > 1e-9) or self.reverse)):
            self.recs.append(post.Rec(drive, {"rpm": rpm, "on": True}))
            self.reverse = False
            if drive == "spindle" and not rpm:
                self.msgs.append("step {}: spindle on without a speed: set the rpm on the step or the tool".format(
                    step + 1))
            self.on[drive] = True
            self.rpm = rpm if drive == "spindle" else self.rpm
        if not self.on["water"]:
            self.recs.append(post.Rec("water", {"on": True}))
            self.on["water"] = True

    def spindle_dir(self, reverse: bool, rpm: float, step: int = -1):
        """Spindle running forward (False) or in reverse (True) at `rpm`: a record only when the direction or the
        speed changes. Tapping reverses it for the way out."""
        if not self.on["spindle"]:
            self.drive_on("spindle", rpm, step)
        if reverse != self.reverse or (rpm and abs(float(rpm) - self.rpm) > 1e-9):
            self.recs.append(post.Rec("spindle", {"rpm": float(rpm), "on": True, "reverse": True} if reverse
                                      else {"rpm": float(rpm), "on": True}))
            self.reverse = bool(reverse)
            self.rpm = float(rpm)

    def all_off(self):
        self.reverse = False
        for k in ("spindle", "wire"):
            if self.on[k]:
                self.recs.append(post.Rec(k, {"rpm": 0.0, "on": False}))
                self.on[k] = False
        if self.on["water"]:
            self.recs.append(post.Rec("water", {"on": False}))
            self.on["water"] = False
        self.rpm = 0.0


WIRE_BOW = {"ur10e": 0.25, "kr120": 0.6, "kr480_r3330_mt": 0.6, "kr500_r2830_mt": 0.6, "irb6700": 0.6}   # wire depth along tool0 z of each cell's bow saw (cells/make_cells.py)


def wire_rungs(face, work: np.ndarray, yaw: float, wire_radius: float, bow: float, rolls_deg: Sequence[float],
               lead: bool = True):
    """Candidate tool0 poses per ruling (one per roll) for a ruled face given in mm in the part frame, on a
    turntable at `yaw`; rulings ordered along the sweep, with one lead-in and one lead-out ruling outside the face."""
    from ..wirepath import order_rulings, turned_face, wire_target
    f = turned_face(face, yaw)
    rs = list(f.rulings) if getattr(f, "ordered", False) else order_rulings(f.rulings)   # profiles keep their order
    lead = lead and not getattr(f, "ordered", False)                                      # profiles carry their leads
    R, o = work[:3, :3], work[:3, 3]
    lines = [(R @ (np.asarray(r.p0) / 1000) + o, R @ (np.asarray(r.p1) / 1000) + o, R @ np.asarray(r.normal))
             for r in rs]
    if lead and len(lines) > 1:
        a, b = lines[0], lines[1]
        lines = [(2 * a[0] - b[0], 2 * a[1] - b[1], a[2])] + lines
        a, b = lines[-1], lines[-2]
        lines.append((2 * a[0] - b[0], 2 * a[1] - b[1], a[2]))
    return [[wire_target(p0, p1, n, wire_radius, math.radians(rd), bow) for rd in rolls_deg] for p0, p1, n in lines]


def wire_rungs_table(face, work: np.ndarray, yaw_order: float, yaws: Sequence[float], wire_radius: float, bow: float,
                     rolls_deg: Sequence[float], lead: bool = True):
    """Candidates over turntable angles as well as rolls: rungs[k] holds one tool0 pose per (yaw, roll), ext[k] the
    yaw (radians) of each. The rulings are ordered once, at `yaw_order`, so every angle sweeps them in one order."""
    from ..wirepath import order_rulings, turned_face, wire_target
    tf = turned_face(face, yaw_order)
    if getattr(tf, "ordered", False):
        order = list(range(len(tf.rulings)))
    else:
        pos = {id(r): k for k, r in enumerate(tf.rulings)}
        order = [pos[id(r)] for r in order_rulings(tf.rulings)]
    lead = lead and not getattr(tf, "ordered", False)
    R, o = work[:3, :3], work[:3, 3]
    per_yaw = []
    for y in yaws:
        fy = turned_face(face, y)
        rs = [fy.rulings[k] for k in order]
        lines = [(R @ (np.asarray(r.p0) / 1000) + o, R @ (np.asarray(r.p1) / 1000) + o, R @ np.asarray(r.normal))
                 for r in rs]
        if lead and len(lines) > 1:
            a, b = lines[0], lines[1]
            lines = [(2 * a[0] - b[0], 2 * a[1] - b[1], a[2])] + lines
            a, b = lines[-1], lines[-2]
            lines.append((2 * a[0] - b[0], 2 * a[1] - b[1], a[2]))
        per_yaw.append([[wire_target(p0, p1, n, wire_radius, math.radians(rd), bow) for rd in rolls_deg]
                        for p0, p1, n in lines])
    rungs = [[T for py in per_yaw for T in py[k]] for k in range(len(per_yaw[0]))]
    ext = [[float(y) for y in yaws for _ in rolls_deg] for _ in range(len(rungs))]
    return rungs, ext


def table_window(centre: float, current: float, window_deg: float, step_deg: float, limits_deg) -> List[float]:
    """Table angles (radians) around `centre` within +-window_deg every step_deg, the centre moved by whole turns
    to the one nearest the current angle that lies inside the limits; angles outside the limits are dropped."""
    lo, hi = (math.radians(v) for v in limits_deg)
    c = centre + 2 * math.pi * round((current - centre) / (2 * math.pi))
    cands = [c + 2 * math.pi * k for k in range(-3, 4)]
    inside = [v for v in cands if lo - 1e-9 <= v <= hi + 1e-9]
    if inside:
        c = min(inside, key=lambda v: abs(v - current))
    n = int(math.floor(window_deg / step_deg + 1e-9)) if step_deg > 0 else 0
    out = [c + math.radians(step_deg * k) for k in range(-n, n + 1)]
    return [v for v in out if lo - 1e-9 <= v <= hi + 1e-9]


def _offcut_guard(i, p, station, robot, wire_r_mm, backend, msgs, errors, state):
    """The freed-piece checks of the wire steps (lithocam.offcut.WireGuard), one stock model per expansion kept in
    `state`; None without a stock box (the program says so)."""
    from .. import offcut
    if state is None:
        return None
    if not isinstance(station.stock, dict):
        msgs.append("step {}: no stock box: freed pieces are not checked (offcut)".format(i + 1))
        return None
    seq = state.get("seq")
    if seq is None:
        s = station.stock
        ext = np.array([s["xmax"] - s["xmin"], s["ymax"] - s["ymin"], s["zmax"] - s["zmin"]], dtype=float)
        cell = max(float(ext.max()) / 60.0, float(np.prod(ext) / 250000.0) ** (1 / 3), 1.0)
        tt = station.turntable
        sup = offcut.Support(float(s["zmin"]), float(tt.get("diameter", 0.8)) * 500.0 if tt else None)
        seq = offcut.CutSequence(s, sup, density=station.material, wire_radius=wire_r_mm, cell=cell)
        state["seq"] = seq
        rm = None
        try:
            from .process import wire_bow_geometry
            half, depth, _ = wire_bow_geometry(station.robot, robot)
            rm = offcut.RobotModel(robot, CELLS / ROBOTS[station.robot][1], wire=(half, depth, wire_r_mm))
        except (ValueError, OSError) as e:
            msgs.append("step {}: offcut: no robot model for the fall-zone check ({})".format(i + 1, e))
        state["robot"] = rm
        msgs.append("step {}: offcut: stock model {:g} mm grid, density {} kg/m3 ({}); gravity -z of the robot base"
                    .format(i + 1, cell, "{:g}".format(seq.density_value) if seq.density_value else "unknown",
                            seq.density_source))
    work = station.work_frame()
    try:
        return offcut.WireGuard(seq, lambda yv: offcut.frame_mm(work, yv), state.get("robot"), p, backend)
    except ValueError as e:
        errors.append("step {}: {}".format(i + 1, e))
        return None


def _operator_stop(recs, proc, texts, step, resume: bool):
    """Drives off, one operator pause per text (posts as a popup, HALT, Stop or M0 with the message), then the wire
    and water back on when the cut goes on."""
    if proc is not None:
        proc.all_off()
    for t in texts:
        recs.append(post.Rec("pause", {"seconds": -1, "text": t}))
    if resume and proc is not None:
        proc.drive_on("wire", 0.0, step)


def _wire_step(i, st, p, station, robot, tools, backend, q, add, recs, msgs, yaw, errors, proc=None, mode="",
               offcut_state=None, defer=None, links=None):
    """Diamond-wire sweep over the ruled faces labelled 'wire': per face the turntable turns the face towards the
    robot, then the ladder planner picks roll and IK branch per ruling.

    Freed pieces (lithocam.offcut): each face is cut into a voxel model of the station's stock; the pieces it frees
    are reported (mass, centre of mass, support, tipping, fall zone against the robot and the wire), and operator
    stops are inserted per the step's secure_pieces, wedge_at, piece_mass_limit_kg and remove_pieces.

    With the table driven as E1 (mode "e1") the table angle is a free choice per ruling as well: candidates every
    table_step_deg (default 10) within +-table_window_deg (default 30) of the facing angle, with the table step per
    ruling at most the turntable's e1_max_step_deg; a table step costs table_weight (default 0.1) times an arm joint
    step of the same angle, so the planner turns the table rather than the arm. The wire moves between rulings in the
    part frame while the table turns, and every motion record carries the table angle."""
    from ..wirepath import facing_yaw, load_ruled_json
    from .planner import NumpyBackend, TableChain, collides, ladder
    if not station.ruled_path and getattr(station, "ruled_cleared", None):
        errors.append("step {}: ruled faces must be recomputed for the modelled part ({})".format(
            i + 1, station.ruled_cleared.get("reason", "the ruled-face file was cleared")))
        return q
    if not station.ruled_path:
        errors.append("step {}: wire cut needs the part's ruled-face JSON (Station.ruled_path)".format(i + 1))
        return q
    rep = load_ruled_json(station.ruled_path)
    want = str(p.get("faces", "all"))
    faces = [f for f in rep.faces if f.label == "wire" and len(f.rulings) >= 2]
    if want != "all":
        keep = {int(s) for s in want.replace(";", ",").split(",") if s.strip()}
        faces = [f for f in faces if f.index in keep]
        # a named face that is not cut must not pass silently (lithocam.ruled / ruledmesh give a coverage per face)
        for f in rep.faces:
            if f.index in keep and f not in faces:
                errors.append("step {}: face {} is not cut by the wire: label {}, {} rulings, coverage {}".format(
                    i + 1, f.index, f.label, len(f.rulings), getattr(f, "coverage", "not stated")))
    for f in list(faces):
        cov = getattr(f, "coverage", None)
        if cov is not None and cov < 1.0:
            errors.append("step {}: wire face {} has rulings over {:.1%} of it only; refused".format(i + 1, f.index, cov))
            faces.remove(f)
    if not faces:
        errors.append("step {}: no wire face to cut in the ruled-face JSON".format(i + 1))
    tid = str(p.get("tool") or "")
    tool = tools.get(tid)
    wire_r = (tool.diameter / 2000) if tool is not None and tool.diameter > 0 else 0.0035
    bow = WIRE_BOW.get(station.robot, 0.25)
    robot.tcp_offset = np.eye(4)                          # wire targets are tool0 poses (the bow is in the URDF)
    if tid and proc is not None:
        proc.tool_change(tid)
    # always state the tool0 TCP the targets are planned with, also without a tool on the step: the tool in force
    # may be a spindle tool from an earlier step (the wire-blank bug, G7). The bow saw's load is not modelled
    wid = tid or (proc.tool if proc is not None and proc.tool else "") or "wire"
    recs.append(post.Rec("tool", {"id": wid, "tcp": np.eye(4).tolist(), "mass": None}))
    be = backend or NumpyBackend(robot, [HOME.get(station.robot, [0.0] * robot.dof)])
    if hasattr(be, "set_tool_mode"):
        be.set_tool_mode("wire")
    cell_ = getattr(be, "cell", None)
    if hasattr(cell_, "set_wire_diameter"):
        # the wire is a collision body (cells/make_cells.py wiresaw_wire): the wire tool's diameter, else its centre
        # line (the targets still use the planning default wire radius, said here)
        if tool is not None and float(getattr(tool, "diameter", 0) or 0) > 0:
            cell_.set_wire_diameter(float(tool.diameter) / 1000.0)
        else:
            cell_.set_wire_diameter(0.0001)
            msgs.append("WARNING: step {}: the wire tool states no diameter: the wire is checked as its centre line"
                        .format(i + 1))
    rolls = [float(v) for v in str(p.get("rolls", ",".join(str(a) for a in range(-90, 91, 10)))).split(",")]
    max_step = math.radians(float(p.get("max_step_deg", 30.0)))
    lead = bool(p.get("lead", True))
    work = station.work_frame()
    set_feed = float(p.get("feed") or getattr(tool, "feed", 0) or 0)      # mm/min of the wire across the stone
    from .. import cutting_data
    rate = cutting_data.lookup(station.material, "diamond_wire", "cut_rate")
    e1 = mode == "e1" and station.turntable is not None
    ts = table_settings(station.turntable) if e1 else None
    chain = TableChain(robot, work)
    guard = _offcut_guard(i, p, station, robot, wire_r * 1000, backend, msgs, errors, offcut_state) if faces else None
    for f in faces:
        nz = float(np.mean([np.asarray(r.normal) for r in f.rulings], axis=0)[2])
        if station.turntable is not None and nz < -0.7:
            msgs.append("step {}: wire face {} faces down onto the table; cut it before the part is set down".format(
                i + 1, f.index))
            continue
        turns = station.turntable is not None and (
            getattr(f, "yaw_deg", None) is not None or (p.get("auto_table", True) and nz < 0.7))
        if e1:
            # the table is a coordinated axis: no stop, drives stay on; the angle is chosen per ruling below
            if getattr(f, "yaw_deg", None) is not None:
                centre = math.radians(float(f.yaw_deg))
            elif p.get("auto_table", True) and nz < 0.7:
                centre = facing_yaw(f, work[:3, 3])
            else:
                centre = yaw[0]                               # top faces: around the present angle
        else:
            if proc is not None and turns:
                proc.all_off()                                # the operator turns the table: drives off first
            new = None
            if station.turntable is not None and getattr(f, "yaw_deg", None) is not None:   # the face names it
                new = math.radians(float(f.yaw_deg))
            elif station.turntable is not None and p.get("auto_table", True) and nz < 0.7:   # top: keep the angle
                new = facing_yaw(f, work[:3, 3])
            if new is not None:
                old, yaw[0] = yaw[0], new
                rec = table_record(station, mode, math.degrees(new))
                if defer is not None:          # posted with the link into the face, where the arm can wait
                    defer(rec, old, new)
                else:
                    recs.append(rec)
                if hasattr(be, "place_part"):
                    be.place_part(work, yaw[0])
        wire_feed = set_feed
        if wire_feed <= 0 and rate:
            # sawing rates are per area: feed = rate / cut height; the cut height is the median ruling length
            L = float(np.median([np.linalg.norm(np.asarray(r.p1) - np.asarray(r.p0)) for r in f.rulings])) / 1000
            e = min(rate, key=lambda x: x.lo)
            wire_feed = e.lo / max(L, 1e-3) * 1000 / 60          # m2/h / m -> m/h -> mm/min
            recs.append(post.Rec("comment", {"text": "wire feed {:.0f} mm/min = {:g} m2/h ({}, {} cutting rate) over "
                                             "a {:.0f} mm cut; source {}".format(wire_feed, e.lo, e.material, e.note
                                                                                or "lower", L * 1000, e.source)}))
            msgs.append("step {}: wire face {}: feed {:.0f} mm/min from the {} sawing rate {:g} m2/h ({})".format(
                i + 1, f.index, wire_feed, e.material, e.lo, e.source_type))
        if wire_feed <= 0:
            errors.append("step {}: wire face {} has no feed: set the step's feed (mm/min) or the wire tool's feed; "
                          "there is no sawing rate for '{}' in the cutting data".format(i + 1, f.index,
                                                                                      station.material))
        if e1:
            yaws = table_window(centre, yaw[0], float(p.get("table_window_deg", 30.0)),
                                float(p.get("table_step_deg", 10.0)), ts["e1_limits_deg"])
            if not yaws:
                errors.append("step {}: wire face {}: no table angle within the E1 limits {} deg".format(
                    i + 1, f.index, ts["e1_limits_deg"]))
                continue
            rungs, ext = wire_rungs_table(f, work, yaws[len(yaws) // 2], yaws, wire_r, bow, rolls, lead)
            lkw = dict(ext_seed=yaw[0], ext_max_step=math.radians(ts["e1_max_step_deg"]),
                       ext_weight=float(p.get("table_weight", 0.1)))
        else:
            rungs, ext = wire_rungs(f, work, yaw[0], wire_r, bow, rolls, lead), None
            lkw = {}
        if links is not None and links.guard is not None and links.floor is not None:
            # rolls that put the wire or the bow under the stock bottom are left out of a ruling's candidates when
            # it has others (the below-stock guard would refuse the breaks next to them)
            G = np.c_[np.asarray(links.guard, dtype=float), np.ones(len(links.guard))].T
            low = 0
            for r_i, cands in enumerate(rungs):
                good = [j for j, T in enumerate(cands)
                        if float(np.min((links.Wi @ np.asarray(T) @ G)[2])) * 1000.0 >= links.floor]
                if good and len(good) < len(cands):
                    low += len(cands) - len(good)
                    rungs[r_i] = [cands[j] for j in good]
                    if ext is not None:
                        ext[r_i] = [ext[r_i][j] for j in good]
            if low:
                msgs.append("step {}: wire face {}: {} roll candidates left out (wire or bow under the stock "
                            "bottom)".format(i + 1, f.index, low))
        res = ladder(rungs, be, seed=q, max_step=max_step, ext=ext, **lkw)
        if lead and len(rungs) > 3:   # lead rulings are optional: drop one that only connects through a jump
            drop_in = 1 in res.breaks or 0 in res.missing
            drop_out = (len(rungs) - 1) in res.breaks or (len(rungs) - 1) in res.missing
            if drop_in or drop_out:
                a_, b_ = 1 if drop_in else 0, len(rungs) - 1 if drop_out else len(rungs)
                rungs = rungs[a_:b_]
                ext = ext[a_:b_] if ext is not None else None
                res = ladder(rungs, be, seed=q, max_step=max_step, ext=ext, **lkw)
                msgs.append("step {}: wire face {}: lead-{} dropped (it only connects through a jump)".format(
                    i + 1, f.index, "in and lead-out" if drop_in and drop_out else ("in" if drop_in else "out")))
        if not res.joints:
            msgs.append("step {}: wire face {}: no reachable ruling".format(i + 1, f.index))
            continue
        qa = np.asarray(res.joints)
        # the wire cuts between rulings too: fill each gap with straight-line poses (tool0 interpolated between the
        # chosen ruling poses) so the joint change per sample stays <= 2 deg, and post them as linear cuts
        poses = [rungs[r][c] for r, c in zip(res.rungs, res.choice)]
        E = np.asarray(res.ext) if e1 else np.full(len(qa), yaw[0])
        sq, sp_, sok, scut, se = [qa[0]], [poses[0]], [True], [False], [E[0]]
        fast = 0
        for k in range(1, len(qa)):
            joined = res.rungs[k] == res.rungs[k - 1] + 1 and res.rungs[k] not in res.breaks
            n = max(1, int(math.ceil(max(np.max(np.abs(qa[k] - qa[k - 1])), abs(E[k] - E[k - 1]))
                                     / math.radians(2))))
            if e1 and joined:                                 # interpolate in the part frame: the table turns
                Pa, Pb = chain.to_part(poses[k - 1], E[k - 1]), chain.to_part(poses[k], E[k])
                if wire_feed > 0 and abs(E[k] - E[k - 1]) > 1e-12:
                    wa = Pa[:3, 3] + Pa[:3, 2] * bow
                    wb = Pb[:3, 3] + Pb[:3, 2] * bow
                    dt = max(float(np.linalg.norm(wb - wa)) * 1000 / (wire_feed / 60.0), 1e-9)   # s
                    if math.degrees(abs(E[k] - E[k - 1])) / dt > ts["e1_speed_deg_s"] + 1e-9:
                        fast += 1
            qq = sq[-1]
            if not joined and links is not None and links.on and n > 1:
                # a break: the joint move between the two rulings is a link; when it would take the wire or the
                # bow under the stock bottom or collide, the link planner plans it (a refusal is an error)
                lin = [qa[k - 1] + (qa[k] - qa[k - 1]) * t for t in np.linspace(0, 1, n + 1)[1:-1]]
                el = [float(E[k - 1] + (E[k] - E[k - 1]) * t) for t in np.linspace(0, 1, n + 1)[1:-1]]
                fail = bool(links.under_floor(lin).any())
                if not fail and backend is not None and getattr(backend, "checks_collision", False):
                    fail = any(collides(backend, x, ee if e1 else None) for x, ee in zip(lin, el))
                if fail:
                    what = "step {}: wire face {}: break between rulings {} and {}".format(
                        i + 1, f.index, res.rungs[k - 1], res.rungs[k])
                    r = links.plan(qa[k - 1], qa[k], float(E[k - 1]), float(E[k]))
                    if r.ok:
                        links.note(r, what)
                        for x, ee in zip(r.samples[1:-1], r.samples_e[1:-1]):
                            sq.append(np.asarray(x, dtype=float))
                            sp_.append(None)
                            sok.append(True)
                            scut.append(False)
                            se.append(float(ee) if e1 else float(E[k]))
                        sq.append(qa[k])
                        sp_.append(poses[k])
                        sok.append(True)
                        scut.append(False)
                        se.append(float(E[k]))
                        continue
                    links.refuse(what, r.reason)
            for t in np.linspace(0, 1, n + 1)[1:]:
                e = float(E[k - 1] + (E[k] - E[k - 1]) * t)
                if t < 1 and joined:
                    T = (chain.to_base(interp_pose(Pa, Pb, float(t)), e) if e1
                         else interp_pose(poses[k - 1], poses[k], float(t)))
                    qq, ok = robot.solve_pose(T, qq)
                    ok = ok and float(np.max(np.abs(qq - sq[-1]))) <= math.radians(4)
                elif t < 1:                                   # a break: joint move, the wire leaves the cut
                    qq, ok, T = qa[k - 1] + (qa[k] - qa[k - 1]) * t, True, None
                else:
                    qq, ok, T, e = qa[k], True, poses[k], float(E[k])
                if ok and backend is not None and getattr(backend, "checks_collision", False) and 0 < t < 1:
                    ok = not collides(backend, qq, e if e1 else None)
                sq.append(qq)
                sp_.append(T)
                sok.append(ok)
                scut.append(joined)
                se.append(e)
        sq = np.asarray(sq)
        se = np.asarray(se, dtype=float)
        bad = len(sok) - int(sum(sok))
        plan = None
        if guard is not None:                                 # freed pieces: cut the face into the stock model
            from ..offcut import frame_mm
            mid = np.full((len(sq), 3), np.nan)
            for k, T in enumerate(sp_):
                if T is not None:
                    Fp = frame_mm(work, float(se[k]))
                    w = (np.asarray(T)[:3, 3] + np.asarray(T)[:3, 2] * bow) * 1000.0
                    mid[k] = np.linalg.solve(Fp[:3, :3], w - Fp[:3, 3])
            plan = guard.face(i + 1, f.index, [(r.p0, r.p1, r.normal) for r in f.rulings],
                              bool(getattr(f, "ordered", False)), mid, scut, list(zip(sq, se)))
            msgs.extend(plan.messages)
            errors.extend(plan.errors)
            if offcut_state is not None:
                offcut_state.setdefault("pieces", []).extend(plan.pieces)
        if e1:
            recs.append(table_record(station, mode, math.degrees(se[0])))
        add(i, "{} face {}".format(st.title(), f.index), sq, scut, sok, se if e1 else None)
        recs.append(post.Rec("comment", {"text": "wire face {}: {} rulings, {} samples, table {}".format(
            f.index, len(qa), len(sq), "E1 {:.1f} to {:.1f} deg (coordinated)".format(
                math.degrees(se.min()), math.degrees(se.max())) if e1 else "{:.1f} deg".format(math.degrees(yaw[0])))}))
        if proc is not None:
            proc.drive_on("wire", 0.0, i)                     # wire motor and water before the first cut
        x1 = (lambda k: {"e1": math.degrees(se[k])}) if e1 else (lambda k: {})
        recs.append(post.Rec("movej", dict({"q": sq[0].tolist()}, **x1(0))))
        if wire_feed > 0:
            recs.append(post.Rec("speed", {"linear": wire_feed / 60.0}))
        for k, (qq, T, c) in enumerate(zip(sq[1:], sp_[1:], scut[1:]), start=1):
            if plan is not None and k in plan.stops:          # wedges / securing: the wire stops in the kerf
                _operator_stop(recs, proc, plan.stops[k], i, resume=True)
                if wire_feed > 0:
                    recs.append(post.Rec("speed", {"linear": wire_feed / 60.0}))
            if c and T is not None:
                recs.append(post.Rec("movel", dict({"q": qq.tolist(), "pose": np.asarray(T).tolist(), "cut": True,
                                                    "v": wire_feed / 60.0 if wire_feed > 0 else None}, **x1(k))))
            else:
                recs.append(post.Rec("movej", dict({"q": qq.tolist()}, **x1(k))))
        if plan is not None:
            if plan.after:                                    # remove the freed pieces before anything else moves
                _operator_stop(recs, proc, plan.after, i, resume=False)
            guard.done(plan)
        if bad:
            msgs.append("step {}: wire face {}: {} of {} samples between rulings did not solve or collide".format(
                i + 1, f.index, bad, len(sq)))
        msgs.append("step {}: wire face {}: {} of {} rulings, {} missing, {} breaks, largest ruling step {:.1f} "
                    "deg, {} nodes, {} colliding nodes rejected ({})".format(
                        i + 1, f.index, len(qa), len(rungs), len(res.missing), len(res.breaks),
                        math.degrees(res.max_step), res.nodes, res.collisions_rejected, be.name))
        if e1:
            msgs.append("step {}: wire face {}: table E1 chosen per ruling from {} angles ({:.1f} to {:.1f} deg); "
                        "used {:.1f} to {:.1f} deg, largest table step {:.1f} deg per ruling (limit {:g})".format(
                            i + 1, f.index, len(yaws), math.degrees(min(yaws)), math.degrees(max(yaws)),
                            math.degrees(se.min()), math.degrees(se.max()), math.degrees(res.max_ext_step),
                            ts["e1_max_step_deg"]))
            if fast:
                msgs.append("WARNING: step {}: wire face {}: at {} ruling gaps the table turns faster than "
                            "e1_speed_deg_s {:g} at the wire feed; lower the feed or the table step".format(
                                i + 1, f.index, fast, ts["e1_speed_deg_s"]))
            yaw[0] = float(se[-1])
            if hasattr(be, "place_part"):
                be.place_part(work, yaw[0])
        q = sq[-1]
    return q


def _link_count(a, b, step_mm: float, step_deg: Optional[float] = None) -> int:
    """Segments of the link a -> b sampled every step_mm (and every step_deg of tool-axis turn)."""
    pa, pb = np.asarray(a[1], dtype=float), np.asarray(b[1], dtype=float)
    n = int(math.ceil(np.linalg.norm(pb - pa) / step_mm))
    if step_deg and len(a) > 2 and len(b) > 2:
        ca = float(np.clip(np.dot(np.asarray(a[2], float), np.asarray(b[2], float)), -1.0, 1.0))
        n = max(n, int(math.ceil(math.degrees(math.acos(ca)) / step_deg)))
    return n


def _sample_links(moves, step_mm: float, step_deg: Optional[float] = None, counts: Optional[Dict[int, int]] = None):
    """Insert points every `step_mm` along rapid and plunge links (not before the first move), so a link is a
    straight line in the simulation as it is in the posted program. With `step_deg`, a link that turns the tool axis
    also gets a point every `step_deg` of the turn, so a turn on a short link is not one joint jump. `counts`
    {index of the link's end move: segments} overrides the count of those links (_sample_links_joint)."""
    out = list(moves[:1])
    for k, (a, b) in enumerate(zip(moves, moves[1:]), start=1):
        if b[0] in ("rapid", "plunge"):
            pa, pb = np.asarray(a[1], dtype=float), np.asarray(b[1], dtype=float)
            n = counts[k] if counts is not None and k in counts else _link_count(a, b, step_mm, step_deg)
            for t in np.linspace(0, 1, n + 1)[1:-1]:
                if len(b) > 2:
                    aa = np.asarray(a[2] if len(a) > 2 else b[2], dtype=float)
                    ax = aa + (np.asarray(b[2], dtype=float) - aa) * t
                    out.append((b[0], pa + (pb - pa) * t, ax / np.linalg.norm(ax)))
                else:
                    out.append((b[0], pa + (pb - pa) * t))
        out.append(b)
    return out


LINK_JOINT_DEG = 2.0    # largest joint step between the samples of a rapid or plunge link (degrees)


def _post_corners_only() -> bool:
    """Links post as their corner points (one straight move per link leg), not as their check samples: URSim 5.26
    measured a 250 mm/s UR10e link posted as 5 mm samples at 41 mm/s at most (23.1 s instead of about 4 s), posted
    as corners at the posted speed (outputs/2026-11-14/pilz_fixes/ursim_corner_results.json). LITHOCAM_LINKS=mm
    keeps the old posting of every sample."""
    import os
    return os.environ.get("LITHOCAM_LINKS", "").strip().lower() != "mm"


def _swept_links(backend, qs, moves, oks) -> int:
    """Continuous collision check (Tesseract, robot.Cell.in_collision_swept) of the motion between consecutive
    samples of every rapid and plunge link whose two samples passed; a contact marks the later sample not ok.
    Returns the number of segments in contact (0 without a collision backend, or with LITHOCAM_LINKS=mm: the old
    5 mm link sampling, checked at its samples only)."""
    import os
    if backend is None or not getattr(backend, "checks_collision", False) or \
            not hasattr(backend, "in_collision_swept") or \
            os.environ.get("LITHOCAM_LINKS", "").strip().lower() == "mm":
        return 0
    hits = 0
    many = getattr(backend, "in_collision_swept_many", None)
    if many is not None:
        # SP3: every candidate segment checked in one batch (chunks in worker processes, studio.parallel), then the
        # serial rule replayed in order: a segment counts only while the sample before it is still ok. The same
        # answers, so the same flags; a segment after a hit may be checked without need.
        cand = [k for k in range(1, len(moves)) if moves[k][0] in ("rapid", "plunge") and oks[k] and oks[k - 1]]
        if not cand:
            return 0
        mask = many(np.asarray([qs[k - 1] for k in cand], float), np.asarray([qs[k] for k in cand], float))
        for k, h in zip(cand, mask):
            if h and oks[k - 1]:
                oks[k] = False
                hits += 1
        return hits
    for k in range(1, len(moves)):
        if moves[k][0] in ("rapid", "plunge") and oks[k] and oks[k - 1]:
            if backend.in_collision_swept(qs[k - 1], qs[k]):
                oks[k] = False
                hits += 1
    return hits


def _sample_links_joint(robot: Robot, wk: np.ndarray, moves, q0, step_mm: float, step_deg: Optional[float] = None,
                        joint_deg: float = LINK_JOINT_DEG, trace: Optional[dict] = None):
    """Rapid and plunge links sampled by joint step instead of every step_mm: each link gets the fewest points
    that keep every joint within `joint_deg` from one sample to the next, never more than _sample_links gives it.

    A link posts as one straight move, so its points only serve the simulation and the checks: the TCP between two
    samples runs on the straight line (the below-stock guard is exact at the samples), the joints change by at most
    joint_deg (a collision backend checks the swept segment between them, _swept_hits). The joints are those of the
    closed form (studio.analytic_ik) with the tool spin at zero: every move solved as a chain, link points on the
    branch nearest the joint-space line between the link's ends, links halved until no step exceeds joint_deg. A link
    with an unreachable end keeps the step_mm sampling. Without a closed form (or LITHOCAM_LINKS=mm) this is
    _sample_links. `trace` (SP3b): AnalyticIK.chain's record of pose 0, the only place q0 is read (untouched when
    the chain does not run)."""
    import os
    from .analytic_ik import for_robot
    ik = for_robot(robot) if robot.dof == 6 else None
    links = [k for k in range(1, len(moves)) if moves[k][0] in ("rapid", "plunge")]
    if ik is None or not links or os.environ.get("LITHOCAM_LINKS", "").strip().lower() == "mm":
        return _sample_links(moves, step_mm, step_deg)
    nmax = {k: max(1, _link_count(moves[k - 1], moves[k], step_mm, step_deg)) for k in links}
    nanv = (np.nan, np.nan, np.nan)
    P = np.array([m[1] for m in moves], dtype=float).reshape(-1, 3)
    A = np.array([m[2] if len(m) > 2 and m[2] is not None else nanv for m in moves], dtype=float).reshape(-1, 3)
    off_inv = np.linalg.inv(robot.tcp_offset)
    Q, found = ik.chain(tool_poses(wk, P, A, np.zeros(len(P))) @ off_inv, np.asarray(q0, dtype=float), trace=trace)
    lim = math.radians(joint_deg) + 1e-9
    n = {}
    for k in links:
        if found[k - 1] and found[k]:
            n[k] = min(nmax[k], max(1, int(math.ceil(float(np.max(np.abs(Q[k] - Q[k - 1]))) / lim - 1e-9))))
        else:
            n[k] = nmax[k]
    todo = [k for k in links if n[k] < nmax[k]]
    for _ in range(12):
        if not todo:
            break
        todo = [k for k in todo if n[k] > 1]          # one segment: its step is the ends' step, within the limit
        if not todo:
            break
        owner = np.concatenate([np.full(n[k] - 1, k) for k in todo])
        t = np.concatenate([np.linspace(0, 1, n[k] + 1)[1:-1] for k in todo])
        pa, pb = P[owner - 1], P[owner]
        Pi = pa + (pb - pa) * t[:, None]
        aa = np.where(np.isnan(A[owner - 1]), A[owner], A[owner - 1])      # as _sample_links interpolates the axis
        with np.errstate(invalid="ignore"):
            Ai = aa + (A[owner] - aa) * t[:, None]
            Ai = Ai / np.linalg.norm(Ai, axis=1)[:, None]                  # NaN rows stay NaN (no tool axis)
        Qi, oki = ik.solve(tool_poses(wk, Pi, Ai, np.zeros(len(Pi))) @ off_inv)
        ref = Q[owner - 1] + (Q[owner] - Q[owner - 1]) * t[:, None]     # the joint-space line between the ends
        Wi, inside = ik.wrap_near(Qi, ref[:, None, :])
        good = oki & inside
        d = np.where(good, np.sum((Wi - ref[:, None, :]) ** 2, axis=2), np.inf)
        j = np.argmin(d, axis=1)
        pick = Wi[np.arange(len(Wi)), j]
        solved = np.isfinite(d[np.arange(len(Wi)), j])
        nxt = []
        start = 0
        for k in todo:
            m = n[k] - 1
            seq = np.vstack([Q[k - 1][None], pick[start:start + m], Q[k][None]])
            okk = bool(solved[start:start + m].all())
            start += m
            step = float(np.max(np.abs(np.diff(seq, axis=0)))) if len(seq) > 1 else 0.0
            if not okk:
                n[k] = nmax[k]
            elif step > lim:
                n[k] = min(nmax[k], max(2 * n[k], int(math.ceil(n[k] * step / lim))))
                if n[k] < nmax[k]:
                    nxt.append(k)
        todo = nxt
    for k in todo:                                   # still not settled after the rounds: the old sampling
        n[k] = nmax[k]
    return _sample_links(moves, step_mm, step_deg, counts=n)

def _polygon(text: str):
    pts = [[float(v) for v in s.split(",")] for s in str(text).replace("\n", ";").split(";") if s.strip()]
    if len(pts) < 3 or any(len(p_) != 2 for p_ in pts):
        raise ValueError("a polygon needs at least 3 points written as 'x,y; x,y; x,y' (mm)")
    P = np.asarray(pts, dtype=float)
    a = 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
    return P if a > 0 else P[::-1]                         # counter-clockwise


def _disc_step(i, st, p, station, robot, tool, backend, q, add, recs, msgs, errors, yaw, sp, proc=None,
               links=None):
    """Saw cuts from lithocam.discsaw, run by the robot: the blade centre is the TCP, the spindle axis is the
    blade normal; the blade is round, so the spin about its axis is left to the planner like a 5-axis spindle."""
    from .. import discsaw
    s = station.stock
    if s is None:
        msgs.append("step {}: the disc saw needs a stock (slab top and thickness)".format(i + 1))
        return q
    top, thick = float(s["zmax"]), float(s["zmax"] - s["zmin"])
    D = float(tool.diameter)
    kerf = float(getattr(tool, "kerf", 0.0) or 0.0) or float(getattr(tool, "segment_height", 0.0) or 0.0)
    if D <= 0 or kerf <= 0:
        errors.append("step {}: tool {} needs a diameter and a kerf".format(i + 1, tool.id))
        return q
    try:
        if st.kind == "disc_cut":
            text = str(p.get("outline") or "")
            outline = _polygon(text) if text.strip() else np.array(
                [[s["xmin"], s["ymin"]], [s["xmax"], s["ymin"]], [s["xmax"], s["ymax"]], [s["xmin"], s["ymax"]]])
            bev = [float(v) for v in str(p.get("bevel", "0")).replace(";", ",").split(",") if v.strip()] or [0.0]
            rep = {}
            cuts = discsaw.profile_cuts(outline, top=top, thickness=thick, blade_diameter=D, kerf=kerf,
                                        flange_diameter=float(p.get("flange_diameter", 100.0)),
                                        stepdown=float(p.get("stepdown", 10.0)),
                                        depth=float(p["depth"]) if float(p.get("depth") or 0) > 0 else None,
                                        bevel_deg=bev[0] if len(bev) == 1 else bev, report=rep)
            for e, k, why in rep.get("skipped", []):
                msgs.append("step {}: edge {} pass {} left uncut: {}".format(i + 1, e, k, why))
            for w in discsaw.uncut_wedges(cuts, outline):
                msgs.append("step {}: uncut wedge for a follow-up tool: {}".format(i + 1, w))
        else:
            region = _polygon(p.get("region") or "")
            ca = str(p.get("cross_angle") or "").strip()
            cuts = discsaw.comb_cuts(region, top=top, thickness=thick, blade_diameter=D, kerf=kerf,
                                     flange_diameter=float(p.get("flange_diameter", 40.0)),
                                     pitch=float(p.get("pitch", 15.0)), stepdown=float(p.get("stepdown", 5.0)),
                                     depth=float(p.get("depth", 10.0)), angle_deg=float(p.get("angle", 0.0)),
                                     cross_angle_deg=float(ca) if ca else None)
    except ValueError as e:
        errors.append("step {}: {}".format(i + 1, e))
        return q
    return _run_disc(i, st, p, station, robot, tool, backend, q, add, recs, msgs, errors, yaw, sp, proc, cuts, links)


def _run_disc(i, st, p, station, robot, tool, backend, q, add, recs, msgs, errors, yaw, sp, proc, cuts,
              links=None):
    """Feed, spindle, and the robot moves of a list of saw cuts (lithocam.discsaw.Cut): the blade centre is the TCP,
    the spindle axis the blade normal, the spin about it chosen by the planner."""
    D = float(tool.diameter)
    kerf = float(getattr(tool, "kerf", 0.0) or 0.0) or float(getattr(tool, "segment_height", 0.0) or 0.0)
    feed = float(p.get("feed") or getattr(tool, "feed", 0) or 0)
    rpm = float(p.get("rpm") or getattr(tool, "spindle_rpm", 0) or 0)
    if not feed or not rpm:
        from .. import cutting_data
        sg = cutting_data.suggest(tool, station.material, float(p.get("stepdown", 0) or 0), sp.max_rpm,
                                  station.robot_factor)
        feed, rpm = feed or sg.feed, rpm or sg.rpm
        msgs.append("step {}: cutting data for {} in {}: {}".format(i + 1, tool.id, station.material, sg.text()))
    if feed <= 0:
        errors.append("step {}: the saw cut has no feed; set it on the step or the tool".format(i + 1))
    if proc is not None:
        proc.drive_on("spindle", rpm, i)                      # spindle and water before the first cut
    elif rpm:
        recs.append(post.Rec("spindle", {"rpm": rpm}))
    if feed > 0:
        recs.append(post.Rec("speed", {"linear": feed / 60.0}))
    work = station.work_frame()
    Rz = np.eye(4)
    Rz[:3, :3] = axis_angle(np.array([0.0, 0.0, 1.0]), yaw[0])
    wk = work @ Rz
    if backend is not None and getattr(backend, "checks_collision", False):
        if hasattr(backend, "set_tool_mode"):
            backend.set_tool_mode("spindle")
    ns = max(1, int(p.get("spins", 8)))
    spins = [2 * math.pi * k / ns for k in range(ns)]
    step_mm = DISC_STEP_MM
    # Links between cuts. A joint move from one cut to the next swings the blade wherever the wrist takes it (with a
    # long spindle that can be far below the table), so a link is Cartesian: straight up until the blade's lowest
    # point clears the top of the stone by `clearance`, across at that height while the blade axis turns, straight
    # down to the next lead-in. Every link point is solved and checked; links post as linear moves at the cell's
    # rapid speed.
    s_ = station.stock or {}
    top_ = max([float(s_.get("zmax", 0.0))] + [float(np.asarray(c.start)[2]) for c in cuts[:1]])
    safe_z = top_ + D / 2.0 + float(p.get("clearance", 20.0))

    def _mid_axis(u, v):
        m_ = np.asarray(u, dtype=float) + np.asarray(v, dtype=float)
        return m_ / np.linalg.norm(m_) if np.linalg.norm(m_) > 0.2 else np.array([0.0, 0.0, 1.0])

    moves = []
    prev = None                                                 # (point, axis) where the last cut ended
    for c in cuts:
        n = -np.asarray(c.normal, dtype=float)                 # tool axis (tip to holder) = minus the blade normal
        if prev is not None and getattr(c, "kind", "") == "comb" and float(np.dot(n, prev[1])) < 0.0:
            # A comb slot is centred on its line, so the spindle may sit on either side of the blade. Zig-zag slots
            # reverse direction, which flips their normal; keeping the spindle side saves turning the blade 180
            # degrees (and the wrist with it) between neighbouring slots.
            n = -n
        a, b = np.asarray(c.start, dtype=float), np.asarray(c.end, dtype=float)
        entry = np.asarray(c.lead_in, dtype=float) if len(c.lead_in) else a
        if prev is not None:
            p0, n0 = prev
            up0 = np.array([p0[0], p0[1], max(p0[2], safe_z)])
            up1 = np.array([entry[0], entry[1], max(entry[2], safe_z)])
            moves.append(("rapid", up0, n0))
            if float(np.dot(n0, n)) < 0.99:                    # turn the blade at the safe height
                moves.append(("rapid", (up0 + up1) / 2.0, _mid_axis(n0, n)))
            moves.append(("rapid", up1, n))
        if len(c.lead_in):
            moves.append(("rapid", entry, n))
        m = max(1, int(math.ceil(np.linalg.norm(b - a) / step_mm)))
        moves += [("feed", a + (b - a) * t, n) for t in np.linspace(0, 1, m + 1)]
        if len(c.lead_out):
            moves.append(("rapid", np.asarray(c.lead_out, dtype=float), n))
        prev = (np.asarray(moves[-1][1], dtype=float), n)
    corners = {id(m) for m in moves}                           # the link corners: what the program posts
    moves = _sample_links_joint(robot, wk, moves, q, max(step_mm, 5.0), step_deg=2.0)   # links by joint step
    approach = p.get("approach_deg")
    if approach is not None and moves:
        sp_ = _approach_spins(robot, wk, moves[0], float(approach))
        if sp_ is None:
            msgs.append("step {}: the approach angle needs an angle head (the spindle axis is along the flange "
                        "axis); the planner chooses the blade spin".format(i + 1))
        else:
            spins, err = sp_
            spins, margins = _order_by_wrist_margin(robot, wk, moves, q, spins)
            msgs.append("step {}: angle head: the arm comes in {:g} deg from vertical (closest spin {:.1f} deg "
                        "off); wrist margin |sin a5| min {:.2f} on the chosen side, {:.2f} on the other".format(
                            i + 1, float(approach), err, margins[0], margins[1]))
    qs, oks, chosen = _solve_five_axis(robot, backend, wk, moves, q, spins, linear_links=True)
    nsw = _swept_links(backend, qs, moves, oks)
    if nsw:
        msgs.append("step {}: {} link segments collide between their samples (continuous check)".format(i + 1, nsw))
    # failing links between cuts: lithocam.linkplan, straight links first (the blade radius is not in the TCP: the
    # safe height clears it)
    spans, span_at = [], {}
    if links is not None and len(qs) == len(moves):
        links.clearance = D / 2.0 + float(p.get("clearance", 20.0))
        spans = links.spans("step {}: {}".format(i + 1, st.title()), [m[0] for m in moves], qs, oks,
                            np.full(len(qs), float(yaw[0])), cut=("feed",), linear=True)
        links.clearance = None
        for s_, g_, res_ in spans:
            oks[g_] = True
            span_at[s_] = (g_, res_)
    feeds_ = [m[0] == "feed" for m in moves]
    if spans:
        add(i, st.title(), _splice(list(qs), spans, lambda r, t: np.asarray(r.samples[t])),
            _splice(feeds_, spans, lambda r, t: False), _splice(list(oks), spans, lambda r, t: True))
    else:
        add(i, st.title(), qs, feeds_, oks)
    recs.append(post.Rec("comment", {"text": "{}: {} cuts with {} (D {:g} mm, kerf {:g} mm)".format(
        st.title(), len(cuts), tool.id, D, kerf)}))
    skip_to = -1
    for k, (m, qq, sn) in enumerate(zip(moves, qs, chosen)):
        if k <= skip_to:
            continue
        T = tool_pose(wk, m[1], m[2], sn)
        if k in span_at:                                       # a replanned link starts here
            g_, res_ = span_at[k]
            recs.append(post.Rec("movel", {"q": np.asarray(qq).tolist(), "pose": T.tolist(),
                                           "v": float(station.rapid_speed)}))
            recs.extend(links.records(res_))
            links.note(res_, "step {}: {}: link {} -> {}".format(i + 1, st.title(), k, g_))
            skip_to = g_
            continue
        if m[0] == "feed":
            recs.append(post.Rec("movel", {"q": np.asarray(qq).tolist(), "pose": T.tolist(), "cut": True,
                                           "v": feed / 60.0 if feed > 0 else None}))
        elif k == 0:                                           # the approach from wherever the robot is
            recs.append(post.Rec("movej", {"q": np.asarray(qq).tolist()}))
        elif id(m) in corners or not _post_corners_only():    # links: straight lines at the cell's rapid speed,
            recs.append(post.Rec("movel", {"q": np.asarray(qq).tolist(), "pose": T.tolist(),   # corners only
                                           "v": float(station.rapid_speed)}))
    bad = len(oks) - int(sum(oks))
    msgs.append("step {}: {}: {} cuts, {} robot samples, {} unreachable or colliding".format(
        i + 1, st.spec.label, len(cuts), len(qs), bad))
    return qs[-1] if qs else q


def _approach_spins(robot: Robot, wk, move, approach_deg: float, n: int = 144, near_deg: float = 10.0):
    """Blade spins that bring the arm in at `approach_deg` from vertical (the flange z axis pointing down and
    tilted by that angle). Only an angle head makes the spin move the arm; with the spindle axis along the flange
    axis (|R_tcp[2, 2]| > 0.9) the result is None. Returns (spins, error of the best spin in degrees): both spins
    at the angle (tilted one way or the other along the cut) and each +-near_deg, best first."""
    off = getattr(robot, "tcp_offset", None)
    if off is None or abs(float(np.asarray(off)[2, 2])) > 0.9:
        return None
    inv = np.linalg.inv(np.asarray(off, dtype=float))
    ss = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    ang = np.empty(n)
    for k, s in enumerate(ss):
        a = (tool_pose(wk, move[1], move[2] if len(move) > 2 else None, s) @ inv)[:3, 2]
        ang[k] = math.degrees(math.acos(max(-1.0, min(1.0, -float(a[2])))))
    err = np.abs(ang - approach_deg)
    best = []
    for k in np.argsort(err):
        if all(abs(math.remainder(ss[k] - ss[b], 2 * math.pi)) > math.radians(30) for b in best):
            best.append(int(k))
        if len(best) == 2:
            break
    d = math.radians(near_deg)
    out = [ss[b] for b in best] + [ss[b] + e for b in best for e in (d, -d)]
    return out, float(err[best[0]])


def _order_by_wrist_margin(robot: Robot, wk, moves, q, spins, samples: int = 40):
    """Of the two approach sides from _approach_spins (spins[0] and spins[1], each followed by its +-near spins in
    spins[2:4] and spins[4:6]), put first the one whose spin track keeps the wrist furthest from its singularity
    (min |sin q5| over a subsample of the step; a5 = 0 on a KUKA, q5 = 0 or 180 deg on a UR). An unreachable sample
    counts as margin 0. Returns (spins, (margin chosen, margin other))."""
    idx = np.unique(np.linspace(0, len(moves) - 1, min(samples, len(moves))).astype(int))
    sub = [moves[k] for k in idx]
    res = []
    for side in (0, 1):
        tr = _spin_tracks(wk, sub, [spins[side]])
        qq, worst = np.asarray(q, dtype=float), 1.0
        for k_, m in enumerate(sub):
            T = tool_pose(wk, m[1], m[2] if len(m) > 2 else None, tr[k_][0])
            if k_ == 0:
                qn, ok = solve_start(robot, T, qq, tries=8)
                qn = _centre_winds(robot, qn) if ok else qn
            else:
                qn, ok = robot.solve_pose(T, qq)
            if not ok:
                worst = 0.0
                continue
            qq = qn
            worst = min(worst, abs(math.sin(float(qq[4]))))
        res.append(worst)
    if res[1] > res[0] + 0.02:
        spins = [spins[1], spins[0]] + list(spins[4:6]) + list(spins[2:4])
        return spins, (res[1], res[0])
    return spins, (res[0], res[1])


def _step_drive(kind: str) -> str:
    """The process a generator step runs: "spindle", or "pen" / "chisel" for the drawing and chisel steps."""
    from .draw_ops import STEP_DRIVE
    return STEP_DRIVE.get(kind, "spindle")


def _gen_params(kind: str, p: dict) -> dict:
    """Generator keyword arguments from a step's parameters: the text fields of the hole steps become point lists and
    ranges, empty text means the generator's own default."""
    from . import ops
    q = {k: v for k, v in p.items() if k != "tool"}
    q.pop("selection", None)      # the name of a saved selection: it filled another parameter before the expansion
    if "points" in q:
        q["points"] = ops.parse_points(q["points"])
    if "diameter_range" in q:
        q["diameter_range"] = ops.parse_range(q["diameter_range"])
    if "boundary" in q and not str(q["boundary"] or "").strip():
        q["boundary"] = None
    if kind == "rest" and not q.get("previous_tool_radius"):
        q.pop("previous_tool_radius", None)
    return q


def _disc_ruled_step(i, st, p, station, robot, tool, backend, q, add, recs, msgs, errors, yaw, sp, proc=None,
                     links=None):
    """Saw cuts along the rulings of Station.ruled_path faces (lithocam.discsaw.ruled_disc_cuts). The log says per
    face how many rulings can be cut, the depth, the twist and the tilt, and why a ruling is left out."""
    from .. import discsaw
    from ..wirepath import load_ruled_json
    if not station.ruled_path and getattr(station, "ruled_cleared", None):
        errors.append("step {}: ruled faces must be recomputed for the modelled part ({})".format(
            i + 1, station.ruled_cleared.get("reason", "the ruled-face file was cleared")))
        return q
    if not station.ruled_path:
        msgs.append("step {}: disc saw on ruled faces needs the part's ruled-face JSON (Station.ruled_path)".format(
            i + 1))
        return q
    D = float(tool.diameter)
    kerf = float(getattr(tool, "kerf", 0.0) or 0.0) or float(getattr(tool, "segment_height", 0.0) or 0.0)
    if D <= 0 or kerf <= 0:
        errors.append("step {}: tool {} needs a diameter and a kerf".format(i + 1, tool.id))
        return q
    rep = load_ruled_json(station.ruled_path)
    faces = [f for f in rep.faces if len(f.rulings) >= 1]
    labels = {s.strip() for s in str(p.get("labels") or "").split(",") if s.strip()}
    if labels:
        faces = [f for f in faces if f.label in labels]
    want = str(p.get("faces") or "all")
    if want != "all":
        keep = {int(s) for s in want.replace(";", ",").split(",") if s.strip()}
        faces = [f for f in faces if f.index in keep]
    if not faces:
        msgs.append("step {}: no ruled face matches (labels '{}', faces '{}')".format(i + 1, ",".join(sorted(labels)),
                                                                                      want))
        return q
    depth = float(p.get("depth") or 0.0)
    kw = dict(blade_diameter=D, flange_diameter=float(p.get("flange_diameter", 100.0)), tol=float(p.get("tol", 0.5)),
              intrusion_tol=float(p.get("intrusion_tol", 0.0)))
    cuts = []
    for f in faces:
        try:
            fe = discsaw.ruled_disc_feasibility(f, kerf=kerf, depth=depth if depth > 0 else None, **kw)
            info = {}
            fc = discsaw.ruled_disc_cuts(f, kerf=kerf, stepdown=float(p.get("stepdown", 10.0)),
                                         depth=depth if depth > 0 else None, report=info, **kw)
        except ValueError as e:
            errors.append("step {}: disc face {}: {}".format(i + 1, f.index, e))
            continue
        msgs.append("step {}: disc face {} ({}): {}".format(i + 1, f.index, f.label, fe.summary()))
        bad = [r for r in fe.rulings if not r.cuttable]
        for r in bad[:6]:
            msgs.append("step {}: disc face {}: ruling {} left out: {}".format(i + 1, f.index, r.index, r.reason))
        if len(bad) > 6:
            msgs.append("step {}: disc face {}: {} more rulings left out".format(i + 1, f.index, len(bad) - 6))
        for ri, why in info.get("skipped", []):
            if all(r.index != ri for r in bad):
                msgs.append("step {}: disc face {}: ruling {} pass left out: {}".format(i + 1, f.index, ri, why))
        cuts += fc
    if not cuts:
        msgs.append("step {}: no ruling of the selected faces can be cut with {}".format(i + 1, tool.id))
        return q
    return _run_disc(i, st, p, station, robot, tool, backend, q, add, recs, msgs, errors, yaw, sp, proc, cuts, links)


DISC_STEP_MM = 5.0      # robot sample spacing along a saw cut, mm
FEED_KINDS = ("feed", "plunge", "tap_in", "tap_out")      # moves that cut (at the step feed, or the move's own)


def _tilted(m) -> bool:
    """The move names a tool axis that is not the setup z axis."""
    return len(m) > 2 and float(np.asarray(m[2], dtype=float) @ np.array([0.0, 0.0, 1.0])) < 1 - 1e-9


def _attrs_text(a: dict) -> str:
    """Per-point attributes (lithocam.polish) as program comment text."""
    parts = []
    if "grit" in a:
        parts.append("grit {}".format(a["grit"]))
    if "pressure_mpa" in a:
        parts.append("pressure {:g} MPa".format(a["pressure_mpa"]))
    if "force_n" in a:
        parts.append("force {:.3g} N (simulation attribute, no force command)".format(a["force_n"]))
    if "water" in a:
        parts.append("water {}".format(a["water"]))
    return ", ".join(parts)


def _polish_groups(i, p, station, tool, tools, tris, mesh, stock_f, msgs, errors):
    """Pad passes per grit (lithocam.polish.polish_steps) for a polish step, or [] with the reason in `errors`."""
    from .. import polish

    def num(v):
        return float(v) if v not in (None, "", 0, 0.0) else None
    grits = [g.strip() for g in str(p.get("grits") or "").replace(";", ",").split(",") if g.strip()] or None
    water = str(p.get("water") or "").strip() or None
    try:
        steps = polish.grit_sequence(station.material, grits=grits, feed=num(p.get("feed")), water=water,
                                     rpm=num(p.get("rpm")), rpm_pick=float(p.get("rpm_pick", 0.5)))
        pads = {}
        for part in str(p.get("grit_tools") or "").replace("\n", ";").split(";"):
            if not part.strip():
                continue
            g, _, tid = part.partition("=")
            if tid.strip() not in tools:
                raise ValueError("pad '{}' for grit '{}' is not in the tool library".format(tid.strip(), g.strip()))
            pads[g.strip()] = tools[tid.strip()]
        region = None
        if str(p.get("region") or "").strip():
            region = tuple(float(v) for v in str(p["region"]).split(","))
            if len(region) != 4:
                raise ValueError("region is 'umin,umax,vmin,vmax' (mm)")
        out = polish.polish_steps(
            tris, mesh, tool, stock_f, steps=steps, pressure=num(p.get("pressure")), tools=pads or None,
            cross=bool(p.get("cross", False)), cross_angle_deg=float(p.get("cross_angle_deg", 90.0)),
            stepover=float(p.get("stepover") or 0.0), overlap=float(p.get("overlap", 0.5)),
            pattern=str(p.get("pattern", "zigzag")), angle_deg=float(p.get("angle_deg", 0.0)),
            clearance=float(p.get("clearance", 20.0)), region=region)
    except ValueError as e:
        errors.append("step {}: polish: {}".format(i + 1, e))
        return []
    msgs.append("step {}: polish: {} grit step{} for {} ({})".format(
        i + 1, len(out), "" if len(out) == 1 else "s", station.material, ", ".join(s.grit for s in steps)))
    return out


def _rest_source(i, p, gp, leftover, tilt, mill_log, last_tool, stock_f, msgs, has_cutter):
    """Choose what a rest step compares with and put it in the generator arguments `gp`; say which in `msgs`.
    In order: an explicit previous tool radius (step parameter); the stock before this step from the stock
    simulation (`leftover`: a callable f(step) or a stock); a Z-map cut along the earlier milling steps
    (`mill_log`, cell = parameter leftover_cell); the previous milling step's tool radius. A tilted setup skips
    the stock and the Z-map: both are vertical-axis height fields."""
    from . import ops

    def with_previous():
        """The stock is compared at the tool centre only; the previous tool adds the corners it could not reach."""
        if last_tool is not None:
            gp["also_previous"] = True
            if has_cutter(last_tool):
                gp["previous_tool"] = last_tool
            else:
                gp["previous_tool_radius"] = float(last_tool.diameter) / 2
    if gp.get("previous_tool_radius"):
        msgs.append("step {}: rest: previous tool radius {:g} mm (no stock)".format(
            i + 1, float(gp["previous_tool_radius"])))
        return
    if "leftover" in gp:
        return
    if leftover is not None and not tilt:
        stock = leftover(i) if callable(leftover) else leftover
        if stock is not None:
            gp["leftover"] = stock
            if callable(leftover):
                with_previous()
            msgs.append("step {}: rest: leftover from the stock simulation before step {}".format(i + 1, i + 1)
                        if callable(leftover) else
                        "step {}: rest: leftover from the stock given to the expansion".format(i + 1))
            return
    if mill_log and not tilt:
        cell = float(p.get("leftover_cell") or 1.0)
        gp["leftover"] = ops.zmap_leftover([(t, m) for _, t, m in mill_log], stock_f, cell)
        with_previous()
        msgs.append("step {}: rest: leftover from a Z-map of steps {}..{} at {:g} mm".format(
            i + 1, mill_log[0][0] + 1, mill_log[-1][0] + 1, cell))
        return
    if last_tool is not None:
        if has_cutter(last_tool):
            gp["previous_tool"] = last_tool
        else:
            gp["previous_tool_radius"] = float(last_tool.diameter) / 2
        msgs.append("step {}: rest: previous tool radius {:g} mm (no stock; the tool of the previous milling "
                    "step, {})".format(i + 1, float(last_tool.diameter) / 2, last_tool.id))


# ---------------------------------------------------------------- pieces of expand that a worker process also runs
# (lithocam.worker, studio.parallel, SP3): module level so the parent and the worker call the same code.

def _setup_F(tilt: float) -> np.ndarray:
    """The setup frame of a 3+2 tilt about the table x axis (radians)."""
    F = np.eye(4)
    ct, sn = math.cos(tilt), math.sin(tilt)
    F[:3, :3] = np.array([[1, 0, 0], [0, ct, -sn], [0, sn, ct]])
    return F


def _part_in_frame(part, stock, F):
    """The part and its stock box expressed in the setup frame F (rotation only): (tris, trimesh, stock box)."""
    from . import cam
    tris, _ = part
    tf = (tris.reshape(-1, 3) @ F[:3, :3]).reshape(-1, 3, 3)
    s = stock
    c = np.array([[x, y, z] for x in (s["xmin"], s["xmax"]) for y in (s["ymin"], s["ymax"])
                  for z in (s["zmin"], s["zmax"])]) @ F[:3, :3]
    box = {"xmin": c[:, 0].min(), "xmax": c[:, 0].max(), "ymin": c[:, 1].min(), "ymax": c[:, 1].max(),
           "zmin": c[:, 2].min(), "zmax": c[:, 2].max()}
    return tf, cam.trimesh(tf), box


def _wk_turn(work: np.ndarray, yaw: float, F: np.ndarray) -> np.ndarray:
    """The work frame turned with the table (yaw, radians), then tilted by the setup frame F."""
    Rz = np.eye(4)
    Rz[:3, :3] = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0],
                           [0, 0, 1.0]])
    return work @ Rz @ F


def _cl_backend_state(backend, work, yaw: float) -> None:
    """The collision scene of a cutter-location step: the spindle collides, the part at the setup's table angle."""
    if backend is not None and getattr(backend, "checks_collision", False):
        if hasattr(backend, "set_tool_mode"):
            backend.set_tool_mode("spindle")
        if hasattr(backend, "place_part"):
            backend.place_part(work, yaw)


@dataclass
class ClPlan:
    """The planning part of a cutter-location step (_plan_cl): what run_cl posts from. Picklable (a worker sends it)."""
    q_end: np.ndarray                       # the joints at the end (the next step starts here)
    done: bool = False                      # nothing to post (empty path or only stops): run_cl returns q_end
    rmoves: list = field(default_factory=list)
    dwell_after: Dict[int, float] = field(default_factory=dict)
    corner_idx: Optional[set] = None        # indices of rmoves that are corners of the simplified path; None = all
    qs: list = field(default_factory=list)
    oks: list = field(default_factory=list)
    poses: list = field(default_factory=list)
    e1m: Optional[np.ndarray] = None        # table angle per move (deg) when the table turns with the moves
    spans: list = field(default_factory=list)   # replanned links [(s, g, LinkResult)]
    msgs: list = field(default_factory=list)    # filled by a worker only (the parent appends to its own list)
    errors: list = field(default_factory=list)  # ditto (refused links)
    refused: int = 0
    # typed findings of the planning, as dicts {code, severity, message, value, limit} (e.g. CHORD_GOUGE from
    # statue_ops.posted_chord_check); run_cl turns them into Issue records of step i, in the parent
    issues: list = field(default_factory=list)
    # the links were planned with statue_ops.CutterGuard (a statue step): the expansion checks the samples it adds
    # between them (add) with the same guard
    guarded: bool = False
    left_out: int = 0                       # cut points dropped and moves trimmed by the planner (statue steps)
    left_out_unknown: bool = False          # the step's split report was missing: what it left out is not known
    # one first cause per left-out cut sample (studio.causes.ledger: {"total", "causes"}); None = no statue step
    causes: Optional[dict] = None
    # where the step's left-out cut samples are: [x, y, z (tool tip, part frame, mm), cause] each (studio.causes)
    left_at: list = field(default_factory=list)
    # the link spans (s, g) of rmoves between two cuts that were refused (_Links.refused_spans)
    bad_spans: list = field(default_factory=list)
    # the non-cutting moves trimmed at the step's ends (_trim_rows), part of left_out: what they are and where
    trimmed: list = field(default_factory=list)
    t3: list = field(default_factory=list)      # a worker's tier 3 counts (_Links.t3; measurements, not the plan)


def _plan_cl(i, p, label, moves, F, wk, q, robot, backend, links, work, yaw: float, table_mode: str,
             max_feed_points: int, msgs: List[str], spec: Optional[dict] = None, tool=None) -> ClPlan:
    """_plan_steps (below) inside the step's wrist turn limit (studio.posture.wrist_scope; the step parameter
    "wrist_turn_limit" over the station's link_planning value over the cell's WRIST_TURN_LIMITS entry; None = the
    robot's joint limits, the robot and backend themselves). With a limit the step is planned with copies that carry
    it (no shared robot, IK or cell is changed), and every posted joint sample of the plan (cut samples and the
    samples of the replanned links) is checked against it afterwards: a sample outside is an error, never posted.
    Every link between two cut runs that turns the wrist over half a turn (posture.unwinds) is named "unwind wrist"
    in the messages and counted in the step's report, with or without a limit."""
    from . import posture as _posture
    wcfg = _posture.wrist_settings(p.get("wrist_turn_limit", links.cfg.get(
        "wrist_turn_limit", WRIST_TURN_LIMITS.get(str(getattr(links.station, "robot", ""))))))
    # the cable allowance of the cell (studio.cell_limits; the suggested value when the user set none) narrows it,
    # and the table's allowance narrows the table range of the step
    if robot.dof == 6:
        cab = _cell_limits.cable_settings(getattr(links.station, "cable_allowance", None),
                                          has_table=bool(getattr(links.station, "turntable", None)))
        wcfg = _posture.wrist_settings(_cell_limits.wrist_limit_from_cables(cab, wcfg))
        tw = _cell_limits.table_window_deg(cab)
        if tw is not None:
            p = dict(p, e1_min=max(float(p.get("e1_min", -360.0)), tw[0]),
                     e1_max=min(float(p.get("e1_max", 360.0)), tw[1]))
    if table_mode == "e1" and getattr(links.station, "turntable", None):
        # the table's own stated range narrows the step's too (never an angle outside it)
        lo_t, hi_t = table_settings(links.station.turntable)["e1_limits_deg"]
        p = dict(p, e1_min=max(float(p.get("e1_min", -360.0)), lo_t), e1_max=min(float(p.get("e1_max", 360.0)), hi_t))
    n_err, n_ref, n_msg = len(links.errors), links.refused, len(msgs)
    with _posture.wrist_scope(robot, backend, wcfg, links) as (rw, bw):
        plan = _plan_steps(i, p, label, moves, F, wk, q, rw, bw, links, work, yaw, table_mode,
                           max_feed_points, msgs, spec, tool)
    if plan.done:
        return plan

    def _report():
        if plan.e1m is None:            # a statue step (the table as E1) has a report
            return None
        try:
            from . import statue_ops
            return statue_ops.REPORTS.get(statue_ops._LAST_STEP.get("key") or "")
        except Exception:  # noqa: BLE001 - no statue report: messages only
            return None
    rep = _report()
    # A refused link in a posture plan (studio.posture): the step is planned again, first without regions (its main
    # configuration alone, "single"), then also with one wrist branch (no wrist flip between passes). The refusals of
    # a plan that is replaced are not kept; the last plan's own refusals are (an error: nothing is posted).
    tries = []
    if rep is not None and rep.get("posture_mode") in ("one", "single"):
        if rep.get("posture_choice") == "regions":
            tries.append(({"mode": "single"}, "the regions plan", "its main arm configuration alone"))
        if rep.get("posture_wrist") != "fixed":
            tries.append(({"mode": "single", "wrist": "fixed"}, "the one-configuration plan",
                          "its main arm configuration and one wrist branch"))
    notes, dropped = [], 0
    for alt, what_, how_ in tries:
        if links.refused <= n_ref:
            break
        first = [e for e in links.errors[n_err:] if "link refused" in e]
        del links.errors[n_err:]
        del msgs[n_msg:]
        links.refused = n_ref
        with _posture.wrist_scope(robot, backend, wcfg, links) as (rw, bw):
            plan = _plan_steps(i, dict(p, arm_configuration=alt), label, moves, F, wk, q, rw, bw, links, work,
                               yaw, table_mode, max_feed_points, msgs, spec, tool)
        if plan.done:
            return plan
        rep = _report()
        dropped += len(first)
        notes.append("step {}: {} had {} refused link(s) ({}); the step is planned again in {}".format(
            i + 1, what_, len(first), first[0][:200] if first else "", how_))
    # The cable allowance (wrist turn limit) leaves cut samples out that the robot's own limits reach: after the table
    # and the other configurations (studio.posture), the step is planned once more with one wrist branch ("wrist":
    # "fixed"), and that plan is kept when it leaves fewer cut samples out with no refused link (station link_planning
    # "cable_wrist_fixed": false turns this off). The unwinds come after it; what is still out is reported.
    if (wcfg is not None and rep is not None and links.refused <= n_ref and
            rep.get("posture_mode") in ("one", "single") and rep.get("posture_wrist") != "fixed" and
            int(rep.get("wrist_out_of_reach_samples") or 0) > 0 and
            links.cfg.get("cable_wrist_fixed", True) not in (False, "false", "off", 0)):
        saved = (plan, list(links.errors[n_err:]), list(msgs[n_msg:]), links.refused, dict(rep))
        from . import statue_ops as _so
        key_ = _so._LAST_STEP.get("key")
        del links.errors[n_err:]
        del msgs[n_msg:]
        alt = {"mode": rep.get("posture_mode"), "wrist": "fixed"}
        with _posture.wrist_scope(robot, backend, wcfg, links) as (rw, bw):
            plan2 = _plan_steps(i, dict(p, arm_configuration=alt), label, moves, F, wk, q, rw, bw, links, work,
                                yaw, table_mode, max_feed_points, msgs, spec, tool)
        rep2 = _report() if not plan2.done else None
        before = int(saved[4].get("reach_dropped_points") or 0)
        after = int((rep2 or {}).get("reach_dropped_points") or 0)
        if rep2 is not None and links.refused <= n_ref and after < before:
            plan, rep = plan2, rep2
            notes.append("step {}: the cable allowance left {} cut samples out; planned again with one wrist branch "
                         "(wrist fixed): {} left out".format(i + 1, before, after))
        else:
            del links.errors[n_err:]
            del msgs[n_msg:]
            links.errors.extend(saved[1])
            msgs.extend(saved[2])
            links.refused = saved[3]
            plan = saved[0]
            if key_:
                _so.REPORTS[key_] = saved[4]
                rep = _report()           # the entry as stored (the side-state recorder sees later changes to it)
            else:
                rep = saved[4]
            notes.append("step {}: the cable allowance left {} cut samples out; one wrist branch (wrist fixed) left "
                         "{} out: the first plan is kept".format(i + 1, before, after if rep2 is not None else "?"))
    msgs.extend(notes)
    if rep is not None and dropped:
        rep["posture_fallback_refusals"] = dropped
    for k_, mv_ in enumerate((rep if rep is not None else {}).get("posture_repositioning_moves") or []):
        msgs.append("step {}: {} (a link the link planner plans and checks)".format(i + 1, mv_.get("name")))
    uw = _posture.unwinds([m[0] for m in plan.rmoves], plan.qs, plan.oks)
    for u in uw:
        msgs.append("step {}: {}: at the retract after move {}, axis 4 {:+.0f} deg, axis 6 {:+.0f} deg, axis 4 + "
                    "axis 6 {:+.0f} deg (a link the link planner plans and checks)".format(
                        i + 1, u["name"], u["s"] + 1, u["axis4_deg"], u["axis6_deg"], u["sum_deg"]))
    if rep is not None:
        rep["wrist_unwind_moves"] = len(uw)
        rep["wrist_unwinds"] = uw
    if wcfg is None:
        return plan
    lo, hi = _posture.wrist_window(robot, wcfg)
    posted = [np.asarray(v, float) for v, ok in zip(plan.qs, plan.oks) if ok]
    for _s, _g, res in plan.spans:
        posted += [np.asarray(v, float) for v in np.asarray(res.samples, float)]
    bad = int(_posture.outside_window(np.asarray(posted).reshape(-1, robot.dof), lo, hi,
                                      _posture.wrist_sum(wcfg)).sum()) if posted else 0
    rep = rep if rep is not None else {}
    text = _posture.wrist_text(wcfg)
    if rep.get("wrist_out_of_reach_samples") is not None:
        msgs.append("step {}: {} in force; {} cut samples out of reach within it (reachable inside the robot's joint "
                    "limits); {} cut samples ({} mm) left out in all".format(
                        i + 1, text, rep["wrist_out_of_reach_samples"], rep.get("reach_dropped_points"),
                        rep.get("reach_dropped_mm")))
    elif rep.get("reach_dropped_points") is not None:
        msgs.append("step {}: {} in force; {} cut samples ({} mm) left out of reach (within it or for the other "
                    "reasons of the step's count)".format(i + 1, text, rep.get("reach_dropped_points"),
                                                          rep.get("reach_dropped_mm")))
    else:
        msgs.append("step {}: {} in force".format(i + 1, text))
    rep["wrist_posted_outside"] = bad
    if bad:
        links.errors.append("step {}: {} posted joint samples turn the wrist beyond the {} (not posted)".format(
            i + 1, bad, text))
    return plan


# Wrist turn limit per robot cell (studio.posture.wrist_settings): None = the robot's own joint limits. No cell sets
# one: the value belongs to the cell (its hose and cable pack and how it is fitted to the arm) and is not assumed
# here. A station sets it with link_planning "wrist_turn_limit", a step with its parameter of the same name.
WRIST_TURN_LIMITS: Dict[str, Optional[dict]] = {name: None for name in ROBOTS}


def _plan_steps(i, p, label, moves, F, wk, q, robot, backend, links, work, yaw: float, table_mode: str,
                max_feed_points: int, msgs: List[str], spec: Optional[dict] = None, tool=None) -> ClPlan:
    """Joint solutions and checks of a cutter-location path (run_cl before it posts): simplify, sample the links,
    solve (3-axis chain or 5-axis ladder), collision and swept checks, replanned links. Messages go to `msgs`,
    refused links to links.errors. It reads no other state of the expansion, so a worker process can run it for a
    band whose entry joints are known (studio.parallel).

    `spec` (SP3b, a worker planning from a guessed q): filled with the state the plan depends on besides its fixed
    inputs ("link": the link chain's pose-0 record, "first" and "start": solve_start's pose and result,
    "usable"), then spec["emit"]() is called before the rest of the planning; a 5-axis step stops there ("five"),
    its ladder reads q continuously. _spec_anchor_ok tests another q against that state (DESIGN.md of speed3b).

    `tool`: the mounted tool (its ball radius for a step with chord_tol). Statue steps (statue_ops): the links are
    planned with the cutter's cutting part checked against the part (statue_ops.CutterGuard), and the posted cuts
    are checked against the chord tolerance (CHORD_GOUGE in ClPlan.issues)."""
    q_start = q                   # a step that posts no cut ends where it started
    left_out_ = 0                 # cut points dropped and moves trimmed here (ClPlan.left_out)
    unknown_ = False              # the split report of this step was missing (ClPlan.left_out_unknown)
    causes_ = None                # the cause ledger of the step's left-out cut samples (ClPlan.causes)
    left_at_: list = []           # their positions and causes (ClPlan.left_at)
    trim_: list = []              # the non-cutting moves trimmed at the step's ends, as report rows (ClPlan.trimmed)
    from . import cam
    if not moves:
        msgs.append("step {}: {}: nothing to cut (empty path)".format(i + 1, label))
        return ClPlan(q, done=True)
    # every posted point: the CL path simplified only within the step tolerance (never thinned by count),
    # and the links between passes sampled as straight lines so the simulation checks what is posted. A link
    # posts as its corners (the simplified path's points); its samples are for the checks and the simulation
    tol = max(float(p.get("tolerance", 0.01) or 0.01), 1e-4)
    c_off = 0.0
    if float(p.get("chord_tol", 0.0) or 0.0) > 0:
        # statue passes are refined to half the chord tolerance (statue.refine_chords); the simplification keeps
        # the ball centre within the other half, so a posted move stays within chord_tol of the surface
        from .. import statue as _statue
        tol = min(tol, 0.5 * float(p["chord_tol"]))
        c_off = _statue.tool_ball_radius(tool) if tool is not None else 0.0
    simp = cam.simplify(moves, tol, centre_offset=c_off)
    corners = None
    if any(len(m) > 3 and isinstance(m[3], dict) and "e1" in m[3] for m in simp):
        allm = _sample_links(simp, 5.0)          # moves that turn the table (statue_ops): every 5 mm as before
    else:
        allm = _sample_links_joint(robot, wk, simp, q, 5.0,   # links by joint step (<= LINK_JOINT_DEG)
                                   trace=None if spec is None else spec.setdefault("link", {}))
        corners = {id(m) for m in simp}
    rmoves, dwell_after = [], {}
    for m in allm:
        if m[0] == "dwell":                      # a timed stop at the last point: no motion of its own
            dwell_after[len(rmoves) - 1] = dwell_after.get(len(rmoves) - 1, 0.0) + float(m[3])
        else:
            rmoves.append(m)
    if not rmoves:
        msgs.append("step {}: {}: nothing to cut (only stops)".format(i + 1, label))
        return ClPlan(q, done=True)
    if len(rmoves) > max_feed_points:
        msgs.append("step {}: {} robot points after simplification (tolerance {:g} mm); planning takes "
                    "longer".format(i + 1, len(rmoves), tol))
    five = any(_tilted(m) for m in rmoves)
    if spec is not None and five:
        spec["five"] = True                       # the ladder is seeded by q itself: not planned from a guess
        return ClPlan(q, done=True)
    _cl_backend_state(backend, work, yaw)
    from . import stock_guard as _sg
    _sg.apply_clearance(backend, links.station, 0.0)     # body clearances (cell data) on the cell
    stock_wrapped = False
    engage_done = False           # a finishing step's engagement rule was applied (statue_ops.solve_e1_cl)
    links.report("solve")         # PROGRESS
    e1m = None                    # table angle per move (deg) when the moves carry one and the table is E1
    statue_e1 = False             # a statue step solved with the table as E1 (statue_ops.solve_e1_cl with a posture)
    guard = None                  # statue steps: the cutter checked against the part on their links
    found: list = []              # typed findings (ClPlan.issues)
    if five:
        ns = max(1, int(p.get("spins", 12)))
        spins = [2 * math.pi * k / ns for k in range(ns)]
        from . import statue_ops
        e1m = statue_ops.move_e1(rmoves)
        if e1m is not None:       # moves with a table angle each (studio/statue_ops.py): the table turns with
            if table_mode != "e1":                    # them as E1; otherwise it stays at the setup's angle
                e1m = None
            elif len(e1m) and float(np.ptp(e1m)) < 1e-9:
                # a setup step (one table angle): outside the table's range the equal angle inside it is taken
                in_ = table_angle_in_range(float(e1m[0]), float(p.get("e1_min", -360.0)),
                                           float(p.get("e1_max", 360.0)))
                if in_ is not None and in_ != float(e1m[0]):
                    msgs.append("step {}: table angle {:g} deg is outside the table's range: the equal angle {:g} "
                                "deg is used".format(i + 1, float(e1m[0]), in_))
                    e1m = np.full(len(e1m), in_)
            # cuts the arm cannot follow are left out and the pass split around them (statue_ops.solve_e1_cl)
            # the repair ladder (station link_planning "repair_ladder", off by default; statue_repair)
            from . import statue_repair
            repair = statue_repair.settings(links.cfg.get("repair_ladder"),
                                            margin=float(p.get("margin", 1.0) or 1.0),
                                            tilt_max_deg=float(p.get("tilt_max_deg", 110.0) or 110.0),
                                            axis_rate=float(p.get("axis_rate", 2.0) or 2.0),
                                            e1_rate=float(p.get("e1_rate", 1.0) or 1.0),
                                            feed=float(p.get("feed", 0.0) or 0.0))
            if repair is not None:
                try:        # the joint velocity limits of the cell (lithocam.ratecheck), for the blend of a repair
                    from .. import ratecheck
                    repair["_step"]["vmax"] = [float(v) for v in ratecheck.robot_limits(links.station.robot).velocity]
                except Exception:   # noqa: BLE001 - no limits known: the blend is checked without them (reported)
                    repair["_step"]["vmax"] = None
            # one arm configuration per step (station link_planning "arm_configuration", the step parameter of the
            # same name over it; studio.posture); only with the table as E1 (an indexed table keeps the ladder's
            # own choice)
            from . import posture as _posture
            pcfg = _posture.settings(p.get("arm_configuration", links.cfg.get("arm_configuration"))) \
                if e1m is not None else None
            # the stone present before the step: the rigid tool bodies checked against it (studio.stock_guard)
            backend, s_notes, s_model, engage_refuse = _sg.wrap(backend, robot, work, F, yaw, p, links.station,
                                                                links.part, tool)
            for nt in s_notes:
                if isinstance(nt, tuple):
                    msgs.append("WARNING: " + _cell_limits.warning_text(nt[0], step=i + 1, **nt[1]))
                else:
                    msgs.append("WARNING: " + _cell_limits.warning_text("stock_not_modelled", step=i + 1, why=nt))
            rr_ = _sg.rough_refusal(p.get(_sg.REF_KEY), bool(getattr(links.station, "rough_unchecked_ok", False))) \
                if isinstance(backend, _sg.StockGuard) else None
            if rr_ is not None:
                t_ = _cell_limits.warning_text(rr_[0], step=i + 1, **rr_[1])
                msgs.append("WARNING: " + t_)
                if rr_[0] in ("rough_left_out", "rough_not_checked"):
                    links.errors.append("step {}: {}".format(i + 1, t_))
            if isinstance(backend, _sg.StockGuard):
                stock_wrapped = True
                msgs.append("step {}: {}".format(i + 1, _sg.stock_text(s_model, backend.stack)))
            if pcfg is not None:
                pcfg.update(e1_min=float(p.get("e1_min", -360.0)), e1_max=float(p.get("e1_max", 360.0)),
                            margin=float(p.get("margin", 1.0) or 1.0))
                if getattr(robot, "wrist_cfg", None) and len(e1m) and float(np.ptp(e1m)) < 1e-9:
                    # a setup step (one table angle for the whole step: a roughing setup) under a wrist turn limit
                    # is planned inside it: one arm configuration, one wrist branch, the table turned by a constant
                    # where the IK says so, the least wrist turn (studio.posture, module text)
                    pcfg.update(mode="single", wrist="fixed", setup_table=True)
            srep_: dict = {}
            rmoves, qs, oks, chosen, poses, e_new = statue_ops.solve_e1_cl(
                robot, backend, work, F, rmoves, q, spins,
                e1m if e1m is not None else np.full(len(rmoves), math.degrees(yaw)), yaw,
                clearance=float(p.get("clearance", 15.0) or 15.0), repair=repair, posture=pcfg, report_out=srep_,
                engage_refuse=engage_refuse)
            engage_done = True
            # this step's own report (not the shared REPORTS key: stale across steps, absent in a worker); missing =
            # not known, which refuses the finishing steps that read this roughing (studio.stock_guard)
            if "reach_dropped_points" in srep_:
                left_out_ += int(srep_["reach_dropped_points"] or 0)
            else:
                unknown_ = True
            # the stone guard's engagement rule (studio.stock_guard, O69): no limit for the tool refuses every cut
            if srep_.get("engage_unset"):
                links.errors.append("step {}: {}: every cut sample refused (engagement rule)".format(
                    i + 1, srep_["engage_unset"]))
            elif srep_.get("engage_refused"):
                msgs.append("step {}: engagement rule: {} of {} cut samples meet stone more than the tool's limit "
                            "above the part: left out".format(i + 1, srep_["engage_refused"],
                                                              srep_.get("engage_checked", 0)))
            statue_e1 = e1m is not None
            causes_ = srep_.get("left_out_causes")
            left_at_ = list(srep_.get("left_out_at") or [])
            if causes_ is not None and rr_ is not None and rr_[0] in ("rough_left_out", "rough_not_checked"):
                # the step is refused by the roughing record before any sample is looked at: that is the first cause
                from . import causes as _causes
                causes_ = _causes.as_rough_record(causes_)
            if e1m is not None:
                e1m = np.asarray(e_new, float)
            guard = statue_ops.link_guard(backend, robot, work, F, yaw)
            if guard is not None:
                msgs.append("step {}: links: cutter guard checks the ball and flutes against the part (exact); the "
                            "shank, holder and extension: {}".format(
                                i + 1, "the voxel field of the step (the cell does not hold them)" if guard.body
                                else "the collision cell (cutter bodies)"))
            found = statue_ops.take_issues()          # e.g. CHORD_GOUGE: a posted move into the part
        else:
            qs, oks, chosen = _solve_five_axis(robot, backend, wk, rmoves, q, spins)
            poses = [tool_pose(wk, m[1], m[2] if len(m) > 2 else None, s) for m, s in zip(rmoves, chosen)]
            nsw = _swept_links(backend, qs, rmoves, oks)
            if nsw:
                msgs.append("step {}: {} link segments collide between their samples (continuous check)".format(
                    i + 1, nsw))
        if qs:
            q = qs[-1]
        msgs.append("step {}: 5-axis: {} points, spin chosen per point from {} candidates ({})".format(
            i + 1, len(qs), ns, getattr(backend, "name", "numpy IK") if backend else "numpy IK"))
    else:
        first = down_pose(wk, rmoves[0][1])
        q, ok = solve_start(robot, first, q)
        if spec is not None:                      # from here on the plan reads (q_start, ok), not the entry q
            spec.update(first=np.asarray(first, float).copy(), start=(np.asarray(q, float).copy(), bool(ok)),
                        usable=True)
            if spec.get("emit") is not None:
                spec["emit"]()
        if not ok:
            msgs.append("step {}: the start of {} is out of reach".format(i + 1, label))
        from .analytic_ik import solve_path
        poses = [down_pose(wk, m[1]) for m in rmoves]
        qs, oks = solve_path(robot, poses, q)          # each point from the one before (one batch when closed form)
        if qs:
            q = qs[-1]
        if backend is not None and getattr(backend, "checks_collision", False):
            if hasattr(backend, "in_collision_many") and len(qs):     # batched, same answers
                hits = [int(k) for k in np.nonzero(backend.in_collision_many(np.asarray(qs, float)))[0]]
            else:
                hits = [k for k, qq in enumerate(qs) if backend.in_collision(qq)]
            for k in hits:
                oks[k] = False
            nsw = _swept_links(backend, qs, rmoves, oks)
            msgs.append("step {}: collision check ({}): {} of {} samples in contact{}".format(
                i + 1, backend.name, len(hits), len(qs),
                ", {} link segments in contact between samples (continuous check)".format(nsw) if nsw else ""))
    if p.get(_sg.REF_KEY) is not None and not engage_done:
        # a finishing statue step solved off the statue path (no table angle per move, or no tilted move): the
        # engagement rule (studio.stock_guard, O69) is not measured there, so every cut sample is refused
        ck = [k for k, m in enumerate(rmoves[:len(oks)]) if m[0] in FEED_KINDS and oks[k]]
        for k in ck:
            oks[k] = False
        links.errors.append("step {}: the engagement rule is not measured on this path (no table angle per move or "
                            "no tilted move: no stone guard): every cut sample refused (engagement rule)".format(i + 1))
    # links between cuts that fail (a contact, out of reach, under the stock bottom): lithocam.linkplan
    links.report("collide")       # PROGRESS
    e_rad = np.radians(np.asarray(e1m, float)) if e1m is not None else np.full(len(qs), float(yaw))
    inner_backend = links.backend
    if guard is not None and len(qs) == len(rmoves):
        # the link ends the generator made (retract, entry) are checked against the cutter and the cell before a
        # link is planned from them; a bad end is solved again from its cut or lifted along the tool axis
        # (statue_ops.fix_link_ends)
        from . import statue_ops
        e_deg = np.array(e1m, float) if e1m is not None else np.full(len(qs), math.degrees(yaw))
        changed, erep, new_poses = statue_ops.fix_link_ends(robot, guard, work, F, yaw, rmoves, qs, oks, chosen,
                                                            e_deg, math.radians(statue_ops.END_JUMP_DEG),
                                                            cut=FEED_KINDS, repair=repair)
        if changed:
            for k in changed:
                poses[k] = new_poses[k]           # the end's tool pose, exactly as solved
            if e1m is not None:
                e1m = e_deg                       # a changed end keeps its cut's table angle
            e_rad = np.radians(np.asarray(e_deg, float)) if e1m is not None else e_rad
        if erep["ends_bad"]:
            msgs.append("step {}: link ends: {} of {} not usable (held {}, contact {}, joint jump {}); {} solved "
                        "again or lifted along the tool axis, {} left as made (the link planner plans from them; "
                        "a link it cannot plan is refused and reported as an error)".format(
                            i + 1, erep["ends_bad"], erep["ends_checked"], erep["ends_held"],
                            erep["ends_contact"], erep["ends_jump"], erep["ends_fixed"], erep["ends_unfixed"]))
        statue_ops.note_link_ends(erep)
        # a link sample where the cutter's cutting part meets the part fails, and the links are planned with it
        # checked too (statue_ops.CutterGuard)
        nc = [k for k, m in enumerate(rmoves) if m[0] not in FEED_KINDS and oks[k]]
        touched = set()
        if nc:
            hit = guard.hits([qs[k] for k in nc], [float(e_rad[k]) for k in nc])
            for k in np.asarray(nc)[hit]:
                oks[int(k)] = False
                touched.add(int(k))
            if hit.any():
                msgs.append("step {}: {} link samples where the cutter meets the part (cutter guard): "
                            "replanned".format(i + 1, int(hit.sum())))
        # the motion between consecutive link samples (the posted straight move and the joint motion the expansion
        # simulates), not only the samples (statue_ops.check_link_moves, 2026-11-17)
        kinds = [m[0] for m in rmoves]
        lrep, refuse = statue_ops.check_link_moves(guard, kinds, qs, oks, e_rad, poses, cell=backend,
                                                   table_e1=table_mode == "e1", cut=FEED_KINDS)
        for s_, g_ in statue_ops.link_spans(kinds, FEED_KINDS):
            if s_ in touched and s_ not in refuse:      # the retract end itself meets the part: nothing replans it
                refuse[s_] = "the retract end (sample {}) puts the cutter in the part".format(s_)
        if lrep["moves_checked"]:
            msgs.append("step {}: link moves: {} checked, {} fail (joint step {}, cutter on the straight move {}, "
                        "cutter on the joint motion {}, cell {}); their links are planned again, {} refused (the "
                        "retract from the cut)".format(i + 1, lrep["moves_checked"], lrep["marked"], lrep["jump"],
                                                       lrep["cutter_line"], lrep["cutter_joint"], lrep["cell"],
                                                       len(refuse)))
        # the stone present on the link moves, as the expansion checks them after planning (add(): the tool
        # bodies on the joint motion, the arm's swept capsules); check_link_moves checks the cutter and the cell
        # at the samples only (run A of 2026-11-25: moves marked after planning, never replanned)
        sg_ = backend if isinstance(backend, _sg.StockGuard) else None
        if sg_ is not None:
            pairs, owner = [], []
            for s_, g_ in statue_ops.link_spans(kinds, FEED_KINDS):
                if not all(oks[j] for j in range(s_ + 1, g_ + 1)):
                    continue                                     # planned again anyway (linkplan checks all)
                for j in range(s_, g_ + 1):
                    if oks[j - 1] and oks[j]:
                        pairs.append((j - 1, j))
                        owner.append((s_, g_))
            if pairs:
                a_ = np.array([t[0] for t in pairs])
                b_ = np.array([t[1] for t in pairs])
                Qa = np.asarray(qs, float)
                hb = _stock_moves_hit(sg_, Qa[a_], Qa[b_], np.asarray(e_rad, float)[a_], np.asarray(e_rad, float)[b_])
                for r in np.nonzero(hb)[0]:
                    ia, ib = pairs[int(r)]
                    s_, g_ = owner[int(r)]
                    oks[ib] = False
                    if (ib == s_ or g_ == s_) and s_ not in refuse:
                        refuse[s_] = ("the move from sample {} to {} (the retract from the cut) meets the stone "
                                      "present".format(ia, ib))
                if hb.any():
                    msgs.append("step {}: {} link moves meet the stone present (tool bodies or arm on the motion): "
                                "their links are planned again".format(i + 1, int(hb.sum())))
        # the moves before the first cut and after the last: checked like the link moves; those that lead to no
        # posted cut are left out (_dead_ends)
        cuts_ = [k for k, m in enumerate(kinds) if m in FEED_KINDS]
        if cuts_:
            f_, l_ = cuts_[0], cuts_[-1]
            endp = [(j - 1, j) for j in range(1, f_) if oks[j - 1] and oks[j]] + \
                   [(j - 1, j) for j in range(l_ + 1, len(kinds)) if oks[j - 1] and oks[j]]
            eb_ = _moves_bad(guard, backend, sg_, endp, qs, e_rad, poses, table_mode == "e1")
            for r in np.nonzero(eb_)[0]:
                oks[endp[int(r)][1]] = False
            lo_, hi_ = _dead_ends(kinds, oks, FEED_KINDS)
            if lo_ > 0 or hi_ < len(rmoves):
                nlead, ntail = lo_, len(rmoves) - hi_
                left_out_ += nlead + ntail
                trim_ += _trim_rows(rmoves, oks, lo_, hi_, FEED_KINDS)
                rmoves, qs, oks, poses = rmoves[lo_:hi_], list(qs[lo_:hi_]), list(oks[lo_:hi_]), poses[lo_:hi_]
                chosen = list(chosen[lo_:hi_]) if chosen is not None and len(chosen) else chosen
                if e1m is not None:
                    e1m = np.asarray(e1m, float)[lo_:hi_]
                e_rad = np.asarray(e_rad, float)[lo_:hi_]
                refuse = {k - lo_: v for k, v in refuse.items() if lo_ <= k < hi_}
                dwell_after = {k - lo_: v for k, v in dwell_after.items() if lo_ <= k < hi_}
                q = np.asarray(qs[-1], float)
                msgs.append("step {}: {} non-cutting moves before the first cut and {} after the last lead to no "
                            "posted cut (their passes' cuts are left out, or a move fails its check): left out; the "
                            "moves into and out of the step are planned from the moves kept".format(
                                i + 1, nlead, ntail))
        elif len(rmoves) and not all(oks):
            # no cut of the step is posted (every cut left out): its non-cutting moves lead nowhere and no link span
            # holds them, so the step posts nothing (run A Detail of 2026-11-25: 89,447 held samples otherwise)
            msgs.append("step {}: no cut of the step is posted (every cut is left out: see the reach, clearance and "
                        "stone messages); its {} non-cutting moves are left out and the step posts nothing".format(
                            i + 1, len(rmoves)))
            pl_ = _no_cut_plan(q_start, guard, left_out_ + len(rmoves))
            pl_.left_out_unknown = unknown_
            pl_.causes = causes_
            pl_.left_at = left_at_
            pl_.trimmed = trim_ + [{"where": "the step posts no cut", "samples": len(rmoves)}]
            return pl_
        links.backend = guard
    else:
        refuse = None
        if stock_wrapped:
            links.backend = backend          # the links keep the stone present checked too
        if statue_e1 and len(qs) == len(rmoves) and len(rmoves) and backend is not None and \
                getattr(backend, "checks_collision", False):
            # a statue step without a cutter guard (a roughing setup): the joint motion into its non-cutting samples
            # is checked here, before the links are planned (until 2026-11-28 the expansion found a contact on it
            # only afterwards and posted the sample as not ok). Inside a link the link is planned again; an exit
            # from a cut in contact leaves its run of cuts out, with the cause "link" in the ledger
            from . import statue_ops as _so2
            kinds = [m[0] for m in rmoves]
            nmark, exits = _so2.check_plain_moves(backend, kinds, qs, oks, e_rad, FEED_KINDS)
            n_exits, n_short = len(exits), 0
            if exits and chosen is not None and len(chosen) == len(rmoves):
                # the first rung for an exit that is not valid: the retract along the tool axis again, shorter
                # (statue_ops.shorten_exits); the link planner plans the way on from the new retract. The other
                # rungs (the other IK branch, a table nudge) are not built: an exit that is still not valid leaves
                # its run of cuts out, as before
                e_deg_ = np.degrees(np.asarray(e_rad, float))
                qs, chosen, rmoves = list(qs), list(chosen), list(rmoves)
                before_ = list(rmoves)
                exits = _so2.shorten_exits(robot, backend, work, F, yaw, rmoves, qs, oks, chosen, e_deg_, exits,
                                           math.radians(10.0), FEED_KINDS)
                n_short = n_exits - len(exits)
                if n_short:
                    Fr_, wk_ = _so2._frames(work, F, yaw)
                    poses = list(poses)
                    e_rad = np.asarray(e_rad, float).copy()
                    e1m = None if e1m is None else np.asarray(e1m, float).copy()
                    for k_ in range(len(rmoves)):
                        if rmoves[k_] is not before_[k_]:          # a retract made again: its pose as solved
                            poses[k_] = _so2._pose_of(rmoves[k_], e_deg_[k_], yaw, Fr_, wk_, chosen[k_])
                            e_rad[k_] = math.radians(float(e_deg_[k_]))
                            if e1m is not None:
                                e1m[k_] = float(e_deg_[k_])
            if exits:
                was_ok = list(oks)
                keep, ndrop = _so2.drop_exit_runs(kinds, oks, exits, FEED_KINDS)
                left_at_ += [[round(float(v), 6) for v in np.asarray(rmoves[k][1], float)] + ["link"]
                             for k in np.nonzero(~keep)[0] if was_ok[k]]
                idx_ = np.nonzero(keep)[0]
                new_of = {int(k): j for j, k in enumerate(idx_)}
                rmoves = [rmoves[k] for k in idx_]
                qs, oks, poses = [qs[k] for k in idx_], [oks[k] for k in idx_], [poses[k] for k in idx_]
                if chosen is not None and len(chosen) == len(keep):
                    chosen = [chosen[k] for k in idx_]
                if e1m is not None:
                    e1m = np.asarray(e1m, float)[idx_]
                e_rad = np.asarray(e_rad, float)[idx_]
                dwell_after = {new_of[k]: v for k, v in dwell_after.items() if k in new_of}
                left_out_ += ndrop
                from . import causes as _causes
                causes_ = _causes.add(causes_, {"total": ndrop, "causes": {"link": ndrop} if ndrop else {}})
            if nmark or n_exits:
                msgs.append("step {}: joint motion into non-cutting samples checked before planning: {} inside links "
                            "in contact (their links are planned again), {} exits from a cut not valid (in contact or "
                            "not reached): {} made again as a shorter retract along the tool axis, {} still not valid "
                            "(their runs of cuts are left out)".format(i + 1, nmark, n_exits, n_short, len(exits)))
        if statue_e1 and len(qs) == len(rmoves) and len(rmoves) and not all(oks):
            # a statue step without a cutter guard (a roughing setup): its non-cutting moves before the first posted
            # cut and after the last that are not reached lead to no posted cut, and no link span holds them (the
            # passes around them are left out, e.g. outside the wrist turn limit). They are left out and counted,
            # as in a guarded step (_dead_ends); the moves into and out of the step are planned from the moves kept
            kinds = [m[0] for m in rmoves]
            if not any(k_ in FEED_KINDS for k_ in kinds):
                msgs.append("step {}: no cut of the step is posted (every cut is left out: see the reach and cable "
                            "messages); its {} non-cutting moves are left out and the step posts nothing".format(
                                i + 1, len(rmoves)))
                pl_ = _no_cut_plan(q_start, None, left_out_ + len(rmoves))
                pl_.left_out_unknown = unknown_
                pl_.causes = causes_
                pl_.left_at = left_at_
                pl_.trimmed = trim_ + [{"where": "the step posts no cut", "samples": len(rmoves)}]
                return pl_
            lo_, hi_ = _dead_ends(kinds, oks, FEED_KINDS)
            if lo_ > 0 or hi_ < len(rmoves):
                nlead, ntail = lo_, len(rmoves) - hi_
                left_out_ += nlead + ntail
                trim_ += _trim_rows(rmoves, oks, lo_, hi_, FEED_KINDS)
                rmoves, qs, oks, poses = rmoves[lo_:hi_], list(qs[lo_:hi_]), list(oks[lo_:hi_]), poses[lo_:hi_]
                if e1m is not None:
                    e1m = np.asarray(e1m, float)[lo_:hi_]
                e_rad = np.asarray(e_rad, float)[lo_:hi_]
                dwell_after = {k - lo_: v for k, v in dwell_after.items() if lo_ <= k < hi_}
                q = np.asarray(qs[-1], float)
                msgs.append("step {}: {} non-cutting moves before the first cut and {} after the last lead to no "
                            "posted cut (their passes' cuts are left out): left out; the moves into and out of the "
                            "step are planned from the moves kept".format(i + 1, nlead, ntail))
    links.refused_spans = []
    try:
        spans = links.spans("step {}: {}".format(i + 1, label), [m[0] for m in rmoves], qs, oks, e_rad,
                            cut=FEED_KINDS, linear=True, refuse=refuse) if len(qs) == len(rmoves) else []
    finally:
        links.backend = inner_backend
    cidx = None if corners is None else {k for k, m in enumerate(rmoves) if id(m) in corners}
    return ClPlan(q, False, rmoves, dwell_after, cidx, qs, oks, poses, e1m, spans, issues=list(found), left_out=left_out_,
                  left_out_unknown=unknown_, causes=causes_, left_at=left_at_, bad_spans=list(links.refused_spans),
                  trimmed=trim_, guarded=guard is not None)


def _arr_json(a) -> dict:
    a = np.ascontiguousarray(a)
    return {"h": a.tobytes().hex(), "s": list(a.shape), "t": a.dtype.str}


def _arr_back(d) -> np.ndarray:
    return np.frombuffer(bytes.fromhex(d["h"]), dtype=np.dtype(d["t"])).reshape(d["s"]).copy()


def _anchor_json(spec: dict) -> dict:
    """The anchor of a speculative plan (_plan_cl spec) as JSON, exact (arrays as their bytes)."""
    link = spec.get("link") or None
    out = {"tcp": _arr_json(spec["tcp"]), "first": _arr_json(spec["first"]),
           "start": [_arr_json(spec["start"][0]), bool(spec["start"][1])], "link": None}
    if link:
        q, f, j = link["first"]
        out["link"] = {"Q0": _arr_json(link["Q0"]), "ok0": _arr_json(link["ok0"]), "T0": _arr_json(link["T0"]),
                       "fallback": bool(link.get("fallback")), "first": [_arr_json(q), bool(f), j]}
    return out


def _anchor_back(d: dict) -> dict:
    """_anchor_json back to arrays."""
    out = {"tcp": _arr_back(d["tcp"]), "first": _arr_back(d["first"]),
           "start": (_arr_back(d["start"][0]), bool(d["start"][1])), "link": None}
    lk = d.get("link")
    if lk:
        out["link"] = {"Q0": _arr_back(lk["Q0"]), "ok0": _arr_back(lk["ok0"]), "T0": _arr_back(lk["T0"]),
                       "fallback": bool(lk["fallback"]),
                       "first": (_arr_back(lk["first"][0]), bool(lk["first"][1]), lk["first"][2])}
    return out


def _spec_anchor_ok(robot: Robot, q, anchor: dict) -> bool:
    """Whether _plan_cl from the joints q gives, bit for bit, the plan a worker made from its guess (SP3b), given
    equal fixed inputs (checked by the caller). The plan reads q in two places only (DESIGN.md of speed3b): the
    link chain's pose 0 (AnalyticIK.chain_first on the worker's batch row) and solve_start; both are computed here
    from q and compared with the worker's values by their bytes."""
    q = np.asarray(q, dtype=float)
    link = anchor.get("link") or None
    if link:
        if link.get("fallback"):
            return False
        from .analytic_ik import for_robot
        ik = for_robot(robot) if robot.dof == 6 else None
        if ik is None:
            return False
        qa, fa, ja = ik.chain_first(link, q)
        qw, fw, jw = link["first"]
        if qa.tobytes() != np.asarray(qw, dtype=float).tobytes() or fa != bool(fw) or ja != jw:
            return False
    qs, oks = solve_start(robot, np.asarray(anchor["first"], dtype=float), q)
    qw, okw = anchor["start"]
    return bool(oks) == bool(okw) and np.asarray(qs, dtype=float).tobytes() == np.asarray(qw, dtype=float).tobytes()


class Cancelled(Exception):
    """Generate was cancelled (expand(cancel=...)): nothing is returned, nothing is posted."""


def expand(station: Station, robot: Robot, program: Program, tools: Dict[str, object], part=None,
           q0: Optional[Sequence[float]] = None, max_feed_points: int = 4000, progress=None,
           backend=None, leftover=None, cancel=None) -> Expansion:
    """Expand a program. `part` = (tris, trimesh) in mm, needed by machining steps. `tools` maps id -> Tool.
    `backend`: a planner backend (studio.planner) for IK branches and collision checks; None = numpy IK only.
    `leftover`: the stock after the earlier operations, used by rest machining when no previous tool radius is
    given: an SdfStock or an (xs, ys, Z) height field in mm (work frame) for the stock at the end, or a callable
    f(step index) -> SdfStock or height field or None for the stock just before that step (livestock.LiveStock,
    from the studio's stock run). Without one rest cuts a Z-map of the earlier milling steps (step parameter
    leftover_cell), and when none can be built it uses the tool of the previous milling step.
    `cancel`: an object with is_set() (threading.Event): checked at every step and while waiting on a worker;
    raises Cancelled. `backend` may be a planner.DeferredBackend (planner.deferred_backend): with workers its cell is
    built after the CAM jobs went out, so they overlap.

    Worker processes (SP3, studio.parallel, lithocam.worker): with LITHOCAM_WORKERS unset or > 1 the CAM
    generators of the independent steps, the bands that start at a movej with explicit joints, and the collision
    batches run in worker processes; the parent takes their results in program order where its state matches bit for
    bit, so the expansion is the same as the serial one. LITHOCAM_WORKERS=1 is the serial path."""
    from . import parallel
    from .planner import resolve_backend
    # a planner.DeferredBackend is built inside parallel.start after the CAM jobs are submitted (SP3c), else here
    par = parallel.start(station, robot, program, tools, part, backend, leftover, q0, max_feed_points, cancel)
    if par is not None:                                    # PROGRESS: stage reports of worker jobs (no result reads them)
        par.report = _progress_events.stage_of(progress)   # PROGRESS
    done = False
    try:
        ex = _expand(station, robot, program, tools, part, q0, max_feed_points, progress,
                     par.backend if par is not None else resolve_backend(backend), leftover, par, cancel)
        if par is not None:
            ex.parallel_info = par.info()
        done = True
        return ex
    finally:
        if par is not None:
            par.close(abort=not done)        # cancelled or failed: the run's jobs still running are killed


def _check_cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled("Generate cancelled")


def _expand(station: Station, robot: Robot, program: Program, tools: Dict[str, object], part, q0,
            max_feed_points: int, progress, backend, leftover, par, cancel) -> Expansion:
    """expand() without the worker set-up; `par` (studio.parallel.Run or None) supplies results of workers."""
    from . import cam
    from .planner import collides

    work = station.work_frame()
    q = np.asarray(q0 if q0 is not None else HOME.get(station.robot, [0.0] * robot.dof), dtype=float)
    segs: List[Segment] = []
    recs: List[post.Rec] = [post.Rec("start", {"name": "".join(c if c.isalnum() else "_" for c in program.name)})]
    msgs: List[str] = []
    errors: List[str] = []
    issues: List[Issue] = []        # typed issues (Expansion.typed_issues); every error also goes to `errors`

    def fail(i, code, text, value=None, limit=None):
        """A step that failed or could not run: an error on that step, so posting is refused."""
        errors.append(text)
        issues.append(Issue(code, "error", i, text, value, limit))

    tool = None
    last_mill = [None]              # the tool of the previous milling step (what a rest step compares with)
    mill_log = []                   # (step index, tool, moves) of earlier vertical-axis milling steps (rest Z-map)
    ops_log: List[dict] = []        # per cutting step: feed, rpm, time (Expansion.ops)
    offcut_state: Dict[str, object] = {"pieces": []}   # the stock model of the wire steps and the pieces they free
    # who turns the table: "" (no table), "operator", "e1" (coordinated external axis) or "io" (PLC through I/O)
    table_mode, terr, twarn = check_table(station)
    errors.extend(terr)
    msgs.extend(twarn)
    if table_mode == "e1" and backend is not None and getattr(backend, "checks_collision", False) and \
            not getattr(backend, "table_axis", False):
        msgs.append("WARNING: the collision backend has no table joint; the part is checked at each setup's angle "
                    "only (build the backend from the station with the table driven 'e1')")
    proc = ProcessState(station, recs, msgs, errors)   # spindle, water and tool-change records via the cell I/O
    collision = ""
    if backend is not None and getattr(backend, "checks_collision", False):
        cp = getattr(backend, "collision_path", None)
        collision = cp() if cp is not None else str(getattr(backend, "name", "collision checks"))
        recs.append(post.Rec("comment", {"text": "collision check: " + collision}))
        msgs.append("collision check: " + collision)
    # cell data the user sets (studio.cell_limits): the cable allowance and the body clearances in use, and their
    # warnings (a red warning in the interface, the messages, the result file and the posted program's header)
    cab = _cell_limits.cable_settings(getattr(station, "cable_allowance", None), has_table=bool(station.turntable))
    ctab, cunset = _cell_limits.clearance_settings(getattr(station, "body_clearance", None))
    cell_warn = _cell_limits.cable_warnings(cab)
    if cunset:
        cell_warn.append(_cell_limits.warning_text("no_body_clearance", classes=", ".join(cunset)))
    msgs.append(_cell_limits.cable_text(cab))
    msgs.append(_cell_limits.clearance_text(ctab, cunset))
    for w in cell_warn:
        msgs.append("WARNING: " + w)
        recs.append(post.Rec("comment", {"text": "WARNING: " + w}))
    if backend is not None and getattr(backend, "checks_collision", False):
        from . import stock_guard as _sg0
        _sg0.apply_clearance(backend, station, 0.0)
    cutter_noted = set()            # tools whose missing cutter bodies were reported

    sp = station.spindle_model()
    if backend is not None and getattr(backend, "checks_collision", False):
        # the station's fixed obstacles (table, floor, fixtures) and the one-time static check of the robot base
        # against them (lithocam.cellscene); a backend built anywhere else gets them from the same call
        from .. import cellscene
        serr, swarn = cellscene.prepare(backend, station)
        errors.extend(serr)
        msgs.extend(swarn)
        if not spindles.has_body(sp):
            msgs.append("WARNING: spindle {}: no body sizes, the spindle body is not collision geometry (not checked "
                        "against the table, the turntable or the robot)".format(sp.id))
    tool_masses = cog.tool_mass_columns(station.tool_library)   # optional cutter and holder masses (tool library CSV)
    yaw = [0.0]                     # turntable angle, radians (a list so the helpers can update it)
    tilt = [0.0]                    # 3+2 tool tilt about the table x axis, radians
    framed = {}                     # tilt -> (tris, trimesh, stock) of the part seen from that setup

    def in_setup_frame(F):
        """The part and its stock box expressed in the setup frame F (rotation only)."""
        key = round(float(tilt[0]), 9)
        if key not in framed:
            framed[key] = _part_in_frame(part, station.stock, F)
        return framed[key]

    def mount(i, tid, force=False):
        """Put the cutter in the spindle: TCP, tool record (with the spindle mass), collet check. `force`: change
        even to the same tool id (a fresh pad per grit)."""
        t = tools[tid]
        if is_wire_tool(t):
            # a diamond wire runs on the cell's bow saw (in the URDF), not in the spindle: its TCP is tool0, as the
            # wire step plans it, and its load is the bow saw's (not modelled: unknown). Before the push gate this
            # mounted the spindle TCP, so wire programs posted tool0 targets under a 440 mm tool (G7)
            robot.tcp_offset = np.eye(4)
            proc.tool_change(tid, force)
            recs.append(post.Rec("tool", {"id": tid, "tcp": np.eye(4).tolist(), "mass": None}))
            return t
        robot.tcp_offset = station.tool_tcp(t)
        proc.tool_change(tid, force)                   # drives off, then the change (only when the tool changes)
        # the spindle's mass carries the payload; 0 in a preset means not stated: None (unknown, ruling D10)
        # load data (studio.cog, H2): mass, centre of gravity and its case, inertia when per-body masses allow it
        extra = tool_masses.get(tid, {})
        pl = cog.tool_payload(sp, t, spindles.stickout(t), float((station.tool_extensions or {}).get(tid, 0.0) or 0.0),
                              tcp=robot.tcp_offset, cutter_mass=extra.get("mass_kg"),
                              holder_mass=extra.get("holder_mass_kg"))
        recs.append(post.Rec("tool", dict({"id": tid, "tcp": robot.tcp_offset.tolist()}, **pl)))
        shank = float(getattr(t, "shank_diameter", 0.0) or 0.0) or float(getattr(t, "diameter", 0.0) or 0.0)
        if sp.max_collet_mm and shank > sp.max_collet_mm + 1e-9 and t.kind not in (
                lc_kinds_without_shank()):
            msgs.append("step {}: {} shank {:g} mm exceeds the {} collet ({:g} mm max)".format(
                i + 1, tid, shank, sp.collet, sp.max_collet_mm))
        if backend is not None and hasattr(backend, "set_cutter"):
            # the cutter's collision bodies: shank above the flutes, holder, extension (docs/COLLISION.md)
            ext_mm = float((station.tool_extensions or {}).get(str(tid), 0.0) or 0.0)
            try:
                from ..statue import parse_extension
                segs_ext = parse_extension(p.get("extension", "")) if isinstance(p, dict) else []
            except ValueError as e:
                segs_ext = []
                msgs.append("WARNING: step {}: extension holder not collision geometry: {}".format(i + 1, e))
            for n in backend.set_cutter(t, ext_mm, segs_ext, float(station.tool_length or 0.0) > 0):
                if (tid, n) not in cutter_noted:
                    cutter_noted.add((tid, n))
                    msgs.append("WARNING: step {}: {}".format(i + 1, n))
        return t

    def table_now() -> float:
        """Table angle at the end of the last segment (the start angle before any)."""
        last = next((s for s in reversed(segs) if len(s.q)), None)
        if last is None:
            return 0.0
        return float(last.e1[-1]) if last.e1 is not None and len(last.e1) else float(last.yaw)

    def hit(x, e):
        """Collision at joints x and table angle e (the angle counts only with the table driven as E1)."""
        return collides(backend, x, e if table_mode == "e1" else None)

    # the CutterGuard of the statue step planned last (statue_ops), while its cutter is mounted and the setup holds:
    # the samples the expansion adds (add), the transitions between segments and the joint and linear move steps
    # after it are checked with it too, so the cutting part is checked on every non-cutting motion (2026-11-17)
    cut_guard = [None]
    stock_g = [None]                # the step's studio.stock_guard.StockGuard (the stone present), with cut_guard
    left_out_steps = [0]            # cut points and moves the planner left out, over the program (the roughing record)
    left_out_unknown = [False]      # a step whose split report was missing
    ledger_steps = [None]           # the cause ledger of the left-out cut samples, over the program (studio.causes)
    rough_plans: Dict[int, tuple] = {}   # step index -> (setup index, plan) of the roughing steps (the roughing record)
    bad_trans: List[tuple] = []     # (step before, step) of the moves between two segments that are not posted clean
    trimmed_steps: List[dict] = []  # the non-cutting moves trimmed at the steps' ends (ClPlan.trimmed), with their step

    def guard_moves(Q, E) -> np.ndarray:
        """bool per sample of Q (n, dof) at table angles E (rad): the joint motion into it from the sample before
        puts the mounted statue cutter in the part (False for the first, and without a guard)."""
        g_ = cut_guard[0]
        Q = np.asarray(Q, dtype=float).reshape(-1, robot.dof)
        out = np.zeros(len(Q), bool)
        if g_ is None or len(Q) < 2:
            return out
        E = np.asarray(E, dtype=float).reshape(len(Q))
        out[1:] = g_.joint_moves_hit(Q[:-1], Q[1:], E[:-1], E[1:])
        sg_ = stock_g[0]
        if sg_ is not None:                    # the stone present: tool bodies and the robot's links
            out[1:] |= sg_.joint_moves_hit(Q[:-1], Q[1:], E[:-1], E[1:])
            for j in np.nonzero(~out[1:])[0]:
                out[j + 1] = sg_._arm_swept(Q[j], Q[j + 1], E[j], E[j + 1])
        return out

    def guarded_link(what, qa, qb, ea, eb):
        """links.link with the mounted statue cutter checked too (the guard as the link planner's backend). With no
        statue cutter guard (a roughing setup, any other step) the link is planned inside the cell's wrist turn
        limit (the station's link_planning value and its cable allowance; studio.posture.wrist_scope): until
        2026-11-28 the move into a step was planned with the robot's own limits (setup 3 of the statue roughing:
        86 samples of the move into the step beyond the cable rule, refused at the cable check)."""
        inner = links.backend
        if cut_guard[0] is not None:
            links.backend = cut_guard[0]
            try:
                return links.link(what, qa, qb, ea, eb)
            finally:
                links.backend = inner
        from . import posture as _posture
        wc = _posture.wrist_settings(links.cfg.get("wrist_turn_limit", WRIST_TURN_LIMITS.get(
            str(getattr(station, "robot", "")))))
        if robot.dof == 6:
            wc = _posture.wrist_settings(_cell_limits.wrist_limit_from_cables(cab, wc))
        with _posture.wrist_scope(robot, links.backend, wc, links):
            return links.link(what, qa, qb, ea, eb)

    links = _Links(station, robot, backend, part, msgs, errors, recs, table_mode)
    links.report = stage = _progress_events.stage_of(progress)   # PROGRESS: stages inside a step (progress panel)
    pending = [None]          # a fixed-table index not posted yet: (table record, angle from, angle to), radians

    def defer_index(i, rec, ea, eb):
        """A table record of an operator or PLC turn: posted with the next motion, after the arm reached a pose
        where it can wait while the table turns (links.index). Without an earlier motion it is posted at once."""
        flush_index(i)
        if not any(len(s.q) for s in segs) or abs(eb - ea) < 1e-12:
            recs.append(rec)
            return
        pending[0] = (rec, float(ea), float(eb))

    def flush_index(i):
        """A pending index with no motion after it: the arm waits where it is (checked), then the record."""
        if pending[0] is None:
            return
        rec, ea, eb = pending[0]
        pending[0] = None
        last = next((s for s in reversed(segs) if len(s.q)), None)
        bad = links.hold_hits(last.q[-1], ea, eb) if last is not None else None
        if bad:
            errors.append("step {}: the arm waits at its last position while the table turns from {:.1f} to {:.1f} "
                          "deg and touches the part at {:.1f} deg: add a move to a waiting pose clear of the part"
                          .format(i + 1, math.degrees(ea), math.degrees(eb), bad))
        recs.append(rec)

    def add(i, label, qs, feed, ok, e1=None):
        """A segment; `e1`: table angle per sample (radians), None = the present table angle throughout."""
        qs = np.asarray(qs, dtype=float).reshape(-1, robot.dof)
        feed, ok = list(np.asarray(feed, bool)), list(np.asarray(ok, bool))
        es = np.full(len(qs), yaw[0]) if e1 is None else np.asarray(e1, dtype=float).reshape(len(qs))
        if len(qs) > 1:
            # joint moves inside a segment (rapids, moves into and out of a cut) are sampled at <= 2 deg like the
            # transitions between segments, so the simulation shows and checks the motion the controller makes
            Q, Fd, Ok, Es = [qs[0]], [feed[0]], [ok[0]], [es[0]]
            for k in range(1, len(qs)):
                jump = float(np.max(np.abs(qs[k] - qs[k - 1])))
                if not feed[k] and max(jump, abs(es[k] - es[k - 1])) > math.radians(2) + 1e-9:
                    n = int(math.ceil(max(jump, abs(es[k] - es[k - 1])) / math.radians(2)))
                    for t in np.linspace(0, 1, n + 1)[1:-1]:
                        x = qs[k - 1] + (qs[k] - qs[k - 1]) * t
                        e = es[k - 1] + (es[k] - es[k - 1]) * t
                        good = True
                        if backend is not None and getattr(backend, "checks_collision", False):
                            good = not hit(x, e)
                        Q.append(x)
                        Fd.append(False)
                        Ok.append(good)
                        Es.append(e)
                elif feed[k] and jump > math.radians(10):
                    ok[k] = False                         # a jump inside a cut: the tool would leave the path
                Q.append(qs[k])
                Fd.append(feed[k])
                Ok.append(ok[k])
                Es.append(es[k])
            qs, feed, ok, es = np.asarray(Q), Fd, Ok, np.asarray(Es, dtype=float)
            if cut_guard[0] is not None:
                # every non-cutting motion of the segment with the mounted statue cutter (the planning checked the
                # same moves; a contact found here is marked, never passed)
                nf = np.nonzero(~np.asarray(feed, bool)[1:])[0] + 1
                if len(nf):
                    hb = cut_guard[0].joint_moves_hit(qs[nf - 1], qs[nf], es[nf - 1], es[nf])
                    if stock_g[0] is not None:        # the stone present (studio.stock_guard)
                        hb = hb | stock_g[0].joint_moves_hit(qs[nf - 1], qs[nf], es[nf - 1], es[nf])
                        hb = hb | np.array([stock_g[0]._arm_swept(qs[j - 1], qs[j], es[j - 1], es[j]) for j in nf],
                                           bool)
                    for j in nf[hb]:
                        ok[int(j)] = False
                    if hb.any():
                        msgs.append("step {}: {} non-cutting moves of '{}' put the cutter in the part (cutter guard, "
                                    "after planning): marked colliding".format(i + 1, int(hb.sum()), label))
        last = next((s for s in reversed(segs) if len(s.q)), None)
        prev = last.q[-1] if last is not None else None
        g = None if links.guard is None else np.asarray(links.guard, dtype=float)
        if prev is not None and len(qs):
            # the controller moves in joint space between the end of one segment and the start of the next:
            # simulate that motion at <= 2 deg per sample and check it like any other motion. With the table as
            # E1 the table turns in the same move (coordinated), so its angle is interpolated too.
            pe = float(last.e1[-1]) if last.e1 is not None and len(last.e1) else last.yaw
            if table_mode != "e1":
                pe = float(es[0])
            jump = max(float(np.max(np.abs(qs[0] - prev))), abs(float(es[0]) - pe))
            tq, te, tok, hits = [], [], [], []
            if jump > math.radians(2) + 1e-9:
                n = int(math.ceil(jump / math.radians(2))) + 1
                ts_ = np.linspace(0, 1, n)[1:-1]
                tq = [prev + (qs[0] - prev) * t for t in ts_]
                te = [pe + (float(es[0]) - pe) * t for t in ts_]
                tok = [True] * len(tq)
                if tq and backend is not None and getattr(backend, "checks_collision", False):
                    hits = [hit(x, e) for x, e in zip(tq, te)]
                    tok = [not h for h in hits]
            # the mounted statue cutter on the transition's joint motion (prev, its samples, the segment's start)
            gmv = guard_moves([prev] + list(tq) + [qs[0]], [pe] + list(te) + [float(es[0])])[1:]
            for p_, h_ in enumerate(gmv[:-1]):
                if h_:
                    tok[p_] = False
            what = "step {}: into '{}'".format(i + 1, label)
            planned = None
            if pending[0] is not None:            # a fixed table turns first: the arm waits where it can
                rec, ea, eb = pending[0]
                pending[0] = None
                planned = links.index(what, rec, prev, qs[0], ea, eb)
            elif (tq or gmv.any()) and links.on and (not all(tok) or gmv.any() or links.under_floor(tq).any() or
                                                    str(links.cfg.get("replan")) == "all"):
                r = guarded_link(what, prev, qs[0], pe, float(es[0]))
                if r is not None:
                    planned = (r.samples[1:-1], r.samples_e[1:-1])
            if planned is not None:
                tq, te = list(planned[0]), list(planned[1])
                tok = [True] * len(tq)
            else:
                if not all(tok) or gmv.any():     # in contact, and no link planned for it (refused, or planning off)
                    bad_trans.append((int(last.step), int(i)))
                if any(hits):
                    msgs.append("step {}: the joint move into '{}' collides at {} of {} samples".format(
                        i + 1, label, sum(hits), len(tq)))
                if gmv.any() and not links.on:      # with link planning on, the refused link is the error
                    errors.append("step {}: the joint move into '{}' puts the cutter in the part (cutter guard) and "
                                  "link planning is off: not posted".format(i + 1, label))
            if tq:
                ttcp = robot.tcp_many(tq)[:, :3, 3]
                segs.append(Segment(i, "transition to " + label, np.asarray(tq), np.zeros(len(tq), bool),
                                    np.asarray(tok, bool), ttcp, robot.tcp_offset.copy(),
                                    getattr(tool, "id", "") if tool is not None else "",
                                    te[0] if table_mode == "e1" else yaw[0], np.asarray(te, dtype=float), g))
        tcp = robot.tcp_many(qs)[:, :3, 3] if len(qs) else np.zeros((0, 3))
        segs.append(Segment(i, label, qs, np.asarray(feed, bool), np.asarray(ok, bool), tcp,
                            robot.tcp_offset.copy(), getattr(tool, "id", "") if tool is not None else "",
                            float(es[0]) if len(es) and table_mode == "e1" else yaw[0], es, g))

    def wk_turn(F):
        """The work frame turned with the table, then tilted by the setup."""
        return _wk_turn(work, yaw[0], F)

    def run_cl(i, st, p, spec, tid, tool, moves, F, wk, q, rpm_in=0.0, feed_in=0.0, what=""):
        """Joint solutions, simulation samples and post records of a cutter-location path (moves: kind, tip point
        mm[, tool axis[, data]], see cam.py and ops.py). Returns the joints at the end. Move kinds: rapid, plunge,
        feed (at the step feed, or the plunge feed), dwell (a timed stop, no motion), tap_in and tap_out (feed at
        their own feed with the spindle forward or in reverse)."""
        label = what or spec.label
        # the plan of a worker (a band whose entry joints are known, studio.parallel) when its entry state equals
        # this one bit for bit; else planned here
        pl = par.plan(i, moves, q, robot.tcp_offset, yaw[0], tilt[0], what, robot=robot, links=links) \
            if par is not None else None
        if pl is not None:
            msgs.extend(pl.msgs)
            errors.extend(pl.errors)
            links.refused += pl.refused
            links.t3.extend(getattr(pl, "t3", None) or [])
            if not pl.done:
                _cl_backend_state(backend, work, yaw[0])
        else:
            from . import stock_guard as _sg
            ref = _sg.step_ref(station, program, i, st.kind)
            pl = _plan_cl(i, p if ref is None else dict(p, **{_sg.REF_KEY: ref}), label, moves, F, wk, q, robot,
                          backend, links, work, yaw[0], table_mode, max_feed_points, msgs, tool=tool)
        left_out_steps[0] += int(getattr(pl, "left_out", 0) or 0)
        if getattr(pl, "left_out_unknown", False):
            left_out_unknown[0] = True
        if getattr(pl, "causes", None) is not None:
            from . import causes as _causes
            ledger_steps[0] = _causes.add(ledger_steps[0], pl.causes)
            if pl.causes.get("total"):
                msgs.append("step {}: {}".format(i + 1, "; ".join(t.strip() for t in _causes.lines(pl.causes))))
        if st.kind == "statue_rough" and pl.done and not int(getattr(pl, "left_out", 0) or 0):
            left_out_steps[0] += 1               # a roughing step that posts no cut counts as left out
        if st.kind == "statue_rough":            # its posted cuts by position, read when the record is written
            rough_plans[i] = (int(p.get("index", 0) or 0), pl)
        for row_ in (getattr(pl, "trimmed", None) or []):
            trimmed_steps.append(dict(row_, step=i + 1, **({"setup": int(p.get("index", 0) or 0) + 1}
                                                          if st.kind == "statue_rough" else {})))
        for iss in pl.issues:                    # e.g. CHORD_GOUGE: a posted move into the part (statue steps)
            text = "step {}: {}: {}".format(i + 1, iss["code"], iss["message"])
            if iss.get("severity") == "error":
                fail(i, iss["code"], text, iss.get("value"), iss.get("limit"))
            else:
                msgs.append(text)
                issues.append(Issue(iss["code"], iss.get("severity", "warning"), i, text, iss.get("value"),
                                    iss.get("limit")))
        # the step's CutterGuard for the motion the expansion adds (add, transitions, the moves after the step)
        cut_guard[0] = None
        stock_g[0] = None
        if getattr(pl, "guarded", False):
            from . import statue_ops
            from . import stock_guard as _sg
            ref_ = _sg.step_ref(station, program, i, st.kind)
            sb, _, _, _ = _sg.wrap(backend, robot, work, F, yaw[0], {} if ref_ is None else {_sg.REF_KEY: ref_}, station,
                                part, tool)
            stock_g[0] = sb if isinstance(sb, _sg.StockGuard) else None
            cut_guard[0] = statue_ops.link_guard(sb, robot, work, F, yaw[0])
        if pl.done:
            return pl.q_end
        q = pl.q_end
        rmoves, dwell_after, qs, oks, poses, e1m, spans = (pl.rmoves, pl.dwell_after, pl.qs, pl.oks, pl.poses,
                                                            pl.e1m, pl.spans)
        corners = pl.corner_idx
        feeds = [m[0] in FEED_KINDS for m in rmoves]
        span_at = {}
        for s_, g_, res_ in spans:
            oks[g_] = True                       # the planned link reaches the approach verified
            span_at[s_] = (g_, res_)
        if spans:
            add(i, st.title() if not what else "{} ({})".format(st.title(), what),
                _splice(list(qs), spans, lambda r, t: np.asarray(r.samples[t])),
                _splice(list(feeds), spans, lambda r, t: False), _splice(list(oks), spans, lambda r, t: True),
                None if e1m is None else _splice(list(np.radians(np.asarray(e1m, float))), spans,
                                                 lambda r, t: float(r.samples_e[t])))
        else:
            add(i, st.title() if not what else "{} ({})".format(st.title(), what), qs, feeds, oks,
                None if e1m is None else np.radians(e1m))
        taps = [m for m in rmoves if m[0] in ("tap_in", "tap_out")]
        needs_feed = any(m[0] in ("feed", "plunge") for m in rmoves)
        rpm = float(rpm_in or p.get("rpm") or getattr(tool, "spindle_rpm", 0) or 0)
        feed = float(feed_in or p.get("feed") or getattr(tool, "feed", 0) or 0)
        if taps and not rpm:
            rpm = float(taps[0][4])
        drive = _step_drive(st.kind)          # "spindle"; "pen" or "chisel" (studio/draw_ops.py): no spindle, no water
        if drive == "spindle" and (not rpm or (not feed and needs_feed)) and (needs_feed or not rpm):
            # sourced starting values for the material (lithocam.cutting_data)
            from .. import cutting_data
            sg = cutting_data.suggest(tool, station.material, float(p.get("stepdown", 0) or 0),
                                      sp.max_rpm, station.robot_factor)
            rpm = rpm or sg.rpm
            feed = feed or sg.feed
            recs.append(post.Rec("comment", {"text": "cutting data ({}): {}; {}; sources: {}".format(
                station.material, sg.text(), "; ".join(sg.notes) or "-", ", ".join(sg.sources) or "none")}))
            msgs.append("step {}: cutting data for {} in {}: {} ({} source{})".format(
                i + 1, tid, station.material, sg.text(), len(sg.sources), "" if len(sg.sources) == 1 else "s"))
        if drive == "spindle":
            proc.drive_on("spindle", rpm, i)          # spindle and water before the first cut
        else:
            proc.all_off()
            recs.append(post.Rec("comment", {"text": "pen: no spindle, no water; pen down and up are the plunges "
                                             "and retracts" if drive == "pen" else
                                             "pneumatic chisel: air valve on now (no cell I/O output is defined for "
                                             "it: set it in the cell program); no water"}))
        if needs_feed and feed <= 0:
            errors.append("step {}: {} has no feed: the step, the tool {} and the cutting data for {} give none. "
                          "Set a feed on the step or the tool.".format(i + 1, label, tid or "(none)",
                                                                       station.material))
        elif feed > 0:
            recs.append(post.Rec("speed", {"linear": feed / 60.0}))
        recs.append(post.Rec("comment", {"text": "{} with {} ({} points)".format(label, tid or "tool", len(rmoves))}))
        if taps:
            recs.append(post.Rec("comment", {"text": "tapping: feed = pitch x rpm in the move, spindle reversed for "
                                                     "the way out"}))
        own_plunge = float(p.get("plunge_feed") or getattr(tool, "plunge_feed", 0) or 0)
        # a drill's plunge is the drilling move itself: the drill feed. Other plunges enter the stock at half feed.
        plunge = own_plunge or (feed if st.kind in ("drill", "core_drill") else feed / 2)
        if not own_plunge and st.kind not in ("drill", "core_drill") and any(m[0] == "plunge" for m in rmoves):
            recs.append(post.Rec("comment", {"text": "plunge at half the feed (no plunge feed on the step or "
                                                     "the tool)"}))
        last_attrs = None
        dwell_total = sum(dwell_after.values())
        if -1 in dwell_after:
            recs.append(post.Rec("dwell", {"seconds": dwell_after[-1]}))
        post_all = corners is None or not _post_corners_only()
        skip_to = -1
        for k, (m, qq, T) in enumerate(zip(rmoves, qs, poses)):
            kind = m[0]
            if k <= skip_to:
                continue                         # inside a replanned link: its records are posted
            if k in span_at:                     # a replanned link starts here: post this point, then the link
                g_, res_ = span_at[k]
                recs.append(post.Rec("movel", {"q": np.asarray(qq).tolist(), "pose": np.asarray(T).tolist(),
                                               "v": float(station.rapid_speed)}))
                if e1m is not None:
                    recs[-1].data["e1"] = float(e1m[k])
                recs.extend(links.records(res_))
                links.note(res_, "step {}: {}: link {} -> {}".format(i + 1, label, k, g_))
                skip_to = g_
                continue
            if not post_all and k > 0 and kind in ("rapid", "plunge") and k not in corners:
                continue                         # a link sample: checked and simulated, not posted
            if kind in ("tap_in", "tap_out"):
                proc.spindle_dir(kind == "tap_out", float(m[4]), i)
                recs.append(post.Rec("movel", {"q": np.asarray(qq).tolist(), "pose": np.asarray(T).tolist(),
                                               "cut": True, "v": float(m[3]) / 60.0, "plunge": True}))
            elif kind in ("feed", "plunge"):   # cutting: pose of the cutter tip in the robot base (URDF) frame
                if proc.reverse:
                    proc.spindle_dir(False, rpm, i)            # forward again after a tap
                if len(m) > 3 and isinstance(m[3], dict) and m[3] != last_attrs:
                    last_attrs = dict(m[3])
                    txt = _attrs_text(last_attrs)
                    if txt:
                        recs.append(post.Rec("comment", {"text": "pass: " + txt}))
                rc = {"q": np.asarray(qq).tolist(), "pose": np.asarray(T).tolist(), "cut": True,
                      "v": (feed if kind == "feed" else plunge) / 60.0}
                if kind == "plunge":
                    rc["plunge"] = True                  # an exact stop at its ends (post.approximate)
                recs.append(post.Rec("movel", rc))
            elif k == 0:                         # the approach from wherever the robot is: a joint move
                recs.append(post.Rec("movej", {"q": np.asarray(qq).tolist()}))
            else:                                # links and retracts: straight lines at the cell's rapid speed
                recs.append(post.Rec("movel", {"q": np.asarray(qq).tolist(), "pose": np.asarray(T).tolist(),
                                               "v": float(station.rapid_speed)}))
            if e1m is not None and recs[-1].kind in ("movej", "movel"):
                recs[-1].data["e1"] = float(e1m[k])
            if k in dwell_after:
                recs.append(post.Rec("dwell", {"seconds": dwell_after[k]}))
        bad = len(oks) - sum(oks)
        if bad:
            msgs.append("step {}: {} of {} points unreachable, at a singularity or colliding".format(
                i + 1, bad, len(oks)))
        feed_len, rapid_len = cam.path_length(moves)
        msgs.append("step {}: {}: {} CL points, feed {:.0f} mm, rapid {:.0f} mm{}".format(
            i + 1, label, len(moves), feed_len, rapid_len,
            ", {:g} s of dwell".format(dwell_total) if dwell_total else ""))
        # the estimate for the setup sheet: every move at its own feed, rapids at the cell's rapid speed, plus dwells
        secs = float(dwell_total)
        known = True
        for ma, mb in zip(rmoves, rmoves[1:]):
            L = float(np.linalg.norm(np.asarray(mb[1], float) - np.asarray(ma[1], float)))
            v = float(mb[3]) if mb[0] in ("tap_in", "tap_out") else \
                feed if mb[0] == "feed" else plunge if mb[0] == "plunge" else float(station.rapid_speed) * 60.0
            if v > 0:
                secs += L / v * 60.0
            elif L > 0:
                known = False
        ops_log.append({"step": i, "label": label, "tool": tid, "feed": feed, "plunge_feed": plunge, "rpm": rpm,
                        "feed_mm": feed_len, "rapid_mm": rapid_len, "dwell_s": float(dwell_total),
                        "seconds": secs if known else None, "points": len(moves)})
        return q

    def lc_has_cutter(t):
        from .core import lc
        return lc.has_cutter(t)

    for i, st in enumerate(program.steps):
        spec = catalog.BY_ID.get(st.kind)
        if spec is None:
            fail(i, "STEP_NOT_READY", "step {}: unknown kind {}".format(i + 1, st.kind))
            continue
        p = dict(catalog.default_params(spec), **st.params)
        _check_cancel(cancel)
        if progress:
            progress(i, len(program.steps), st.title())
        if st.kind in ("pause", "io", "gripper", "call"):
            flush_index(i)                     # a stop or a signal after a table index: the table turns first
        if st.kind.startswith(("print_", "cal_")) and backend is not None and hasattr(backend, "set_cutter"):
            backend.set_cutter(None)           # a nozzle or a probe on the flange: no cutter in the spindle
        if st.kind not in ("movej", "movel", "comment", "speed"):
            cut_guard[0] = None                # a tool change, a setup or another step: the statue cutter's check ends
            stock_g[0] = None
        lt = p.get("link_tiers")               # a step's own link tiers, e.g. [1, 2]: no sampled planner here
        links.tiers = lt if lt not in (None, "", []) else None
        links.clearance = None
        if st.kind in ("movej", "movel") and p.get("target"):
            tg = station.target(str(p["target"]))
            if tg is None:
                fail(i, "STEP_NOT_READY", "step {}: target '{}' does not exist".format(i + 1, p["target"]))
                continue
            p = dict(p, joints=tg["joints"], pose=tg["pose"])
        if st.kind in ("set_tool", "tool_change"):
            tid = str(p.get("tool", ""))
            if tid in tools:
                tool = mount(i, tid)
            else:
                fail(i, "STEP_NOT_READY", "step {}: tool '{}' is not in the library".format(i + 1, tid))
        elif st.kind == "movej":
            target = np.radians(np.asarray(p["joints"], dtype=float)) if p.get("joints") is not None else q
            pe = table_now() if table_mode == "e1" else yaw[0]
            n = max(2, int(max(np.max(np.abs(target - q)), abs(yaw[0] - pe)) / math.radians(2)) + 1)
            qs = [q + (target - q) * t for t in np.linspace(0, 1, n)]
            es_ = np.linspace(pe, yaw[0], n) if table_mode == "e1" else None
            oks_ = [True] * n
            if backend is not None and getattr(backend, "checks_collision", False) and n > 2 and links.on:
                oks_ = [not hit(x, e) for x, e in zip(qs, es_ if es_ is not None else [yaw[0]] * n)]
            if backend is not None and getattr(backend, "checks_collision", False):
                # after a statue step: the cutter on the joint motion (the cell lets the cutting part touch the part)
                gmv = guard_moves(qs, es_ if es_ is not None else [yaw[0]] * n)
                oks_ = [o and not h for o, h in zip(oks_, gmv)]
            done = False
            if any(len(s.q) for s in segs) and (pending[0] is not None or (links.on and (
                    not all(oks_) or links.under_floor(qs).any()))):
                # the joint move collides, goes under the stock or follows a table index: plan it as a link
                what = "step {}: {}".format(i + 1, st.title())
                if pending[0] is not None:
                    rec, ea, eb = pending[0]
                    pending[0] = None
                    pl = links.index(what, rec, q, target, ea, eb)
                else:
                    r = guarded_link(what, q, target, pe, yaw[0])
                    pl = None if r is None else (r.samples[1:-1], r.samples_e[1:-1])
                if pl is not None:
                    Qm = np.vstack([q[None], np.asarray(pl[0]).reshape(-1, robot.dof), target[None]])
                    Em = np.concatenate([[pe], np.asarray(pl[1], float), [yaw[0]]])
                    add(i, st.title(), Qm, [False] * len(Qm), [True] * len(Qm),
                        Em if table_mode == "e1" else None)
                    done = True
            if not done:
                add(i, st.title(), qs, [False] * n, oks_, es_)
                recs.append(post.Rec("movej", {"q": target.tolist(), "vj": float(p.get("speed") or 0) / 100 or None}))
            q = target
        elif st.kind == "movel":
            if p.get("pose") is None:
                fail(i, "STEP_NOT_READY", "step {}: linear move without a pose".format(i + 1))
                continue
            B = np.asarray(p["pose"], dtype=float)
            A = robot.tcp(q)
            n = max(2, int(np.linalg.norm(B[:3, 3] - A[:3, 3]) / 0.005) + 1)
            from .analytic_ik import solve_path
            qs, oks = solve_path(robot, [interp_pose(A, B, t) for t in np.linspace(0, 1, n)], q)
            q = qs[-1]
            add(i, st.title(), qs, [False] * n, oks,
                np.linspace(table_now(), yaw[0], n) if table_mode == "e1" else None)
            recs.append(post.Rec("movel", {"q": q.tolist(), "pose": B.tolist(), "v": float(p.get("speed") or 0) or None,
                                           "r": float(p.get("blend") or 0) / 1000}))
            if not all(oks):
                msgs.append("step {}: {} of {} linear samples did not converge".format(i + 1, n - sum(oks), n))
        elif st.kind == "speed":
            recs.append(post.Rec("speed", {"linear": p["linear"], "joint": p["joint"] / 100}))
        elif st.kind == "pause":
            recs.append(post.Rec("pause", {"seconds": p["seconds"]}))
        elif st.kind == "io":
            recs.append(post.Rec("io_set" if p["mode"] == "set" else "io_wait",
                                 {"port": p["port"], "value": p["value"]}))
        elif st.kind == "gripper":
            recs.append(post.Rec("gripper", {"width": p["width"], "force": p["force"]}))
        elif st.kind == "comment":
            recs.append(post.Rec("comment", {"text": p["text"]}))
        elif st.kind == "call":
            recs.append(post.Rec("call", {"name": p["name"]}))
        elif st.kind == "setup":
            if station.turntable is not None:
                if table_mode != "e1":
                    proc.all_off()                     # the operator or the PLC turns the table: drives off first
                old = yaw[0]
                yaw_deg = float(p.get("yaw", 0.0))
                if table_mode == "e1":
                    # never a table angle outside the table's stated range: the equal angle inside it (whole turns)
                    lo_, hi_ = table_settings(station.turntable)["e1_limits_deg"]
                    tw_ = _cell_limits.table_window_deg(cab)
                    if tw_ is not None:
                        lo_, hi_ = max(lo_, tw_[0]), min(hi_, tw_[1])
                    in_ = table_angle_in_range(yaw_deg, lo_, hi_)
                    if in_ is None:
                        errors.append("step {}: the setup's table angle {:g} deg has no equal angle inside the "
                                      "table's range {:g} to {:g} deg: not posted".format(i + 1, yaw_deg, lo_, hi_))
                    elif in_ != yaw_deg:
                        msgs.append("step {}: the setup's table angle {:g} deg is outside the table's range {:g} to "
                                    "{:g} deg: the equal angle {:g} deg is used".format(i + 1, yaw_deg, lo_, hi_, in_))
                        yaw_deg = in_
                yaw[0] = math.radians(yaw_deg)
                rec = table_record(station, table_mode, math.degrees(yaw[0]))
                if table_mode != "e1":
                    defer_index(i, rec, old, yaw[0])   # posted where the arm can wait while the table turns
                else:
                    recs.append(rec)
                if table_mode == "e1" and backend is not None and hasattr(backend, "place_part"):
                    backend.place_part(work, yaw[0])   # the next moves turn the table with the arm (coordinated)
            tilt[0] = math.radians(float(p.get("tilt", 0.0)))
            if tilt[0]:
                recs.append(post.Rec("comment", {"text": "3+2 setup: tool tilted {:.1f} deg about the table x axis"
                                                 .format(math.degrees(tilt[0]))}))
        elif st.kind.startswith("print_"):      # robot printing (studio/print_ops.py)
            from . import print_ops
            proc.all_off()
            q = print_ops.run(i, st, p, station, robot, backend, q, add, recs, msgs, errors, proc, part, ops_log)
        elif st.kind.startswith("cal_"):        # cell calibration and scan poses (studio/calib_ops.py)
            from . import calib_ops
            proc.all_off()
            # the collision scene as a machining step sets it (the tool mode of the tool in force, the part at the
            # table angle); the table angle goes to the step, which posts its points only with the table at 0 deg
            scene = calib_ops.collision_scene(tools, proc.tool, [program] + list(station.programs or []), backend,
                                              work, yaw[0])
            if scene:
                msgs.append("step {}: collision scene of the calibration: {}".format(i + 1, scene))
            q = calib_ops.run(i, st, p, station, robot, backend, q, add, recs, msgs, errors, part, issues=issues,
                              table_deg=math.degrees(yaw[0]) if station.turntable is not None else None)
        elif st.kind == "wire_ruled":
            try:
                links.guard = wire_guard_points(station.robot, robot)     # the guard checks the wire and the bow
            except (ValueError, OSError, AttributeError) as e:
                links.guard = None
                msgs.append("step {}: the below-stock guard checks the flange only: {}".format(i + 1, e))
            try:
                q = _wire_step(i, st, p, station, robot, tools, backend, q, add, recs, msgs, yaw, errors, proc,
                               table_mode, offcut_state, defer=lambda rec, a, b, _i=i: defer_index(_i, rec, a, b),
                               links=links)
            finally:
                links.guard = None
        elif st.kind in ("disc_cut", "disc_comb"):
            tid = str(p.get("tool") or "")
            if tid not in tools:
                fail(i, "STEP_NOT_READY", "step {}: disc saw needs a disc tool from the library".format(i + 1))
                continue
            tool = mount(i, tid)
            q = _disc_step(i, st, p, station, robot, tool, backend, q, add, recs, msgs, errors, yaw, sp, proc, links)
        elif st.kind == "disc_ruled":
            tid = str(p.get("tool") or "")
            if tid not in tools:
                fail(i, "STEP_NOT_READY", "step {}: disc saw needs a disc tool from the library".format(i + 1))
                continue
            tool = mount(i, tid)
            q = _disc_ruled_step(i, st, p, station, robot, tool, backend, q, add, recs, msgs, errors, yaw, sp, proc,
                                 links)
        elif st.kind in cam.GENERATORS or st.kind == "polish":
            tid = str(p.get("tool") or "")
            if tid:
                if tid not in tools:
                    fail(i, "STEP_NOT_READY", "step {}: tool '{}' is not in the library".format(i + 1, tid))
                    continue
                tool = tools[tid] if st.kind == "polish" else mount(i, tid)     # a pad is mounted per grit
            if tool is None or part is None or station.stock is None:
                fail(i, "STEP_NOT_READY", "step {}: {} needs a part, a stock and a tool".format(i + 1, spec.label))
                continue
            F = _setup_F(tilt[0])              # setup frame: tilted about table x
            if tilt[0]:
                tris, mesh, stock_f = in_setup_frame(F)
            else:
                (tris, mesh), stock_f = part, station.stock
            if st.kind == "polish":
                # one pad pass per grit, a pad change before each
                groups = _polish_groups(i, p, station, tool, tools, tris, mesh, stock_f, msgs, errors)
                for g in groups:
                    pad = g["tool"]
                    tid = str(pad.id)
                    tool = mount(i, tid, force=True)
                    recs.append(post.Rec("comment", {"text": "polish grit {}: pad {}, {:g} rev/min, {:g} mm/min, water "
                                                             "{}, pressure {:g} MPa, force {:.3g} N (simulation "
                                                             "attributes; no force command is sent)".format(
                                                                 g["grit"], tid, g["rpm"], g["feed_mm_min"],
                                                                 g["water"], g["pressure_mpa"], g["force_n"])}))
                    q = run_cl(i, st, p, spec, tid, tool, g["moves"], F, wk_turn(F), q,
                               rpm_in=g["rpm"], feed_in=g["feed_mm_min"], what="polish grit {}".format(g["grit"]))
                continue
            try:
                gp = _gen_params(st.kind, p)
                if st.kind == "rest":
                    _rest_source(i, p, gp, leftover, tilt[0], mill_log, last_mill[0], stock_f, msgs, lc_has_cutter)
                if st.kind.startswith("statue_"):
                    from . import statue_ops        # the planning may rebuild the step's model here (worker moves)
                    statue_ops.note_part(tris)
                # a worker's moves (studio.parallel) when it generated this step from the same inputs, else here
                stage("toolpath")                           # PROGRESS
                moves = par.moves(i, st.kind, gp, tool, tilt[0]) if par is not None else None
                if moves is None:
                    moves = cam.GENERATORS[st.kind](tris, mesh, tool, stock_f, **gp)
            except Exception as e:   # noqa: BLE001 - a generator that raises is an error on its step (GEN_FAILED);
                # this covers a worker process that crashed twice on the step (studio.parallel)
                fail(i, "GEN_FAILED", "step {}: {} failed: {}".format(i + 1, spec.label, e))
                continue
            if st.kind == "rest" and not moves:
                msgs.append("step {}: rest: the region is empty, {} leaves no more than {:g} mm that the previous "
                            "tool did not cut".format(i + 1, tool.id, float(p.get("threshold", 0.05))))
            if st.kind not in ("drill", "core_drill", "tap"):
                last_mill[0] = tool
                if moves and not tilt[0] and not any(_tilted(m) for m in moves) and lc_has_cutter(tool):
                    mill_log.append((i, tool, moves))
            q = run_cl(i, st, p, spec, tid, tool, moves, F, wk_turn(F), q)
        else:
            recs.append(post.Rec("comment", {"text": "{} ({}): no generator yet".format(spec.label, spec.status)}))
            msgs.append("step {}: {} is {}; posted as a comment".format(i + 1, spec.label, spec.status))
    flush_index(len(program.steps) - 1)
    stage("write")                                     # PROGRESS
    links.tiers = links.clearance = None
    proc.all_off()                                     # spindle, wire motor and water off before the program end
    recs.append(post.Rec("end"))
    if table_mode == "e1":
        # every motion carries the table angle: the one its step chose (wire), else the last table record's
        cur = 0.0
        for r in recs:
            if r.kind == "table":
                cur = float(r.data.get("deg", 0.0))
            elif r.kind in ("movej", "movel"):
                if r.data.get("e1") is None:
                    r.data["e1"] = cur
                else:
                    cur = float(r.data["e1"])
    # approximate positioning (blend radius, C_DIS, zone) from the station's path tolerance, then the joint-rate
    # check on the blended time law: slowed moves get a lower "v", reported
    recs[:] = post.approximate(recs, float(getattr(station, "path_tolerance_mm", 0.0) or 0.0))
    try:
        recs[:] = _rate_check(station, recs, msgs, robot)
    except (ValueError, OSError) as e:
        w = "WARNING: rate check skipped: {}".format(e)
        msgs.append(w)
        issues.append(Issue("RATE_SKIPPED", "warning", None, w))
    if links.planned or links.refused:
        msgs.append("link planning: {} links replanned, {} refused ({})".format(
            links.planned, links.refused, ", ".join("{} {}".format(k, links.cfg[k]) for k in
                                                     ("tiers", "engine", "budget_s", "seed"))))
    below = _links_below_stock(station, segs, robot)
    if below:
        errors.append(below)
    bow = _bow_below_stock(station, segs, robot)
    if bow:
        msgs.append(bow)
    # per posted sample: the least rigid-body gaps (stone present, finished part, table top); a posted sample under
    # the clearance in use from the stone is an error (studio.stock_guard)
    from . import stock_guard as _sg
    gaps = _sg.measure(station, robot, program, tools, part, backend, segs)
    if gaps is not None:
        for e in gaps.pop("errors"):
            errors.append(e)
            issues.append(Issue("BODY_CLEARANCE", "error", None, e))
        msgs.extend(gaps.pop("notes"))
        msgs.extend("WARNING: " + w for w in gaps.pop("warnings", []))
        if "stock" not in gaps:
            gaps = None
    # the roughing as planned, for the finishing steps that read it (studio.stock_guard.ROUGH_STATE)
    rough_cuts = None
    if rough_plans:
        # what each roughing setup posts of its cuts, by position: the stone model credits these and no others
        # (studio.stock_guard.swept_of). Two steps of one setup index add up.
        from . import statue_ops as _so_r
        rough_cuts = {}
        for i_, (idx_, pl_) in sorted(rough_plans.items()):
            rep_ = _so_r.rough_cut_report(pl_, entry_bad=any(b_ == i_ for _, b_ in bad_trans),
                                          exit_bad=any(a_ == i_ for a_, _ in bad_trans))
            have_ = rough_cuts.setdefault(str(idx_), {"posted": [], "left": [], "drop": []})
            for k_ in have_:
                have_[k_] += rep_[k_]
    rough_rec = _sg.record_rough(program, station, sum(int((~s.ok).sum()) for s in segs), len(errors),
                                 left_out_steps[0], left_out_unknown[0], cuts=rough_cuts, trimmed=trimmed_steps)
    # the cell data warnings of the steps (stone not modelled, arm not covered, roughing not checked): with the
    # station's own in cell_warnings, the result header and the posted header
    cell_warn += _cell_warnings_from(msgs, cell_warn)
    # the cable report: peak and range per axis, the named moves with their angles (studio.cell_limits)
    cable = None
    if robot.dof == 6:
        cable = _cell_limits.cable_report(segs, cab)
        # the cut samples the cable allowance left out (studio.posture: reachable inside the robot's limits, not
        # inside the allowance) and where they fall in axis 5
        try:
            from . import statue_ops as _so
            reps_ = [v for v in _so.REPORTS.values() if isinstance(v, dict) and "wrist_out_of_reach_samples" in v]
        except Exception:  # noqa: BLE001 - no statue reports
            reps_ = []
        if reps_:
            b5 = [v["wrist_out_of_reach_axis5_deg"] for v in reps_ if v.get("wrist_out_of_reach_axis5_deg")]
            cable["left_out"] = {"cut_samples": int(sum(int(v["wrist_out_of_reach_samples"]) for v in reps_)),
                                 "axis5_deg": [min(b[0] for b in b5), max(b[1] for b in b5)] if b5 else None}
        msgs.extend("cable: " + t for t in _cell_limits.cable_report_lines(cable))
        if (cable.get("wrist") or {}).get("over"):
            e_ = ("{} posted samples turn the wrist beyond the cable allowance at their axis 5 ({}): not "
                  "posted".format(cable["wrist"]["over"], cable["wrist"]["source"]))
            errors.append(e_)
            issues.append(Issue("CABLE_ALLOWANCE", "error", None, e_, float(cable["wrist"]["over"])))
        # a limit measured on axis 4, axis 6 or their sum is checked at every posted sample too (review of
        # 2026-11-28: |axis 4 + axis 6| 534.8 deg posted under a measured 270)
        for e_, n_over in _cell_limits.axis_over_errors(cab, cable):
            errors.append(e_)
            issues.append(Issue("CABLE_ALLOWANCE", "error", None, e_, float(n_over)))
        tw = _cell_limits.table_window_deg(cab)
        if tw is not None and cable["axes"].get("table", {}).get("over"):
            e_ = ("{} posted samples turn the table beyond its cable allowance (+/-{:g} deg about {:g} "
                  "deg): not posted".format(cable["axes"]["table"]["over"], cab["table"]["deg"],
                                           cab["table_neutral_deg"]))
            errors.append(e_)
            issues.append(Issue("CABLE_ALLOWANCE", "error", None, e_, float(cable["axes"]["table"]["over"])))
    if ledger_steps[0] is not None:
        from . import causes as _causes
        msgs.extend("left out: " + t for t in _causes.lines(ledger_steps[0]))
    for e in errors:
        msgs.append("ERROR " + e)
    checked = bool(backend is not None and getattr(backend, "checks_collision", False))
    return Expansion(segs, recs, msgs, errors, station_key(station, program, checked), ops_log,
                     list(offcut_state.get("pieces", [])), typed_issues=issues, collisions=checked,
                     stats={"links_planned": links.planned, "link_plan_s": links.plan_s,
                            "tier3": _tier3_summary([r for r in links.t3 if not r.get("clr")]),
                            "clearance": _clearance_summary([r for r in links.t3 if r.get("clr")])},
                     collision=collision, body_gaps=gaps, cable=cable, cell_warnings=list(cell_warn), rough_record=rough_rec,
                     left_out_causes=ledger_steps[0])


def _clearance_summary(rows: list) -> dict:
    """The clearance tier's outcomes (2026-11-21): links built, why the others fell back (the reason's first words),
    their waypoints constructed and posted, retract and approach lengths, sector or full-turn shell, branch joins."""
    out = {"links": len(rows), "built": sum(1 for r in rows if r.get("ok")),
           "seconds": round(sum(float(r.get("seconds", 0.0)) for r in rows), 1), "fallback": {}, "final_tier": {}}
    for r in rows:
        if not r.get("ok"):
            w = r.get("why", "")
            key = ("branch join" if "branch join" in w else w.split("(")[0].split(":")[-1].strip())[:60]
            if "refused by the verification" in w and "branch join" not in w:
                key = "verification: " + w.split("waypoints: ")[-1].split(")")[0][:50]
            out["fallback"][key] = out["fallback"].get(key, 0) + 1
            out["final_tier"][str(r.get("final_tier", 0))] = out["final_tier"].get(str(r.get("final_tier", 0)), 0) + 1
    ok = [r["clearance"] for r in rows if r.get("ok") and r.get("clearance")]
    if ok:
        for k in ("constructed", "waypoints", "retract_mm", "approach_mm", "radius_mm", "thin_checks"):
            v = np.array([float(c.get(k, 0.0)) for c in ok])
            out[k] = {"sum": round(float(v.sum()), 1), "p50": round(float(np.percentile(v, 50)), 1),
                      "max": round(float(v.max()), 1)}
        out["sector"] = sum(1 for c in ok if c.get("sector"))
        out["joins_over_step"] = sum(1 for c in ok if float(c.get("join_deg", 0.0)) > 2.0)
        out["travel_backward"] = sum(1 for c in ok if c.get("travel_backward"))
    return out


def _tier3_summary(t3: list) -> dict:
    """Counts of the links that reached tier 3 (lithocam.linkplan: edge checks, why each tree stopped, time)."""
    out = {"links": len(t3), "ok": sum(1 for r in t3 if r.get("ok")), "stops": {}, "stops_swept": {},
           "seconds": round(sum(float(r.get("tier3_s", 0.0)) for r in t3), 1)}
    for r in t3:
        for k, key in (("stop", "stops"), ("stop_swept", "stops_swept")):
            if r.get(k):
                out[key][r[k]] = out[key].get(r[k], 0) + 1
    ext = np.array([int(r.get("extends", 0)) for r in t3], dtype=float)
    out["extends"] = {} if not len(ext) else {"max": int(ext.max()), "p50": float(np.percentile(ext, 50)),
                                              "p90": float(np.percentile(ext, 90)), "sum": int(ext.sum())}
    # the edge checks a deadline left: how many a count-based budget must allow so as to be no worse (item 2)
    dl = [int(r["extends"]) for r in t3 if r.get("stop") == "deadline"]
    dls = [int(r["extends_swept"]) for r in t3 if r.get("stop_swept") == "deadline"]
    out["extends_at_deadline"] = sorted(dl)
    out["extends_swept_at_deadline"] = sorted(dls)
    ok_ext = [int(r["extends"]) for r in t3 if r.get("ok") and r.get("stop") == "found"]
    out["extends_when_found_max"] = max(ok_ext) if ok_ext else 0
    sw_ok = [int(r["extends_swept"]) for r in t3 if r.get("ok") and r.get("stop_swept") == "found"]
    out["extends_swept_when_found_max"] = max(sw_ok) if sw_ok else 0
    return out


def _rate_check(station: Station, recs, msgs, robot: Optional[Robot] = None) -> list:
    """lithocam.ratecheck on the expanded records (outputs/2026-11-14/pilz_fixes/INTEGRATION.md, B1): every linear
    run timed by the estimator's blended law and slowed where a joint velocity or acceleration limit binds; a slowed
    move gets a lower "v", the path is unchanged. Reported: the runs slowed, the seconds added, the limits used
    (the acceleration is Station.joint_accel, else an EXAMPLE value, said so)."""
    from .. import estimate as EST, ratecheck
    lim = ratecheck.robot_limits(station.robot, acceleration=getattr(station, "joint_accel", None),
                                 cells_dir=CELLS)
    blend = float(POST_OPTIONS.get(station.robot, {}).get("blend_mm", 0.0))
    # a joint move that starts a linear run needs its TCP position: the pose from the joints and the tool in force
    # (lent for the check, taken off again)
    lent = []
    if robot is not None:
        tcp = np.asarray(robot.tcp_offset, dtype=float)
        inv = np.linalg.inv(tcp)
        tool = np.eye(4)
        for k, r in enumerate(recs):
            if r.kind == "tool" and r.data.get("tcp") is not None:
                tool = np.asarray(r.data["tcp"], dtype=float)
            elif r.kind == "movej" and r.data.get("pose") is None and r.data.get("q") is not None and \
                    k + 1 < len(recs) and any(x.kind == "movel" for x in recs[k + 1:k + 4]):
                q = np.asarray(r.data["q"], dtype=float)
                if len(q) == robot.dof:
                    r.data["pose"] = (robot.tcp(q) @ inv @ tool).tolist()
                    lent.append(k)
    try:
        out, reps = ratecheck.check_records(recs, lim, EST.Limits(blend_mm=blend))
    finally:
        for k in lent:
            recs[k].data.pop("pose", None)
    for k in lent:
        out[k].data.pop("pose", None)
    if reps:
        added = sum(r.added_s for _, r in reps)
        bad = sum(1 for _, r in reps if not r.converged or not r.ok_after)
        msgs.append("rate check: {} linear run{} slowed where a joint limit binds, +{:.2f} s in all (local "
                    "slow-downs, the path unchanged); limits: velocity {}, acceleration {}".format(
                        len(reps), "" if len(reps) == 1 else "s", added, lim.velocity_source,
                        lim.acceleration_source))
        for k, rep in reps[:5]:
            msgs.append("  run at record {}: {}".format(k, rep.summary().splitlines()[0]))
        if len(reps) > 5:
            msgs.append("  ... {} more slowed runs".format(len(reps) - 5))
        if bad:
            msgs.append("WARNING: rate check: {} run(s) still exceed a joint limit after slowing".format(bad))
    return out


def _heights_mm(robot: Robot, Q, Wi: np.ndarray, guard=None) -> np.ndarray:
    """Work-frame height (mm) per joint sample: of the TCP, or with `guard` (points in the tool0 frame, m) of the
    lowest guard point (a wire step: the wire's ends and the bow, wire_guard_points)."""
    Q = np.asarray(Q, dtype=float).reshape(-1, robot.dof)
    if not len(Q):
        return np.zeros(0)
    T = robot.tcp_many(Q)
    if guard is None or not len(guard):
        return (T[:, :3, 3] @ Wi[2, :3] + Wi[2, 3]) * 1000.0
    G = np.asarray(guard, dtype=float).reshape(-1, 3)
    T0 = T @ np.linalg.inv(np.asarray(robot.tcp_offset, dtype=float))
    P = np.einsum("nij,kj->nki", T0[:, :3, :3], G) + T0[:, None, :3, 3]
    return ((P @ Wi[2, :3] + Wi[2, 3]) * 1000.0).min(axis=1)


def _stock_moves_hit(sg, QA, QB, EA, EB) -> np.ndarray:
    """The stone present (studio.stock_guard.StockGuard `sg`) on joint moves, exactly as the expansion checks every
    non-cutting move of a statue step after planning (add()): the tool bodies on the joint motion and the arm's
    swept capsule covers."""
    QA = np.asarray(QA, float).reshape(-1, sg.robot.dof)
    QB = np.asarray(QB, float).reshape(-1, sg.robot.dof)
    EA = np.asarray(EA, float).reshape(len(QA))
    EB = np.asarray(EB, float).reshape(len(QA))
    if not len(QA):
        return np.zeros(0, bool)
    hb = np.asarray(sg.joint_moves_hit(QA, QB, EA, EB), bool).copy()
    for r in np.nonzero(~hb)[0]:
        hb[r] = bool(sg._arm_swept(QA[r], QB[r], float(EA[r]), float(EB[r])))
    return hb


def _moves_bad(guard, cell, sg, pairs, qs, e_rad, poses, table_e1: bool) -> np.ndarray:
    """Per move (a, b) of `pairs`: it fails a check of statue_ops.check_link_moves (a joint step over
    LINK_MOVE_JUMP_DEG, the cutter on the straight move or the joint motion, the cell at the samples the expansion
    adds) or the stone present on the move (_stock_moves_hit, when `sg`)."""
    from . import statue_ops
    from .planner import collides_many
    if not pairs:
        return np.zeros(0, bool)
    a = np.array([t[0] for t in pairs])
    b = np.array([t[1] for t in pairs])
    Q, E, P = np.asarray(qs, float), np.asarray(e_rad, float), np.asarray(poses, float)
    bad = np.max(np.abs(Q[b] - Q[a]), axis=1) > math.radians(statue_ops.LINK_MOVE_JUMP_DEG) + 1e-12
    bad |= np.asarray(guard.pose_moves_hit(P[a], P[b], E[a], E[b]), bool)
    bad |= np.asarray(guard.joint_moves_hit(Q[a], Q[b], E[a], E[b]), bool)
    if cell is not None and getattr(cell, "checks_collision", False):
        two = math.radians(statue_ops.SIM_STEP_DEG)
        rows, X, Xe = [], [], []
        for r, (ia, ib) in enumerate(zip(a, b)):
            de = abs(float(E[ib] - E[ia])) if table_e1 else 0.0
            d = max(float(np.max(np.abs(Q[ib] - Q[ia]))), de)
            if d > two + 1e-9:
                for t in np.linspace(0, 1, int(math.ceil(d / two)) + 1)[1:-1]:
                    X.append(Q[ia] + (Q[ib] - Q[ia]) * t)
                    Xe.append(E[ia] + (E[ib] - E[ia]) * t)
                    rows.append(r)
        if X:
            h = collides_many(cell, np.asarray(X, float), np.asarray(Xe, float) if table_e1 else None)
            np.logical_or.at(bad, np.asarray(rows), np.asarray(h, bool))
    if sg is not None:
        rest = np.nonzero(~bad)[0]
        if len(rest):
            bad[rest] = _stock_moves_hit(sg, Q[a[rest]], Q[b[rest]], E[a[rest]], E[b[rest]])
    return bad


def _no_cut_plan(q_start, guard, left_out: int = 0) -> "ClPlan":
    """The plan of a statue step that posts no cut: nothing to post, the next step starts where it started, and the
    step's cutter guard stays on for the motion the expansion adds after it (review of 2026-11-28, item 1); its
    left-out moves are counted (the roughing record, studio.stock_guard.record_rough)."""
    return ClPlan(np.asarray(q_start, float), done=True, guarded=guard is not None, left_out=int(left_out))


def _cell_warnings_from(msgs, have=()) -> List[str]:
    """The cell data warnings among the messages ("WARNING: " + a studio.cell_limits.WARNINGS text), in order, once
    each, without those in `have`."""
    out = list(have)
    for m in msgs:
        if m.startswith("WARNING: "):
            t = m[len("WARNING: "):]
            if _cell_limits.is_cell_warning(t) and t not in out:
                out.append(t)
    return out[len(have):]


def _dead_ends(kinds, oks, cut) -> Tuple[int, int]:
    """(lo, hi): the moves of a statue step kept, lo .. hi - 1. A non-cutting move before the first cut, or after the
    last, that is not ok (not reached: held at the joints before; or failing a move check) leads to no posted cut
    (the cuts of its pass are left out); no link span holds it (lithocam.linkplan plans between two cuts), so it and
    every move before it (before the first cut), or it and every move after it (after the last cut), are left out.
    The transition into the step and out of it is planned from the moves kept (studio.program, guarded_link)."""
    n = len(kinds)
    cuts = [k for k in range(n) if kinds[k] in cut]
    if not cuts:
        return 0, n
    f, l_ = cuts[0], cuts[-1]
    lo = max([k + 1 for k in range(f) if not oks[k]], default=0)
    hi = min([k for k in range(l_ + 1, n) if not oks[k]], default=n)
    return lo, hi


def _trim_rows(rmoves, oks, lo: int, hi: int, cut) -> List[dict]:
    """What _dead_ends trims of a statue step's moves (those before lo and from hi on), as report rows: where
    ("before the first cut", "after the last cut"), the samples, their move kinds, the first and last tool tip
    (part frame, mm), how many of them are not reached, and for the moves after the last cut how far along that
    cut's tool axis the first trimmed one lies and how far off the axis the stretch goes (0 = a straight retract).
    The rows say what the count holds; they prove nothing about the moves (a "rapid" is a kind, not a proof that
    the tool meets no stone), so the roughing record still counts every one of them as left out."""
    n = len(rmoves)
    out = []

    def tip(k):
        return [round(float(v), 3) for v in np.asarray(rmoves[k][1], float)]
    if lo > 0:
        out.append({"where": "before the first cut", "samples": int(lo), "kinds": sorted({rmoves[k][0] for k in range(lo)}),
                    "not_reached": int(sum(1 for k in range(lo) if not oks[k])), "first_tip": tip(0),
                    "last_tip": tip(lo - 1)})
    if hi < n:
        row = {"where": "after the last cut", "samples": int(n - hi),
               "kinds": sorted({rmoves[k][0] for k in range(hi, n)}),
               "not_reached": int(sum(1 for k in range(hi, n) if not oks[k])), "first_tip": tip(hi),
               "last_tip": tip(n - 1)}
        last = max((k for k in range(hi) if rmoves[k][0] in cut), default=None)
        if last is not None and len(rmoves[last]) > 2:
            p0, ax = np.asarray(rmoves[last][1], float), np.asarray(rmoves[last][2], float)
            d = np.array([np.asarray(rmoves[k][1], float) - p0 for k in range(hi, n)])
            row["kept_after_the_last_cut"] = int(hi - last - 1)
            row["along_tool_axis_mm"] = [round(float(d[0] @ ax), 1), round(float(d[-1] @ ax), 1)]
            row["off_tool_axis_mm"] = round(float(np.linalg.norm(np.cross(d, ax), axis=1).max()), 3)
        out.append(row)
    return out


def _links_below_stock(station: Station, segs, robot: Optional[Robot] = None) -> str:
    """An error text when a non-cutting sample puts the TCP more than BELOW_STOCK_MM below the bottom of the stock
    (into the table or the fixture), else "". Plunges that finish a through-cut sit a little under the bottom, hence
    the margin. Collision models usually hold no table, so this is checked on its own. On a wire step (a segment
    with guard points, given `robot`) the wire's ends and the bow are checked, not only the flange (tool0 is the
    TCP of a wire step, and the wire runs hundreds of millimetres in front of it)."""
    s = station.stock
    if not isinstance(s, dict) or "zmin" not in s:
        return ""
    Wi = np.linalg.inv(station.work_frame())
    zbot = float(s["zmin"])
    zmin = zbot - BELOW_STOCK_MM
    hits = []
    k0 = 0
    wire = False
    for sg in segs:
        if len(sg.tcp):
            g = getattr(sg, "guard", None)
            if g is not None and robot is not None:
                z = _heights_mm(robot, sg.q, Wi, g)
                wire = wire or bool(len(g))
                low = z < zmin
            else:
                P = (np.asarray(sg.tcp, dtype=float) @ Wi[:3, :3].T + Wi[:3, 3]) * 1000.0
                z = P[:, 2]
                low = (z < zmin) | under_table(station, P)
            bad = np.where((~np.asarray(sg.feed, bool)) & low)[0]
            if len(bad):
                hits.append((sg.label, k0 + int(bad[0]), len(bad), float(z[bad].min()), g is not None))
        k0 += len(sg.q)
    if not hits:
        return ""
    lab, first, n, zlow, w = hits[0]
    return ("{} non-cutting samples take the {} below the bottom of the stock (first at sample {} in '{}', lowest "
            "{:.0f} mm against a stock bottom of {:.0f} mm): the move would enter the table".format(
                sum(h[2] for h in hits), "TCP, the wire or the bow" if any(h[4] for h in hits) else "TCP", first, lab,
                zlow, zbot))


def _bow_below_stock(station: Station, segs, robot: Robot) -> str:
    """A warning text when the bow (not the wire) of a wire step goes under the stock bottom while it cuts (the
    wire itself may: it leaves the stone at the bottom of a through-cut), else ""."""
    s = station.stock
    if not isinstance(s, dict) or "zmin" not in s:
        return ""
    Wi = np.linalg.inv(station.work_frame())
    zmin = float(s["zmin"]) - BELOW_STOCK_MM
    n, low, lab = 0, None, ""
    for sg in segs:
        g = getattr(sg, "guard", None)
        if g is None or not len(sg.q) or not np.asarray(sg.feed, bool).any():
            continue
        bow = np.asarray(g, dtype=float)[WIRE_GUARD_WIRE:]                 # the points after the wire's ends
        f = np.asarray(sg.feed, bool)
        z = _heights_mm(robot, np.asarray(sg.q)[f], Wi, bow)
        b = z < zmin
        if b.any():
            n += int(b.sum())
            if low is None or float(z[b].min()) < low:
                low, lab = float(z[b].min()), sg.label
    if not n:
        return ""
    return ("WARNING: at {} cutting samples the wire bow (frame, pulleys or motor) is under the bottom of the stock "
            "(lowest {:.0f} mm in '{}', stock bottom {:.0f} mm): check the bow against the table".format(
                n, low, lab, zmin + BELOW_STOCK_MM))


WIRE_GUARD_WIRE = 3      # wire_guard_points: the flange, then the wire's two ends, then the bow


def wire_guard_points(robot_name: str, robot: Optional[Robot] = None) -> np.ndarray:
    """Points (m, tool0 frame) the below-stock guard checks on a wire step: the flange origin, the two ends of the
    wire (at the pulley bottoms, x = -half and +half, z = depth), then the corners of the bow's boxes (plate, beam,
    arms, drive motor) and the pulley rims every 15 degrees, from cells/make_cells.py WIRE_TOOLS (the geometry the
    cell URDFs are generated from). Without that file: the flange and the wire's ends from
    process.wire_bow_geometry (the URDF pulley visuals)."""
    if robot_name in _WIRE_GUARD:
        return _WIRE_GUARD[robot_name]
    import importlib.util
    pts = [[0.0, 0.0, 0.0]]
    t = None
    path = CELLS / "make_cells.py"
    if path.exists():
        spec = importlib.util.spec_from_file_location("lithocam_make_cells_guard", str(path))
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
            t = mod.WIRE_TOOLS.get(robot_name)
        except Exception:  # noqa: BLE001 - a cells folder without the generator: fall back below
            t = None
    if t is None:
        from .process import wire_bow_geometry
        half, depth, _ = wire_bow_geometry(robot_name, robot)
        pts += [[-half / 1000, 0.0, depth / 1000], [half / 1000, 0.0, depth / 1000]]
        out = np.asarray(pts, dtype=float)
        _WIRE_GUARD[robot_name] = out
        return out
    h, d, rp, w = float(t["half"]), float(t["depth"]), float(t["rp"]), float(t["beam"])
    px, py, pz = (float(v) for v in t["plate"])
    mx, my, mz = (float(v) for v in t["motor"])
    pts += [[-h, 0.0, d], [h, 0.0, d]]
    zb = pz + w / 2
    arm = (d - rp) - zb

    def box(size, c):
        return [[c[0] + sx * size[0] / 2, c[1] + sy * size[1] / 2, c[2] + sz * size[2] / 2]
                for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    pts += box((px, py, pz), (0, 0, pz / 2)) + box((2 * h + 2 * rp, w, w), (0, 0, zb))
    pts += box((w, w, arm), (-h, 0, zb + arm / 2)) + box((w, w, arm), (h, 0, zb + arm / 2))
    pts += box((mx, my, mz), (-h * 0.5, 0, zb + w / 2 + mz / 2))
    for cx in (-h, h):
        for a in np.radians(np.arange(0.0, 360.0, 15.0)):
            for y in (-0.4 * w, 0.4 * w):
                pts.append([cx + rp * math.cos(a), y, d - rp + rp * math.sin(a)])
    out = np.asarray(pts, dtype=float)
    _WIRE_GUARD[robot_name] = out
    return out


_WIRE_GUARD: Dict[str, np.ndarray] = {}

# Link planning between cuts (lithocam.linkplan; outputs/2026-11-14/link_planning/INTEGRATION.md). Station
# "link_planning" overrides these keys. replan: "failing" plans only the links with a sample that collides, is out of
# reach or under the stock bottom; "all" plans every link. engine "rrtc" is seeded (two expansions of one station
# agree); "ompl" is not seeded from Python. budget_s is tier 3's safety stop per link.
LINK_PLANNING_DEFAULTS: Dict[str, object] = {"enabled": True, "replan": "failing", "tiers": [1, 2, 3],
                                             "engine": "rrtc", "budget_s": 5.0, "seed": 0, "clearance_mm": 50.0,
                                             "retract_mm": 20.0, "law": "trapezoid",
                                             # tier 3 stop rule (lithocam.linkplan.LinkOptions)
                                             # ("deadline" with budget_s: the rule before 2026-11-17)
                                             "tier3_budget": "extends", "rrt_max_extends": 2000,
                                             "rrt_max_extends_swept": 800,
                                             # edge check order (linkplan.LinkOptions.edge_order): same answers
                                             "edge_order": "spread",
                                             # clearance links (linkplan.TIER_CLEARANCE, 2026-11-17): off by default;
                                             # parked 2026-11-21 (docs/STATUE_MILLING.md: air travel +5.5 to 7 %)
                                             "clearance_links": False, "clearance_band_mm": None,
                                             "max_retract_mm": 1000.0,
                                             # 2026-11-22 (linkplan.TIER_REUSE, TIER_RETREAT; spindle steps with a
                                             # part): before the search the waypoints of a nearby accepted link of
                                             # the same step are tried between the new ends; after a search that
                                             # fails, both ends back away along the tool axis by retreat_mm and the
                                             # middle is planned again. Every result is verified like any other.
                                             # Both on by default (the owner's ruling of 2026-11-22, after the
                                             # head and fold planned with no refused link:
                                             # docs/STATUE_MILLING.md); they act on statue steps only (_Links._on)
                                             "reuse_links": True, "reuse_max_deg": 30.0, "reuse_tries": 3,
                                             "retreat_links": True, "retreat_mm": [10.0, 20.0, 40.0, 80.0, 160.0],
                                             # linkplan.LinkOptions.arm_cast_split: 0 = off (an owner decision)
                                             "arm_cast_split": 0,
                                             # 2026-11-23 (studio.posture; the owner's ruling): "one" = one arm
                                             # configuration per statue step, the table turning for it, regions with
                                             # one repositioning move only when one configuration leaves out more
                                             # than the free plan; "single" = one configuration, never regions;
                                             # "free" = the ladder's own choice per sample (until 2026-11-23)
                                             "arm_configuration": "one"}


TIER_CLEARANCE_ID = 4    # lithocam.linkplan.TIER_CLEARANCE (the clearance link's tier id)
TIER_RETREAT_ID = 5      # lithocam.linkplan.TIER_RETREAT
TIER_REUSE_ID = 6        # lithocam.linkplan.TIER_REUSE


def link_settings(station: Station) -> Dict[str, object]:
    """The station's link planning settings with the defaults filled in."""
    cfg = dict(LINK_PLANNING_DEFAULTS)
    lp = getattr(station, "link_planning", None)
    if isinstance(lp, dict):
        cfg.update({k: v for k, v in lp.items() if v is not None})
    return cfg


class _Links:
    """lithocam.linkplan in one expansion: plans the links that fail (or all), the waiting pose of a fixed-table
    index, and keeps the messages; refused links are errors (posting is refused)."""

    def __init__(self, station, robot, backend, part, msgs, errors, recs, table_mode):
        self.station, self.robot, self.backend, self.part = station, robot, backend, part
        self.msgs, self.errors, self.recs, self.table_mode = msgs, errors, recs, table_mode
        self.cfg = link_settings(station)
        self.on = bool(self.cfg.get("enabled", True))
        self.guard = None              # tool0 points the guard checks (wire steps), None = the TCP
        self.tiers = None              # a step's own tiers (step parameter link_tiers), None = the station's
        self.clearance = None          # a step's own safe-height clearance (mm), None = the station's
        s = station.stock
        self.zmin = float(s["zmin"]) if isinstance(s, dict) and "zmin" in s else None
        self.Wi = np.linalg.inv(station.work_frame())
        self.coll = backend is not None and bool(getattr(backend, "checks_collision", False))
        self.planned = 0
        self.refused = 0
        self.refused_spans = []        # the spans (s, g) refused since the caller last cleared it (spans())
        self.plan_s = 0.0              # summed planning wall time of the links noted (Expansion.stats["link_plan_s"])
        self.t3 = []                   # per link that reached tier 3: its counts (Expansion.stats["tier3"])
        self._shell = None             # the clearance links' obstacle envelope (built once, shell())
        self.memory = None             # accepted links of the spans() call under way (the reuse tier of linkplan)
        self.report = _progress_events.stage_of(None)   # PROGRESS: stage sink (does nothing unless a caller sets one)

    def clearance_on(self) -> bool:
        """Clearance links (station link_planning "clearance_links"; off by default) for a spindle step with a
        part (not a wire step: its guard points are the wire and the bow)."""
        v = self.cfg.get("clearance_links", False)
        if isinstance(v, str):
            v = v.strip().lower() in ("1", "true", "on", "yes")
        return bool(v) and self.part is not None and self.guard is None

    def _on(self, key: str) -> bool:
        """A link planning switch of the station (true, "on", 1) for the links of a statue step: a spindle step with
        a part whose links are planned with the cutter guard in force (statue_ops.CutterGuard; the head and fold
        benchmark of 2026-11-22 is the only measurement of these tiers). Other steps keep the station's tiers; a
        station that lists the tier ids in "tiers" gets them on every step."""
        v = self.cfg.get(key, False)
        if isinstance(v, str):
            v = v.strip().lower() in ("1", "true", "on", "yes")
        return (bool(v) and self.part is not None and self.guard is None
                and getattr(self.backend, "extra_swept", None) is not None)

    def shell(self):
        """linkplan.Shell of what turns with the table (the part, the turntable disc's rim, fixtures on the
        table), in the work frame at table angle 0, mm."""
        if self._shell is None:
            from ..linkplan import shell_envelope
            tris = self.part[0] if isinstance(self.part, (tuple, list)) else self.part
            groups = [np.asarray(tris, dtype=float).reshape(-1, 3, 3)]          # each triangle with its height span
            ring = []                    # pieces that count round the whole turn (every angular bin)
            d = table_disc(self.station)
            if d is not None:                                   # the disc's rim at its top
                ring.append(np.repeat(np.array([[[d[0], 0.0, d[1]]]]), 3, axis=1))
            for fx in (getattr(self.station, "fixtures", None) or []):
                if fx.get("on_turntable") and fx.get("size_mm"):
                    # a sphere about the box centre holds it at any orientation (a mesh fixture: not covered here,
                    # the checks see it)
                    hd = 0.5 * math.sqrt(sum(float(v) ** 2 for v in fx["size_mm"]))
                    o = [float(v) for v in (fx.get("origin") or {}).get("xyz", [0.0, 0.0, 0.0])]
                    r = math.hypot(o[0], o[1]) + hd
                    ring.append(np.array([[[r, 0.0, o[2] - hd], [r, 0.0, o[2] + hd], [r, 0.0, o[2] + hd]]]))
            self._shell = shell_envelope(np.concatenate(groups), everywhere=np.concatenate(ring) if ring else None)
        return self._shell

    @property
    def floor(self) -> Optional[float]:
        """Lowest allowed non-cutting TCP (or guard point) z, work frame mm: the stock bottom less below_stock_mm."""
        if self.zmin is None:
            return None
        return self.zmin - BELOW_STOCK_MM

    def under_floor(self, Q) -> np.ndarray:
        Q = np.asarray(Q, dtype=float).reshape(-1, self.robot.dof)
        if self.floor is None or not len(Q):
            return np.zeros(len(Q), bool)
        bad = _heights_mm(self.robot, Q, self.Wi, self.guard) < self.floor - 1e-9
        if self.guard is None:                     # a spindle tool: not under the top of a turntable disc
            P = (self.robot.tcp_many(Q)[:, :3, 3] @ self.Wi[:3, :3].T + self.Wi[:3, 3]) * 1000.0
            bad |= under_table(self.station, P)
        return bad

    def options(self, linear: bool = False):
        from ..linkplan import LinkOptions
        c = self.cfg
        tiers = self.tiers if self.tiers else c["tiers"]
        if isinstance(tiers, str):
            tiers = [int(v) for v in tiers.replace(";", ",").split(",") if v.strip()]
        tiers = [int(t) for t in tiers]
        if self.clearance_on() and TIER_CLEARANCE_ID not in tiers:
            # the clearance link after the direct one (a short hop stays a direct move), before the pattern and the
            # search (statue_links DESIGN.md section 5)
            at = tiers.index(1) + 1 if 1 in tiers else 0
            tiers = tiers[:at] + [TIER_CLEARANCE_ID] + tiers[at:]
        if 3 in tiers:
            # the reuse link before the search, the retreat link after a search that failed (2026-11-22); a station
            # that lists either tier itself keeps its own order
            if self._on("reuse_links") and TIER_REUSE_ID not in tiers:
                at = tiers.index(3)
                tiers = tiers[:at] + [TIER_REUSE_ID] + tiers[at:]
            if self._on("retreat_links") and TIER_RETREAT_ID not in tiers:
                at = tiers.index(3) + 1
                tiers = tiers[:at] + [TIER_RETREAT_ID] + tiers[at:]
        band = c.get("clearance_band_mm")
        return LinkOptions(tiers=tuple(tiers), engine=str(c["engine"]), seed=int(c["seed"]),
                           memory=self.memory, reuse_max_deg=float(c.get("reuse_max_deg", 30.0)),
                           arm_cast_split=int(c.get("arm_cast_split", 0) or 0),
                           reuse_tries=int(c.get("reuse_tries", 3)),
                           retreat_mm=tuple(float(v) for v in (c.get("retreat_mm") or (10.0, 20.0, 40.0, 80.0, 160.0))),
                           clearance_band_mm=LinkOptions.clearance_band_mm if band in (None, "") else float(band),
                           max_retract_mm=float(c["max_retract_mm"]),
                           budget_s=float(c["budget_s"]), tier3_budget=str(c["tier3_budget"]),
                           rrt_max_extends=int(c["rrt_max_extends"]),
                           rrt_max_extends_swept=int(c["rrt_max_extends_swept"]),
                           edge_order=str(c.get("edge_order", "spread")),
                           clearance_mm=float(self.clearance if self.clearance is not None else c["clearance_mm"]),
                           retract_mm=float(c["retract_mm"]), law=str(c["law"]), linear=bool(linear),
                           guard_points=None if self.guard is None else np.asarray(self.guard).tolist())

    def plan(self, qa, qb, ea: float, eb: float, linear: bool = False):
        """plan_link from qa (table angle ea, radians) to qb (eb)."""
        from .. import linkplan
        scene = linkplan.scene_from_station(self.station, {"yaw_start": math.degrees(ea),
                                                           "yaw_goal": math.degrees(eb)}, self.part)
        scene.e1_driven = self.table_mode == "e1"          # the mode the expansion runs (check_table), not the wish
        if self.clearance_on():
            scene.shell = self.shell()
        opt = self.options(linear)
        opt.linear_speed_mm_s = float(self.station.rapid_speed)
        res = linkplan.plan_link(self.robot, self.backend, np.asarray(qa, float), np.asarray(qb, float), scene,
                                 options=opt)
        t3 = next((a.get("t3") for a in res.attempts if a.get("tier") == 3 and a.get("t3")), None)
        if t3 is not None:            # measurements (Expansion.stats["tier3"]), not part of the plan
            self.t3.append(dict(t3, ok=bool(res.ok), tier=int(res.tier),
                                tier3_s=float(next(a["seconds"] for a in res.attempts if a.get("tier") == 3))))
        ca = next((a for a in res.attempts if a.get("tier") == TIER_CLEARANCE_ID), None)
        if ca is not None:            # the clearance tier's outcome (Expansion.stats["clearance"]; measurements)
            self.t3.append({"clr": True, "ok": bool(ca["ok"]), "why": str(ca.get("reason") or "")[:300],
                            "seconds": float(ca.get("seconds", 0.0)), "final_tier": int(res.tier) if res.ok else 0,
                            **({"clearance": dict(res.checks.get("clearance") or {})} if ca["ok"] else {})})
        return res

    def note(self, res, what: str):
        self.planned += 1
        self.recs.append(post.Rec("comment", {"text": "link replanned: tier {} ({}), {} waypoints, {:.1f} s".format(
            res.tier, res.engine, len(res.waypoints), res.motion_s)}))
        # the planning wall time differs between any two runs: it goes to Expansion.stats, not into the message, so
        # two expansions of one station give the same messages (SP3c, owner decision)
        self.plan_s += float(res.plan_s)
        self.msgs.append("{}: link replanned, tier {} ({}), {} waypoints, {:.1f} s of motion"
                         .format(what, res.tier, res.engine, len(res.waypoints), res.motion_s))

    def refuse(self, what: str, reason: str):
        self.refused += 1
        self.errors.append("{}: link refused (not posted): {}".format(what, reason))

    def records(self, res):
        return res.records(self.robot, float(self.station.rapid_speed))

    def link(self, what: str, qa, qb, ea: float, eb: float, linear: bool = False):
        """A replanned link: (samples between the ends, their table angles) with its records posted (the goal
        included), or None when refused (an error stands, nothing is posted)."""
        res = self.plan(qa, qb, ea, eb, linear)
        if not res.ok:
            self.refuse(what, res.reason)
            return None
        self.recs.extend(self.records(res))
        self.note(res, what)
        return res

    # ------------------------------------------------------------------ fixed-table index (operator or PLC)
    def hold_hits(self, q, ea: float, eb: float) -> Optional[float]:
        """The table angle (deg) at which the arm, holding at q, touches the part while a fixed table turns from ea
        to eb (radians), 0.0 when clear, None when not checked (no collision backend)."""
        if not self.coll:
            return None
        be = self.backend
        n = max(1, int(math.ceil(abs(eb - ea) / math.radians(5.0))))
        work = self.station.work_frame()
        try:
            for e in np.linspace(ea, eb, n + 1):
                if getattr(be, "table_axis", False):
                    hit = be.in_collision(q, float(e))
                else:
                    if hasattr(be, "place_part"):
                        be.place_part(work, float(e))
                    hit = be.in_collision(q)
                if hit:
                    return math.degrees(float(e)) or 1e-9
        finally:
            if hasattr(be, "place_part") and not getattr(be, "table_axis", False):
                be.place_part(work, float(eb))
        return 0.0

    def park_candidates(self, q):
        """Waiting poses to try when the arm cannot wait where it is: the station target named "park" (or
        "wait"), the robot's home, home with axis 1 turned 90 degrees either way."""
        out = []
        for name in ("park", "wait"):
            t = self.station.target(name)
            if t is not None:
                out.append(np.radians(np.asarray(t["joints"], dtype=float)))
        home = np.asarray(HOME.get(self.station.robot, np.zeros(self.robot.dof)), dtype=float)
        out.append(home)
        for d in (90.0, -90.0):
            h = home.copy()
            h[0] += math.radians(d)
            out.append(h)
        lo, hi = np.asarray(self.robot.lower, float), np.asarray(self.robot.upper, float)
        return [c for c in out if np.all(c >= lo - 1e-9) and np.all(c <= hi + 1e-9)]

    def index(self, what: str, rec, qa, qb, ea: float, eb: float):
        """The motion from qa to qb around a fixed-table index ea -> eb (the arm waits while the table turns; the
        table record `rec`): posted as the link up to its waiting point, the table record, the rest. Returns (samples
        between qa and qb, their table angles) or None (then only the table record is posted; an error stands when
        the waiting pose touches the part)."""
        if not self.on:
            bad = self.hold_hits(qa, ea, eb)
            if bad:
                self.errors.append("{}: the arm waits at its last position while the table turns from {:.1f} to "
                                   "{:.1f} deg and touches the part at {:.1f} deg: move it to a waiting pose clear "
                                   "of the part before the turn, or enable link planning".format(
                                       what, math.degrees(ea), math.degrees(eb), bad))
            self.recs.append(rec)
            return None
        res = self.plan(qa, qb, ea, eb)
        if res.ok:
            R = self.records(res)
            k = int(res.index_at or 0)
            self.recs.extend(R[:k])
            self.recs.append(rec)
            self.recs.extend(R[k:])
            self.note(res, what)
            if res.index_at is not None and res.index_at > 0:
                self.msgs.append("{}: the arm waits at a lifted pose while the table turns from {:.1f} to {:.1f} deg"
                                 .format(what, math.degrees(ea), math.degrees(eb)))
            return res.samples[1:-1], res.samples_e[1:-1]
        # no tier found a waiting pose on the way: move to a park pose, wait there, go on
        for w in self.park_candidates(qa):
            if self.under_floor(w[None]).any() or self.hold_hits(w, ea, eb):
                continue
            r1 = self.plan(qa, w, ea, ea)
            if not r1.ok:
                continue
            r2 = self.plan(w, qb, eb, eb)
            if not r2.ok:
                continue
            self.recs.extend(self.records(r1))
            self.recs.append(rec)
            self.recs.extend(self.records(r2))
            self.note(r1, what + " (to the waiting pose)")
            self.note(r2, what + " (from the waiting pose)")
            self.msgs.append("{}: the arm waits at {} deg while the table turns from {:.1f} to {:.1f} deg (its last "
                             "position touches the part: {})".format(
                                 what, np.round(np.degrees(w), 1).tolist(), math.degrees(ea), math.degrees(eb),
                                 res.reason))
            Q = np.vstack([r1.samples[1:], r2.samples[1:-1]])
            E = np.concatenate([r1.samples_e[1:], r2.samples_e[1:-1]])
            return Q, E
        self.refuse(what + " (table index {:.1f} -> {:.1f} deg)".format(math.degrees(ea), math.degrees(eb)),
                    res.reason + " | no waiting pose (park target, home, home turned 90 deg) is clear")
        self.recs.append(rec)
        return None

    # ------------------------------------------------------------------ links between cuts (sites C and D)
    def spans(self, what: str, kinds, qs, oks, e_rad=None, cut=("feed", "plunge", "tap_in", "tap_out"),
              linear: bool = True, refuse=None):
        """[(s, g, LinkResult)]: the non-cutting spans between two cuts (s = the first move after a cut, its retract;
        g = the last before the next cut, its approach) whose inside samples fail (not ok, or under the stock
        bottom), or every span with replan "all", replanned from qs[s] to qs[g]. A refused span is an error.
        `refuse` {s: reason}: spans whose start (the retract from the cut, which no link plan moves) fails; they
        are refused without planning (statue_ops.check_link_moves)."""
        out = []
        if not self.on or len(qs) < 4:
            if refuse:                                 # never posted silently: an error stands
                for s, why in sorted(refuse.items()):
                    self.refuse("{}: link from {}".format(what, s), why)
                    self.refused_spans.append((int(s), int(s)))
            return out
        # the reuse tier's memory lives for this call: the links of one step, in their order (a step is planned in
        # one process, so the serial and the parallel expansion remember the same links)
        self.memory = [] if self._on("reuse_links") else None
        try:
            return self._spans(out, what, kinds, qs, oks, e_rad, cut, linear, refuse)
        finally:
            self.memory = None

    def _spans(self, out, what, kinds, qs, oks, e_rad, cut, linear, refuse):
        n = len(kinds)
        isc = [k in cut for k in kinds]
        allp = str(self.cfg.get("replan", "failing")) == "all"
        seen, total, r0 = 0, _progress_events.count_spans(isc), self.refused   # PROGRESS
        k = 1
        while k < n:
            if isc[k - 1] and not isc[k]:
                self.report("links", seen, total, spans=out, refused=self.refused - r0)   # PROGRESS
                seen += 1                                                                 # PROGRESS
                g = k
                while g + 1 < n and not isc[g + 1]:
                    g += 1
                if refuse and k in refuse and g + 1 < n:
                    self.refuse("{}: link {} -> {}".format(what, k, g), refuse[k])
                    self.refused_spans.append((int(k), int(g)))
                    k = g + 1
                    continue
                if g + 1 < n and g - k >= 1:                       # a span k..g between two cuts
                    s = k
                    inside = list(range(s + 1, g + 1))
                    fail = not all(oks[j] for j in inside) or self.under_floor([qs[j] for j in inside]).any()
                    if fail or allp:
                        ea = float(e_rad[s]) if e_rad is not None else 0.0
                        eb = float(e_rad[g]) if e_rad is not None else 0.0
                        res = self.plan(qs[s], qs[g], ea, eb, linear)
                        lab = "{}: link {} -> {}".format(what, s, g)
                        if res.ok:
                            out.append((s, g, res))
                        elif fail:
                            self.refuse(lab, res.reason)
                            self.refused_spans.append((int(s), int(g)))
                k = g + 1
            else:
                k += 1
        self.report("links", total, total, spans=out, refused=self.refused - r0)   # PROGRESS
        return out


def _splice(seq, spans, fill):
    """`seq` (one value per move) with each replanned span's inside (s+1 .. g) replaced by one value per sample of
    the new link between its ends: fill(res, t), t = 1 .. len(res.samples) - 2, then the goal g kept."""
    out = []
    k = 0
    for s, g, res in spans:
        out.extend(seq[k:s + 1])
        out.extend(fill(res, t) for t in range(1, len(res.samples) - 1))
        k = g
    out.extend(seq[k:])
    return out


BELOW_STOCK_MM = 5.0     # a non-cutting TCP lower than this under the stock bottom is an error (a through-cut bed)


def table_disc(station: Station) -> Optional[Tuple[float, float]]:
    """(radius mm, top z mm) of the turntable disc in the work frame (its axis is the work z axis, its top the stock
    bottom), None without a turntable or a stock."""
    t = getattr(station, "turntable", None)
    s = getattr(station, "stock", None)
    if not t or not isinstance(s, dict) or "zmin" not in s:
        return None
    return float(t.get("diameter", 0.8)) * 500.0, float(s["zmin"])


def under_table(station: Station, P_mm) -> np.ndarray:
    """Work-frame points (n, 3) mm of a spindle tool's TCP that lie under the top of the turntable disc, inside it: the
    stone stands on the solid table, so no through-cut margin applies there (BELOW_STOCK_MM is for a bed; outside the
    disc the tool may pass lower, e.g. a side roughing pass). 2026-11-16: a planned link of the statue loop took the
    TCP 2.7 mm under the table top inside the old 5 mm margin."""
    P = np.asarray(P_mm, dtype=float).reshape(-1, 3)
    d = table_disc(station)
    if d is None:
        return np.zeros(len(P), bool)
    return (P[:, 2] < d[1] - 1e-9) & (np.hypot(P[:, 0], P[:, 1]) < d[0])


# the date of the last change to what the collision cell holds (2026-11-24: the tool holder as its own link, body
# clearances as pair margins, the stone present before a statue step)
COLLISION_MODEL = "2026-11-24"


def station_key(station: Station, program: Program, collisions: bool = False) -> str:
    """Hash of everything an expansion depends on, so a stale result is never posted: the station, the program
    and whether it was planned with collision checks (a plan without them never stands in for one with them)."""
    import hashlib
    # the controller profile does not change the plan: it is left out (and so a station file from before the profile
    # existed keeps its key)
    d = asdict(station)
    d.pop("controller", None)
    for k in ("table", "floor_z_mm", "fixtures", "end_effector", "part_model", "selections", "ruled_for",
              "ruled_cleared", "body_clearance", "rough_unchecked_ok", "cable_allowance",
              "path_accuracy_mm", "path_tolerance_stated"):   # unset fields: a station file keeps its key
        if d.get(k) in (None, [], ""):
            d.pop(k, None)
    blob = json.dumps(d, indent=1) + "\n" + program.name + "\n" + json.dumps(
        [[s.kind, s.params, s.label] for s in program.steps], sort_keys=True, default=str) + \
        "\ncollisions={}".format(int(bool(collisions)))
    if collisions:
        # the collision model of the cells changed on 2026-11-17 (the wire as a body, sampled self-collision
        # exclusions, the table, fixtures and blades) and on 2026-11-24 (COLLISION_MODEL): a plan checked before
        # never stands in for one checked now
        blob += "\ncollision_model={}".format(COLLISION_MODEL)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


class PostRefused(ValueError):
    """The post gate refused a program. The message says why and how to proceed."""


# Stone milling uses plain water as coolant (the owner's coolant ruling, 2026-11-16): no oil, emulsion or additive is
# modelled or posted. Tools marked wet-only (electroplated and sintered diamond) need a water output in the cell I/O
# for stone production. Other materials (wood, boards, a foam prototype) are not stone production.
STONE_MATERIALS = ("granite", "marble", "limestone", "sandstone", "travertine", "quartzite", "quartz_engineered")
COOLANT_MEDIUM = "water"


def tool_wet_only(station: Station, tools: Optional[Dict[str, object]] = None) -> Dict[str, bool]:
    """wet_only per tool id: the tool's own `wet_only` attribute when it has one, else the `wet_only` column (yes /
    no) of the station's tool library CSV (the column the statue tool tables use; the core reader ignores it).
    Tools with neither are absent: not known, so not blocked. Data entry belongs in the tool tables."""
    out: Dict[str, bool] = {}
    if station.tool_library and Path(station.tool_library).is_file():
        import csv
        with open(station.tool_library, encoding="utf-8") as f:
            lines = [ln for ln in f if not ln.lstrip().startswith("#")]
        for r in csv.DictReader(lines):
            w = str(r.get("wet_only") or "").strip().lower()
            if w and r.get("id"):
                out[str(r["id"]).strip()] = w in ("yes", "true", "1", "y")
    for tid, t in (tools or {}).items():
        v = getattr(t, "wet_only", None)
        if v is not None:
            out[str(tid)] = bool(v)
    return out


def water_output(station: Station, records: List[post.Rec]) -> Tuple[bool, str]:
    """(the program can switch water on, why not): the cell I/O the expansion loaded (its io_map record) is for the
    robot's own controller and its water section has an output action (a digital or analog output, a register or a
    call), not only comments."""
    from .. import cell_io
    m = next((r for r in records if r.kind == "io_map"), None)
    if m is None or m.data.get("io") is None:
        return False, "no cell I/O definition is loaded (Station.cell_io)"
    io = cell_io.from_dict(m.data["io"], str(m.data.get("path", "")))
    native = ROBOTS.get(station.robot, ("", "", ""))[2]
    if io.controller != native:
        return False, "the cell I/O {} is for {} programs, not {}".format(io.name, io.controller, native)
    if io.data.get("water") is None:
        return False, "the cell I/O {} has no water section".format(io.name)
    if not any(op[0] in ("do", "ao", "register", "call") for op in io.switch("water", True)):
        return False, "the water section of the cell I/O {} has no output action".format(io.name)
    return True, ""


def water_gate(station: Station, records: List[post.Rec], tools: Optional[Dict[str, object]] = None
               ) -> Tuple[Optional[str], List[str]]:
    """(refusal or None, wet-only tool ids used). Stone production with a wet-only tool needs a water output."""
    used = []
    for r in records:
        if r.kind in ("tool", "tool_change") and r.data.get("id") and str(r.data["id"]) not in used:
            used.append(str(r.data["id"]))
    wet = tool_wet_only(station, tools)
    wet_used = [t for t in used if wet.get(t)] if station.material in STONE_MATERIALS else []
    if not wet_used:
        return None, []
    ok, why = water_output(station, records)
    if ok:
        return None, wet_used
    return ("not posted: tool(s) {} run wet only (electroplated or sintered diamond) and {}. Stone milling runs on "
            "plain water: select a cell I/O with a water output (Station.cell_io, e.g. 'default' for cells/{}_io.json, "
            "set for your cell)".format(", ".join(wet_used), why, station.robot)), wet_used


def gate_records(station: Station, expansion: "Expansion", allow_unreachable: bool = False,
                 allow_no_collisions: bool = False, tools: Optional[Dict[str, object]] = None) -> List[post.Rec]:
    """The checks every post runs before writing (the studio's Post and api.Session.post), and the records to
    write: the expansion's records with a gate header (comment records after the start record) that states what
    was checked. Refused (PostRefused): a replayed or stale plan, any error (a failed step, a refused link, a
    missing feed), unreachable or colliding samples unless allow_unreachable, a plan made without collision checks
    unless allow_no_collisions (ruling D11, 2026-11-15), a wet-only tool on stone without a water output in the
    cell I/O (coolant ruling, 2026-11-16; water_gate). `tools`: the tool library (for a tool's wet_only)."""
    ex = expansion
    if not ex.key:
        raise PostRefused("not posted: {} is replayed only (a posted program or a stale result); generate it, "
                          "then post".format(ex.origin or "this plan"))
    # the cable allowance first (owner's ruling 2026-11-24): with no measured limit and no dressing measurements entered,
    # nothing is posted; the simulation placeholder never reaches a posted program (studio.cell_limits)
    cab_ = _cell_limits.cable_settings(getattr(station, "cable_allowance", None), has_table=bool(station.turntable))
    why = _cell_limits.post_refusal(cab_)
    if why:
        raise PostRefused(why)
    cable_rep = getattr(ex, "cable", None)
    if cable_rep is not None and not cable_rep.get("postable", True):
        raise PostRefused("not posted: the plan was made with the cable simulation placeholder; generate it again "
                          "with the cable allowance entered")
    if ex.has_errors:
        errs = list(ex.errors) + [i.message for i in ex.typed_issues if i.severity == "error" and
                                  i.message not in ex.errors]
        raise PostRefused("not posted, fix first:\n  " + "\n  ".join(errs))
    if ex.unreachable and not allow_unreachable:
        raise PostRefused("not posted: {} samples are unreachable or colliding (see the messages)".format(
            ex.unreachable))
    if not ex.collisions and not allow_no_collisions:
        raise PostRefused("not posted: the plan was made without collision checks. Generate it with collisions on "
                          "(Tesseract), or post it with allow_no_collisions (recorded in the program header)")
    refused, wet = water_gate(station, ex.records, tools)
    if refused:
        raise PostRefused(refused)
    head = ["lithocam post gate: station key {}".format(ex.key[:12]),
            "collision check: {}".format("done (Tesseract)" if ex.collisions else
                                         "NOT done; posted with allow_no_collisions")]
    if wet:
        head.append("coolant: plain {}; wet-only tools {}".format(COOLANT_MEDIUM, ", ".join(wet)))
    # the cell data warnings (studio.cell_limits): no body clearance. Posting is allowed with it; the header says so
    _, un_ = _cell_limits.clearance_settings(getattr(station, "body_clearance", None))
    cw = _cell_limits.cable_warnings(cab_) + ([_cell_limits.warning_text(
        "no_body_clearance", classes=", ".join(un_))] if un_ else [])
    cw += [w for w in (getattr(ex, "cell_warnings", None) or []) if w not in cw]
    head.append(_cell_limits.cable_text(cab_))
    head += ["WARNING: " + w for w in cw]
    if ex.unreachable:
        head.append("WARNING: {} samples unreachable or colliding; posted with allow_unreachable".format(
            ex.unreachable))
    recs = list(ex.records)
    at = 1 if recs and recs[0].kind == "start" else 0
    return recs[:at] + [post.Rec("comment", {"text": t}) for t in head] + recs[at:]


def unknown_payload_tools(records: List[post.Rec]) -> List[str]:
    """Ids of the tool records whose mass is not known (post.payload): KRL and RAPID refuse them unless
    allow_unknown_payload (ruling D10)."""
    out = []
    for r in records:
        if r.kind == "tool" and post.payload(r.data)[0] is None and str(r.data.get("id", "")) not in out:
            out.append(str(r.data.get("id", "")))
    return out


def placeholder_cog_tools(records: List[post.Rec]) -> List[str]:
    """Ids of the tool records whose centre of gravity is a PLACEHOLDER estimate (studio.cog): KRL and RAPID
    refuse them unless allow_placeholder_cog (H2)."""
    out = []
    for r in records:
        if r.kind == "tool" and r.data.get("cog_case") == "placeholder" and post.payload(r.data)[0] is not None                 and str(r.data.get("id", "")) not in out:
            out.append(str(r.data.get("id", "")))
    return out


@dataclass
class Posted:
    """A program written and read back by write_checked."""
    text: str                          # every file joined (what post.write returns)
    files: List[str]                   # one text per program file, main first (post.write_files)
    readback: List[str]                # one line per check, each PASS
    warnings: List[str]
    controller: List[str] = field(default_factory=list)   # the controller-limits lines written into the header


# Cartesian read-back tolerances (write_checked). TEXT: the posted target against the planned pose, the rounding of
# the posts (0.001 mm and 1e-6 rad or 1e-4 deg per number) with margin. FK: the posted target against forward
# kinematics of the planned joints with the TCP the program has in force; adds the TCP rounding and the IK acceptance
# (1e-6 m, 1e-6 rad in Robot.solve_pose), with margin. A wrong TCP or frame is off by millimetres to metres.
READBACK_TEXT_MM, READBACK_TEXT_DEG = 0.002, 0.001
READBACK_FK_MM, READBACK_FK_DEG = 0.01, 0.01


def cartesian_readback(robot: Robot, records: List[post.Rec], text: str, dialect: str, base_frame=None
                       ) -> Tuple[int, List[str], List[str]]:
    """Check every Cartesian target of a posted URScript, KRL or RAPID program (post.read_motions) against the plan:
    the target must equal the record's pose (within READBACK_TEXT_*), and forward kinematics of the record's joints
    with the TCP in force in the program must reach it (within READBACK_FK_*). The second check finds a tool or frame
    the program states wrongly (a linear move under the wrong tool). `base_frame`: the controller base in the robot
    base (URScript). Returns (Cartesian targets checked, text mismatches, FK mismatches), mismatches as text."""
    mot = post.read_motions(text, dialect)
    moves = [r for r in records if r.kind in ("movej", "movel")]
    if len(mot) != len(moves):
        return 0, ["{} motions read back, {} planned".format(len(mot), len(moves))], []
    idx = [k for k, m in enumerate(mot) if m.cartesian]
    if not idx:
        return 0, [], []
    Bi = np.linalg.inv(np.asarray(base_frame, dtype=float)) if base_frame is not None else np.eye(4)
    Q = np.array([moves[k].data["q"] for k in idx], dtype=float)
    F = robot.tcp_many(Q) @ np.linalg.inv(np.asarray(robot.tcp_offset, dtype=float))     # tool0, robot base
    bad_text, bad_fk = [], []
    for j, k in enumerate(idx):
        m, r = mot[k], moves[k]
        if r.data.get("pose") is None:
            bad_text.append("line {}: a Cartesian target for a joint move".format(m.line))
            continue
        d, a = post.pose_error(m.pose, Bi @ np.asarray(r.data["pose"], dtype=float))
        if d > READBACK_TEXT_MM or a > READBACK_TEXT_DEG:
            bad_text.append("line {}: target {:.4f} mm, {:.4f} deg from the planned pose".format(m.line, d, a))
        tcp = m.tcp if m.tcp is not None else np.eye(4)
        d, a = post.pose_error(m.pose, Bi @ F[j] @ tcp)
        if d > READBACK_FK_MM or a > READBACK_FK_DEG:
            bad_fk.append("line {}: the planned joints with the program's TCP reach {:.3f} mm, {:.3f} deg from the "
                          "target".format(m.line, d, a))
    return len(idx), bad_text, bad_fk


def write_checked(station: Station, robot: Robot, records: List[post.Rec], dialect: str, unreachable_ok: int = 0,
                  production: bool = True, **options) -> Posted:
    """Write `records` (gate_records) in a native dialect and read the program back: the joint targets and, with
    the table driven as E1, the table angles must equal the plan, and every Cartesian target must equal the
    planned pose and be reached by the planned joints with the TCP the program has in force (cartesian_readback).
    Refused (PostRefused) on any difference or when the writer refuses (an option or a record it cannot post).
    `unreachable_ok`: FK mismatches tolerated (the unreachable samples of a plan posted with allow_unreachable,
    whose joints are the last IK iterate). `options`: post.write options; the cell's post_options are the
    defaults. The controller profile of the station (lithocam.controller) gives the split limits and naming for KRL
    and RAPID and its state goes into the header: an edited profile without a recorded dry run is refused unless
    allow_unverified_controller; a profile without a line limit posts one file and asks when that file is longer
    than post.MAX_LINES_DEFAULT unless allow_unsplit. `production=False` is the dry run itself (no header, no
    acknowledgement)."""
    from .. import controller
    allow_unv = bool(options.pop("allow_unverified_controller", False))
    allow_unsplit = bool(options.pop("allow_unsplit", False))
    if "krl_generation" in options:
        raise PostRefused("not posted: krl_generation is a station setting (Session.set_generation, Station, "
                          "Controller generation), not a post option: the program header and the dry run package "
                          "state the generation the station is set to")
    try:
        popts, chead = controller.resolve(station, dialect, options, production, allow_unv)
    except controller.ControllerError as e:
        raise PostRefused("not posted: " + str(e)) from None
    opts = dict(post_options(station.robot, dialect), **dict(popts, **options))
    warn = opts.setdefault("warnings", [])
    if chead:
        at = 1 if records and records[0].kind == "start" else 0
        records = list(records[:at]) + [post.Rec("comment", {"text": t}) for t in chead] + list(records[at:])
    try:
        files = post.write_files(records, dialect, **opts)
    except ValueError as e:
        raise PostRefused("not posted ({}): {}".format(dialect, e)) from None
    if production and controller.uses_limits(dialect) and popts.get("max_lines") == 0 and not allow_unsplit:
        longest = max(f.count(chr(10)) for f in files)
        if longest > post.MAX_LINES_DEFAULT[dialect]:
            raise PostRefused("not posted: the program has {} lines in one file and this robot's controller profile "
                              "has no line limit ({}). Set max_lines in the controller profile (Station, Controller) "
                              "or pass allow_unsplit=True to post one file".format(longest, controller.NO_SUGGESTION))
    text = "".join(files)
    lines = []
    back = post.joint_targets(text, dialect)
    want = [x.data["q"] for x in records if x.kind in ("movej", "movel")]
    err = float(np.max(np.abs(np.asarray(back) - np.asarray(want)))) if back and len(back) == len(want) else None
    if len(back) != len(want) or (err is not None and err > 1e-5):
        raise PostRefused("not posted: the posted joint targets do not read back equal to the plan ({} read, {} "
                          "planned{})".format(len(back), len(want), "" if err is None else
                                              ", largest difference {:.2e} rad".format(err)))
    lines.append("joint targets: PASS ({} motions)".format(len(want)))
    want_e1 = [x.data.get("e1") for x in records if x.kind in ("movej", "movel")]
    if any(v is not None for v in want_e1):               # the table is a coordinated axis: E1 reads back too
        got = post.external_axes(text, dialect)
        if len(got) != len(want_e1) or any((g is None) != (w is None) or (g is not None and abs(g - w) > 1e-3)
                                           for g, w in zip(got, want_e1)):
            raise PostRefused("not posted: the posted E1 values do not read back equal to the plan")
        lines.append("E1: PASS ({} values)".format(sum(v is not None for v in got)))
    if dialect in ("urscript", "krl", "rapid"):
        n, bad_text, bad_fk = cartesian_readback(robot, records, text, dialect, opts.get("base_frame"))
        if bad_text:
            raise PostRefused("not posted: {} Cartesian target(s) differ from the planned poses, first: {}".format(
                len(bad_text), bad_text[0]))
        if len(bad_fk) > unreachable_ok:
            raise PostRefused("not posted: {} Cartesian target(s) are not where the planned joints put the TCP the "
                              "program has in force (a wrong tool or frame), first: {}".format(len(bad_fk),
                                                                                              bad_fk[0]))
        lines.append("Cartesian targets: PASS ({} checked against the plan and forward kinematics{})".format(
            n, "; {} unreachable samples off their joints, posted with allow_unreachable".format(len(bad_fk))
            if bad_fk else ""))
    return Posted(text, list(files), lines, list(warn), list(chead))
