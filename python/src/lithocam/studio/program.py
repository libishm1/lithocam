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

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import post
from . import catalog, cell_limits as _cell_limits, cog, spindles
from . import link_limits as _ll, upright as _upright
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
          "irb6700": ("ABB IRB 6700-200/2.60", "irb6700.urdf", "rapid"),
          # Universal_Robots_ROS2_Description 0eb1a86 (cells/make_cells.py UR_E_KIN); URScript post
          "ur20": ("UR20", "ur20.urdf", "urscript"), "ur30": ("UR30", "ur30.urdf", "urscript")}
# Controller base frame in the URDF base_link frame. UR controllers' "base" is base_link turned by pi about z
# (ur_description; Universal_Robots_ROS2_Description urdf/ur_macro.xacro line 413, the same macro for every UR model,
# so the UR20 and UR30 too); KUKA and ABB writers post joint targets only, so their base frame is not needed yet.
CONTROLLER_BASE = {"ur10e": np.diag([-1.0, -1.0, 1.0, 1.0]), "ur20": np.diag([-1.0, -1.0, 1.0, 1.0]),
                   "ur30": np.diag([-1.0, -1.0, 1.0, 1.0])}
# post choices of the URScript writer: the UR20 and UR30 post as the UR10e, with two measured differences (URSim
# 5.26.3, 2026-12-07, lithocam_office record URSIM_UR20_UR30_2026-12-07.md): their movep minimum step
# (post.UR_MOVEP_MIN_STEP_BY_MODEL, 120 um) and every r = 0 cut stop posted as movel (post._ur_stop_movel, finding F4)
POST_OPTIONS = {"ur10e": {"cut_motion": "movep", "blend_mm": 0.5}, "kr120": {}, "kr480_r3330_mt": {},
                "kr500_r2830_mt": {}, "irb6700": {},
                "ur20": {"cut_motion": "movep", "blend_mm": 0.5, "stop_motion": "movel",
                         "movep_min_step_m": post.UR_MOVEP_MIN_STEP_BY_MODEL["ur20"][0]},
                "ur30": {"cut_motion": "movep", "blend_mm": 0.5, "stop_motion": "movel",
                         "movep_min_step_m": post.UR_MOVEP_MIN_STEP_BY_MODEL["ur30"][0]}}
def post_options(robot: str, dialect: str) -> Dict[str, object]:
    """Writer options for a cell: cutting motion, blend and the controller base frame (URScript only); for FANUC TP
    the robot's J2/J3 linkage factor and its source (post_fanuc.J23), when one is sourced."""
    if dialect == "fanuc":
        from .. import post_fanuc
        j = post_fanuc.J23.get(robot)
        return {"fanuc_j23": j[0], "fanuc_j23_source": j[1]} if j else {}
    if dialect != "urscript" or robot not in CONTROLLER_BASE:
        return {}
    return dict(POST_OPTIONS.get(robot, {}), base_frame=CONTROLLER_BASE[robot])


HOME = {"ur10e": [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0], "kr120": [0.0, -1.5708, 1.5708, 0.0, 0.5, 0.0],
        "kr480_r3330_mt": [0.0, -1.5708, 1.5708, 0.0, 0.5, 0.0], "kr500_r2830_mt": [0.0, -1.5708, 1.5708, 0.0, 0.5, 0.0],
        # IRB 6700 zero pose: upper arm vertical, forearm horizontal; wrist bent 30 degrees (flange 2.1 m up)
        "irb6700": [0.0, 0.0, 0.0, 0.0, 0.5236, 0.0],
        # UR20 and UR30: the UR10e's home joint values (same joint layout and zero); inside their limits
        "ur20": [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0], "ur30": [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]}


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


_LIMITS_RAD: Dict[str, tuple] = {}


def _home_rad(h, dof: int, robot) -> Optional[np.ndarray]:
    """A home entry {"joints_deg": [...]} in radians, or None: not a flat list of dof real numbers (a bool, text, a
    nested list is not one), not finite, or outside the axis limits of `robot` (a Robot, or a robot key)."""
    v = h.get("joints_deg") if isinstance(h, dict) else None
    if isinstance(v, np.ndarray):
        if v.ndim != 1 or v.dtype.kind not in "iuf":
            return None
        v = v.tolist()
    if not isinstance(v, (list, tuple)) or len(v) != dof or not all(
            isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_)) for x in v):
        return None
    a = np.radians(np.asarray(v, float))
    if not np.all(np.isfinite(a)):
        return None
    if isinstance(robot, str):
        if robot not in _LIMITS_RAD:
            try:
                rb = load_robot(robot)
                _LIMITS_RAD[robot] = (np.asarray(rb.lower, float), np.asarray(rb.upper, float))
            except (KeyError, OSError, ValueError):
                _LIMITS_RAD[robot] = None
        lim = _LIMITS_RAD[robot]
    else:
        lim = (np.asarray(robot.lower, float), np.asarray(robot.upper, float)) if robot is not None else None
    if lim is None or len(lim[0]) != dof:
        return None                                    # the limits are not known: not proven inside (fail closed)
    if np.any(a < lim[0] - 1e-9) or np.any(a > lim[1] + 1e-9):
        return None
    return a


@dataclass
class Program:
    name: str = "Program1"
    steps: List[Step] = field(default_factory=list)
    # the user's explicit option (studio.config_split, owner 2026-12-06): when the cuts need more than one arm
    # configuration, plan the job as one program per configuration (never automatic: False = refused with the
    # suggestion to split)
    split_at_config_change: bool = False


# station file keys that are text for people, kept out of the Station (Station.from_json); and keys naming an
# external axis lithocam does not model, refused when a file holds them
STATION_TEXT_KEYS = ("title", "note", "notes", "description", "comment")
STATION_AXIS_KEYS = ("rail", "rails", "track", "gantry", "positioner", "positioners", "linear_axis", "linear_axes",
                     "external_axes", "external_axis", "ext_axes", "axes", "e2", "e3", "e4", "e5", "e6")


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
    # a two-axis tilt-turn positioner as external axes E1 (tilt) and E2 (turn), beside the one-axis turntable (use one):
    # {"model": "KP2-HV2600 HW" | "DKP750-2 HW", "pose": {"xyz_mm", "yaw_deg", "example"} (None = the EXAMPLE pose),
    # "driven": "e1e2", "energy_supply": True (default: with the energy supply system, the narrower A2 range; False = the
    # range without it), "cable": {"tilt": A, "turn": A} (studio.positioner_plan), "load": {"density_kg_m3",
    # "fixture_mass_kg", "fixture_thickness_mm", "tilt_deg"}}
    # (lithocam.positioner, studio.load_check; density and fixture have no default). None = no positioner.
    positioner: Optional[Dict[str, object]] = None
    # the role of each external axis the posted programs write (station_axes, lithocam.post.AXIS_ROLES; positioner fix 5):
    # {"e1": "turntable" | "positioner_tilt", "e2": "positioner_turn" | "extruder"}. A positioner and a turntable driven
    # "e1" declare theirs (station_axes derives them); state here what they do not, e.g. {"e2": "extruder"} for a printing
    # extruder driven as E2. None = nothing stated: a program that writes an undeclared axis is refused, never guessed
    axes: Optional[Dict[str, str]] = None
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
    # the least gap the cutting part keeps from the stone present on a roughing step's non-cutting moves (its lead-in
    # start, retract end, the joint and linear moves and links into and out of it; studio.statue_ops.cutter_clearance,
    # O61), mm: a number or {"mm": number, "note": text}. None = not set: 0 mm (contact only) and a warning
    rough_cutter_clearance: Optional[object] = None
    # the largest tilt (deg) of the tool axis about the tool tip at a roughing step's end when no spin or posture keeps
    # the link clearance there (studio.statue_ops.tilt_step_ends, owner 2026-12-02). None = not set: no tilt (such an
    # end is trimmed and its cuts left out as trimmed_near_miss)
    end_tilt_max_deg: Optional[float] = None
    # the last program of this station that is posted as robot code (owner 2026-12-02: a statue job may stop machining
    # after roughing or finishing and leave the rest to hand carving). Every program is still planned and simulated;
    # the programs after the named one are simulated only and refused at the post gate (machine_until_status).
    # None = every program is machined and posted. An unknown program name is an error
    machine_until: Optional[str] = None
    # tool changes (studio.toolchange, owner plan 2026-12-02): {"mode": "manual", "change_pose": "home" | {"joints":
    # [deg]} | {"target": name}, "measure": "manual", "length_tolerance_mm", "time_s", "note"}; job data, no defaults.
    # None = as before (a tool_change record only, no change pose, no length entry)
    tool_change: Optional[Dict[str, object]] = None
    # the load the robot carries with a wire tool on the bow saw (studio.cog.wire_payload, owner 2026-12-02): {"tool":
    # wire tool id, "mass_kg", "cog_mm": [x, y, z] in tool0, "inertia_kgm2": 3x3 about the centre of gravity (optional),
    # "note"}; job data, no default. None = the load is not known (KRL and RAPID refuse the payload, a manual change to
    # the wire tool is TOOLCHANGE_MISSING_TOOL_DATA)
    wire_load: Optional[Dict[str, object]] = None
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
    # the most rounds the one-button roughing closure (studio.rough_closure.close_loop, Session.plan_closed) runs for
    # this job; job data, no default. None = the closure derives a budget from the chain (its levels) and says so
    close_rounds: Optional[int] = None
    # the tool-upright rule (studio.upright, owner 2026-12-05): the safe plane (work frame z, mm) the linear links of a
    # milling tool rise to, and the linear approach and retract along the tool axis (mm). A number or {"mm": number,
    # "note": text}; a step's own safe_height_mm / approach_mm wins. Job data, no default: None = not entered (a joint
    # move that breaks the rule cannot be replaced; a machine post of a milling program is refused)
    safe_height_mm: Optional[object] = None
    approach_mm: Optional[object] = None
    # link-move limits of the cell (studio.link_limits, owner 2026-12-05): {"joint_speed_pct" or "joint_speed_deg_s",
    # "max_travel_deg", "note"}. Job data, no default: None = a machine post is refused (SIMULATION ONLY)
    link_limits: Optional[Dict[str, object]] = None
    # the controlled unwind (studio.link_limits): {"pose_deg": the cell's taught unwind pose, "spindle_rundown_s",
    # "note"}. Job data, no default: None = an unwind cannot be planned (a free unwind is refused at the post gate)
    unwind: Optional[Dict[str, object]] = None
    # the cell's enclosure (studio.enclosure, owner plan 2026-12-05): solid bodies with their own clearance, keep-in
    # and keep-out zones on the controller's tool model, the near-miss band. Job data, no defaults; None = none
    enclosure: Optional[Dict[str, object]] = None
    # the tool-direction limits (studio.enclosure): the cell's cone, a mirrored controller cone, and the owner's
    # explicit turning off of the tool-upright rule with its reason. None = the rule alone
    tool_direction: Optional[Dict[str, object]] = None

    # the cell's home pose (owner 2026-12-06: home in the work configuration): {"joints_deg": [deg per axis], "note"},
    # entered or taught (a target's joints), in the arm configuration the program cuts in. Job data, no default:
    # None = a program starts and ends where its steps say (the planner assumes the robot's own HOME before the first
    # move, as before), and a tool change to "home" is refused with this field named
    home: Optional[Dict[str, object]] = None
    # one home per arm configuration (studio.config_split, owner 2026-12-06): {"<branch code>": {"joints_deg", "note"}},
    # entered or taught; a split job needs one for each configuration its programs run in. No default
    homes: Optional[Dict[str, Dict[str, object]]] = None
    # the cell setup record (studio.cell_setup, owner plan 2026-12-05): {"name", "file" (the .lcc.json), "starters":
    # {item: {"accepted", "value"}}}. Not None: the readiness checklist gates this station's machine posts. None = no
    # cell setup (every other gate check runs as before). Not in the plan key
    cell_setup: Optional[Dict[str, object]] = None
    # what the cell's controller holds for the post (Cell setup page, .lcc.json; cell_post_options): "routines" {name:
    # [argument types]} the call steps and templates may name (paged posts round 8: a declared list, no default names),
    # "fanuc_uframe" / "fanuc_utool" the FANUC frame numbers. Entered for the cell; no default. Options given to a post
    # override them for that post
    cell_post: Optional[Dict[str, object]] = None

    def home_for(self, robot, code: int) -> Optional[np.ndarray]:
        """The home of arm configuration `code` (rad): Station.homes[code], else Station.home when it is in that
        configuration; None when the cell has none (the caller names the field)."""
        from .posture import classify_code
        h = (self.homes or {}).get(str(int(code))) if isinstance(self.homes, dict) else None
        if h is not None:
            # an entered home of this configuration that does not read (round 6: bools, text, a table, a value
            # outside the axis limits were taken) or is in another configuration: none (the caller names the field)
            a = _home_rad(h, robot.dof, robot)
            return a if a is not None and int(classify_code(robot, a[None])[0]) == int(code) else None
        a = self.home_joints(robot.dof, robot)
        if a is not None and int(classify_code(robot, a[None])[0]) == int(code):
            return a
        return None

    def home_joints(self, dof: int = 6, robot=None) -> Optional[np.ndarray]:
        """The home pose in radians (Station.home), or None when it is not entered or does not read as dof numbers
        inside the axis limits (round 6: bools, text and tables are refused; the limits of `robot`, else of the
        station's robot)."""
        return _home_rad(self.home, dof, robot if robot is not None else self.robot)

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
        check_step_params(st)            # a step of 0 in the file never ends its passes: refused at open
        for k in ("part_path", "ruled_path", "tool_library", "cell_io", "end_effector"):
            v = getattr(st, k)
            if v and "${LITHOCAM_DATA}" in v:          # the user data cache (lithocam.statue.cache_dir)
                from ..statue import expand_data_path
                v = expand_data_path(v)
                setattr(st, k, v)
            if v and v != "default" and not Path(v).is_absolute():
                setattr(st, k, str((path.parent / v).resolve()))
        # the mesh files of fixtures and enclosure bodies, relative to the station file like part_path (until
        # 2026-12-07 they were opened, and hashed for the plan key, relative to the working folder)
        encl = st.enclosure.get("bodies") if isinstance(st.enclosure, dict) else None
        for b in list(st.fixtures or []) + list(encl if isinstance(encl, list) else []):
            m = b.get("mesh") if isinstance(b, dict) else None
            if isinstance(m, str) and m.strip() and not Path(m).is_absolute():
                b["mesh"] = str((path.parent / m).resolve())
        return st

    @staticmethod
    def from_json(text: str) -> "Station":
        d = json.loads(text)
        from dataclasses import fields as _fields
        # every Program field the file holds (round 6: split_at_config_change was dropped on reload, True became False)
        pk = {f.name for f in _fields(Program)} - {"name", "steps"}
        progs = [Program(p["name"], [Step(**s) for s in p["steps"]], **{k: v for k, v in p.items() if k in pk})
                 for p in d.pop("programs", [])]
        known = {f.name for f in _fields(Station)}
        unknown = sorted(k for k in d if k not in known and k not in STATION_TEXT_KEYS)
        # a key naming an external axis lithocam does not model (a rail, a positioner) is refused, never dropped: the
        # cell would be planned and checked without it (until 2026-12-07 it was dropped silently). With an enclosure
        # or a tool-direction limit every unknown key is refused: those checks hold only on the cell as modelled
        axis_keys = [k for k in unknown if k.lower() in STATION_AXIS_KEYS]
        if axis_keys or (unknown and (d.get("enclosure") or d.get("tool_direction"))):
            raise ValueError("station: unknown key(s) {} not modelled by lithocam ({}); remove them or describe the "
                             "cell with the station's own fields".format(", ".join(repr(k) for k in (
                                 axis_keys or unknown)), "external axes are one turntable driven as E1" if axis_keys
                                 else "the enclosure and tool-direction checks hold only on the modelled cell"))
        st = Station(**{k: v for k, v in d.items() if k in known})   # extra keys (a title for menus) are kept out
        st.programs = progs or [Program()]
        why = positioner_model_problem(st.positioner)
        if why:
            raise ValueError("station: " + why)
        return st


def positioner_model_problem(pos) -> Optional[str]:
    """None when `pos` is no positioner (None) or names a known positioner model (lithocam.positioner.load), else the
    reason naming the field. Until 2026-12-07 a positioner entry without a known model loaded silently and raised a
    raw KeyError later (station_axes, the plan, the post)."""
    if pos is None:
        return None
    from .. import positioner as pz
    if not isinstance(pos, dict):
        return "positioner must be an object with a 'model' (known: {}), not {}".format(
            ", ".join(pz.models()), type(pos).__name__)
    m = pos.get("model")
    if not isinstance(m, str) or not m.strip():
        return "positioner.model is not entered (known: {})".format(", ".join(pz.models()))
    try:
        pz.load(m)
    except KeyError:
        return "positioner.model {!r} is no known positioner (known: {})".format(m, ", ".join(pz.models()))
    return None


class StepParamError(ValueError):
    """A step parameter (catalog.STEP_PARAMS) not finite and over 0: the program, step and field are named."""


def check_step_params(station: "Station", programs=None) -> None:
    """Raise StepParamError for the first step parameter of the station's programs (or of `programs`) that is not
    finite and over 0 (0 only where the parameter states it; catalog.step_param_error). Only the values set on a step
    are checked: the defaults of 0 that are not an automatic value (tap pitch, rest step-down) are refused by their own
    step when it runs."""
    for prog in (station.programs if programs is None else programs):
        for i, st in enumerate(prog.steps):
            spec = catalog.BY_ID.get(st.kind)
            if spec is None:
                continue
            for k, v in dict(st.params or {}).items():
                err = catalog.step_param_error(spec, k, v)
                if err:
                    raise StepParamError("program '{}', step {}: {}".format(prog.name, i + 1, err))


def load_robot(name: str) -> Robot:
    r = load_urdf(CELLS / ROBOTS[name][1])
    # UR20/UR30: UR's own meshes for display when the user fetched them (tools/fetch_ur_meshes.py, SHA-256 checked);
    # otherwise the cell's own shapes are drawn. Collision checks use the cell's shapes either way.
    from .. import ur_meshes
    ur_meshes.apply_display(r, name)
    return r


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


def station_axes(station: "Station") -> Dict[str, str]:
    """The declared role of each external axis of the station (lithocam.post.AXIS_ROLES), never guessed from the values a
    program writes: a positioner's model with a tilt and a turn axis declares E1 "positioner_tilt" and E2
    "positioner_turn"; else a turntable driven "e1" declares E1 "turntable"; Station.axes states the rest (the printing
    extruder: {"e2": "extruder"}). A Station.axes entry that is not valid, or that differs from what the positioner or
    the turntable declares, raises ValueError naming the field."""
    derived: Dict[str, str] = {}
    pos = getattr(station, "positioner", None)
    if pos:
        from .. import positioner as pz
        desc = pz.load(pos["model"])
        if desc.get("tilt_axis") and desc.get("turn_axis"):
            derived = {"e1": "positioner_tilt", "e2": "positioner_turn"}
    elif station.turntable is not None and table_settings(station.turntable)["driven"] == "e1":
        derived = {"e1": "turntable"}
    stated = getattr(station, "axes", None)
    bad = post.axis_role_problems(stated, "Station.axes")
    if bad:
        raise ValueError("; ".join(bad))
    for k, v in (stated or {}).items():
        if k in derived and derived[k] != v:
            raise ValueError("Station.axes.{} = {!r}, but the station's {} makes {} the {!r} axis".format(
                k, v, "positioner model" if pos else "turntable (driven e1)", k.upper(), derived[k]))
    out = dict(derived, **(stated or {}))
    bad = post.axis_role_problems(out, "Station.axes")
    if bad:
        raise ValueError("; ".join(bad))
    return out
def _finite_number(v) -> bool:
    """A finite int or float (numpy included), not a bool."""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        return False
    return math.isfinite(float(v))


def _not_a_number(x) -> bool:
    return isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating))


def number_array(v) -> Optional[np.ndarray]:
    """`v` (a joint list or a pose matrix) as a float array when every element is an int or a float (numpy included);
    None when one is a bool, a text or anything else, or the shape is ragged. True is not 1 rad, "45" is not a
    number: never converted (audit 2026-12-05 round 3). Finiteness is the caller's check."""
    try:
        raw = np.asarray(v, dtype=object).ravel()
    except (TypeError, ValueError):
        return None
    if raw.size == 0 or any(_not_a_number(x) for x in raw):
        return None
    return np.asarray(v, dtype=float)


def older_program_note(path, name: str = "") -> str:
    """What a refused post says about older files it leaves alone (owner 2026-12-05: never delete the user's files):
    the file at `path` and the numbered part files beside it (<stem>_p<k> and <name>_p<k> with the same suffix, the
    names a split program's parts are written under). "" when there is none."""
    if not path:
        return ""
    import datetime
    import re
    p = Path(path)
    found = [p] if p.is_file() else []
    prog = "".join(c if c.isalnum() else "_" for c in str(name or ""))
    for stem in dict.fromkeys(s for s in (p.stem, prog) if s):
        if not p.parent.is_dir():
            break
        for q in sorted(p.parent.iterdir()):
            if q.is_file() and q.suffix.lower() == p.suffix.lower() and q not in found and \
                    re.fullmatch(re.escape(stem) + r"_p\d+", q.stem):
                found.append(q)
    if not found:
        return ""
    return "Nothing was written. " + " ".join(
        "An older program from {} is still at {}; it does not match this plan.".format(
            datetime.datetime.fromtimestamp(q.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"), q) for q in found)


def table_type_errors(turntable) -> List[str]:
    """The "turntable E1:" errors of the entered table values, checked by type before any is read: the table is a
    dict, its E1 speed and step are finite numbers (never a bool: True is not 1 deg), its travel is [low, high] of
    finite numbers. [] when every entered value has its type (an unset value is a placeholder: table_e1_missing)."""
    if not isinstance(turntable, dict):
        return ["turntable E1: the turntable {!r} refused: it is a dict of the table values".format(turntable)]
    bad = ["{} {!r}".format(k, turntable[k]) for k in ("e1_speed_deg_s", "e1_max_step_deg")
           if turntable.get(k) is not None and not _finite_number(turntable[k])]
    lim = turntable.get("e1_limits_deg")
    if lim is not None and not (isinstance(lim, (list, tuple)) and len(lim) == 2 and
                                all(_finite_number(v) for v in lim)):
        bad.append("e1_limits_deg {!r}".format(lim))
    if bad:
        return ["turntable E1: {} refused: each E1 value must be a finite number (a bool is not a number; the travel "
                "is [low, high] in deg)".format(", ".join(bad))]
    return []


def table_joint_missing(table_mode: str, backend) -> bool:
    """True when the table is driven as E1 but the collision backend's cell has no single table joint (positioner fix
    11/12: planner.ext_axes decides, never the table_axis flag alone; refused flags count as missing): the part is then
    checked at each setup's angle only, and expand warns."""
    if table_mode != "e1" or backend is None or not getattr(backend, "checks_collision", False):
        return False
    from .planner import ext_axes
    return ext_axes(backend)[0] != 1


def check_table(station: "Station") -> Tuple[str, List[str], List[str]]:
    """(mode used, errors, warnings) for the station's turntable. The mode used is "" without a turntable. A mode the
    cell cannot run is an error (posting is refused) and the expansion goes on in operator mode."""
    if station.turntable is None:
        return "", [], []
    # the entered values are checked by type before any is read (audit 2026-12-05): a text, a bool, a NaN or a travel
    # that is not two numbers is refused with a reason, never raised as a raw ValueError or TypeError
    bad = table_type_errors(station.turntable)
    if bad:
        return "operator", bad, []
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


def cut_run_issues(station, records, robot, tools) -> List["Issue"]:
    """CUT_RUN_TWIST warnings (studio.post_validator.cut_run_twists): one per cutting run whose summed wrist turn is
    over 360 deg (owner 2026-12-06)."""
    from . import post_validator as _pv_c
    if robot.dof != 6:
        return []
    return [Issue("CUT_RUN_TWIST", "warning", None, _pv_c.cut_run_text(w), w["deg"], _pv_c.CUT_RUN_WARN_DEG)
            for w in _pv_c.cut_run_twists(station, records, robot, tools)]


def _window_bad(robot: Robot, Q) -> np.ndarray:
    """Per joint row: outside the wrist turn window the robot carries (studio.posture.limited_robot: the window as
    joint limits, the combined limit on axis 4 + axis 6 as robot.wrist_sum), exactly (1e-9 rad)."""
    from .posture import outside_window
    return outside_window(np.asarray(Q, float).reshape(-1, robot.dof), np.asarray(robot.lower, float),
                          np.asarray(robot.upper, float), getattr(robot, "wrist_sum", None) if robot.dof == 6 else None)


def _wrist_flip(qa, qb) -> bool:
    from .link_limits import wrist_flip
    return bool(wrist_flip(qa, qb))


def _pick_spin(robot: Robot, q, s_prev: float, cands):
    """The spin solution a sample takes (no collision backend): of `cands` [(joints, spin)], those inside the wrist
    window (_window_bad) and in the arm and wrist configuration of q (round 6: a rapid into a feed took a 172 deg
    axis 5 jump with a configuration flip), the least wrist twist (studio.post_validator.wrist_step; then the least
    axis 5 turn) first, then the spin nearest s_prev. (joints, spin), or None when none is inside."""
    from .link_limits import wrist_flip
    from .post_validator import wrist_step
    from .posture import classify_code
    q = np.asarray(q, float)
    best = None
    cands = [(np.asarray(qq, float), s) for qq, s in cands]
    if not cands:
        return None
    inside = ~_window_bad(robot, np.array([c[0] for c in cands]))
    codes = classify_code(robot, np.vstack([q[None]] + [c[0][None] for c in cands])) if robot.dof == 6 else None
    for n, (qq, s) in enumerate(cands):
        if not inside[n]:
            continue
        if robot.dof == 6:
            # the configuration kept: the wrist (sign of axis 5) and, where the closed form names it, the arm
            if wrist_flip(q, qq) or (codes[0] >= 0 and codes[n + 1] >= 0 and codes[0] != codes[n + 1]):
                continue
            cost = (float(np.max(wrist_step(q, qq))), abs(float(qq[4] - q[4])),
                    abs(math.remainder(s - s_prev, 2 * math.pi)))
        else:
            cost = (0.0, 0.0, abs(math.remainder(s - s_prev, 2 * math.pi)))
        if best is None or cost < best[0]:
            best = (cost, qq, s)
    return None if best is None else (best[1], best[2])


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
    # the start of the step's search: spin 0 solved from q only when it lies inside the wrist window (round 6: an
    # out-of-window spin-0 solution replaced the joints the robot stands at)
    q0_, ok = solve_start(robot, tool_pose(wk, m0[1], m0[2] if len(m0) > 2 else None, 0.0), q)
    if ok and not bool(_window_bad(robot, np.asarray(q0_, float)[None])[0]) and \
            not _leaves_config(robot, wk, m0, spins, q, q0_):
        q = q0_
    prev_kind = "rapid"
    # with a closed form every (move, spin) pose is solved in batches up front; bank.solve(k, c, q) is then
    # solve_pose of that pose from q (and solve_start adds nothing: the closed form already searched every branch)
    from .posture import classify_code
    sidx = {s: c for c, s in enumerate(spins)}
    bank = _move_bank(robot, wk, rmoves, lambda k0, k1: np.tile(np.asarray(spins, float), (k1 - k0, 1)))
    # the wrist turn window in force (studio.posture.limited_robot: the window as joint limits and the combined limit
    # on axis 4 + axis 6): every spin is tried and only a solution inside it is taken, the least wrist twist first
    # (studio.post_validator.wrist_step), then the spin nearest the last; a point with none inside is marked, never
    # posted. Until 2026-12-06 the first of the 4 spins nearest the last one was taken and the window was checked
    # only after the step (the dome's 5-axis surfacing without collisions: 156 samples outside it, an error)
    for km, m in enumerate(rmoves):
        order = sorted(spins, key=lambda s: abs(math.remainder(s - s_prev, 2 * math.pi)))
        free = m[0] != "feed" or prev_kind != "feed"       # moves into or out of a cut are joint moves
        cands_w = []
        # the configuration of the joints the sample is solved from (round 7: the bank's nearest branch of the other
        # configuration hid the same-configuration one, which _pick_spin then could not take)
        code_q = int(classify_code(robot, np.asarray(q, float)[None])[0]) if (bank is not None and robot.dof == 6) \
            else None
        for s in order:
            if bank is not None:
                qq, ok = bank.solve(km, sidx[s], q, code=code_q)
            else:
                T = tool_pose(wk, m[1], m[2] if len(m) > 2 else None, s)
                qq, ok = robot.solve_pose(T, q)
                if not ok and free:
                    qq, ok = solve_start(robot, T, q, tries=8)
            if not (ok and (free or float(np.max(np.abs(qq - q))) < math.radians(20))):
                continue
            cands_w.append((np.asarray(qq, float), s))
        best = _pick_spin(robot, q, s_prev, cands_w)
        prev_kind = m[0]
        if best is None:
            # no solution inside the window: the point is marked not reached and the joints stay where they are
            # (inside the window). Round 6: they moved on to the nearest solution, out of the window, and those
            # joints were posted with the not-reached record (allow_unreachable), past every check of the window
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


def _cfg_code(robot: Robot, q) -> int:
    """The closed-form branch code of q (studio.posture.classify_code), -1 when not known."""
    if robot.dof != 6:
        return -1
    from .posture import classify_code
    return int(classify_code(robot, np.asarray(q, float)[None])[0])


def _first_choices(robot: Robot, wk, m, spins_, q) -> list:
    """The first move m of a step in the configuration of q, the joints the step starts from: [(wrist turn deg,
    spin index, joints)] over the spins `spins_`, each solution in q's branch code at the wind nearest q
    (same_config), inside the wrist window; the turns under UNWIND_DEG first, then the least turn, then the spin."""
    from .cell_limits import UNWIND_DEG
    from .post_validator import wrist_step
    out = []
    q = np.asarray(q, float)
    for c, s in enumerate(spins_):
        qq = same_config(robot, tool_pose(wk, m[1], m[2] if len(m) > 2 else None, s), q)
        if qq is None or bool(_window_bad(robot, qq[None])[0]):
            continue
        out.append((float(np.max(wrist_step(q, qq))), c, qq))
    return sorted(out, key=lambda r: (r[0] >= UNWIND_DEG - 1e-6, r[0], r[1]))


def _leaves_config(robot: Robot, wk, m0, spins_, q, q0) -> bool:
    """The nearest start q0 of a step's first move m0 is in another configuration than q (both codes known) while the
    move has a solution in q's configuration inside the wrist window (_first_choices): the step should start there
    (2026-12-07: a program runs in one arm configuration; the move from q into q0 is refused by the gates)."""
    if not START_POSTED["on"]:
        return False                    # no posted pose before the step: its first move may start anywhere
    a, b = _cfg_code(robot, q), _cfg_code(robot, q0)
    if a < 0 or b < 0 or a == b:
        return False
    return bool(_first_choices(robot, wk, m0, spins_, q))


def _solve_tracks_dls(robot: Robot, wk, rmoves, q, track):
    """Damped least squares along spin tracks for moves posted as linear moves: only the first move may pick any
    configuration; every later move must follow from the one before within 20 degrees per joint, else it is marked
    not ok (the joints move on with the nearest solution so the next points are judged from there)."""
    ns = len(track[0])
    qs, oks, chosen = [], [], []
    c_prev = 0
    m0 = rmoves[0]
    # the start only inside the wrist window (round 8: an out-of-window start replaced the joints and was emitted on
    # a missed first sample)
    q0_, ok = solve_start(robot, tool_pose(wk, m0[1], m0[2] if len(m0) > 2 else None, track[0][0]), q)
    q0_ = _centre_winds(robot, q0_)
    # the first move keeps the configuration of the joints the step starts from when it can (2026-12-07: a program
    # runs in one arm configuration; until then the first move took any configuration and the move into it was
    # refused by the gates)
    keep_ = _leaves_config(robot, wk, m0, track[0], q, q0_)
    code_in = int(_cfg_code(robot, q)) if keep_ else None
    if ok and not bool(_window_bad(robot, np.asarray(q0_, float)[None])[0]) and not keep_:
        q = q0_
    q = np.asarray(q, float)
    bank = _move_bank(robot, wk, rmoves, lambda k0, k1: np.asarray(track[k0:k1], dtype=float))
    from .posture import classify_code
    for k_, m in enumerate(rmoves):
        # every track, the nearest first (round 6: only the 4 nearest; one inside the window may lie further)
        order = sorted(range(ns), key=lambda c: min((c - c_prev) % ns, (c_prev - c) % ns))
        ax = m[2] if len(m) > 2 else None
        best = None
        # after the first move: the configuration of q only (round 8: the bank's nearest branch of another
        # configuration hid the same-configuration solution)
        code_q = int(classify_code(robot, np.asarray(q, float)[None])[0]) \
            if (bank is not None and k_ > 0 and robot.dof == 6) else None
        if k_ == 0 and code_in is not None:
            # the first move in the start's configuration: of every track, the least wrist turn from the start
            fc_ = _first_choices(robot, wk, m, track[0], q)
            if fc_:
                best = (fc_[0][2], fc_[0][1])
                order = []
        for c in order:
            if bank is not None:                          # solve_pose from q, solved in batches up front
                qq, ok = bank.solve(k_, c, q, code=code_q)
            else:
                T = tool_pose(wk, m[1], ax, track[k_][c])
                qq, ok = robot.solve_pose(T, q)
                if not ok and k_ == 0:
                    qq, ok = solve_start(robot, T, q, tries=8)
            if ok and k_ == 0:
                qq = _centre_winds(robot, qq)
            # inside the wrist window only (round 6: this path took the first of 4 spins with no window check)
            # and never a wrist flip from the move before (round 7: axis 5 -4 -> +4 deg passed here)
            if ok and (k_ == 0 or (float(np.max(np.abs(qq - q))) < math.radians(20) and
                                   not (robot.dof == 6 and _wrist_flip(q, qq)))) and \
                    not bool(_window_bad(robot, np.asarray(qq, float)[None])[0]):
                best = (qq, c)
                break
        if best is None:
            # not reached: the joints stay where they are, inside the window (never moved on outside it)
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
    # "" = the program is posted; else the text "simulated only, not posted (machine_until = X): left for hand
    # finishing" (Station.machine_until): the post gate refuses it
    simulated_only: str = ""
    # "prove" (default, the only mode that posts) or "inspect" (studio.inspect_mode: failing samples kept and marked,
    # never posted); `inspect` holds the marks of an INSPECT plan (None in PROVE)
    mode: str = "prove"
    inspect: Optional[List[dict]] = None
    # sha256 of the input files the plan read (inputs_digest), taken when it was made; "" = not recorded (a replay,
    # an old result): the post gate then takes it at the post and says so in the header
    inputs_digest: str = ""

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


def machine_until_status(station: "Station", program: "Program") -> Tuple[str, str]:
    """(state, text) of Station.machine_until for `program`: "" with no text when the field is absent or the
    program is machined; "simulated_only" for a program after the named one; "unknown" when the name is not a
    program of the station."""
    mu = getattr(station, "machine_until", None)
    if mu in (None, ""):
        return "", ""
    names = [p.name for p in station.programs]
    if mu not in names:
        return "unknown", ("machine_until = '{}' is not a program of this station. Programs: {}".format(
            mu, ", ".join(names) or "(none)"))
    if program.name in names and names.index(program.name) > names.index(mu):
        return "simulated_only", ("simulated only, not posted (machine_until = {}): left for hand "
                                  "finishing".format(mu))
    return "", ""


def is_wire_tool(tool) -> bool:
    """A diamond wire or multi-wire saw: it runs on the cell's bow saw, its TCP is tool0."""
    from .core import lc
    return getattr(tool, "kind", None) in (lc.ToolKind.DiamondWire, lc.ToolKind.MultiWireSaw)


def wire_radius_mm(tool) -> Optional[float]:
    """The wire's radius (mm) from the tool's stated diameter; None unless that diameter is a finite number above 0
    (no default wire size, review R6: 0, a negative, NaN or an infinite diameter is no wire size; nor is a bool or a
    text, which float() would read as 1.0 or a number)."""
    raw = getattr(tool, "diameter", None)
    if isinstance(raw, (bool, np.bool_, str, bytes)):
        return None
    try:
        d = float(raw)
    except (TypeError, ValueError):
        return None
    return d / 2.0 if math.isfinite(d) and d > 0.0 else None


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


START_SPINS = 12        # planning preference: spins about the tool axis tried for a 3-axis step's start (30 deg apart)
# whether the step being planned starts from a posted pose (set by expand per step; True elsewhere): only then is
# the configuration of the joints before a step kept for its first cut (a program's first motion may start anywhere)
START_POSTED = {"on": True}


def start_branch(robot: Robot, first: np.ndarray, q_now: Sequence[float]) -> Tuple[np.ndarray, bool, float]:
    """The start of a 3-axis step (tool along the work z, a spindle tool: it cuts the same at every spin about its
    axis): (joints, found, spin rad). The nearest solution of `first` (solve_start) when it keeps q_now's arm
    configuration (closed-form branch code), or when the step does not start from a posted pose (START_POSTED).
    Otherwise the solution in q_now's configuration, over START_SPINS spins of `first` about the tool axis, inside the
    joint limits and the wrist turn window the robot carries: a wrist turn (post_validator.wrist_step) under
    UNWIND_DEG first, then the least turn, then the smaller spin. None such: the nearest solution, spin 0 (as before
    2026-12-07; the gates refuse its configuration change).

    Why (2026-12-07): the start was the Euclidean nearest solution at spin 0 only. A home whose configuration cannot
    reach the spin-0 pose inside the wrist window (the UR10e dome raster: code 7 at q4 + q6 = -220 deg) got a start
    in another configuration, 219 deg of wrist turn away, which the link and post gates refuse (a program runs in one
    arm configuration; a free move never unwinds the wrist)."""
    q_now = np.asarray(q_now, dtype=float)
    q0, ok0 = solve_start(robot, first, q_now)
    from .cell_limits import UNWIND_DEG
    from .post_validator import wrist_step
    if not START_POSTED["on"] or same_config(robot, first, q_now, code_only=True) is None:
        return q0, ok0, 0.0             # no posted pose before the step, no closed form or q_now's code unknown

    def twist(q):
        return float(np.max(wrist_step(q_now, q)))
    if ok0 and same_config(robot, None, q_now, q_other=q0):
        # the configuration kept: as before, also when the wrist turns UNWIND_DEG or more (the controlled unwind plans
        # that move, or the gates refuse it)
        return q0, ok0, 0.0
    best = None
    for k in range(START_SPINS):
        s = 2 * math.pi * k / START_SPINS
        s = s - 2 * math.pi if s > math.pi + 1e-12 else s           # 0, 30, ..., 180, -150, ..., -30 deg
        T = first if k == 0 else first.copy()
        if k:
            T[:3, :3] = T[:3, :3] @ axis_angle(np.array([0.0, 0.0, 1.0]), s)
        q = same_config(robot, T, q_now)
        if q is None:
            continue
        tw = twist(q)
        # under UNWIND_DEG first; else the least turn (an unwind the expansion plans as the controlled unwind, or
        # refuses), still better than another configuration, which no move of a program may change
        key = (tw >= UNWIND_DEG - 1e-6, tw, abs(s))
        if best is None or key < best[0]:
            best = (key, q, s)
    if best is None:
        return q0, ok0, 0.0
    return best[1], True, float(best[2])


def same_config(robot: Robot, T, q_ref: Sequence[float], code_only: bool = False, q_other=None):
    """The in-limit solution of the TCP pose T in the closed-form branch code (arm configuration and wrist branch,
    studio.analytic_ik) of q_ref, each joint at the wind nearest q_ref (inside the robot's joint limits and the wrist
    turn window it carries), or None: no closed form, q_ref's code not known, or no such solution.
    code_only: q_ref's code (int) or None. q_other: whether q_other has q_ref's code (bool; T not read)."""
    from . import analytic_ik
    from .posture import classify_code
    ik = analytic_ik.for_robot(robot) if robot.dof == 6 else None
    if ik is None:
        return None if q_other is None else False
    q_ref = np.asarray(q_ref, dtype=float)
    if q_other is not None:
        c = classify_code(robot, np.vstack([q_ref, np.asarray(q_other, float)]))
        return bool(c[0] >= 0 and c[0] == c[1])
    code = int(classify_code(robot, q_ref[None])[0])
    if code < 0:
        return None
    if code_only:
        return code
    Q, V = ik.solve(analytic_ik.tool0_targets(robot, np.asarray(T, float)[None]), q_ref[None])
    if not V[0, code]:
        return None
    W, inside = ik.wrap_near(Q[0, code][None], q_ref[None])
    return np.asarray(W[0], float) if inside[0] else None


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

    def tool_change(self, tid: str, force: bool = False, mode: Optional[str] = None):
        """A tool change record when the mounted tool changes. `force`: also for the same tool id (a new pad of the
        same kind per grit). `mode`: the station's tool_change mode (studio.toolchange), else the cell I/O's."""
        if not tid or (tid == self.tool and not force):
            return
        self.all_off()
        self._warn()
        mode = mode or (self.io.tool_mode() if self.io is not None else "manual")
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


WIRE_BOW = {"ur10e": 0.25, "kr120": 0.6, "kr480_r3330_mt": 0.6, "kr500_r2830_mt": 0.6, "irb6700": 0.6,
            "ur20": 0.25, "ur30": 0.25}   # wire depth along tool0 z of each cell's bow saw (cells/make_cells.py)


def _wire_ee(station: Station):
    """Loaded EndEffector when station.end_effector names a wire_saw file, else None."""
    ee_path = getattr(station, "end_effector", "")
    if not ee_path:
        return None
    from .. import endeffector as _ee
    ee = _ee.load(ee_path)
    return ee if ee.kind == "wire_saw" else None


def _station_wire_load(station: Station, tid: str, ee=None):
    """Station.wire_load when set, else the mounted wire_saw end effector's stated load for `tid`, else None."""
    if station.wire_load is not None:
        return station.wire_load
    ee = _wire_ee(station) if ee is None else ee
    return ee.wire_load(tid) if ee is not None else None


from .wire_guard import WireStockGuard as _WireStockGuard  # noqa: E402  (the wire saw's stock guard, task 3b)
from .wire_guard import seg_aabb_dist_mm as _seg_aabb_dist_mm  # noqa: E402,F401

# Opt-in wire stations only (a wire_saw end-effector file): the ladder's node cost on axis 4 and axis 6 (weight per
# rad^2), a planning preference for an untwisted wrist, not a physical value. Stations without one plan as before.
WIRE_WRIST_COST = 0.02


STOCK_KEYS = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")

# the banner of a wire_saw station's program posted for simulation without its stock box (claim C5, 2026-12-05)
WIRE_STOCK_SIM_BANNER = ("SIMULATION ONLY - NOT FOR MACHINING - the wire saw station has no stock box (Station.stock): "
                         "the wire and the bow were not checked against the stock")


# the banner of a simulation-only post with a tool whose payload mass is not filled (wiresaw fixes 4)
PAYLOAD_SIM_BANNER = ("SIMULATION ONLY - NOT FOR MACHINING - the payload mass of tool(s) {} is not filled (None or 0 "
                      "kg): the load data is a PLACEHOLDER")

# the maker's payload diagram of each robot (lithocam.load_diagram.DIAGRAMS); a robot without one is not checked
# against a diagram and its post header says so (wiresaw fixes 9, finding 1)
LOAD_DIAGRAM_OF = {"kr120": "kr120", "irb6700": "irb6700"}
LOAD_SIM_BANNER = ("SIMULATION ONLY - NOT FOR MACHINING - the payload of tool(s) {} is outside the robot's load "
                   "diagram or cannot be checked against it")


def wire_stock_problem(stock) -> Optional[str]:
    """Why `stock` is no stock box the wire guard can check against (a dict of the six finite bounds, mm, each min
    below its max), or None when it is one. A wire_saw station needs it (claim C5): without it the wire guard cannot
    run."""
    if not isinstance(stock, dict):
        return "no stock box is set"
    miss = [k for k in STOCK_KEYS if k not in stock]
    if miss:
        return "the stock box has no {}".format(", ".join(miss))
    # a number only: a bool or a text bound is no stock size (float(True) is 1.0, float("5") is 5.0)
    if any(isinstance(stock[k], (bool, np.bool_, str, bytes)) for k in STOCK_KEYS):
        return "the stock box holds a bound that is not a number"
    try:
        v = {k: float(stock[k]) for k in STOCK_KEYS}
    except (TypeError, ValueError):
        return "the stock box holds a bound that is not a number"
    if not all(math.isfinite(x) for x in v.values()):
        return "the stock box holds a bound that is not finite"
    if not (v["xmin"] < v["xmax"] and v["ymin"] < v["ymax"] and v["zmin"] < v["zmax"]):
        return "the stock box has a min not below its max"
    return None


def _make_wire_stock_guard(station: Station, robot: Robot, backend, yaw_ref, wire_r_mm: Optional[float],
                           check_wire: bool, clearance_mm: Optional[float]):
    """The wire-and-bow to stock guard (studio.wire_guard) of a station that mounts a wire_saw end-effector file, with
    the station's wire clearance (cell_limits.wire_clearance_mm; None: the floor). None for every other station (they
    plan as before, review R1), without a stock box, without collision checks, or without the wire's radius."""
    ee = _wire_ee(station)
    if ee is None or wire_stock_problem(station.stock) is not None or backend is None or \
            not getattr(backend, "checks_collision", False) or not (wire_r_mm is not None and wire_r_mm > 0):
        return None
    from .wire_guard import body_primitives
    ga_mm, gb_mm = ee.wire_line()
    return _WireStockGuard(backend, robot, station.work_frame(), station.stock, ga_mm, gb_mm, wire_r_mm,
                           body_primitives(ee), yaw_ref, clearance_mm, check_wire=check_wire)


APPROACH_OUTWARD_BLEND = 0.6   # side-face approach: outward share of the direction (a ratio, not a distance)


def _part_wire_lines_mm(face, ordered: bool, lead: bool, stock: Optional[dict], wire_r_mm: float,
                        clear_mm: Optional[float] = None, retract_mm: Optional[float] = None):
    """Build [(p0_mm, p1_mm, normal), ...] in the unrotated part frame, plus (has_approach, has_retract).

    Without `stock`: keeps the legacy one-step lead-in and lead-out extrapolation and no approach/retract rungs.
    With `stock` and `lead`: orders vertical/inclined sweeps top-down, extends lead_in and lead_out outside the stock
    box by `clear_mm` (stepping horizontally outward along the face normal at the foot when a downward tangent exit
    would go below zmin), and adds a non-cutting linear approach before lead_in and a clear linear retraction after
    lead_out. With `stock`, `clear_mm` (the step's lead_clearance_mm) and `retract_mm` (the step's retract_mm) are
    required: no built-in distance (review R6). Path shaping only: the wire guard proves the gaps.
    The approach of a side face leaves along the sweep and outward along the face normal, mixed by
    APPROACH_OUTWARD_BLEND (a direction ratio, no units); a sweep whose last ruling lies more than the wire diameter
    above its first is cut top-down."""
    from ..wirepath import order_rulings
    if isinstance(stock, dict) and lead and not ordered and (clear_mm is None or retract_mm is None):
        raise ValueError("the wire step needs lead_clearance_mm and retract_mm (mm; no default)")
    rs = list(face.rulings) if ordered else order_rulings(face.rulings)
    if not ordered and isinstance(stock, dict) and len(rs) >= 2:
        z_first = 0.5 * (float(rs[0].p0[2]) + float(rs[0].p1[2]))
        z_last = 0.5 * (float(rs[-1].p0[2]) + float(rs[-1].p1[2]))
        if z_last - z_first > 2.0 * float(wire_r_mm):
            rs = list(reversed(rs))
    core = [(np.asarray(r.p0, float), np.asarray(r.p1, float), np.asarray(r.normal, float)) for r in rs]
    if not (lead and not ordered and len(core) >= 2):
        return core, False, False
    if not isinstance(stock, dict):
        a, b = core[0], core[1]
        lin = (2 * a[0] - b[0], 2 * a[1] - b[1], a[2])
        a, b = core[-1], core[-2]
        lout = (2 * a[0] - b[0], 2 * a[1] - b[1], a[2])
        return [lin] + core + [lout], False, False

    from ..wireplan.leads import line_hull_distance
    spts = np.array([[x, y, z] for x in (float(stock["xmin"]), float(stock["xmax"]))
                     for y in (float(stock["ymin"]), float(stock["ymax"]))
                     for z in (float(stock["zmin"]), float(stock["zmax"]))], dtype=float)
    zmin, zmax = float(stock["zmin"]), float(stock["zmax"])
    need = float(clear_mm) + float(wire_r_mm)

    def _span_step(mid_ref, dir_r, step_dir, n_vec, min_step):
        span_hi = 2.0 * (float(np.max(np.linalg.norm(spts - mid_ref, axis=1))) + need)
        lo_s, hi_s = 0.0, span_hi
        for _ in range(50):
            ms = 0.5 * (lo_s + hi_s)
            if line_hull_distance(mid_ref + ms * step_dir + n_vec * wire_r_mm, dir_r, spts) >= need:
                hi_s = ms
            else:
                lo_s = ms
        return max(hi_s, min_step)

    # Lead-in before core[0] (parallel to core[0] so the wire does not twist steeper in empty air):
    r0 = np.stack([core[0][0], core[0][1]])
    r1 = np.stack([core[1][0], core[1][1]])
    n0 = core[0][2] / max(float(np.linalg.norm(core[0][2])), 1e-12)
    L0 = float(np.linalg.norm(r0[1] - r0[0]))
    d_in = (r0[1] - r0[0]) / max(L0, 1e-9)
    step0 = float(np.linalg.norm(r0.mean(0) - r1.mean(0)))
    e0_in = (r0.mean(0) - r1.mean(0)) / max(step0, 1e-9)
    e0_in = e0_in - float(np.dot(e0_in, d_in)) * d_in
    e0_in = e0_in / float(np.linalg.norm(e0_in)) if float(np.linalg.norm(e0_in)) > 1e-6 else n0
    s_in_u = _span_step(r0.mean(0), d_in, e0_in, n0, step0)
    lift_in = float(clear_mm) if n0[2] > 0.5 else 0.0
    mid_in = r0.mean(0) + s_in_u * e0_in + lift_in * n0
    lin = (mid_in - 0.5 * L0 * d_in, mid_in + 0.5 * L0 * d_in, n0)

    # Lead-out after core[-1] (parallel to core[-1]; horizontal outward foot-exit when tangent exit dips below zmin):
    rL = np.stack([core[-1][0], core[-1][1]])
    rP = np.stack([core[-2][0], core[-2][1]])
    nL = core[-1][2] / max(float(np.linalg.norm(core[-1][2])), 1e-12)
    LL = float(np.linalg.norm(rL[1] - rL[0]))
    d_out = (rL[1] - rL[0]) / max(LL, 1e-9)
    stepL = float(np.linalg.norm(rL.mean(0) - rP.mean(0)))
    e0_out = (rL.mean(0) - rP.mean(0)) / max(stepL, 1e-9)
    e0_out = e0_out - float(np.dot(e0_out, d_out)) * d_out
    e0_out = e0_out / float(np.linalg.norm(e0_out)) if float(np.linalg.norm(e0_out)) > 1e-6 else nL
    s_out_u = _span_step(rL.mean(0), d_out, e0_out, nL, stepL)
    lift_out = float(clear_mm) if nL[2] > 0.5 else 0.0
    mid_out = rL.mean(0) + s_out_u * e0_out + lift_out * nL
    p0_out, p1_out = mid_out - 0.5 * LL * d_out, mid_out + 0.5 * LL * d_out
    foot_exit = min(float(p0_out[2]), float(p1_out[2])) < zmin - 1e-6
    if foot_exit:
        nh = np.array([nL[0], nL[1], 0.0], dtype=float)
        nh = nh / float(np.linalg.norm(nh)) if float(np.linalg.norm(nh)) > 1e-6 else np.array([0.0, 0.0, 1.0])
        s_foot = _span_step(rL.mean(0), d_out, nh, nL, stepL)
        mid_out = rL.mean(0) + s_foot * nh
        zlift = max(0.0, zmin - min(float(mid_out[2] - 0.5 * LL * d_out[2]), float(mid_out[2] + 0.5 * LL * d_out[2])))
        mid_out[2] += zlift
        p0_out, p1_out = mid_out - 0.5 * LL * d_out, mid_out + 0.5 * LL * d_out
    lout = (p0_out, p1_out, nL)

    if retract_mm <= 0:
        return [lin] + core + [lout], False, False

    # Approach rung (non-cutting linear move into lead_in):
    if n0[2] > 0.5:
        dz_in = max(float(retract_mm), zmax + need - min(float(lin[0][2]), float(lin[1][2])))
        shift_in = np.array([0.0, 0.0, dz_in])
    else:
        nh0 = np.array([n0[0], n0[1], 0.0], dtype=float)
        nh0 = nh0 / max(float(np.linalg.norm(nh0)), 1e-9) if float(np.linalg.norm(nh0)) > 1e-6 else np.zeros(3)
        u_in = e0_in / max(float(np.linalg.norm(e0_in)), 1e-9) + APPROACH_OUTWARD_BLEND * nh0
        u_in /= max(float(np.linalg.norm(u_in)), 1e-9)
        shift_in = float(retract_mm) * u_in
        z_need = max(0.0, zmax + need - min(float(lin[0][2] + shift_in[2]), float(lin[1][2] + shift_in[2])))
        shift_in[2] += z_need
    app = (lin[0] + shift_in, lin[1] + shift_in, n0)

    # Retract rung (non-cutting linear retraction out of lead_out, clear of stock and turntable sweep):
    if nL[2] > 0.5 and not foot_exit:
        dz_out = max(float(retract_mm), zmax + need - min(float(lout[0][2]), float(lout[1][2])))
        shift_out = np.array([0.0, 0.0, dz_out])
    else:
        nh = np.array([nL[0], nL[1], 0.0], dtype=float)
        nh = nh / max(float(np.linalg.norm(nh)), 1e-9) if float(np.linalg.norm(nh)) > 1e-6 else np.array([0.0, 0.0, 1.0])
        r_cyl = math.hypot(max(abs(float(stock["xmin"])), abs(float(stock["xmax"]))),
                           max(abs(float(stock["ymin"])), abs(float(stock["ymax"])))) + need
        cur_r = float(np.dot(0.5 * (lout[0][:2] + lout[1][:2]), nh[:2]))
        extra_h = max(float(retract_mm), r_cyl - cur_r)
        shift_out = extra_h * nh + np.array([0.0, 0.0, float(clear_mm)])
    ret = (lout[0] + shift_out, lout[1] + shift_out, nL)
    return [app, lin] + core + [lout, ret], True, True


def wire_rungs(face, work: np.ndarray, yaw: float, wire_radius: float, bow: float, rolls_deg: Sequence[float],
               lead: bool = True, wire_tcp: Optional[np.ndarray] = None, stock: Optional[dict] = None,
               clear_mm: Optional[float] = None, retract_mm: Optional[float] = None, return_meta: bool = False,
               part_frame: bool = False):
    """Candidate tool0 poses per ruling (one per roll) for a ruled face given in mm in the part frame, on a
    turntable at `yaw`; rulings ordered along the sweep, with one lead-in and one lead-out ruling outside the face.
    `part_frame` (a station with a wire_saw end-effector file, task 3b): rulings ordered in the part frame, leads
    outside the stock and approach/retract rungs (_part_wire_lines_mm). Without it: exactly as before (review R1)."""
    from ..wirepath import order_rulings, rot_z, turned_face, wire_target
    if not part_frame:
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
        rungs = [[wire_target(p0, p1, n, wire_radius, math.radians(rd), bow) for rd in rolls_deg]
                 for p0, p1, n in lines]
        return (rungs, False, False) if return_meta else rungs
    ordered = bool(getattr(face, "ordered", False))
    part_lines, has_app, has_ret = _part_wire_lines_mm(
        face, ordered, lead, stock, wire_radius * 1000.0, clear_mm=clear_mm, retract_mm=retract_mm)
    Rz = rot_z(yaw)
    R, o = work[:3, :3] @ Rz, work[:3, 3]
    lines = [(R @ (p0 / 1000.0) + o, R @ (p1 / 1000.0) + o, R @ n) for p0, p1, n in part_lines]
    rungs = [[wire_target(p0, p1, n, wire_radius, math.radians(rd), bow, wire_tcp=wire_tcp) for rd in rolls_deg]
             for p0, p1, n in lines]
    return (rungs, has_app, has_ret) if return_meta else rungs


def wire_rungs_table(face, work: np.ndarray, yaw_order: float, yaws: Sequence[float], wire_radius: float, bow: float,
                     rolls_deg: Sequence[float], lead: bool = True, wire_tcp: Optional[np.ndarray] = None,
                     stock: Optional[dict] = None, clear_mm: Optional[float] = None,
                     retract_mm: Optional[float] = None, return_meta: bool = False, part_frame: bool = False):
    """Candidates over turntable angles as well as rolls: rungs[k] holds one tool0 pose per (yaw, roll), ext[k] the
    yaw (radians) of each. The rulings are ordered once, at `yaw_order`, so every angle sweeps them in one order;
    `part_frame` (wire_saw end-effector stations): ordered in the part frame as wire_rungs."""
    from ..wirepath import order_rulings, rot_z, turned_face, wire_target
    if not part_frame:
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
        return (rungs, ext, False, False) if return_meta else (rungs, ext)
    ordered = bool(getattr(face, "ordered", False))
    part_lines, has_app, has_ret = _part_wire_lines_mm(
        face, ordered, lead, stock, wire_radius * 1000.0, clear_mm=clear_mm, retract_mm=retract_mm)
    Rw, o = work[:3, :3], work[:3, 3]
    per_yaw = []
    for y in yaws:
        R = Rw @ rot_z(y)
        lines = [(R @ (p0 / 1000.0) + o, R @ (p1 / 1000.0) + o, R @ n) for p0, p1, n in part_lines]
        per_yaw.append([[wire_target(p0, p1, n, wire_radius, math.radians(rd), bow, wire_tcp=wire_tcp)
                         for rd in rolls_deg] for p0, p1, n in lines])
    rungs = [[T for py in per_yaw for T in py[k]] for k in range(len(per_yaw[0]))]
    ext = [[float(y) for y in yaws for _ in rolls_deg] for _ in range(len(rungs))]
    return (rungs, ext, has_app, has_ret) if return_meta else (rungs, ext)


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
            ee_ = _wire_ee(station)
            if ee_ is not None:
                ga, gb = ee_.wire_line()
                rm = offcut.RobotModel(robot, CELLS / ROBOTS[station.robot][1], wire=(ga, gb, wire_r_mm))
            else:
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
    ee_ = _wire_ee(station)
    opt = ee_ is not None              # a wire_saw end-effector file: the wire guard and the part-frame leads (task 3b)
    if opt:
        if tool is None or wire_radius_mm(tool) is None:
            # no default wire size on a station that checks the wire against the stock (review R6): refused
            text_ = _cell_limits.warning_text("wire_diameter_not_set", step=i + 1, tool=tid or "(none)")
            errors.append(text_)
            msgs.append("WARNING: " + text_)
            return q
        wire_r = float(tool.diameter) / 2000.0
    else:
        wire_r = (tool.diameter / 2000) if tool is not None and tool.diameter > 0 else 0.0035
    wire_tcp = ee_.wire_frame_m() if ee_ is not None else None
    bow = float(wire_tcp[2, 3]) if wire_tcp is not None else WIRE_BOW.get(station.robot, 0.25)
    robot.tcp_offset = np.eye(4)                          # wire targets are tool0 poses (the bow is in the URDF)
    if tid and proc is not None:
        proc.tool_change(tid)
    # always state the tool0 TCP the targets are planned with, also without a tool on the step: the tool in force
    # may be a spindle tool from an earlier step (the wire-blank bug, G7). The bow saw's load is the station's
    # wire_load for this tool (studio.cog.wire_payload), else the wire_saw end-effector file's stated mass/COG, else unknown
    wid = tid or (proc.tool if proc is not None and proc.tool else "") or "wire"
    wpl, werr = cog.wire_payload(_station_wire_load(station, wid, ee_), wid)
    if werr:
        errors.append("step {}: {}".format(i + 1, werr))
    recs.append(post.Rec("tool", dict({"id": wid, "tcp": np.eye(4).tolist(), "upright": False, "mounts": "wire"},
                                      **wpl)))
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
    lead_clear_mm = retract_mm = None
    be_cut = be_noncut = be
    wcost = None
    wg_cut = wg_noncut = None
    if opt:
        # the lead-in/out distance outside the stock and the approach/retract distance: step fields, no default (R6)
        lead_clear_mm, retract_mm = (p.get(k_) if float(p.get(k_) or 0.0) > 0 else None
                                     for k_ in ("lead_clearance_mm", "retract_mm"))      # 0 or empty: not set
        if lead and isinstance(station.stock, dict) and (lead_clear_mm is None or retract_mm is None):
            errors.append("step {}: the wire step needs lead_clearance_mm and retract_mm (mm; no default): the "
                          "lead-in/out distance outside the stock and the approach/retract distance".format(i + 1))
            return q
        lead_clear_mm = None if lead_clear_mm is None else float(lead_clear_mm)
        retract_mm = None if retract_mm is None else float(retract_mm)
        clr = _cell_limits.wire_clearance_mm(getattr(station, "body_clearance", None))
        wg_cut = _make_wire_stock_guard(station, robot, be, yaw, wire_r * 1000.0, check_wire=False, clearance_mm=clr)
        wg_noncut = _make_wire_stock_guard(station, robot, be, yaw, wire_r * 1000.0, check_wire=True,
                                           clearance_mm=clr)
        be_cut, be_noncut = wg_cut or be, wg_noncut or be
        wcost = (lambda Q: WIRE_WRIST_COST * (Q[:, 3] ** 2 + Q[:, 5] ** 2)) if robot.dof >= 6 else None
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
                    if defer(rec, old, new):
                        # the arm waits at a pose before this face while the table turns; that hold is checked where
                        # the link is planned (links.index, hold_hits). No joints checked before the turn were held
                        # through it, so the face guards forget them: a face at the same arm joints as an earlier
                        # face (the twisted column's faces 1 to 3, 90 deg apart) is not a held turn (wiresaw fixes 4)
                        for g_ in (wg_cut, wg_noncut):
                            if g_ is not None:
                                g_.reset_held()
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
            rungs, ext, has_app, has_ret = wire_rungs_table(
                f, work, yaws[len(yaws) // 2], yaws, wire_r, bow, rolls, lead, wire_tcp=wire_tcp,
                stock=station.stock if opt else None, clear_mm=lead_clear_mm, retract_mm=retract_mm,
                return_meta=True, part_frame=opt)
            lkw = dict(ext_seed=yaw[0], ext_max_step=math.radians(ts["e1_max_step_deg"]),
                       ext_weight=float(p.get("table_weight", 0.1)))
        else:
            rungs, has_app, has_ret = wire_rungs(
                f, work, yaw[0], wire_r, bow, rolls, lead, wire_tcp=wire_tcp, stock=station.stock if opt else None,
                clear_mm=lead_clear_mm, retract_mm=retract_mm, return_meta=True, part_frame=opt)
            ext = None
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
        res = ladder(rungs, be_cut, seed=q, max_step=max_step, ext=ext, node_cost=wcost, **lkw)
        if (has_app or has_ret) and len(rungs) > 4:
            drop_app = has_app and (1 in res.breaks or 0 in res.missing)
            drop_ret = has_ret and ((len(rungs) - 1) in res.breaks or (len(rungs) - 1) in res.missing)
            if drop_app or drop_ret:
                a_, b_ = (1 if drop_app else 0), (len(rungs) - 1 if drop_ret else len(rungs))
                rungs = rungs[a_:b_]
                ext = ext[a_:b_] if ext is not None else None
                has_app = has_app and not drop_app
                has_ret = has_ret and not drop_ret
                res = ladder(rungs, be_cut, seed=q, max_step=max_step, ext=ext, node_cost=wcost, **lkw)
        if lead and not has_app and not has_ret and len(rungs) > 3:   # lead rulings are optional when no approach/retract remains
            drop_in = 1 in res.breaks or 0 in res.missing
            drop_out = (len(rungs) - 1) in res.breaks or (len(rungs) - 1) in res.missing
            if drop_in or drop_out:
                a_, b_ = 1 if drop_in else 0, len(rungs) - 1 if drop_out else len(rungs)
                rungs = rungs[a_:b_]
                ext = ext[a_:b_] if ext is not None else None
                res = ladder(rungs, be_cut, seed=q, max_step=max_step, ext=ext, node_cost=wcost, **lkw)
                msgs.append("step {}: wire face {}: lead-{} dropped (it only connects through a jump)".format(
                    i + 1, f.index, "in and lead-out" if drop_in and drop_out else ("in" if drop_in else "out")))
        if not res.joints:
            msgs.append("step {}: wire face {}: no reachable ruling".format(i + 1, f.index))
            if opt:                     # a named face that is not cut does not pass silently (wire_saw stations)
                errors.append("step {}: wire face {}: no reachable ruling: the face is not cut".format(i + 1, f.index))
            continue
        qa = np.asarray(res.joints)
        # the wire cuts between rulings too: fill each gap with straight-line poses (tool0 interpolated between the
        # chosen ruling poses) so the joint change per sample stays <= 2 deg, and post them as linear cuts
        poses = [rungs[r][c] for r, c in zip(res.rungs, res.choice)]
        E = np.asarray(res.ext) if e1 else np.full(len(qa), yaw[0])
        cut_r0 = 1 if has_app else 0
        cut_r1 = (len(rungs) - 2) if has_ret else (len(rungs) - 1)
        sq, sp_, sok, scut, slin, se = [qa[0]], [poses[0]], [True], [False], [False], [E[0]]
        fast = 0
        for k in range(1, len(qa)):
            joined = res.rungs[k] == res.rungs[k - 1] + 1 and res.rungs[k] not in res.breaks
            is_cut_gap = joined and (res.rungs[k - 1] >= cut_r0) and (res.rungs[k] <= cut_r1)
            is_lin_gap = joined and not is_cut_gap
            n = max(1, int(math.ceil(max(np.max(np.abs(qa[k] - qa[k - 1])), abs(E[k] - E[k - 1]))
                                     / math.radians(2))))
            if e1 and joined:                                 # interpolate in the part frame: the table turns
                Pa, Pb = chain.to_part(poses[k - 1], E[k - 1]), chain.to_part(poses[k], E[k])
                if is_cut_gap and wire_feed > 0 and abs(E[k] - E[k - 1]) > 1e-12:
                    wa = (Pa[:3, :3] @ wire_tcp[:3, 3] + Pa[:3, 3]) if wire_tcp is not None else (
                        Pa[:3, 3] + Pa[:3, 2] * bow)
                    wb = (Pb[:3, :3] @ wire_tcp[:3, 3] + Pb[:3, 3]) if wire_tcp is not None else (
                        Pb[:3, 3] + Pb[:3, 2] * bow)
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
                    # its samples (the wire-and-bow guard over the cell's check, wire saw) and the motion between them
                    # (swept, with the table angles when E1; until 2026-12-06 the samples only)
                    fail = any(collides(be_noncut, x, ee if e1 else None) for x, ee in zip(lin, el)) or bool(
                        _swept_hits(backend, [qa[k - 1]] + lin + [qa[k]],
                                    [float(E[k - 1])] + el + [float(E[k])] if e1 else None, True).any())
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
                            slin.append(False)
                            se.append(float(ee) if e1 else float(E[k]))
                        sq.append(qa[k])
                        sp_.append(poses[k])
                        sok.append(True)
                        scut.append(False)
                        slin.append(False)
                        se.append(float(E[k]))
                        continue
                    links.refuse(what, r.reason, r)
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
                    ok = not collides(be_cut if is_cut_gap else be_noncut, qq, e if e1 else None)
                sq.append(qq)
                sp_.append(T)
                sok.append(ok)
                scut.append(is_cut_gap)
                slin.append(is_lin_gap)
                se.append(e)
        if opt and wg_noncut is not None and len(sq) and sok[0]:
            # the first sample is the end of the joint move into the face (posted as movej): wire and bow keep the
            # clearance there, also when no motion comes before it to check (cross-check finding 2: a first step
            # wire_ruled with lead=False put the wire in the stock with ok=True)
            if bool(wg_noncut.is_bad(wg_noncut.gaps(*wg_noncut.part_poses([sq[0]], [se[0]])))[0]):
                sok[0] = False
                errors.append("step {}: wire face {}: the first pose puts the wire or the bow in the stock box or "
                              "within the wire clearance ({}): the joint move into it is refused".format(
                                  i + 1, f.index, "{:g} mm".format(wg_noncut.clearance_mm)
                                  if wg_noncut.clearance_mm is not None else "not set: a gap above 0 mm"))
        if opt and wg_noncut is not None and len(sq) > 1:
            # every move between two samples, proven clear of the stock box (studio.wire_guard, reviews R3 and R4):
            # the cuts and the approach/retract moves as the post writes them, straight tool0 moves in the robot root
            # frame with the table angle linear (E1; a fixed table: straight in the part frame), bow bodies only on a
            # cut; the rest as joint-linear moves (wire and bow)
            Qs_, Es_ = np.asarray(sq, dtype=float), np.asarray(se, dtype=float)
            Rw_, tw_ = wg_noncut.work_poses(Qs_)
            ks_ = [k for k in range(1, len(sq)) if sok[k] and sok[k - 1]]
            lin_c = [k for k in ks_ if scut[k] and sp_[k] is not None and sp_[k - 1] is not None]
            lin_n = [k for k in ks_ if slin[k] and not scut[k] and sp_[k] is not None and sp_[k - 1] is not None]
            jnt = [k for k in ks_ if k not in set(lin_c) | set(lin_n)]
            hit_k = []
            for ks, g_, lin_ in ((lin_c, wg_cut, True), (lin_n, wg_noncut, True), (jnt, wg_noncut, False)):
                if not ks or g_ is None:
                    continue
                a_, b_ = np.asarray(ks) - 1, np.asarray(ks)
                h_ = (g_.table_linear_moves_hit(Rw_[a_], tw_[a_], Rw_[b_], tw_[b_], Es_[a_], Es_[b_]) if lin_ else
                      g_.joint_moves_hit(Qs_[a_], Qs_[b_], Es_[a_], Es_[b_]))
                hit_k += [int(k) for k, h in zip(ks, h_) if h]
            for k in hit_k:
                sok[k] = False
            if hit_k:
                errors.append("step {}: wire face {}: {} moves between samples are not proven clear of the stock box "
                              "by the wire clearance ({}; wire and bow bodies, swept): refused".format(
                                  i + 1, f.index, len(hit_k), "{:g} mm".format(wg_noncut.clearance_mm)
                                  if wg_noncut.clearance_mm is not None else "not set: a gap above 0 mm"))
        sq = np.asarray(sq)
        se = np.asarray(se, dtype=float)
        if backend is not None and getattr(backend, "checks_collision", False) and len(sq) > 1:
            # the motion between every two samples (rulings, the cuts between them, breaks and planned links): swept
            # in pieces of at most SWEPT_STEP_DEG, with the table angles when the table is E1; a backend without a
            # continuous check marks every pair (not proven: fail closed). Until 2026-12-06 the wire step ran no
            # swept check, and a pair with no sample between its ends (n == 1) ran no check at all
            cand = [k for k in range(1, len(sq)) if sok[k]]
            if cand:
                idx = np.asarray(cand, int)
                for k, h in zip(cand, _swept_pairs(backend, sq[idx - 1], sq[idx],
                                                   se[idx - 1] if e1 else None, se[idx] if e1 else None, True)):
                    if h:
                        sok[k] = False
        bad = len(sok) - int(sum(sok))
        plan = None
        if guard is not None:                                 # freed pieces: cut the face into the stock model
            from ..offcut import frame_mm
            mid = np.full((len(sq), 3), np.nan)
            for k, T in enumerate(sp_):
                if T is not None:
                    Fp = frame_mm(work, float(se[k]))
                    Tm = np.asarray(T)
                    w = (Tm[:3, :3] @ wire_tcp[:3, 3] + Tm[:3, 3] if wire_tcp is not None
                         else Tm[:3, 3] + Tm[:3, 2] * bow) * 1000.0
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
        x1 = (lambda k: {"e1": math.degrees(se[k])}) if e1 else (lambda k: {})
        if not opt and proc is not None:
            proc.drive_on("wire", 0.0, i)                     # wire motor and water before the first cut (as before)
        recs.append(post.Rec("movej", dict({"q": sq[0].tolist()}, **x1(0))))
        wire_on = not opt
        if not opt:
            if wire_feed > 0:
                recs.append(post.Rec("speed", {"linear": wire_feed / 60.0}))
        elif not any(slin[k] and not scut[k] for k in range(1, len(sq))):
            if proc is not None:
                proc.drive_on("wire", 0.0, i)
            if wire_feed > 0:
                recs.append(post.Rec("speed", {"linear": wire_feed / 60.0}))
            wire_on = True
        for k, (qq, T, c, ln) in enumerate(zip(sq[1:], sp_[1:], scut[1:], slin[1:]), start=1):
            if plan is not None and k in plan.stops:          # wedges / securing: the wire stops in the kerf
                _operator_stop(recs, proc, plan.stops[k], i, resume=True)
                wire_on = True
                if wire_feed > 0:
                    recs.append(post.Rec("speed", {"linear": wire_feed / 60.0}))
            if c and T is not None:
                if not wire_on:
                    if proc is not None:
                        proc.drive_on("wire", 0.0, i)
                    if wire_feed > 0:
                        recs.append(post.Rec("speed", {"linear": wire_feed / 60.0}))
                    wire_on = True
                recs.append(post.Rec("movel", dict({"q": qq.tolist(), "pose": np.asarray(T).tolist(), "cut": True,
                                                    "v": wire_feed / 60.0 if wire_feed > 0 else None}, **x1(k))))
            elif ln and T is not None:
                if wire_on:
                    if proc is not None:
                        proc.all_off()                        # stop wire motor and water before retracting
                    wire_on = False
                recs.append(post.Rec("movel", dict({"q": qq.tolist(), "pose": np.asarray(T).tolist(),
                                                    "v": float(station.rapid_speed)}, **x1(k))))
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


def _swept_links(backend, qs, moves, oks, E=None) -> int:
    """Continuous collision check (Tesseract, robot.Cell.in_collision_swept) of the motion between consecutive
    samples of every move whose two samples passed: links, approaches and cuts alike, each pair in pieces of at most
    SWEPT_STEP_DEG (_swept_hits), with the table angles E (rad per sample; None: the table is not an axis of the
    moves); a contact marks the later sample not ok. A collision backend without a continuous check marks every such
    pair (not proven: fail closed). Returns the number of segments in contact (0 without a collision backend).
    Until 2026-12-06 only rapid and plunge pairs were checked (a "feed" move into or along a cut never was), each in
    one cast without the table angle, and LITHOCAM_LINKS=mm (the 5 mm link sampling) skipped the check."""
    if backend is None or not getattr(backend, "checks_collision", False) or len(qs) < 2:
        return 0
    n = min(len(qs), len(moves), len(oks))
    # only pairs whose two samples already passed can change oks[k]; skip pairs with an already-failed endpoint
    # (verdict-identical: the serial replay below only marks oks[k] when both oks[k] and oks[k - 1] are True)
    cand = [k for k in range(1, n) if oks[k] and oks[k - 1]]
    if not cand:
        return 0
    Q = np.asarray(qs[:n], float)
    idx = np.asarray(cand, int)
    E_ = None if E is None else np.asarray(E, float)[:n]
    sw = _swept_pairs(backend, Q[idx - 1], Q[idx],
                      None if E_ is None else E_[idx - 1], None if E_ is None else E_[idx], True)
    hits = 0
    for k, hit in zip(cand, sw):
        if hit and oks[k - 1]:
            oks[k] = False
            hits += 1
    return hits


SWEPT_STEP_DEG = 2.0       # the largest joint or table turn of one swept cast (the sampling of joint moves)


def _swept_hits(backend, Q, E=None, unproven: bool = True) -> np.ndarray:
    """bool per pair (Q[k-1], Q[k]), k = 1 .. n-1: the backend's continuous check finds a contact on the motion
    between them. Each pair is cut into pieces of at most SWEPT_STEP_DEG on every joint and on the table; E (table
    angles per sample, rad; None = the table is not an axis of the move) goes to every piece at both of its ends.
    A backend without a continuous check gives `unproven` for every pair (True: not proven; False: where a caller
    keeps its sample checks alone, as it did before the swept check was added)."""
    Q = np.asarray(Q, dtype=float)
    n = len(Q)
    if n < 2:
        return np.zeros(0, bool)
    E = None if E is None else np.asarray(E, dtype=float).reshape(n)
    return _swept_pairs(backend, Q[:-1], Q[1:], None if E is None else E[:-1], None if E is None else E[1:], unproven)


def _swept_pairs(backend, QA, QB, EA_=None, EB_=None, unproven: bool = True) -> np.ndarray:
    """_swept_hits for separate moves QA[k] -> QB[k] (table angles EA_[k] -> EB_[k], rad, or None): bool per move."""
    QA, QB = np.asarray(QA, dtype=float), np.asarray(QB, dtype=float)
    n1 = len(QA)
    if not n1:
        return np.zeros(0, bool)
    if not hasattr(backend, "in_collision_swept"):
        return np.full(n1, bool(unproven))
    E = None if EA_ is None else (np.asarray(EA_, dtype=float).reshape(n1), np.asarray(EB_, dtype=float).reshape(n1))
    A, B, EA, EB, owner = [], [], [], [], []
    step = math.radians(SWEPT_STEP_DEG)
    for k in range(n1):
        d = float(np.max(np.abs(QB[k] - QA[k])))
        if E is not None:
            d = max(d, abs(float(E[1][k] - E[0][k])))
        m = max(1, int(math.ceil(d / step - 1e-9)))
        ts = np.linspace(0.0, 1.0, m + 1)
        for a, b in zip(ts[:-1], ts[1:]):
            A.append(QA[k] + (QB[k] - QA[k]) * a)
            B.append(QA[k] + (QB[k] - QA[k]) * b)
            if E is not None:
                EA.append(float(E[0][k] + (E[1][k] - E[0][k]) * a))
                EB.append(float(E[0][k] + (E[1][k] - E[0][k]) * b))
            owner.append(k)
    out = np.zeros(n1, bool)
    many = getattr(backend, "in_collision_swept_many", None) if E is None else None
    if many is not None:
        hits = np.asarray(many(np.asarray(A), np.asarray(B)), bool)
    elif E is None:
        hits = [bool(backend.in_collision_swept(a, b)) for a, b in zip(A, B)]
    else:
        hits = [bool(backend.in_collision_swept(a, b, ea, eb)) for a, b, ea, eb in zip(A, B, EA, EB)]
    for o, h in zip(owner, hits):
        out[o] |= bool(h)
    return out


def _swept_any(backend, Q, E=None, unproven: bool = True) -> bool:
    """True when _swept_hits(backend, Q, E, unproven).any() is True, stopping on the first hitting piece when the
    backend has no batched swept hook (exact same verdict, avoids casting the remaining pieces of a colliding move)."""
    Q = np.asarray(Q, dtype=float)
    n = len(Q)
    if n < 2:
        return False
    if not hasattr(backend, "in_collision_swept"):
        return bool(unproven)
    E_ = None if E is None else np.asarray(E, dtype=float).reshape(n)
    if E_ is None and getattr(backend, "in_collision_swept_many", None) is not None:
        return bool(np.any(_swept_hits(backend, Q, E_, unproven)))
    step = math.radians(SWEPT_STEP_DEG)
    pieces = []
    for k in range(n - 1):
        qa, qb = Q[k], Q[k + 1]
        d = float(np.max(np.abs(qb - qa)))
        if E_ is not None:
            ea, eb = float(E_[k]), float(E_[k + 1])
            d = max(d, abs(eb - ea))
        m = max(1, int(math.ceil(d / step - 1e-9)))
        ts = np.linspace(0.0, 1.0, m + 1)
        for a, b in zip(ts[:-1], ts[1:]):
            p0, p1 = qa + (qb - qa) * a, qa + (qb - qa) * b
            pieces.append((p0, p1) if E_ is None else (p0, p1, float(ea + (eb - ea) * a), float(ea + (eb - ea) * b)))
    if not pieces:
        return False
    # check start and goal pieces first (most colliding links fail at an end), then the interior; exact same set
    order = [0] + ([len(pieces) - 1] if len(pieces) > 1 else []) + list(range(1, len(pieces) - 1))
    for idx in order:
        pc = pieces[idx]
        if (backend.in_collision_swept(pc[0], pc[1]) if E_ is None
                else backend.in_collision_swept(pc[0], pc[1], pc[2], pc[3])):
            return True
    return False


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
    nsw = _swept_links(backend, qs, moves, oks,
                       np.full(len(qs), float(yaw[0])) if getattr(backend, "table_axis", False) else None)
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


def _absorb_moves(step, tools, part, stock):
    """The cutter-location moves of a milling step for the table yaw absorption's look-ahead (its generator called
    here; the step generates them again when it runs), or None (no generator, tool, part or stock)."""
    from . import cam
    tid = str((step.params or {}).get("tool") or "")
    if step.kind not in cam.GENERATORS or tid not in tools or part is None or stock is None:
        return None
    tris, mesh = part
    return cam.GENERATORS[step.kind](tris, mesh, tools[tid], stock, **_gen_params(step.kind, step.params or {}))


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
    # the cut samples a roughing step marks not reached against the stone after the setup (O71, statue_ops
    # rough_end_check): [x, y, z (tool tip, part frame, mm), cause (studio.causes), body, gap mm, clearance mm] each.
    # They stay in the plan as samples not ok (the roughing record's unreachable), not as left-out cuts
    unreachable_at: list = field(default_factory=list)
    # a roughing step's cut samples beyond the tool's reach, not planned (statue_ops.reach_report; None = none)
    beyond_reach: Optional[dict] = None


def _plan_cl(i, p, label, moves, F, wk, q, robot, backend, links, work, yaw: float, table_mode: str,
             max_feed_points: int, msgs: List[str], spec: Optional[dict] = None, tool=None,
             reach_pre=None) -> ClPlan:
    """_plan_cl_wrist (below), after a roughing step's cut samples beyond the tool's reach are left out of its moves
    (statue_ops.reach_chain, owner 2026-12-02): they are not planned, the stone model keeps their stone, and the
    plan carries their record (ClPlan.beyond_reach). A step whose every cut is beyond the reach posts nothing and
    is not counted as left out (the roughing record's beyond_tool_reach holds it). reach_pre: (moves, record) of
    _rough_reach made by the caller already (studio.reuse.plan_setup), the same as made here."""
    moves, reach = _rough_reach(i, p, moves, F, robot, backend, links, msgs, tool) if reach_pre is None else reach_pre
    if reach is not None and reach.get("all"):
        return ClPlan(q, done=True, beyond_reach=reach)
    plan = _plan_cl_wrist(i, p, label, moves, F, wk, q, robot, backend, links, work, yaw, table_mode,
                          max_feed_points, msgs, spec, tool)
    if reach is not None and isinstance(plan, ClPlan):
        plan.beyond_reach = reach
    return plan


def _rough_reach(i, p, moves, F, robot, backend, links, msgs, tool):
    """(moves, reach record or None): the start of _plan_cl for a roughing step (not a rest step: its moves are checked
    already): the moves without the cut samples beyond the tool's reach (_reach_filter, through the W4b stage store)."""
    from .statue_ops import REST_KEY, ROUGH_STONE_KEY
    if not (p.get(ROUGH_STONE_KEY) and moves and REST_KEY not in p):
        return moves, None
    from . import reuse as _reuse
    from ..worker.fingerprint import tool_fingerprint as _tfp

    def _rf():
        mv_, rp_ = _reach_filter(i, p, moves, F, robot, backend, links, msgs, tool)
        return (None if mv_ is moves else mv_), rp_
    # W4b: the filter through the store, keyed on every input it reads (moves, step parameters with the setups'
    # floors, the tool, the robot, the cell and its code, the blank STL's and the part's bytes: a file rewritten
    # under its name is another key); its messages and errors are stored with it
    from .statue_ops import blank_sha256 as _bsha

    def _files():
        part = links.part
        tris = part[0] if isinstance(part, (tuple, list)) else part
        pb = b"nopart" if tris is None else np.ascontiguousarray(np.asarray(tris, float)).tobytes()
        return [_bsha(p.get("blank")), hashlib.sha256(pb).hexdigest()]
    mv_r, reach = _reuse.stage(
        "reach", lambda: _reuse.stage_key("reach", robot, [backend], [i, p, np.asarray(F, float),
                                                                     "" if tool is None else _tfp(tool)] + _files(),
                                          moves=moves), _rf, effects=(msgs, links.errors))
    return (moves if mv_r is None else mv_r), reach


def _reach_filter(i, p, moves, F, robot, backend, links, msgs, tool):
    """(moves, record or None): the roughing step's moves without its cut samples beyond the tool's reach
    (statue_ops.reach_cut) and their record (statue_ops.reach_report), or the moves as they are when nothing is
    beyond it or the reach cannot be read (then the O71 check after the ladder is the only one, as before)."""
    from . import statue_ops as _so
    from . import stock_guard as _sg
    station, part = links.station, links.part
    if part is None or station is None or getattr(station, "stock", None) is None:
        return moves, None
    if not np.allclose(np.asarray(F, float), np.eye(4)):        # as rough_guards: the chain is in the part frame
        return moves, None
    try:
        bd = _so.reach_bodies(backend, robot, station, tool, p)
        if bd is None:
            return moves, None
        stack, need, radius, flute = bd
        tris = part[0] if isinstance(part, (tuple, list)) else part
        gp = {k: v for k, v in p.items() if k not in ("tool", _so.ROUGH_STONE_KEY, _sg.REF_KEY)}
        rr = _so.reach_chain(tris, tool, station.stock, gp, stack, need, radius, flute)
        if rr is None or not rr["drop"]:
            return moves, None
        ch, _su = _so._chain_of(tris, tool, station.stock, gp)
        gen = ch["results"][int(gp.get("index", 0) or 0)].moves
        if len(gen) != len(moves) or any(
                g[0] != m[0] or not np.allclose(np.asarray(g[1], float)[:3], np.asarray(m[1], float)[:3], atol=1e-9)
                for g, m in zip(gen, moves)):
            msgs.append("WARNING: step {}: the moves are not the chain's own: the reach check is not applied (the O71 "
                        "check after the ladder stands)".format(i + 1))
            return moves, None
    except Exception as e:   # noqa: BLE001 - not read: an error, nothing is assumed reachable or not
        links.errors.append("step {}: the tool's reach in the stone cannot be read: {}".format(i + 1, e))
        return moves, None
    rep = _so.reach_report(moves, rr, stack)
    rep["setup"] = int(gp.get("index", 0) or 0)
    msgs.append("step {}: {}".format(i + 1, _so.reach_text(rep)))
    if rep["all"]:
        return [], rep
    return _so.reach_cut(moves, rr["drop"], clearance=float(p.get("clearance", 15.0) or 15.0)), rep


def _plan_cl_wrist(i, p, label, moves, F, wk, q, robot, backend, links, work, yaw: float, table_mode: str,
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
    # one arm configuration for the whole program (studio.arm_config): the step's IK keeps to its branch code
    from . import arm_config as _arm
    # a step's own "program_configuration" (a branch code) wins: the user's choice for that step (studio.config_split)
    pin = _arm.pinned(p.get(_arm.KEY, links.cfg.get(_arm.KEY)), robot)
    from .. import decisions as _dec           # measurements only (bandit audit phase A)
    _dec.CONTEXT["step"] = "step {}: {}".format(i + 1, label)[:120]
    tr_ = _dec.Trial("step.replan")
    tr_.next("default")
    with _posture.wrist_scope(robot, backend, wcfg, links, pin) as (rw, bw):
        plan = _plan_steps(i, p, label, moves, F, wk, q, rw, bw, links, work, yaw, table_mode,
                           max_feed_points, msgs, spec, tool)
    if plan.done:
        tr_.finish(True)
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
        tr_.next("+".join(str(v) for v in alt.values()))
        with _posture.wrist_scope(robot, backend, wcfg, links, pin) as (rw, bw):
            plan = _plan_steps(i, dict(p, arm_configuration=alt), label, moves, F, wk, q, rw, bw, links, work,
                               yaw, table_mode, max_feed_points, msgs, spec, tool)
        if plan.done:
            tr_.finish(True)
            return plan
        rep = _report()
        dropped += len(first)
        notes.append("step {}: {} had {} refused link(s) ({}); the step is planned again in {}".format(
            i + 1, what_, len(first), first[0][:200] if first else "", how_))
    tr_.finish(links.refused <= n_ref)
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
        import time as _time                    # measurements only: the seconds of the wrist-fixed plan
        t_cw = _time.perf_counter()
        with _posture.wrist_scope(robot, backend, wcfg, links, pin) as (rw, bw):
            plan2 = _plan_steps(i, dict(p, arm_configuration=alt), label, moves, F, wk, q, rw, bw, links, work,
                                yaw, table_mode, max_feed_points, msgs, spec, tool)
        t_cw = _time.perf_counter() - t_cw
        rep2 = _report() if not plan2.done else None
        before = int(saved[4].get("reach_dropped_points") or 0)
        after = int((rep2 or {}).get("reach_dropped_points") or 0)
        # best of two, logged in the order paid: the wrist-fixed plan (its seconds), then keep_free (the plan made,
        # chosen by comparing after it, no extra seconds), so the fixed order replays the real cost. When the plan made
        # stays, the wrist-fixed plan is prunable (the oracle skips it: its seconds are the oracle gain); no bound
        # skips it, so tools/bandit_audit.py keeps this point out of the learner replay (NO_LEARNER)
        won_cw = rep2 is not None and links.refused <= n_ref and after < before
        _dec.record("step.cable_wrist", [("wrist_fixed", t_cw), ("keep_free", 0.0)], 0 if won_cw else 1,
                    kind="best", prunable=[not won_cw, False])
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
    # every sample the records carry, reached or not (round 6: run_cl posts the not-reached ones too, and they were
    # left out of this check, so 13 joints outside the window posted under allow_unreachable)
    posted = [np.asarray(v, float) for v in plan.qs]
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
    unreach_at_: list = []        # the cut samples the O71 check marks not reached (ClPlan.unreachable_at)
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
            nsw = _swept_links(backend, qs, rmoves, oks,
                               np.full(len(qs), float(yaw)) if getattr(backend, "table_axis", False) else None)
            if nsw:
                msgs.append("step {}: {} link segments collide between their samples (continuous check)".format(
                    i + 1, nsw))
        if qs:
            q = qs[-1]
        msgs.append("step {}: 5-axis: {} points, spin chosen per point from {} candidates ({})".format(
            i + 1, len(qs), ns, getattr(backend, "name", "numpy IK") if backend else "numpy IK"))
    else:
        first = down_pose(wk, rmoves[0][1])
        # the start in the configuration of the joints before, the wrist turned least (a spin about the tool axis
        # when the spin-0 pose needs another configuration or an unwind: start_branch)
        q, ok, spin0 = start_branch(robot, first, q)
        if spec is not None:                    # from here on the plan reads (q_start, ok), not the entry q
            spec.update(first=np.asarray(first, float).copy(), start=(np.asarray(q, float).copy(), bool(ok)),
                        usable=True)
            if spec.get("emit") is not None:
                spec["emit"]()
        if not ok:
            msgs.append("step {}: the start of {} is out of reach".format(i + 1, label))
        from .analytic_ik import solve_path
        poses = [tool_pose(wk, m[1], None, spin0) for m in rmoves]
        qs, oks = solve_path(robot, poses, q)        # each point from the one before (one batch when closed form)
        if qs:
            q = qs[-1]
        if backend is not None and getattr(backend, "checks_collision", False):
            if hasattr(backend, "in_collision_many") and len(qs):     # batched, same answers
                hits = [int(k) for k in np.nonzero(backend.in_collision_many(np.asarray(qs, float)))[0]]
            else:
                hits = [k for k, qq in enumerate(qs) if backend.in_collision(qq)]
            for k in hits:
                oks[k] = False
            nsw = _swept_links(backend, qs, rmoves, oks,
                               np.full(len(qs), float(yaw)) if getattr(backend, "table_axis", False) else None)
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
            from . import reuse as _reuse     # W4b: the stage through the store (inputs: samples, backend, code)
            nmark, exits = _reuse.stage(
                "check_plain_moves", lambda: _reuse.stage_key("check_plain_moves", None, [backend],
                                                              [kinds, qs, oks, e_rad, FEED_KINDS]),
                lambda: _so2.check_plain_moves(backend, kinds, qs, oks, e_rad, FEED_KINDS), muts=(oks,))
            n_exits, n_short = len(exits), 0
            if exits and chosen is not None and len(chosen) == len(rmoves):
                # the first rung for an exit that is not valid: the retract along the tool axis again, shorter
                # (statue_ops.shorten_exits); the link planner plans the way on from the new retract. The other
                # rungs (the other IK branch, a table nudge) are not built: an exit that is still not valid leaves
                # its run of cuts out, as before
                e_deg_ = np.degrees(np.asarray(e_rad, float))
                qs, chosen, rmoves = list(qs), list(chosen), list(rmoves)
                before_ = list(rmoves)
                exits = _reuse.stage(
                    "shorten_exits", lambda: _reuse.stage_key(
                        "shorten_exits", robot, [backend], [np.asarray(work, float), np.asarray(F, float), yaw,
                                                            qs, oks, chosen, e_deg_, exits, math.radians(10.0),
                                                            FEED_KINDS], moves=rmoves),
                    lambda: _so2.shorten_exits(robot, backend, work, F, yaw, rmoves, qs, oks, chosen, e_deg_, exits,
                                               math.radians(10.0), FEED_KINDS),
                    muts=(rmoves, qs, oks, chosen, e_deg_))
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
        from .statue_ops import ROUGH_STONE_KEY as _RSK
        if statue_e1 and p.get(_RSK) and len(qs) == len(rmoves) and len(rmoves):
            # a roughing step: its first and last sample and the robot's links on its lead-in and retract against the
            # stone present before and after the setup (statue_ops.rough_end_check, O61); a sample that fails is not
            # reached, so the step's end is trimmed and counted below, never passed
            from . import statue_ops as _so4
            try:
                gb4, ga4, why4 = _so4.rough_guards(backend, robot, work, F, yaw, links.station, links.part, tool, p)
            except Exception as e4:   # noqa: BLE001 - the stone cannot be modelled: an error, nothing is assumed clear
                gb4, why4 = None, None
                links.errors.append("step {}: the stone present at the ends of the roughing step cannot be modelled: "
                                    "{}".format(i + 1, e4))
            if gb4 is None and why4 is not None:
                msgs.append("WARNING: step {}: the stone present is not checked at the ends of this roughing step: "
                            "{}".format(i + 1, why4))
            elif gb4 is not None:
                if chosen is not None and len(chosen) == len(rmoves):
                    # the end postures chosen with the link clearance as a constraint (2026-12-02): the last
                    # reached sample keeps the link-start clearance from the stone after the setup, the first the
                    # link-goal clearance from the stone before it (the link checks themselves); the samples walked
                    # back to the step's own postures pass the checks of a sample of the step
                    qs, chosen = list(qs), list(chosen)
                    erep = _so4.clear_step_ends(
                        robot, rmoves, qs, oks, chosen, np.degrees(np.asarray(e_rad, float)), yaw, work, F, spins,
                        math.radians(_so4.ROUGH_CUT_JUMP_DEG), ga4.in_collision, gb4.in_collision,
                        _so4.rough_sample_bad(backend, ga4, [m[0] for m in rmoves], FEED_KINDS), within_step=True)
                    if erep.get("changed"):
                        Fr4, wk4 = _so4._frames(work, F, yaw)
                        poses = list(poses)
                        for k_ in erep["changed"]:
                            poses[k_] = _so4._pose_of(rmoves[k_], math.degrees(float(e_rad[k_])), yaw, Fr4, wk4,
                                                      chosen[k_])
                    if any(erep.get(k_) not in (None, "clear") for k_ in ("last", "first")):
                        msgs.append("step {}: end postures and the link clearance: last {} ({} postures tried), "
                                    "first {} ({} tried), {} samples solved again".format(
                                        i + 1, erep.get("last", "-"), erep.get("last_tried", 0),
                                        erep.get("first", "-"), erep.get("first_tried", 0),
                                        len(erep.get("changed", []))))
                    nf4 = [k_ for k_ in ("last", "first") if erep.get(k_) == "not found"]
                    if nf4:
                        # no spin or posture clears an end (owner 2026-12-02): tilt the tool axis there about the
                        # tip up to the station's end_tilt_max_deg (not set: no tilt), else trim the fewest end
                        # samples so the new end clears; trimmed cuts are left out as trimmed_near_miss
                        qs, oks, rmoves, poses, chosen, e_rad, e1m, dwell_after, q, left_out_, causes_, left_at_, \
                            trim_ = _end_tilt_trim(
                                i, robot, work, F, yaw, links, gb4, ga4, backend, nf4, rmoves, qs, oks, poses,
                                chosen, e_rad, e1m, dwell_after, q, left_out_, causes_, left_at_, trim_, msgs,
                                corners)
                from . import reuse as _reuse4     # W4b: the end checks through the store (both stone models hashed)
                kinds4 = [m[0] for m in rmoves]
                rep4 = _reuse4.stage(
                    "rough_end_check", lambda: _reuse4.stage_key("rough_end_check", None, [gb4, ga4],
                                                                 [kinds4, qs, oks, e_rad, FEED_KINDS]),
                    lambda: _so4.rough_end_check(gb4, ga4, kinds4, qs, oks, e_rad, FEED_KINDS), muts=(oks,))
                msgs.append("step {}: stone present at the step's ends: lead-in start {}, retract end {}, robot links "
                            "on the lead-in {} and on the retract {} in contact (not reached: trimmed and counted "
                            "below)".format(i + 1, rep4["leadin_start"], rep4["retract_end"], rep4["arm_leadin"],
                                            rep4["arm_retract"]))
                msgs.append("step {}: cut samples against the stone after the setup (O71): {} with a robot link and "
                            "{} with a tool body under the clearance{}(not reached: left out)".format(
                                i + 1, rep4["cut_arm"], rep4["cut_body"],
                                " ({} on the motion between cut samples) ".format(rep4["cut_swept"])
                                if rep4.get("cut_swept") else " "))
                unreach_at_ = [[round(float(v), 6) for v in np.asarray(rmoves[r_[0]][1], float)[:3]] + list(r_[1:])
                               for r_ in rep4.get("cut_rows") or []]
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
                pl_.unreachable_at = unreach_at_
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
                  trimmed=trim_, guarded=guard is not None, unreachable_at=unreach_at_)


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
    qs, oks, _ = start_branch(robot, np.asarray(anchor["first"], dtype=float), q)
    qw, okw = anchor["start"]
    return bool(oks) == bool(okw) and np.asarray(qs, dtype=float).tobytes() == np.asarray(qw, dtype=float).tobytes()


class Cancelled(Exception):
    """Generate was cancelled (expand(cancel=...)): nothing is returned, nothing is posted."""


def expand(station: Station, robot: Robot, program: Program, tools: Dict[str, object], part=None,
           q0: Optional[Sequence[float]] = None, max_feed_points: int = 4000, progress=None,
           backend=None, leftover=None, cancel=None, mode: str = "prove") -> Expansion:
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
    bit, so the expansion is the same as the serial one. LITHOCAM_WORKERS=1 is the serial path.

    `mode`: "prove" (default) or "inspect" (studio.inspect_mode): the same plan and checks, every failing sample,
    move and step kept and marked with its cause (Expansion.inspect); the post gate refuses it."""
    check_step_params(station, [program])      # a step of 0 never ends its passes: refused before any work starts
    ex = _expand_entry(station, robot, program, tools, part, q0, max_feed_points, progress, backend, leftover, cancel,
                       mode)
    if getattr(station, "positioner", None) and station.positioner.get("fixed_tilt_deg") is None and \
            ex is not None and ex.key and inspect_mode_key_ok(ex):
        # a positioner station is planned on its derived station(s) (a fixed tilt, or one per setup), so the plan's key
        # is theirs: the key of the station as entered goes with it, for the post gate's check that the plan is of this
        # station now (merge of dev/positioner and dev/paged-posts, 2026-12-06)
        ex.source_key = station_key(station, program, bool(ex.collisions))
    return ex


def inspect_mode_key_ok(ex) -> bool:
    """An inspect-mode plan carries a marked key the post gate refuses; it gets no source key."""
    from . import inspect_mode
    return not str(ex.key).endswith(inspect_mode.KEY_SUFFIX)


def _expand_entry(station: Station, robot: Robot, program: Program, tools: Dict[str, object], part=None,
                  q0: Optional[Sequence[float]] = None, max_feed_points: int = 4000, progress=None,
                  backend=None, leftover=None, cancel=None, mode: str = "prove") -> Expansion:
    """expand() without the source key (see expand)."""
    if getattr(station, "positioner", None) and station.positioner.get("fixed_tilt_deg") is None:
        from . import positioner_plan as _pp_derive     # the positioner as a turntable at its fixed tilt (E2 = table axis)
        if station.positioner.get("setup_tilts") is not None:       # one tilt per setup: parts expanded and joined
            return _pp_derive.expand_per_setup(station, robot, program, tools, part, expand, q0, max_feed_points, progress,
                                               leftover, cancel, mode)
        station = _pp_derive.effective_station(station)
    from . import inspect_mode
    if inspect_mode.check_mode(mode) == inspect_mode.INSPECT:
        with inspect_mode.rough_state_for_inspect():
            ex = expand(station, robot, program, tools, part, q0, max_feed_points, progress, backend, leftover,
                        cancel)
            inspect_mode.finish(ex, ex.key)
        return ex
    # one arm configuration for the program when its steps planned on their own use several (studio.arm_config)
    from . import arm_config

    def run(st, fail_fast: bool = False):
        return _expand_par(st, robot, program, tools, part, q0, max_feed_points, progress, backend, leftover, cancel,
                           fail_fast=fail_fast)
    run._supports_fail_fast = True
    return arm_config.choose(station, robot, program, run(station), run)


def _expand_par(station, robot, program, tools, part, q0, max_feed_points, progress, backend, leftover,
                cancel, fail_fast: bool = False) -> Expansion:
    """expand() of one station: the worker set-up, then _expand."""
    from . import parallel
    from .planner import resolve_backend
    # the station and its files before anything is loaded: compared again at the end, so a file edited while the plan
    # loads or runs never stamps its new bytes on a plan made from the old ones (round 4 hashed only at the end)
    canon0 = station_canonical(station, program)
    # a planner.DeferredBackend is built inside parallel.start after the CAM jobs are submitted (SP3c), else here.
    # A fail-fast arm_config trial skips speculative worker jobs so an early-failing candidate does not waste worker CPU.
    par = None if fail_fast else parallel.start(station, robot, program, tools, part, backend, leftover, q0,
                                                max_feed_points, cancel)
    if par is not None:                                    # PROGRESS: stage reports of worker jobs (no result reads them)
        par.report = _progress_events.stage_of(progress)   # PROGRESS
    done = False
    try:
        # the tool-direction limits of the station (the rule, a cell cone, a mirrored controller cone; studio.enclosure)
        # hold for every check of studio.upright inside the expansion
        with _upright.limits_of(station):
            ex = _expand(station, robot, program, tools, part, q0, max_feed_points, progress,
                         par.backend if par is not None else resolve_backend(backend), leftover, par, cancel,
                         fail_fast=fail_fast)
            ex.inputs_digest = inputs_digest(station)          # C9: the input files this plan read (post header)
        if par is not None:
            ex.parallel_info = par.info()
        if station_canonical(station, program) != canon0:
            import uuid
            text_ = ("the station or a file it references changed while this plan was made: the plan may hold the "
                     "old or the new bytes, so it is never posted (simulate again)")
            ex.errors.append(text_)
            ex.typed_issues.append(Issue("STATION_CHANGED", "error", None, text_))
            ex.key = "changed while planning:" + uuid.uuid4().hex
        done = True
        return ex
    finally:
        if par is not None:
            par.close(abort=not done)        # cancelled or failed: the run's jobs still running are killed


def _check_cancel(cancel) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled("Generate cancelled")


def _expand(station: Station, robot: Robot, program: Program, tools: Dict[str, object], part, q0,
            max_feed_points: int, progress, backend, leftover, par, cancel, fail_fast: bool = False) -> Expansion:
    """expand() without the worker set-up; `par` (studio.parallel.Run or None) supplies results of workers."""
    from . import cam
    from . import arm_config as _arm_config
    from .planner import collides
    absorbed: List[dict] = []       # the setups whose table angle absorbs the tool's yaw (arm_config.table_absorb)
    if backend is not None and hasattr(backend, "reset_tool_scenes"):
        backend.reset_tool_scenes()  # the scenes this expansion mounts its tools with (enclosure.mount_scene)

    work = station.work_frame()
    from . import reuse as _reuse0
    if _reuse0.folder() is not None and backend is not None:       # W4: name the cell the piece keys are built on
        _reuse0.attach(backend, _reuse0.cell_key(station, robot, tools, part))
    # where the robot stands before the first move: the given joints, else the cell's home (Station.home), else the
    # robot's own HOME (as before)
    home_ = station.home_joints(robot.dof)
    q = np.asarray(q0 if q0 is not None else home_ if home_ is not None else
                   HOME.get(station.robot, [0.0] * robot.dof), dtype=float)
    segs: List[Segment] = []
    # ASCII punctuation becomes '_'; any non-ASCII character stays, so the writers refuse the name with the reason
    # (round 8: an emoji or a zero-width space was rewritten to '_' and the program posted; isalnum() is False for them)
    recs: List[post.Rec] = [post.Rec("start", {"name": "".join(c if c.isalnum() or not c.isascii() else "_"
                                                               for c in program.name)})]
    msgs: List[str] = []
    errors: List[str] = []
    issues: List[Issue] = []        # typed issues (Expansion.typed_issues); every error also goes to `errors`

    def fail(i, code, text, value=None, limit=None):
        """A step that failed or could not run: an error on that step, so posting is refused."""
        errors.append(text)
        issues.append(Issue(code, "error", i, text, value, limit))

    # the declared role of each external axis rides on the start record: every writer and the gate read it there
    try:
        axes_decl = station_axes(station)
    except ValueError as e_:
        axes_decl = {}
        fail(None, "STATION_AXES", "station axes: {}".format(e_))
    if axes_decl:
        recs[0].data["axes"] = dict(axes_decl)

    tool = None
    last_mill = [None]              # the tool of the previous milling step (what a rest step compares with)
    mill_log = []                   # (step index, tool, moves) of earlier vertical-axis milling steps (rest Z-map)
    ops_log: List[dict] = []        # per cutting step: feed, rpm, time (Expansion.ops)
    offcut_state: Dict[str, object] = {"pieces": []}   # the stock model of the wire steps and the pieces they free
    # who turns the table: "" (no table), "operator", "e1" (coordinated external axis) or "io" (PLC through I/O)
    table_mode, terr, twarn = check_table(station)
    errors.extend(terr)
    msgs.extend(twarn)
    if getattr(station, "positioner", None) or getattr(station, "end_effector", ""):
        from . import load_check as _load_check        # positioner load diagram, robot payload diagram
        lerr, lwarn = _load_check.station_load_checks(station)
        errors.extend(lerr)
        msgs.extend(lwarn)
    if table_joint_missing(table_mode, backend):
        msgs.append("WARNING: the collision backend has no table joint; the part is checked at each setup's angle "
                    "only (build the backend from the station with the table driven 'e1')")
    proc = ProcessState(station, recs, msgs, errors)   # spindle, water and tool-change records via the cell I/O
    # the station's tool changes (studio.toolchange): change pose, operator stop, manual length entry
    from . import toolchange as _toolchange
    tc_cfg, tc_errs = _toolchange.settings(getattr(station, "tool_change", None))
    for code_, text_ in tc_errs:
        errors.append(text_)
        issues.append(Issue(code_, "error", None, text_))
    tc_mode = str(tc_cfg["mode"]) if tc_cfg is not None else None
    # joint motions are planned at the nominal tool length, the posted program runs the measured one: the guard
    # checks of joint motions also put the tip length_tolerance_mm further along the tool axis (toolchange)
    tc_ext = _toolchange.joint_check_extension_mm(station)
    if tc_ext > 0:
        text_ = ("tool change: joint motions (links, approaches, retracts, the link to each change pose) are checked "
                 "by the cutter and stone guards at the nominal tool length and {:g} mm longer along the tool axis "
                 "(tool_change.length_tolerance_mm); the cell's cutter bodies stay nominal".format(tc_ext))
        msgs.append(text_)
        recs.append(post.Rec("comment", {"text": text_}))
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
    if getattr(station, "positioner", None) and _cell_limits.positioner_clearance_unset(getattr(station, "body_clearance", None)):
        cell_warn.append(_cell_limits.warning_text("no_positioner_clearance"))
    # the wire saw's clearance from the stock box (a station with a wire_saw end-effector file only, task 3b)
    wire_clr = None
    wire_stock_why = None           # a wire_saw station without a usable stock box: simulation only (claim C5)
    if _wire_ee(station) is not None:
        wire_stock_why = wire_stock_problem(station.stock)
        if wire_stock_why is not None:
            cell_warn.append("Station.stock: {}: the wire saw station needs its stock box, the wire-and-bow to stock "
                             "guard cannot run without it. The program can be simulated and posted SIMULATION ONLY; "
                             "the machine post is refused. Set the stock box (Station page, Stock)".format(
                                 wire_stock_why))
        wire_clr = _cell_limits.wire_clearance_mm(getattr(station, "body_clearance", None))
        if wire_clr is None:
            cell_warn.append(_cell_limits.warning_text("no_wire_clearance"))
        else:
            msgs.append("wire clearance: the wire (beyond its radius) and the bow keep {:g} mm from the stock box"
                        .format(wire_clr))
        if backend is None or not getattr(backend, "checks_collision", False):
            cell_warn.append(_cell_limits.warning_text("wire_guard_off"))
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
        if serr:
            # fail closed (owner decision 2026-12-06): a cell with set-up errors plans nothing, so no sample is
            # reported clear and no certificate is issued; the errors are the expansion (posting refused)
            for e in errors:
                msgs.append("ERROR " + e)
            return Expansion(segs, recs, msgs, errors, station_key(station, program, True), typed_issues=issues,
                             collisions=True, stats={"links_planned": 0, "link_plan_s": 0.0}, collision=collision,
                             cell_warnings=list(cell_warn))
        if not spindles.has_body(sp):
            msgs.append("WARNING: spindle {}: no body sizes, the spindle body is not collision geometry (not checked "
                        "against the table, the turntable or the robot)".format(sp.id))
    tool_masses = cog.tool_mass_columns(station.tool_library)   # optional cutter and holder masses (tool library CSV)
    from .wire_guard import TableAngle
    yaw = TableAngle([0.0])         # turntable angle, radians (a list so the helpers can update it; counts writes)
    tilt = [0.0]                    # 3+2 tool tilt about the table x axis, radians
    framed = {}                     # tilt -> (tris, trimesh, stock) of the part seen from that setup

    def in_setup_frame(F):
        """The part and its stock box expressed in the setup frame F (rotation only)."""
        key = round(float(tilt[0]), 9)
        if key not in framed:
            framed[key] = _part_in_frame(part, station.stock, F)
        return framed[key]

    def tool_mode_for(tid):
        """Switch the collision backend to the bodies of tool `tid` (2026-12-02): the bow saw for a wire tool, the
        spindle and its cutter for any other; an inactive tool's bodies never block or pass a link. No tool: as is."""
        t_ = tools.get(tid) if tid else None
        if t_ is not None and backend is not None and hasattr(backend, "set_tool_mode"):
            backend.set_tool_mode("wire" if is_wire_tool(t_) else "spindle")
            if hasattr(backend, "note_tool_mode"):           # the enclosure body report sets it again per step
                backend.note_tool_mode(tid, "wire" if is_wire_tool(t_) else "spindle")

    def mount(i, tid, force=False):
        """Put the cutter in the spindle: TCP, tool record (with the spindle mass), collet check. `force`: change
        even to the same tool id (a fresh pad per grit)."""
        t = tools[tid]
        was = proc.tool
        # the collision bodies of the mounted tool from here on: the links after the change (to the next approach)
        # are planned with them (the link to the change pose carries the old tool: change_move)
        tool_mode_for(tid)
        if tc_cfg is not None and was != tid and program.steps[i].kind not in ("set_tool", "tool_change"):
            msgs.append("WARNING: step {}: mounts tool {} without a set_tool step: no change pose and no length entry "
                        "for it (add a set_tool step before it)".format(i + 1, tid))
        if is_wire_tool(t):
            # a diamond wire runs on the cell's bow saw (in the URDF), not in the spindle: its TCP is tool0, as the
            # wire step plans it, and its load is the bow saw's: Station.wire_load for this tool, else unknown.
            # Before the push gate this mounted the spindle TCP, so wire programs posted tool0 targets under a 440 mm
            # tool (G7)
            robot.tcp_offset = np.eye(4)
            proc.tool_change(tid, force, tc_mode)
            wpl, werr = cog.wire_payload(_station_wire_load(station, tid), tid)
            recs.append(post.Rec("tool", dict({"id": tid, "tcp": np.eye(4).tolist(), "upright": False,
                                               "mounts": "wire"}, **wpl)))
            changing = tc_cfg is not None and was != tid
            if werr:
                fail(i, "TOOLCHANGE_MISSING_TOOL_DATA" if changing else "STEP_NOT_READY",
                     "step {}: tool {}: {}".format(i + 1, tid, werr))
            elif changing:
                miss = _toolchange.missing_tool_data(t, wpl, True)
                if miss:
                    fail(i, "TOOLCHANGE_MISSING_TOOL_DATA", "step {}: tool {}: the manual tool change needs the tool "
                         "data: {} missing".format(i + 1, tid, "; ".join(miss)))
            # the wire-and-bow to stock guard on every move while the wire is mounted (wire_saw end-effector files
            # only). A wire tool without a valid diameter has no guard, so no move with it is proven clear of the
            # stock: refused here, at the mount (cross-check 3, finding 1: set_tool with a 0 mm wire, then movel 40 mm
            # into the stock and movej to 10 mm above it, were posted ok)
            wr_mm_ = wire_radius_mm(t)
            if wr_mm_ is None and _wire_ee(station) is not None:
                text_ = ("step {}: the wire tool {} states no valid diameter ({!r} mm; a finite size above 0 mm): the "
                         "wire and the bow cannot be checked against the stock box on any move, so the program is "
                         "refused (no default wire size). Enter the wire diameter in mm in the tool library".format(
                             i + 1, tid, getattr(t, "diameter", None)))
                fail(i, "STEP_NOT_READY", text_)
                msgs.append("WARNING: " + text_)
                if text_ not in cell_warn:
                    cell_warn.append(text_)
            wire_g[0] = _make_wire_stock_guard(station, robot, backend, yaw, wr_mm_, check_wire=True,
                                               clearance_mm=wire_clr)
            return t
        wire_g[0] = None
        robot.tcp_offset = station.tool_tcp(t)
        proc.tool_change(tid, force, tc_mode)          # drives off, then the change (only when the tool changes)
        # the spindle's mass carries the payload; 0 in a preset means not stated: None (unknown, ruling D10)
        # load data (studio.cog, H2): mass, centre of gravity and its case, inertia when per-body masses allow it
        extra = tool_masses.get(tid, {})
        # the spindle that carries the load: a spindle-kind end-effector file when Station.spindle is not set
        # (payload_spindle; its 105 kg was ignored for the default preset: wiresaw fixes 11)
        psp, pwhy = payload_spindle(station)
        pl = {"mass": None, "mass_text": pwhy} if pwhy else cog.tool_payload(
            psp, t, spindles.stickout(t), float((station.tool_extensions or {}).get(tid, 0.0) or 0.0),
            tcp=robot.tcp_offset, cutter_mass=extra.get("mass_kg"), holder_mass=extra.get("holder_mass_kg"))
        # "upright": the tool-upright rule covers this tool (studio.upright; the post gate reads it, absent = covered)
        trec = post.Rec("tool", dict({"id": tid, "tcp": robot.tcp_offset.tolist(),
                                      "upright": bool(_upright.applies(t)), "mounts": "spindle"}, **pl))
        recs.append(trec)
        if tc_cfg is not None and was != tid:
            miss = _toolchange.missing_tool_data(t, pl, False)
            if miss:
                fail(i, "TOOLCHANGE_MISSING_TOOL_DATA", "step {}: tool {}: the manual tool change needs the tool "
                     "data: {} missing".format(i + 1, tid, "; ".join(miss)))
            elif tc_cfg.get("measure") == "manual":
                nom = float(t.stickout)
                ext_ = float((station.tool_extensions or {}).get(str(tid), 0.0) or 0.0)
                axis_ = (np.array([0.0, 0.0, 1.0]) if float(station.tool_length or 0.0) > 0 else
                         _toolchange.tool_axis(lambda s_: sp.tcp(s_ + ext_), nom))
                recs.append(post.Rec("tool_length", {"id": tid, "nominal_mm": nom,
                                                     "tol_mm": float(tc_cfg["length_tolerance_mm"]),
                                                     "axis": axis_.tolist(), "tcp": robot.tcp_offset.tolist(),
                                                     "joint_check_ext_mm": tc_ext}))
                msgs.append("step {}: tool {}: joint motions checked at the nominal length and +{:g} mm along the "
                            "tool axis (the measured length runs the cuts)".format(i + 1, tid, tc_ext))
        shank =float(getattr(t, "shank_diameter", 0.0) or 0.0) or float(getattr(t, "diameter", 0.0) or 0.0)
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
            # the cutter bodies on the tool record: the post validator's swept pass casts each motion with the cutter
            # of the tool it runs with (round 6), and its key holds them
            trec.data["cutter"] = {"extension_mm": ext_mm, "extension": [[float(a), float(b)] for a, b in segs_ext],
                                   "length_override": float(station.tool_length or 0.0) > 0}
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
    # the stone present at a roughing step's ends (statue_ops.RoughStoneGuard, O61): before the setup while the move
    # into the step is added, after it for the joint and linear moves that follow
    rough_g = [None]
    wire_g = [None]                 # _WireStockGuard while a wire tool is mounted: checks wire + bow vs stock on links
    left_out_steps = [0]            # cut points and moves the planner left out, over the program (the roughing record)
    left_out_unknown = [False]      # a step whose split report was missing
    ledger_steps = [None]           # the cause ledger of the left-out cut samples, over the program (studio.causes)
    rough_plans: Dict[int, tuple] = {}   # step index -> (setup index, plan) of the roughing steps (the roughing record)
    rest_plans: Dict[int, tuple] = {}    # the same of the rest roughing steps (statue_rest_rough; their own record)
    bad_trans: List[tuple] = []     # (step before, step) of the moves between two segments that are not posted clean
    trimmed_steps: List[dict] = []  # the non-cutting moves trimmed at the steps' ends (ClPlan.trimmed), with their step

    def guard_moves(Q, E) -> np.ndarray:
        """bool per sample of Q (n, dof) at table angles E (rad): the joint motion into it from the sample before
        puts the mounted statue cutter in the part, or meets the stone present (False for the first, and without a
        guard)."""
        g_ = cut_guard[0]
        Q = np.asarray(Q, dtype=float).reshape(-1, robot.dof)
        out = np.zeros(len(Q), bool)
        if (g_ is None and rough_g[0] is None and wire_g[0] is None) or len(Q) < 2:
            return out
        E = np.asarray(E, dtype=float).reshape(len(Q))
        from . import reuse as _reuse_gm
        if _reuse_gm.folder() is not None:
            # through the reuse store: keyed on the motion, every guard's fingerprint (its stone model hashed whole,
            # its cell) and the tool-change extension; a guard without a fingerprint gives no key (checked here)
            # (merge of 2026-12-06: the wire saw's guard is one of them; it has no fingerprint, so its moves are checked
            # here every time and never answered from a key that left it out)
            gs_ = [x for x in (g_, stock_g[0] if g_ is not None else None, rough_g[0], wire_g[0]) if x is not None]
            return _reuse_gm.stage("guard_moves", lambda: _reuse_gm.stage_key(
                "guard_moves", robot, gs_, [Q, E, float(tc_ext), [g_ is not None, g_ is not None and stock_g[0] is
                                                                  not None, rough_g[0] is not None,
                                                                  wire_g[0] is not None]]),
                lambda: _guard_moves_now(Q, E, g_, out))
        return _guard_moves_now(Q, E, g_, out)

    def _guard_moves_now(Q, E, g_, out) -> np.ndarray:
        if g_ is not None:
            out[1:] = g_.joint_moves_hit(Q[:-1], Q[1:], E[:-1], E[1:])
        for sg_ in ((stock_g[0],) if g_ is not None else ()) + (rough_g[0],):
            if sg_ is not None:                # the stone present: tool bodies, the cutting part of a roughing step's
                out[1:] |= sg_.joint_moves_hit(Q[:-1], Q[1:], E[:-1], E[1:])     # guard, and the robot's links
                for j in np.nonzero(~out[1:])[0]:
                    out[j + 1] = sg_._arm_swept(Q[j], Q[j + 1], E[j], E[j + 1])
        if wire_g[0] is not None:
            out[1:] |= wire_g[0].joint_moves_hit(Q[:-1], Q[1:], E[:-1], E[1:])
        if tc_ext > 0:                         # the tip up to the length tolerance further (toolchange)
            for g2_ in ((g_,) if g_ is not None else ()) + ((rough_g[0],) if rough_g[0] is not None else ()):
                out[1:] |= _toolchange.moves_hit_extended(g2_, robot, tc_ext, Q[:-1], Q[1:], E[:-1], E[1:])
        return out

    def _link_wrist_cfg():
        from . import posture as _posture
        wc = _posture.wrist_settings(links.cfg.get("wrist_turn_limit", WRIST_TURN_LIMITS.get(
            str(getattr(station, "robot", "")))))
        if robot.dof == 6:
            wc = _posture.wrist_settings(_cell_limits.wrist_limit_from_cables(cab, wc))
        return wc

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
        with _posture.wrist_scope(robot, links.backend, _link_wrist_cfg(), links):
            rg_ = rough_g[0] if rough_g[0] is not None else wire_g[0]
            if rg_ is None:
                return links.link(what, qa, qb, ea, eb)
            # the stone present at a roughing step's end or wire stock guard around the limited view
            keep_, view_ = rg_.inner, links.backend
            rg_.inner, links.backend = view_, rg_
            try:
                return links.link(what, qa, qb, ea, eb)
            finally:
                rg_.inner, links.backend = keep_, view_

    links = _Links(station, robot, backend, part, msgs, errors, recs, table_mode)
    links.report = stage = _progress_events.stage_of(progress)   # PROGRESS: stages inside a step (progress panel)
    pending = [None]          # a fixed-table index not posted yet: (table record, angle from, angle to), radians

    def defer_index(i, rec, ea, eb):
        """A table record of an operator or PLC turn: posted with the next motion, after the arm reached a pose
        where it can wait while the table turns (links.index). Without an earlier motion it is posted at once.
        Returns True when the turn is deferred so (its hold is then checked where the arm waits), else False."""
        flush_index(i)
        if not any(len(s.q) for s in segs) or abs(eb - ea) < 1e-12:
            recs.append(rec)
            return False
        pending[0] = (rec, float(ea), float(eb))
        return True

    def _index_with_wire_guard(fn):
        """Run a deferred table-index link or hold check inside the cell's wrist turn limit (studio.posture.wrist_scope,
        as guarded_link does) with the wire stock guard around the limited view when a wire tool is active."""
        from . import posture as _posture
        with _posture.wrist_scope(robot, links.backend, _link_wrist_cfg(), links):
            wg_ = wire_g[0]
            if wg_ is None:
                return fn()
            keep_, view_ = wg_.inner, links.backend
            wg_.inner, links.backend = view_, wg_
            try:
                return fn()
            finally:
                wg_.inner, links.backend = keep_, view_

    def flush_index(i):
        """A pending index with no motion after it: the arm waits where it is (checked), then the record."""
        if pending[0] is None:
            return
        rec, ea, eb = pending[0]
        pending[0] = None
        last = next((s for s in reversed(segs) if len(s.q)), None)
        bad = _index_with_wire_guard(lambda: links.hold_hits(last.q[-1], ea, eb)) if last is not None else None
        if bad:
            errors.append("step {}: the arm waits at its last position while the table turns from {:.1f} to {:.1f} "
                          "deg and touches the part at {:.1f} deg: add a move to a waiting pose clear of the part"
                          .format(i + 1, math.degrees(ea), math.degrees(eb), bad))
        recs.append(rec)

    # the tool-upright rule (studio.upright, owner 2026-12-05): the step under way (its kind and parameters), the
    # counters, and why a joint move could not be replaced (read by the final check of the records)
    up_cur = {"kind": "", "p": {}}
    up = {"replaced": 0, "why": {}, "s": 0.0}
    rec_step: List[Tuple[int, int]] = []    # (first record index, step index) per step, for the places of findings

    def upright_on() -> bool:
        """The rule covers the motion now: a covered tool is mounted and the step is not a wire, disc, print or
        calibration step."""
        k = up_cur["kind"]
        if k.startswith(("print_", "cal_")) or k in ("wire_ruled", "disc_cut", "disc_comb", "disc_ruled"):
            return False
        return proc.tool is not None and _upright.applies(tools.get(proc.tool))

    def motion_hits(Q, E, unproven: bool = True) -> np.ndarray:
        """bool per sample of Q (n, dof) at table angles E (rad): the sample collides, or the motion into it from the
        sample before does (the backend's continuous check between the two, Tesseract), or it puts the mounted
        statue cutter in the part or meets the stone present (guard_moves). Every linear move (the movel step, the
        tool-upright routes, the controlled unwind) runs it: until 2026-12-05 a movel step ran no collision check
        (the wire-saw agent's probe, handoffs/wiresaw_fixes3.md). A backend without a continuous check marks every
        motion (`unproven`, True for every caller since 2026-12-06: the joint move, the tool change's move and the
        print moves passed on their samples alone before)."""
        Q = np.asarray(Q, dtype=float).reshape(-1, robot.dof)
        E = np.asarray(E, dtype=float).reshape(len(Q))
        out = np.zeros(len(Q), bool)
        if backend is not None and getattr(backend, "checks_collision", False) and len(Q):
            out |= np.array([bool(hit(x, e)) for x, e in zip(Q, E)])
            if len(Q) > 1:
                # the swept check between the samples: a pair whose joints or table turn more than SWEPT_STEP_DEG is
                # cut into pieces (a cast is linear between its two poses), and with the table driven as E1 every
                # piece carries its planned table angles at both ends (until 2026-12-05 the angles were left out: a
                # fixture on the turning table that swept through the arm between the samples was not seen)
                cand = np.flatnonzero(~out[1:]) + 1
                if len(cand):
                    out[cand] |= _swept_pairs(backend, Q[cand - 1], Q[cand],
                                              E[cand - 1] if table_mode == "e1" else None,
                                              E[cand] if table_mode == "e1" else None, unproven)
        out |= guard_moves(Q, E)
        return out

    def upright_route(i, what, qa, qb, ea, eb, force=False):
        """The joint move qa -> qb (table angles ea -> eb, rad) when it breaks the rule: (samples between the ends,
        their table angles, records) of the linear replacement, checked for collisions, the guards and the stock
        floor; None when the move keeps the rule or no replacement passes (the reason is kept for the final check).
        `force`: the replacement even when the direct move keeps the rule (a planned link that breaks it)."""
        import time as _time
        t0_ = _time.perf_counter()
        try:
            qa, qb = np.asarray(qa, float), np.asarray(qb, float)
            bad, worst, _, which_, _ = _upright.joint_moves_detail(robot, qa[None], qb[None])
            if not bad[0] and not force:
                return None
            key = (qa.tobytes(), qb.tobytes())
            cone_ = _upright.active()[int(which_[0])] if int(which_[0]) >= 0 else _upright.RULE
            desc_ = _upright.describe({"deg": float(worst[0]), "cone": cone_}) if bad[0] else \
                "the planned link turns the tool above horizontal"
            f = _upright.fields(station, up_cur["p"])
            route, why = _upright.linear_route(robot, qa, qb, work, f["safe_height_mm"], f["approach_mm"])
            if route is not None:
                Q = route["Q"]
                nA = 1 + int(route["nA"])
                nm = int(route["nm"])
                E = np.concatenate([np.full(nA, ea), np.linspace(ea, eb, nm + 2)[1:-1], np.full(len(Q) - nA - nm, eb)])
                mh_ = motion_hits(Q, E)
                if mh_[1:].any():
                    route, why = None, "the linear route collides (samples or between them) at {} of {} " \
                                       "samples".format(int(mh_[1:].sum()), len(Q))
                if route is not None and links.under_floor(Q[1:-1]).any():
                    route, why = None, "the linear route goes under the stock bottom or the table top"
            if route is None:
                up["why"][key] = "{}: {}".format(desc_, why)
                return None
            out = []
            for kind_, q_, P_ in route["recs"]:
                d_ = {"q": np.asarray(q_, float).tolist()}
                if kind_ == "movel":
                    d_.update(pose=np.asarray(P_, float).tolist(), v=float(station.rapid_speed))
                out.append(post.Rec(kind_, d_))
            if table_mode == "e1":
                # the table turns in the move across at the safe height (coordinated); the A side stays at ea
                k_mid = int(route["k_mid"])
                for k_, r_ in enumerate(out):
                    r_.data["e1"] = math.degrees(ea if k_ < k_mid else eb)
            up["replaced"] += 1
            text_ = "{}: {}; replaced by {} linear moves (safe height {:g} mm, approach {:g} mm)".format(
                what, desc_, route["legs"], f["safe_height_mm"], f["approach_mm"])
            msgs.append(text_)
            issues.append(Issue("UPRIGHT_LINK_REPLACED", "warning", i, text_, float(worst[0]), cone_.limit_deg))
            return Q[1:-1], E[1:-1], out
        finally:
            up["s"] += _time.perf_counter() - t0_

    ll_cfg = _ll.limits(station, robot.dof)
    uw_cfg = _ll.unwind_settings(station, robot.dof)
    unw = {"planned": 0, "seconds": 0.0, "needed": 0, "missing": set()}

    def unwind_route(i, what, qa, qb, ea, eb, ahead=None, table_rec=None):
        """The controlled unwind (studio.link_limits.plan_unwind) when the joint move qa -> qb unwinds the wrist:
        (samples between the ends, their table angles); the spindle stop, the run-down wait and the moves are posted
        here. None when the move does not unwind, or no controlled unwind passes (then the free move stays and the
        post gate refuses it). The move unwinds by the post validator's own rule (studio.post_validator.run_travel and
        wrist_step; until 2026-12-06 by the net turn of this move alone): the wrist travel summed over the run of
        non-cutting motions it is part of, the records since the last cut, this move and `ahead` (the joints after
        qb up to the next cut), at UNWIND_DEG."""
        qa, qb = np.asarray(qa, float), np.asarray(qb, float)
        if robot.dof != 6:
            return None
        from . import post_validator as _pv_u
        run_ = _pv_u.run_travel(station, recs, robot, tools) + _pv_u.wrist_step(qa, qb)
        chain_ = [qb] + [np.asarray(x, float) for x in (ahead if ahead is not None else [])]
        for a_, b_ in zip(chain_, chain_[1:]):
            run_ = run_ + _pv_u.wrist_step(a_, b_)
        if not (_ll.needs_unwind(robot, qa, qb) or float(np.max(run_)) >= _cell_limits.UNWIND_DEG - 1e-9):
            return None
        unw["needed"] += 1
        f = _upright.fields(station, up_cur["p"])
        plan, why = None, ""
        for variant_ in (0, 1):                         # the tool aligned with axis 4 on one side, then the other
            plan_, why_ = _ll.plan_unwind(robot, qa, qb, work, f, uw_cfg, ll_cfg, float(station.rapid_speed),
                                          str(station.robot), variant=variant_)
            if plan_ is not None:
                Q = plan_["Q"]
                E = np.linspace(ea, eb, len(Q))
                mh_ = motion_hits(Q, E)
                if mh_[1:].any():
                    plan_, why_ = None, "the unwind collides (samples or between them) at {} of {} samples".format(
                        int(mh_[1:].sum()), len(Q))
            if plan_ is not None:
                # round 6: the moves to the unwind pose (retract, linear move) are free moves of the run before the
                # single-axis turns restart it; a run that reaches UNWIND_DEG on them is refused here by name (the
                # gate refuses such a plan too), never posted as a controlled unwind
                legs_, q_l = _pv_u.run_travel(station, recs, robot, tools), qa
                for kr_, qr_, _ in plan_["recs"]:
                    qr_ = np.asarray(qr_, float)
                    if kr_ == "movej" and int((np.abs(qr_ - q_l) > 1e-6).sum()) == 1:
                        break
                    legs_ = legs_ + _pv_u.wrist_step(q_l, qr_)
                    q_l = qr_
                if float(np.max(legs_)) >= _cell_limits.UNWIND_DEG - 1e-9:
                    plan_, why_ = None, ("the run of free moves reaches {:.1f} deg on the way to the unwind pose "
                                         "(at or over {:g} deg): the unwind is needed earlier".format(
                                             float(np.max(legs_)), _cell_limits.UNWIND_DEG))
            if plan_ is not None:
                plan = plan_
                break
            why = why or why_
        if plan is not None:
            Q = plan["Q"]
            E = np.linspace(ea, eb, len(Q))
            if plan is not None and links.under_floor(Q[1:-1]).any():
                plan, why = None, "the unwind goes under the stock bottom or the table top"
        kind_, turn_, _ = _cell_limits.named_move(qa, qb)
        how_ = "unwinds the wrist {:.0f} deg".format(turn_) if kind_ == "unwind" else \
            "changes the {} configuration (the tool-upright rule is not proven on it)".format(
                "wrist" if _ll.wrist_flip(qa, qb) else "arm")
        if plan is None:
            if uw_cfg["missing"] or "safe height" in why:
                unw["missing"] |= set(uw_cfg["missing"])
                text_ = ("WARNING: {}: the move {} as a free swing: {}; a machine post is refused (SIMULATION "
                         "ONLY)".format(what, how_, why))
                msgs.append(text_)
                issues.append(Issue("UNWIND_NOT_PLANNED", "warning", i, text_, turn_, _cell_limits.UNWIND_DEG))
            else:
                fail(i, "UNWIND_REFUSED", "{}: the move {} and no controlled unwind passes: {}".format(
                    what, how_, why))
            return None
        proc.all_off()                                  # the spindle stop (and the water) before the unwind
        recs.append(post.Rec("comment", {"text": "controlled unwind: spindle stopped, run-down {:g} s".format(
            uw_cfg["rundown_s"])}))
        recs.append(post.Rec("dwell", {"seconds": float(uw_cfg["rundown_s"])}))
        q_prev = qa
        # the table angle each record posts: the checked one at the record's end sample (motion_hits ran with E; until
        # 2026-12-06 every record posted eb, so the table turned on the first move while the check spread the turn)
        e_post, at_ = [], 1
        for _, q_, _ in plan["recs"]:
            while at_ < len(Q) - 1 and float(np.max(np.abs(Q[at_] - np.asarray(q_, float)))) > 1e-9:
                at_ += 1
            e_post.append(float(E[at_]))
        for (kind_r, q_, P_), e_r in zip(plan["recs"], e_post):
            d_ = {"q": np.asarray(q_, float).tolist()}
            if kind_r == "movel":
                d_.update(pose=np.asarray(P_, float).tolist(), v=float(station.rapid_speed))
            elif int((np.abs(np.asarray(q_, float) - q_prev) > 1e-6).sum()) == 1:
                d_["unwind"] = True                     # a single-axis turn at the unwind pose
            q_prev = np.asarray(q_, float)
            if table_mode == "e1":
                d_["e1"] = math.degrees(e_r)
            recs.append(post.Rec(kind_r, d_))
            if table_rec is not None and uw_cfg["pose"] is not None and \
                    np.allclose(q_prev[:3], np.asarray(uw_cfg["pose"], float)[:3], atol=1e-4):
                # a fixed table turns while the arm waits at the unwind pose (tucked, spindle stopped)
                recs.append(table_rec)
                table_rec = None
        if table_rec is not None:
            recs.insert(len(recs) - len(plan["recs"]), table_rec)       # not at the pose: before the moves
        t = plan["turns"]
        secs = float(plan["seconds"]) + float(uw_cfg["rundown_s"])
        unw["planned"] += 1
        unw["seconds"] += secs
        text_ = ("{}: unwind: J6 {:+.0f} deg, J4 {:+.0f} deg{} at the unwind pose, spindle stopped (run-down {:g} s), "
                 "about {:.0f} s".format(what, t["J6"], t["J4"], ", J5 aligned and back" if abs(t["J5"]) > 1e-6
                                         else "", uw_cfg["rundown_s"], secs))
        msgs.append(text_)
        issues.append(Issue("UNWIND", "warning", i, text_, float(turn_), _cell_limits.UNWIND_DEG))
        return Q[1:-1], E[1:-1]

    def add(i, label, qs, feed, ok, e1=None, own_unwind=False):
        """A segment; `e1`: table angle per sample (radians), None = the present table angle throughout.
        `own_unwind`: the caller ran the unwind planner on this motion itself (a movej step), none is run again on
        the transition into it."""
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
                        hb = hb | stock_g[0].arm_moves_hit(qs[nf - 1], qs[nf], es[nf - 1], es[nf])
                    if tc_ext > 0:             # the tip up to the length tolerance further (toolchange)
                        hb = hb | _toolchange.moves_hit_extended(cut_guard[0], robot, tc_ext, qs[nf - 1], qs[nf],
                                                                 es[nf - 1], es[nf])
                    for j in nf[hb]:
                        ok[int(j)] = False
                    if hb.any():
                        msgs.append("step {}: {} non-cutting moves of '{}' put the cutter in the part (cutter guard, "
                                    "after planning): marked colliding".format(i + 1, int(hb.sum()), label))
            if stock_g[0] is not None:
                # cutting moves against the stone present (O99: rigid tool bodies and robot links on the motion)
                fd = np.nonzero(np.asarray(feed, bool)[1:] & np.asarray(ok, bool)[:-1] & np.asarray(ok, bool)[1:])[0] + 1
                if len(fd):
                    hc = stock_g[0].cut_moves_hit(qs[fd - 1], qs[fd], es[fd - 1], es[fd], endpoints_checked=True)
                    for j in fd[hc]:
                        ok[int(j)] = False
                    if hc.any():
                        msgs.append("step {}: {} cutting moves of '{}' meet the stone present (tool bodies or arm on "
                                    "the motion, after planning): marked colliding".format(i + 1, int(hc.sum()), label))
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
                    # the motion between the samples too (swept, with the table angles; until 2026-12-05 the samples
                    # only): a contact on the way into a sample marks that sample
                    sw_ = _swept_hits(backend, [prev] + list(tq) + [qs[0]],
                                      [pe] + list(te) + [float(es[0])] if table_mode == "e1" else None, True)
                    hits = [bool(h) or bool(s_) for h, s_ in zip(hits, sw_[:-1])]
                    if sw_[-1]:
                        hits[-1] = True                   # the last piece, into the segment's start
                    tok = [not h for h in hits]
            # a move of 2 deg or less has no samples between its ends: its end (the segment's start) and the motion
            # into it are checked here (samples and swept, with the table angles), like every other move; until
            # 2026-12-05 such a move ran no check at all
            small_bad = False
            if not tq and jump > 1e-12 and backend is not None and getattr(backend, "checks_collision", False):
                small_bad = bool(hit(qs[0], float(es[0]))) or bool(_swept_hits(
                    backend, [prev, qs[0]], [pe, float(es[0])] if table_mode == "e1" else None, True)[0])
            # the mounted statue cutter on the transition's joint motion (prev, its samples, the segment's start)
            gmv = guard_moves([prev] + list(tq) + [qs[0]], [pe] + list(te) + [float(es[0])])[1:]
            for p_, h_ in enumerate(gmv[:-1]):
                if h_:
                    tok[p_] = False
            what = "step {}: into '{}'".format(i + 1, label)
            planned = None
            # the tool-upright rule: a joint move into the segment that turns the tool above horizontal is replaced
            # by linear moves (studio.upright) before any other link planning
            fd_ = np.nonzero(np.asarray(feed, bool))[0]
            # a fixed table's pending turn (a setup) runs inside the unwind when one is needed, while the arm waits at
            # the unwind pose; else the link planner places it (links.index, below). Every transition, a short one
            # too (round 6: a 1.5 deg move with no samples between its ends skipped the unwind after a 179 deg run,
            # and the gate refused the plan at 180.5 deg); round 7: a 0 deg one too, whose run ahead may reach the limit
            un_r = unwind_route(i, what, prev, qs[0], pe, float(es[0]),
                                ahead=qs[1:int(fd_[0]) + 1] if len(fd_) else qs[1:],
                                table_rec=pending[0][0] if pending[0] is not None else None) \
                if (not own_unwind and upright_on()) else None
            if un_r is not None:
                pending[0] = None
            up_r = upright_route(i, what, prev, qs[0], pe, float(es[0])) \
                if (un_r is None and pending[0] is None and tq and upright_on()) else None
            if un_r is not None:
                planned = un_r
            elif up_r is not None:
                recs.extend(up_r[2])
                planned = (up_r[0], up_r[1])
            elif pending[0] is not None:            # a fixed table turns first: the arm waits where it can
                rec, ea, eb = pending[0]
                pending[0] = None
                planned = _index_with_wire_guard(lambda: links.index(what, rec, prev, qs[0], ea, eb))
            elif (tq or gmv.any() or small_bad) and links.on and (not all(tok) or gmv.any() or small_bad or
                                                                  links.under_floor(tq).any() or
                                                                  str(links.cfg.get("replan")) == "all"):
                n_rec = len(recs)
                r = guarded_link(what, prev, qs[0], pe, float(es[0]))
                if r is not None:
                    planned = (r.samples[1:-1], r.samples_e[1:-1])
                    if upright_on() and _upright.scan_records(robot, [post.Rec("tool", {
                            "tcp": robot.tcp_offset.tolist()}), post.Rec("movej", {"q": list(prev)})] +
                            recs[n_rec:])["bad"]:
                        # the planned link turns the tool above horizontal: the linear replacement instead
                        up_r = upright_route(i, what, prev, qs[0], pe, float(es[0]), force=True)
                        if up_r is not None:
                            del recs[n_rec:]
                            recs.extend(up_r[2])
                            planned = (up_r[0], up_r[1])
            if planned is not None:
                tq, te = list(planned[0]), list(planned[1])
                tok = [True] * len(tq)
            else:
                if not all(tok) or gmv.any() or small_bad:   # in contact, no link planned (refused, or planning off)
                    bad_trans.append((int(last.step), int(i)))
                if small_bad:                     # the short move's end is the segment's first sample: marked
                    ok[0] = False
                    msgs.append("step {}: the joint move into '{}' ({:.2f} deg, no sample between its ends) collides "
                                "(its end or the motion into it)".format(i + 1, label, math.degrees(jump)))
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

    def wire_add(straight: bool):
        """add() for the steps with no wire check of their own (calibration and print moves): while a wire tool is
        mounted (wire_g), every move between two samples of a segment is proven clear of the stock box by the wire
        guard as a joint-linear move, and also as a straight tool0 move when the step may post it as one
        (`straight`); every sample is checked too, so a segment of one sample (a first step has no move into it) is
        not passed unchecked (wiresaw fixes 4, finding 3). A sample or move not proven marks its sample not ok and
        the step is refused with the reason."""
        def _add(i, label, qs, feed, ok, e1=None):
            wg_ = wire_g[0]
            Q_ = np.asarray(qs, dtype=float).reshape(-1, robot.dof)
            if wg_ is not None and len(Q_) >= 1:
                E_ = np.full(len(Q_), float(yaw[0])) if e1 is None else np.asarray(e1, dtype=float).reshape(len(Q_))
                pts_ = np.asarray(wg_._hits_only(Q_, E_), bool)              # the samples themselves
                bad_ = pts_.copy()
                h_ = np.zeros(len(Q_) - 1, bool)
                if len(Q_) > 1:                                              # the moves between them, swept
                    h_ = wg_.joint_moves_hit(Q_[:-1], Q_[1:], E_[:-1], E_[1:])
                    if straight:
                        Rw_, tw_ = wg_.work_poses(Q_)
                        h_ = h_ | wg_.table_linear_moves_hit(Rw_[:-1], tw_[:-1], Rw_[1:], tw_[1:], E_[:-1], E_[1:])
                    bad_[1:] |= h_
                if bad_.any():
                    ok = list(np.asarray(ok, bool))
                    for k_ in np.nonzero(bad_)[0]:
                        ok[int(k_)] = False
                    errors.append("step {}: {}: {} of {} samples and {} of {} moves between samples are not proven "
                                  "clear of the stock box by the wire clearance ({}; a wire tool is mounted; wire and "
                                  "bow bodies, swept): refused".format(
                                      i + 1, label, int(pts_.sum()), len(Q_),
                                      int(h_.sum()), len(h_),
                                      "{:g} mm".format(wg_.clearance_mm) if wg_.clearance_mm is not None
                                      else "not set: a gap above 0 mm"))
            add(i, label, qs, feed, ok, e1)
        return _add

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
        planned_here = False
        if pl is None and st.kind in ("statue_rough", "statue_rest_rough"):
            # W4 (studio.reuse): the step plan from the store when every input is the same, else planned here (and
            # stored); a stored plan comes back as a worker's plan does, with its messages and errors on it
            from . import reuse as _reuse
            if _reuse.folder() is not None:
                from .statue_ops import ROUGH_STONE_KEY as _RSK
                p_r = dict(p, **{_RSK: True})
                # whole-setup reuse (studio.reuse.plan_setup): the key leaves the other setups' text out; the stone
                # the stored plan read is compared where it was read
                pl, _side, hit_ = _reuse.plan_setup(
                    dict(i=i, p=p_r, label=label, moves=moves, F=F, wk=wk, q=q, robot=robot, backend=backend,
                         work=work, yaw=yaw[0], table_mode=table_mode, max_feed_points=max_feed_points, tool=tool),
                    msgs, links, st.kind)
                if not hit_:
                    planned_here = True
        if pl is not None and not planned_here:
            msgs.extend(pl.msgs)
            errors.extend(pl.errors)
            links.refused += pl.refused
            links.t3.extend(getattr(pl, "t3", None) or [])
            if not pl.done:
                _cl_backend_state(backend, work, yaw[0])
        elif not planned_here:
            from . import stock_guard as _sg
            ref = _sg.step_ref(station, program, i, st.kind, part)
            p_ = p if ref is None else dict(p, **{_sg.REF_KEY: ref})
            if st.kind in ("statue_rough", "statue_rest_rough"):   # the stone at the step's ends (statue_ops, O61)
                from .statue_ops import ROUGH_STONE_KEY
                p_ = dict(p_, **{ROUGH_STONE_KEY: True})
            pl = _plan_cl(i, p_, label, moves, F, wk, q, robot, backend, links, work, yaw[0], table_mode,
                          max_feed_points, msgs, tool=tool)
        if st.kind == "statue_rest_rough":       # its own record (rest_rough): the stone model credits no rest cut
            rest_plans[i] = (int(p.get("index", 0) or 0), pl)
        else:
            left_out_steps[0] += int(getattr(pl, "left_out", 0) or 0)
        if getattr(pl, "left_out_unknown", False):
            left_out_unknown[0] = True
        if getattr(pl, "causes", None) is not None:
            from . import causes as _causes
            ledger_steps[0] = _causes.add(ledger_steps[0], pl.causes)
            if pl.causes.get("total"):
                msgs.append("step {}: {}".format(i + 1, "; ".join(t.strip() for t in _causes.lines(pl.causes))))
        if st.kind == "statue_rough" and pl.done and not int(getattr(pl, "left_out", 0) or 0) and \
                not (getattr(pl, "beyond_reach", None) or {}).get("all"):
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
            ref_ = _sg.step_ref(station, program, i, st.kind, part)
            sb, _, _, _ = _sg.wrap(backend, robot, work, F, yaw[0], {} if ref_ is None else {_sg.REF_KEY: ref_}, station,
                                part, tool)
            stock_g[0] = sb if isinstance(sb, _sg.StockGuard) else None
            cut_guard[0] = statue_ops.link_guard(sb, robot, work, F, yaw[0])
        # a roughing step: the stone present before the setup while its move in is added, after it from then on
        # (statue_ops.rough_guards, O61); a step that posts nothing leaves the stone before it in place
        rough_g[0] = None
        rough_after = None
        if st.kind in ("statue_rough", "statue_rest_rough"):
            from . import statue_ops as _so_rg
            try:
                gb_, ga_, why_ = _so_rg.rough_guards(backend, robot, work, F, yaw[0], station, part, tool, p)
            except Exception as e_:   # noqa: BLE001 - the stone cannot be modelled: an error, nothing is assumed clear
                gb_, ga_, why_ = None, None, None
                fail(i, "STEP_NOT_READY", "step {}: the stone present at the ends of the roughing step cannot be "
                                          "modelled: {}".format(i + 1, e_))
            if gb_ is None and why_ is not None:
                msgs.append("WARNING: step {}: the stone present is not checked on the moves into and out of this "
                            "roughing step: {}".format(i + 1, why_))
            elif gb_ is not None:
                rough_g[0], rough_after = gb_, ga_
                msgs.append("step {}: the stone present ({}; {}) checked on the move into the step, its first and "
                            "last sample and the moves after it{}".format(i + 1, gb_.model.source, ga_.model.source,
                                                                         "; " + why_ if why_ else ""))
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
        if rough_after is not None:
            rough_g[0] = rough_after             # the setup's cuts are made: the stone it leaves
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

    def change_move(i, tid, guards, q_now):
        """A manual tool change at step i (studio.toolchange): drives off, then the move from the last pose to the
        change pose, planned by the link planner with the stone left at that moment guarded (the guards of the step
        before: its statue cutter, the stone present, the roughing step's stone). Returns the joints after it. No
        motion before (the first mount of a program): no move. The operator stop is the tool_change record (mount)."""
        old = proc.tool
        if old is None or not any(len(s.q) for s in segs):
            return q_now
        # "home" is the cell's home (Station.home, owner 2026-12-06), never a guess: not entered = refused, field named
        qc, why = _toolchange.change_joints(tc_cfg, station, robot,
                                            {station.robot: home_} if home_ is not None else {})
        if qc is None and tc_cfg.get("change_pose") == "home" and home_ is None:
            why = "no home pose entered for the cell (Station.home joints_deg; no default)"
        if qc is None:
            fail(i, "TOOLCHANGE_POSE_UNREACHABLE", "step {}: tool change {} -> {}: {}".format(i + 1, old, tid, why))
            return q_now
        flush_index(i)                         # a table index after the last cut: the table turns first
        proc.all_off()
        tool_mode_for(old)                     # the move to the change pose carries the old tool's bodies
        recs.append(post.Rec("comment", {"text": "tool change {} -> {} ({}): move to the change pose".format(
            old, tid, tc_cfg["mode"])}))
        what = "step {}: tool change {} -> {}: move to the change pose".format(i + 1, old, tid)
        pe = table_now() if table_mode == "e1" else yaw[0]
        keep = (cut_guard[0], stock_g[0], rough_g[0])
        cut_guard[0], stock_g[0], rough_g[0] = guards
        try:
            if links.on:
                n_err = len(errors)
                r = guarded_link(what, q_now, qc, pe, yaw[0])
                if r is None:          # the link planner's typed refusal stands as the error; the change code too
                    text = "step {}: tool change {} -> {}: the move to the change pose was refused ({})".format(
                        i + 1, old, tid, errors[-1] if len(errors) > n_err else "no link")
                    issues.append(Issue("TOOLCHANGE_LINK_REFUSED", "error", i, text))
                    return q_now
                Qm = np.vstack([q_now[None], np.asarray(r.samples[1:-1]).reshape(-1, robot.dof), qc[None]])
                Em = np.concatenate([[pe], np.asarray(r.samples_e[1:-1], float), [yaw[0]]])
                add(i, "tool change to {}: change pose".format(tid), Qm, [False] * len(Qm), [True] * len(Qm),
                    Em if table_mode == "e1" else None)
            else:                      # link planning off: the straight joint move, checked like a movej step
                n = max(2, int(max(np.max(np.abs(qc - q_now)), abs(yaw[0] - pe)) / math.radians(2)) + 1)
                qs_ = [q_now + (qc - q_now) * t_ for t_ in np.linspace(0, 1, n)]
                # its samples, the motion between them (swept) and the guards (motion_hits; until 2026-12-05 the
                # samples and the guards only), with the table turning from pe as E1 (until 2026-12-06 held at the end
                # angle), its start too (until 2026-12-06 a colliding start was not counted)
                es_ = np.linspace(pe, yaw[0], n) if table_mode == "e1" else None
                oks_ = [not h for h in motion_hits(qs_, es_ if es_ is not None else np.full(n, yaw[0]))]
                if not all(oks_):
                    fail(i, "MOVEJ_COLLISION", "step {}: tool change {} -> {}: the move to the change pose collides "
                                               "with the cell and link planning is off: not posted".format(i + 1, old,
                                                                                                         tid))
                add(i, "tool change to {}: change pose".format(tid), qs_, [False] * n, oks_, es_)
                recs.append(post.Rec("movej", {"q": qc.tolist(), "vj": None}))
        finally:
            cut_guard[0], stock_g[0], rough_g[0] = keep
        return qc

    # the collision scene before the first mount: the bodies of the first tool the program names (as a calibration
    # step sets its scene, calib_ops.collision_scene), never the spindle and the bow saw at once (a fresh cell holds
    # both, and they overlap): since 2026-12-06 the first joint move is checked and planned like any other
    tool_mode_for(next((str((s_.params or {}).get("tool")) for s_ in program.steps
                        if str((s_.params or {}).get("tool") or "") in tools), None))

    def _ff_abort(err_msg=None, err_code=None, step_i=None):
        if err_msg:
            errors.append(err_msg)
            if err_code:
                issues.append(Issue(err_code, "error", step_i, err_msg))
        return Expansion(segs, recs, msgs, errors, key="", typed_issues=issues,
                         stats={"link_limits": {"unwinds_needed": unw["needed"], "unwinds_planned": unw["planned"]}})

    if fail_fast and robot.dof == 6:
        # An arm_config.choose trial keeps a candidate only when it has zero errors, zero failed samples and zero
        # unplanned unwinds. If every mounted tool is covered and any fixed movej step stands in another branch code
        # than the pinned candidate, transit_config_changes is guaranteed to refuse the plan: abort before step 0.
        pin_ff = _arm_config.pinned(links.cfg.get(_arm_config.KEY), robot)
        if pin_ff is not None and len(pin_ff) == 1 and not any(
                _arm_config.KEY in (s_.params or {}) for s_ in program.steps):
            tids_ff = {str((s_.params or {}).get("tool") or "") for s_ in program.steps
                       if (s_.params or {}).get("tool")}
            has_mill_ff = any(s_.kind in cam.GENERATORS and s_.kind not in _arm_config.SKIP_KINDS
                              for s_ in program.steps)
            if tids_ff and has_mill_ff and all(t_ in tools and _upright.applies(tools[t_]) for t_ in tids_ff):
                from . import post_validator as _pv_ff0
                for mi_, ms_ in enumerate(program.steps):
                    if ms_.kind != "movej":
                        continue
                    mp_ = ms_.params or {}
                    mj_ = mp_.get("joints")
                    if mp_.get("target"):
                        tg_ = station.target(str(mp_["target"]))
                        mj_ = None if tg_ is None else tg_.get("joints")
                    ja_ff = number_array(mj_) if mj_ is not None else None
                    if ja_ff is not None and ja_ff.shape == (robot.dof,):
                        cm_ = _cfg_code(robot, np.radians(ja_ff))
                        if cm_ >= 0 and cm_ != pin_ff[0]:
                            return _ff_abort(
                                "step {}: movej is in {} (not {}): {}".format(
                                    mi_ + 1, _arm_config.name(robot, cm_), _arm_config.name(robot, pin_ff[0]),
                                    _pv_ff0.CONFIG_TEXT),
                                "CONFIG_CHANGE_REFUSED", mi_)

    ff_state = {"seg": 0, "rec": 0, "prev_q": None, "tcp": np.eye(4), "tool": None, "spindle": None, "table": None,
                "motion": None, "motion_tool": None, "motion_table": None}

    def _ff_step_check():
        """Abort an arm_config.choose trial as soon as a completed step guarantees rejection at arm_config.py:374."""
        if errors:
            return _ff_abort()
        if unw["planned"] < unw["needed"] or any(
                iss.code in _arm_config.UNPLANNED_CODES or iss.severity == "error" for iss in issues):
            return _ff_abort()
        if any(not np.all(s_.ok) for s_ in segs[ff_state["seg"]:]):
            return _ff_abort()
        ff_state["seg"] = len(segs)
        if len(recs) > ff_state["rec"]:
            new_r = recs[ff_state["rec"]:]
            has_mot = any(r_.kind in ("movej", "movel") for r_ in new_r)
            if has_mot and ll_cfg.get("travel") is not None:
                sl_ll = [post.Rec("tool", {"tcp": ff_state["tcp"].tolist()})]
                if ff_state["prev_q"] is not None:
                    sl_ll.append(post.Rec("movej", {"q": ff_state["prev_q"].tolist()}))
                off_ll = len(sl_ll)
                sl_ll += [post.Rec(r_.kind, dict(r_.data)) for r_ in new_r]
                llr_p = _ll.apply(sl_ll, robot, ll_cfg, float(station.rapid_speed))
                if llr_p["refused"]:
                    k_, why_ = llr_p["refused"][0]
                    rk_ = ff_state["rec"] + max(0, k_ - off_ll)
                    si_ = max((n_ for n_, (s_, _) in enumerate(rec_step) if s_ <= rk_), default=None)
                    si_ = None if si_ is None else rec_step[si_][1]
                    return _ff_abort("{}record {}: {}; not posted".format(
                        "step {}: ".format(si_ + 1) if si_ is not None else "", rk_, why_),
                        "LINK_TRAVEL_REFUSED", si_)
            if has_mot and robot.dof == 6:
                from . import post_validator as _pv_ff
                sl_cc = []
                if ff_state["motion"] is not None:
                    if ff_state["motion_tool"] is not None:
                        sl_cc.append(ff_state["motion_tool"])
                    if ff_state["motion_table"] is not None:
                        sl_cc.append(ff_state["motion_table"])
                    sl_cc.append(ff_state["motion"])
                if ff_state["tool"] is not None and ff_state["tool"] is not ff_state["motion_tool"]:
                    sl_cc.append(ff_state["tool"])
                if ff_state["spindle"] is not None:
                    sl_cc.append(ff_state["spindle"])
                if ff_state["table"] is not None and ff_state["table"] is not ff_state["motion_table"]:
                    sl_cc.append(ff_state["table"])
                sl_cc += new_r
                cc_p = _pv_ff.transit_config_changes(station, sl_cc, robot, tools)
                if cc_p:
                    return _ff_abort("1 non-cutting move(s) change the arm configuration: {}".format(
                        _pv_ff.CONFIG_TEXT), "CONFIG_CHANGE_REFUSED", None)
            for r_ in new_r:
                if r_.kind == "tool":
                    ff_state["tool"] = r_
                    ff_state["tcp"] = np.asarray(r_.data.get("tcp", np.eye(4)), float)
                elif r_.kind == "spindle":
                    ff_state["spindle"] = r_
                elif r_.kind == "table":
                    ff_state["table"] = r_
                elif r_.kind in ("movej", "movel"):
                    ff_state["prev_q"] = np.asarray(r_.data["q"], float)
                    ff_state["motion"] = r_
                    ff_state["motion_tool"] = ff_state["tool"]
                    ff_state["motion_table"] = ff_state["table"]
            ff_state["rec"] = len(recs)
        return None

    for i, st in enumerate(program.steps):
        if fail_fast and i > 0:
            aborted_ = _ff_step_check()
            if aborted_ is not None:
                return aborted_
        spec = catalog.BY_ID.get(st.kind)
        if spec is None:
            fail(i, "STEP_NOT_READY", "step {}: unknown kind {}".format(i + 1, st.kind))
            continue
        p = dict(catalog.default_params(spec), **st.params)
        up_cur["kind"], up_cur["p"] = st.kind, p       # the tool-upright rule: the step under way
        rec_step.append((len(recs), i))                # the records from here on belong to step i
        # the step starts from a posted pose (a motion record before it, or given joints): its first cut keeps that
        # pose's arm configuration (start_branch, _leaves_config); before any motion the robot may stand anywhere
        START_POSTED["on"] = q0 is not None or any(r_.kind in ("movej", "movel") for r_ in recs)
        _check_cancel(cancel)
        if progress:
            progress(i, len(program.steps), st.title())
        if st.kind in ("pause", "io", "gripper", "call"):
            flush_index(i)                     # a stop or a signal after a table index: the table turns first
        if st.kind.startswith(("print_", "cal_")) and backend is not None and hasattr(backend, "set_cutter"):
            backend.set_cutter(None)           # a nozzle or a probe on the flange: no cutter in the spindle
        tc_guards = (cut_guard[0], stock_g[0], rough_g[0])   # the stone left before this step (a tool change's move)
        if st.kind not in ("movej", "movel", "comment", "speed"):
            cut_guard[0] = None                # a tool change, a setup or another step: the statue cutter's check ends
            stock_g[0] = None
            rough_g[0] = None                  # ... and the roughing step's stone (its tool, its setup frame)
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
                if tc_cfg is not None and tid != proc.tool:
                    q = change_move(i, tid, tc_guards, q)
                was_ = proc.tool
                tool = mount(i, tid)
                if tc_cfg is not None and was_ is not None and proc.tool != was_:
                    ts_ = tc_cfg.get("time_s")
                    msgs.append("step {}: tool change {} -> {} ({}){}".format(
                        i + 1, was_, tid, tc_cfg["mode"], ": +{:g} s (tool_change.time_s{})".format(
                            float(ts_), "; " + str(tc_cfg["note"]) if tc_cfg.get("note") else "")
                        if ts_ is not None else ": time not stated (tool_change.time_s)"))
            else:
                fail(i, "STEP_NOT_READY", "step {}: tool '{}' is not in the library".format(i + 1, tid))
        elif st.kind == "movej":
            ja_ = number_array(p["joints"]) if p.get("joints") is not None else None
            if p.get("joints") is not None and ja_ is None:     # a bool or a text: not angles
                fail(i, "STEP_NOT_READY", "step {}: joint move to joints that are not numbers: {!r}".format(
                    i + 1, p.get("joints")))
                continue
            if ja_ is not None and ja_.shape != (robot.dof,):   # a scalar, a short list or a matrix (round 4)
                fail(i, "STEP_NOT_READY", "step {}: joint move to {!r}, not a list of {} joint values".format(
                    i + 1, p.get("joints"), robot.dof))
                continue
            if p.get("spindle_stop"):
                # the spindle stop and its run-down before this move (studio.config_split: the move to the home of a
                # split program and its TRANSFER comment run with the spindle stopped and run down, round 6)
                proc.all_off()
                if uw_cfg["rundown_s"] is None:
                    fail(i, "UNWIND_FIELDS_MISSING", "step {}: the spindle stop before the move needs the spindle "
                         "run-down time (Station.unwind spindle_rundown_s, entered; no default)".format(i + 1))
                else:
                    recs.append(post.Rec("comment", {"text": "spindle stopped, run-down {:g} s".format(
                        uw_cfg["rundown_s"])}))
                    recs.append(post.Rec("dwell", {"seconds": float(uw_cfg["rundown_s"])}))
            target = np.radians(np.asarray(p["joints"], dtype=float)) if p.get("joints") is not None else q
            if not np.isfinite(target).all():           # NaN or inf joints: an error of the step, never planned
                fail(i, "STEP_NOT_READY", "step {}: joint move to joints that are not finite numbers: {}".format(
                    i + 1, p.get("joints")))
                continue
            pe = table_now() if table_mode == "e1" else yaw[0]
            n = max(2, int(max(np.max(np.abs(target - q)), abs(yaw[0] - pe)) / math.radians(2)) + 1)
            qs = [q + (target - q) * t for t in np.linspace(0, 1, n)]
            es_ = np.linspace(pe, yaw[0], n) if table_mode == "e1" else None
            # the cell's collision checks on the joint move, at its samples and between them, with the table angles
            # and the statue cutter and stone guards (motion_hits); until 2026-12-05 a short move (two samples) and
            # any move with link planning off ran no check, and none ran the swept check
            mh_j = motion_hits(qs, es_ if es_ is not None else np.full(n, yaw[0]))
            oks_ = [not h for h in mh_j]
            done = False
            if pending[0] is None and upright_on() and float(np.max(np.abs(target - q))) > 0:
                # a wrist unwind runs as the controlled unwind (studio.link_limits); else the tool-upright rule: a
                # joint move that turns the tool above horizontal is replaced by linear moves
                n_rec_ = len(recs)
                un_r = unwind_route(i, "step {}: {}".format(i + 1, st.title()), q, target, pe, yaw[0])
                if un_r is not None:
                    tail_ = recs[n_rec_:]                # its records follow the segment's samples (add first)
                    del recs[n_rec_:]
                    Qm = np.vstack([q[None], np.asarray(un_r[0]).reshape(-1, robot.dof), target[None]])
                    Em = np.concatenate([[pe], np.asarray(un_r[1], float), [yaw[0]]])
                    add(i, st.title(), Qm, [False] * len(Qm), [True] * len(Qm), Em if table_mode == "e1" else None,
                        own_unwind=True)
                    recs.extend(tail_)
                    done = True
                up_r = None if done else upright_route(i, "step {}: {}".format(i + 1, st.title()), q, target, pe,
                                                       yaw[0])
                if up_r is not None:
                    Qm = np.vstack([q[None], np.asarray(up_r[0]).reshape(-1, robot.dof), target[None]])
                    Em = np.concatenate([[pe], np.asarray(up_r[1], float), [yaw[0]]])
                    add(i, st.title(), Qm, [False] * len(Qm), [True] * len(Qm), Em if table_mode == "e1" else None,
                        own_unwind=True)
                    recs.extend(up_r[2])
                    done = True
            if not done and (pending[0] is not None or (links.on and (
                    not all(oks_) or links.under_floor(qs).any()))):
                # the joint move collides, goes under the stock or follows a table index: plan it as a link (the first
                # motion of the program too: until 2026-12-06 it was neither planned nor refused, only marked)
                what = "step {}: {}".format(i + 1, st.title())
                if pending[0] is not None:
                    rec, ea, eb = pending[0]
                    pending[0] = None
                    pl = _index_with_wire_guard(lambda: links.index(what, rec, q, target, ea, eb))
                else:
                    r = guarded_link(what, q, target, pe, yaw[0])
                    pl = None if r is None else (r.samples[1:-1], r.samples_e[1:-1])
                if pl is not None:
                    Qm = np.vstack([q[None], np.asarray(pl[0]).reshape(-1, robot.dof), target[None]])
                    Em = np.concatenate([[pe], np.asarray(pl[1], float), [yaw[0]]])
                    add(i, st.title(), Qm, [False] * len(Qm), [True] * len(Qm),
                        Em if table_mode == "e1" else None, own_unwind=True)
                    done = True
            if not done:
                if not all(oks_) and not links.on:      # its start too (until 2026-12-06 not counted)
                    fail(i, "MOVEJ_COLLISION", "step {}: {}: the joint move collides with the cell (samples or the "
                                               "motion between them) at {} of {} samples and link planning is off: "
                                               "not posted".format(i + 1, st.title(), n - sum(oks_), n))
                add(i, st.title(), qs, [False] * n, oks_, es_, own_unwind=True)
                recs.append(post.Rec("movej", dict({"q": target.tolist(), "vj": float(p.get("speed") or 0) / 100 or None},
                                                   **_axes_hold(p))))
            q = target
        elif st.kind == "movel":
            if p.get("pose") is None:
                fail(i, "STEP_NOT_READY", "step {}: linear move without a pose".format(i + 1))
                continue
            B = number_array(p["pose"])                 # None: a bool or a text in the pose, never converted
            if B is None or B.shape != (4, 4) or not np.isfinite(B).all():  # NaN or inf: never planned
                fail(i, "STEP_NOT_READY", "step {}: linear move to a pose that is not a 4x4 matrix of finite "
                     "numbers: {}".format(i + 1, p.get("pose")))
                continue
            A = robot.tcp(q)
            # samples every 5 mm, every 2 deg of the tool's turn and every 2 deg of the table's (until 2026-12-05 the
            # count came from the travel only: a turn in place had two samples)
            _, rot_ = _upright._rot_axis_angle(B[:3, :3] @ np.asarray(A, float)[:3, :3].T)
            de_ = abs(yaw[0] - table_now()) if table_mode == "e1" else 0.0
            n = max(2, int(np.linalg.norm(B[:3, 3] - A[:3, 3]) / 0.005) + 1,
                    int(math.ceil(max(rot_, de_) / math.radians(2.0))) + 1)
            from .analytic_ik import solve_path
            qs, oks = solve_path(robot, [interp_pose(A, B, t) for t in np.linspace(0, 1, n)], q)
            # the cell's collision checks on the linear move, at its samples and between them (motion_hits), and the
            # stock floor (the linear moves of the tool-upright routes and the unwind are held to it too)
            mh_ = motion_hits(qs, np.linspace(table_now(), yaw[0], n) if table_mode == "e1" else np.full(n, yaw[0]))
            if mh_.any():
                oks = [bool(o) and not h for o, h in zip(oks, mh_)]
                fail(i, "MOVEL_COLLISION", "step {}: {}: the linear move collides with the cell (samples or the motion "
                                           "between them) at {} of {} samples: not posted".format(
                                               i + 1, st.title(), int(mh_.sum()), n))
            uf_ = links.under_floor(np.asarray(qs, float)[1:])
            if uf_.any():
                oks = [bool(o) and not h for o, h in zip(oks, np.concatenate([[False], uf_]))]
                fail(i, "MOVEL_UNDER_FLOOR", "step {}: {}: the linear move goes under the stock bottom or the table top "
                                             "at {} of {} samples: not posted".format(i + 1, st.title(), int(uf_.sum()),
                                                                                      n))
            q = qs[-1]
            es_l = np.linspace(table_now(), yaw[0], n) if table_mode == "e1" else None
            if wire_g[0] is not None:
                # a wire tool is mounted: the wire and the bow along the linear move, proven clear of the stock box
                # between the samples as the post writes it (cross-check finding 2: movel never ran the wire guard)
                wg_ = wire_g[0]
                Qm_ = np.asarray(qs, dtype=float).reshape(-1, robot.dof)
                Em_ = np.asarray(es_l if es_l is not None else np.full(n, yaw[0]), dtype=float)
                Rw_, tw_ = wg_.work_poses(Qm_)
                bad0 = bool(wg_.is_bad(wg_.gaps(*wg_.part_poses(Qm_[:1], Em_[:1])))[0])
                hm_ = wg_.table_linear_moves_hit(Rw_[:-1], tw_[:-1], Rw_[1:], tw_[1:], Em_[:-1], Em_[1:])
                oks = list(oks)
                oks[0] = bool(oks[0]) and not bad0
                for k_ in np.nonzero(hm_)[0]:
                    oks[int(k_) + 1] = False
                if bad0 or hm_.any():
                    errors.append("step {}: linear move: {} of {} moves between samples are not proven clear of the "
                                  "stock box by the wire clearance ({}; wire and bow bodies, swept): refused".format(
                                      i + 1, int(hm_.sum()) + int(bad0), n - 1, "{:g} mm".format(wg_.clearance_mm)
                                      if wg_.clearance_mm is not None else "not set: a gap above 0 mm"))
            add(i, st.title(), qs, [False] * n, oks, es_l)
            recs.append(post.Rec("movel", dict({"q": q.tolist(), "pose": B.tolist(), "v": float(p.get("speed") or 0) or None,
                                                "r": float(p.get("blend") or 0) / 1000}, **_axes_hold(p))))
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
                # turntable yaw absorption (studio.arm_config.table_absorb, plan C.1): the setup's table angle
                # within table_absorb_deg where the setup's milling steps turn the wrist least
                try:
                    lo_a, hi_a = (lo_, hi_) if table_mode == "e1" else (-360.0, 360.0)
                    tw_a = _cell_limits.table_window_deg(cab)
                    if tw_a is not None:
                        # the table's cable allowance on every drive mode (until 2026-12-06 on E1 only: an operator
                        # or I/O table was turned past it and the program was refused at the end)
                        lo_a, hi_a = max(lo_a, tw_a[0]), min(hi_a, tw_a[1])
                    ab_ = _arm_config.table_absorb(station, robot, program, i, p, yaw_deg, lo_a, hi_a, tools,
                                                   part, lambda k: _absorb_moves(program.steps[k], tools, part,
                                                                                 station.stock), q=q)
                except (ValueError, KeyError) as e:
                    fail(i, "STEP_NOT_READY", "step {}: table yaw absorption: {}".format(i + 1, e))
                    ab_ = None
                if ab_ is not None:
                    absorbed.append(dict(ab_, step=i + 1))
                    msgs.append("step {}: table yaw absorption: the setup's table at {:g} deg (given {:g}, turned "
                                "{:+g}); mean wrist turn of its cut samples {} -> {} deg, axis 6 {} -> {} deg (IK "
                                "bound on {} samples, {} turns tried); the table turns only at setups".format(
                                    i + 1, ab_["deg"], ab_["given_deg"], ab_["shift_deg"], ab_["turn_before_deg"],
                                    ab_["turn_after_deg"], ab_["axis6_before_deg"], ab_["axis6_after_deg"],
                                    ab_["samples"], ab_["tried"]))
                    yaw_deg = ab_["deg"]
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
            q = print_ops.run(i, st, p, station, robot, backend, q, wire_add(True), recs, msgs, errors, proc, part,
                              ops_log, motion_hits=lambda Q_: motion_hits(Q_, np.full(len(Q_), yaw[0])))
        elif st.kind.startswith("cal_"):        # cell calibration and scan poses (studio/calib_ops.py)
            from . import calib_ops
            proc.all_off()
            # the collision scene as a machining step sets it (the tool mode of the tool in force, the part at the
            # table angle); the table angle goes to the step, which posts its points only with the table at 0 deg
            scene = calib_ops.collision_scene(tools, proc.tool, [program] + list(station.programs or []), backend,
                                              work, yaw[0])
            if scene:
                msgs.append("step {}: collision scene of the calibration: {}".format(i + 1, scene))
            q = calib_ops.run(i, st, p, station, robot, backend, q, wire_add(False), recs, msgs, errors, part,
                              issues=issues,
                              table_deg=math.degrees(yaw[0]) if station.turntable is not None else None)
        elif st.kind == "wire_ruled":
            tid_w = str(p.get("tool") or proc.tool or "")
            tw_ = tools.get(tid_w)
            wr_mm = wire_radius_mm(tw_) if tw_ is not None else None
            wire_g[0] = _make_wire_stock_guard(station, robot, backend, yaw, wr_mm, check_wire=True,
                                               clearance_mm=wire_clr)
            try:
                links.guard = wire_guard_points(station.robot, robot, getattr(station, "end_effector", ""))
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
            if st.kind == "statue_rest_rough":
                # rest roughing with a long-reach tool (statue_ops.rest_rough, owner 2026-12-02): the roughing tool's
                # and the mounted long tool's bodies, as plain data in the step parameters
                from . import statue_ops as _so_rr
                rtid = str(p.get("rough_tool") or "")
                try:
                    rdat = _so_rr.rest_bodies(backend, robot, station, tool, tools.get(rtid), p) \
                        if rtid in tools else None
                except Exception as e_rr:   # noqa: BLE001 - not known: the step is not planned
                    rdat, rtid = None, "{} ({})".format(rtid, e_rr)
                if rdat is None:
                    fail(i, "STEP_NOT_READY", "step {}: rest roughing needs its roughing tool '{}' in the library and "
                                              "a collision cell with coaxial tool bodies".format(i + 1, rtid))
                    continue
                p = dict(p, **{_so_rr.REST_KEY: rdat})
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
    if fail_fast:
        aborted_ = _ff_step_check()
        if aborted_ is not None:
            return aborted_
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
    # the tool-upright rule on every posted motion and every cutting sample (studio.upright, owner 2026-12-05): the
    # check the post gate runs again; a move or a cut that breaks it is refused, never posted
    # the link-move limits of the cell (studio.link_limits, owner 2026-12-05): every non-cutting joint move at the link
    # speed, a move over the link travel split on its own path; the cycle time before and after (estimate)
    import time as _time_ll
    t_ll = _time_ll.perf_counter()
    from .. import estimate as _est
    cyc0 = _est.estimate(recs).seconds
    llr = _ll.apply(recs, robot, ll_cfg, float(station.rapid_speed))
    rec_step[:] = [(llr["map"][s_] if s_ < len(llr["map"]) else len(llr["records"]), i_) for s_, i_ in rec_step]
    recs[:] = llr["records"]
    cyc1 = _est.estimate(recs).seconds

    def _step_at(k_):
        j_ = max((n_ for n_, (s_, _) in enumerate(rec_step) if s_ <= k_), default=None)
        return None if j_ is None else rec_step[j_][1]
    for k_, why_ in llr["refused"]:
        fail(_step_at(k_), "LINK_TRAVEL_REFUSED", "{}record {}: {}; not posted".format(
            "step {}: ".format(_step_at(k_) + 1) if _step_at(k_) is not None else "", k_, why_))
    for m_ in llr["named"]:
        i_ = _step_at(m_["index"])
        text_ = "{}{} link (record {}): wrist {:.0f} deg, axis 1 {:.0f} deg, posted at {}".format(
            "step {}: ".format(i_ + 1) if i_ is not None else "", m_["kind"], m_["index"], m_["turn_deg"],
            m_["j1_deg"], "{:.0f} % axis speed".format(100.0 * float(m_["vj"])) if m_.get("vj") else
            "{:g} mm/s".format(float(m_["v"])) if m_.get("v") else "the controller's default speed")
        issues.append(Issue("LINK_" + m_["kind"].upper(), "warning", i_, text_, m_["turn_deg"], None))
    g_ll = _ll.gate_check(station, recs, robot)
    if g_ll is not None:
        text_ = g_ll[0].replace("not posted: ", "", 1)
        if g_ll[1]:
            msgs.append("WARNING: " + text_ + " (SIMULATION ONLY)")
        else:
            errors.append(text_)
            issues.append(Issue("LINK_LIMITS", "error", None, text_))
    ll_missing = sorted(set(ll_cfg["missing"]) | unw["missing"])
    if ll_cfg["missing"]:
        text_ = ("WARNING: no link-move limits entered ({}; no default): links post at the controller's default speed "
                 "and length; a machine post is refused (SIMULATION ONLY)".format(", ".join(ll_cfg["missing"])))
        msgs.append(text_)
        issues.append(Issue("LINK_LIMITS_MISSING", "warning", None, text_))
    ll_stats = {"links_checked": llr["checked"], "links_over_travel": llr["over"], "links_split": llr["split"],
                "links_refused": len(llr["refused"]), "named_moves": len(llr["named"]),
                "unwinds_needed": unw["needed"], "unwinds_planned": unw["planned"],
                "unwind_s": round(unw["seconds"], 1), "cycle_s_before_limits": round(cyc0, 1),
                "cycle_s": round(cyc1, 1), "fields_missing": ll_missing, "link_speed": ll_cfg["speed_how"],
                "seconds": _time_ll.perf_counter() - t_ll}
    msgs.append("link limits: {} links checked, {} over the travel ({} split, {} refused), {} named moves, {} unwinds "
                "({} controlled, {:.0f} s); cycle estimate {:.0f} s -> {:.0f} s".format(
                    llr["checked"], llr["over"], llr["split"], len(llr["refused"]), len(llr["named"]), unw["needed"],
                    unw["planned"], unw["seconds"], cyc0, cyc1))
    # a step's own approach distance goes on its motion records, so the final check and the post gate inherit the
    # approach and retract of its cuts up to that distance (until 2026-12-05 both read the station's alone)
    for n_, (k0_, i_) in enumerate(rec_step):
        k1_ = rec_step[n_ + 1][0] if n_ + 1 < len(rec_step) else len(recs)
        ap_ = _upright._num((program.steps[i_].params or {}).get("approach_mm")) if 0 <= i_ < len(program.steps) \
            else None
        if ap_ is not None and ap_ >= 0:
            for r_ in recs[k0_:k1_]:
                if r_.kind in ("movej", "movel"):
                    r_.data["approach_mm"] = float(ap_)
    upc = _upright.final_check(robot, recs, segs, program, station, tools, rec_step, up["why"], up["replaced"])
    for code_, sev_, i_, text_, v_, l_ in upc["issues"]:
        if sev_ == "error":
            errors.append(text_)
        issues.append(Issue(code_, sev_, i_, text_, v_, l_))
    msgs.extend(upc["messages"])
    up_stats = dict(upc["stats"], replace_s=up["s"])
    # the cell's enclosure bodies, zones and tool-direction cone (studio.enclosure): one record per blocking limit
    from . import enclosure as _encl
    enc = _encl.final_check(robot, recs, segs, station, rec_step, backend, upc.get("records"))
    for code_, sev_, i_, text_, v_, l_ in enc["issues"]:
        if sev_ == "error":
            errors.append(text_)
        issues.append(Issue(code_, sev_, i_, text_, v_, l_))
    msgs.extend(enc["messages"])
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
    rest_own = [s for s in segs if s.step in rest_plans and not str(s.label).startswith("transition")]
    rough_rec = _sg.record_rough(program, station, sum(int((~s.ok).sum()) for s in segs if not any(
                                     s is r_ for r_ in rest_own)), len(errors),
                                 left_out_steps[0], left_out_unknown[0], cuts=rough_cuts, trimmed=trimmed_steps,
                                 part=part)
    if isinstance(rough_rec, dict) and rest_plans:
        # what each rest setup posts of its cuts, by position (2026-12-03, per-tool floors P2): posted, left with
        # their causes, drop; the same lists as a roughing setup's, under "rest_cuts". The stone model credits none
        # of them (it reads "cuts" only); studio.rough_closure reads them to raise the rest tool's own floors
        import hashlib
        from . import statue_ops as _so_rc
        rest_cuts: Dict[str, dict] = {}
        for i_, (idx_, pl_) in sorted(rest_plans.items()):
            rep_ = _so_rc.rough_cut_report(pl_, entry_bad=any(b_ == i_ for _, b_ in bad_trans),
                                           exit_bad=any(a_ == i_ for a_, _ in bad_trans))
            have_ = rest_cuts.setdefault(str(idx_), {"posted": [], "left": [], "drop": []})
            for k_ in have_:
                have_[k_] += rep_[k_]
            # the runs the generator dropped before planning (their rapid down the axis meets stone): typed rows
            have_["left"] += [list(r_) for r_ in (_so_rc.REST_LAST.get(idx_) or {}).get("descent_rows") or []]
        rough_rec["rest_cuts"] = rest_cuts
        rough_rec["rest_cuts_sha"] = hashlib.sha1(json.dumps(rest_cuts, sort_keys=True,
                                                             default=str).encode()).hexdigest()
    # every refused link, typed (linkplan.FAIL_*), with the body pair and depth of an end in collision and the
    # other postures tried (2026-12-02): in the stats and in the roughing record
    link_refusals = [{k: v for k, v in r.items() if k != "refusal"} for r in links.t3 if r.get("refusal")]
    if isinstance(rough_rec, dict) and link_refusals:
        rough_rec["link_refusals"] = link_refusals
    if isinstance(rough_rec, dict) and rough_plans:
        # the cut samples beyond the tool's reach, per setup (statue_ops.reach_report, owner 2026-12-02): not
        # planned, so in none of unreachable, left_out, errors; their stone is kept by the stone model (no credit).
        # A report: the roughing-record rule (stock_guard.rough_refusal) does not read it
        btr = {str(idx_): dict(pl_.beyond_reach) for i_, (idx_, pl_) in sorted(rough_plans.items())
               if getattr(pl_, "beyond_reach", None)}
        if btr:
            rough_rec["beyond_tool_reach"] = {
                "samples": int(sum(int(v["samples"]) for v in btr.values())),
                "stone_left_mm3": round(float(sum(float(v["stone_left_mm3"]) for v in btr.values())), 1),
                "setups": btr}
        # the cause of each unreachable roughing sample the O71 check marks, per setup, with its body and gap
        # (studio.causes.unreachable_ledger, 2026-12-02); the rest of `unreachable` is counted as not classified
        from . import causes as _causes_u
        rows_u: Dict[str, list] = {}
        for i_, (idx_, pl_) in sorted(rough_plans.items()):
            rows_u.setdefault(str(idx_), []).extend(getattr(pl_, "unreachable_at", None) or [])
        rough_rec["unreachable_causes"] = _causes_u.unreachable_ledger(rows_u, rough_rec.get("unreachable", 0))
    if isinstance(rough_rec, dict) and rest_plans:
        # the rest roughing steps (statue_ops.rest_rough, owner 2026-12-02): per setup the cuts kept, the stone they
        # remove and the stone still beyond reach (the generator's report), with the samples the planner did not
        # reach and left out. A report: the stone model of the later steps credits no rest cut, so the roughing-record
        # rule does not read it
        from . import statue_ops as _so_rest
        rsu: Dict[str, dict] = {}
        for i_, (idx_, pl_) in sorted(rest_plans.items()):
            rep_ = dict(_so_rest.REPORTS.get("statue_rest_rough[{}]".format(idx_)) or {})
            if len(rep_.get("rows") or []) > 200:      # the first rows only (the record stays small)
                rep_["rows"] = rep_["rows"][:200]
            rep_["step"] = i_ + 1
            rep_["left_out"] = int(getattr(pl_, "left_out", 0) or 0)
            rep_["unreachable"] = int(sum(int((~s.ok).sum()) for s in rest_own if s.step == i_))
            rsu[str(idx_)] = rep_
        rough_rec["rest_rough"] = {
            "steps": len(rsu), "cut_samples": int(sum(int(v.get("cut_samples") or 0) for v in rsu.values())),
            "stone_removed_mm3": round(float(sum(float(v.get("stone_removed_mm3") or 0) for v in rsu.values())), 1),
            "stone_still_beyond_reach_mm3": round(float(min(
                (float(v.get("stone_still_beyond_reach_mm3") or 0) for v in rsu.values()), default=0.0)), 1),
            "stone_target_left_mm3": round(float(min(
                (float(v.get("stone_target_left_mm3") or 0) for v in rsu.values()), default=0.0)), 1),
            "beyond_long_tool_reach": int(sum(int(v.get("beyond_long_tool_reach") or 0) for v in rsu.values())),
            "unreachable": int(sum(v["unreachable"] for v in rsu.values())),
            "left_out": int(sum(v["left_out"] for v in rsu.values())), "setups": rsu}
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
    mu_state, mu_text = machine_until_status(station, program)
    sim_only = ""
    if mu_state == "unknown":
        errors.append(mu_text)
        issues.append(Issue("MACHINE_UNTIL_UNKNOWN", "error", None, mu_text))
    elif mu_state == "simulated_only":
        sim_only = mu_text
        msg_ = "program {}: {}".format(program.name, mu_text)
        msgs.append(msg_)
        issues.append(Issue("PROGRAM_SIMULATED_ONLY", "info", None, msg_))
    # tool changes of this program (studio.toolchange; toolchange.job_summary sums a job's programs): the mounted
    # tools in order; the first mount is not a change. Setups are not regrouped by tool (counted, not reordered)
    tc_seq = [str(r.data.get("id", "")) for r in recs if r.kind == "tool_change"]
    tc_n = max(len(tc_seq) - 1, 0)
    tc_per = None if tc_cfg is None or tc_cfg.get("time_s") is None else float(tc_cfg["time_s"])
    tc_stats = {"sequence": tc_seq, "changes": tc_n, "distinct_tools": len(set(tc_seq)),
                "time_per_change_s": tc_per, "time_s": None if tc_per is None else tc_n * tc_per}
    if tc_cfg is not None:
        msg_ = "tool changes: {} ({}; {} tools{}){}".format(
            tc_n, " -> ".join(tc_seq) or "none", len(set(tc_seq)),
            "; {} change(s) return to a tool used before".format(len(tc_seq) - len(set(tc_seq)))
            if len(tc_seq) > len(set(tc_seq)) else "",
            ", time {:g} s at {:g} s per change".format(tc_n * tc_per, tc_per) if tc_per is not None else
            ", time not stated (tool_change.time_s)")
        msgs.append(msg_)
        issues.append(Issue("TOOLCHANGE_COUNT", "info", None, msg_, float(tc_n)))
    checked = bool(backend is not None and getattr(backend, "checks_collision", False))
    from . import post_validator as _pv
    # one arm configuration per program (owner 2026-12-06): a transit that changes it is an error here and refused
    # at the post gate, with the split suggestion
    cc_ = _pv.transit_config_changes(station, recs, robot, tools)
    if cc_:
        e_ = "{} non-cutting move(s) change the arm configuration (first record {}): {}".format(
            len(cc_), cc_[0], _pv.CONFIG_TEXT)
        errors.append(e_)
        issues.append(Issue("CONFIG_CHANGE_REFUSED", "error", None, e_))
    if checked:
        # the swept collision check of every non-cutting motion of the final records, as posted (studio.post_validator,
        # owner 2026-12-06): each result goes on its record, keyed by its posted joints; the post gate refuses a
        # non-cutting motion without one (fail closed), whatever produced it
        sw_ = _pv.swept_pass(station, recs, robot, backend, tools, final_yaw=yaw[0])
        if sw_["hits"]:
            # a contact is a colliding motion: the post gate refuses it unless the post allows colliding samples
            w_ = ("WARNING: {} posted non-cutting motion(s) collide on their swept check (first record {}): not "
                  "posted unless colliding samples are allowed".format(len(sw_["hits"]), sw_["hits"][0]))
            msgs.append(w_)
            issues.append(Issue("SWEPT_CONTACT", "warning", None, w_))
        if sw_["unproven"]:
            w_ = ("WARNING: {} posted non-cutting motion(s) have no swept collision check (no continuous check in the "
                  "backend, or no continuous solution of a linear move; first record {}): the post gate refuses "
                  "them".format(len(sw_["unproven"]), sw_["unproven"][0]))
            msgs.append(w_)
            issues.append(Issue("SWEPT_NOT_PROVEN", "warning", None, w_))
        if sw_.get("encl_hits"):
            # the enclosure bodies on the posted motions (cutting or not; studio.enclosure.BodyCheck): always refused
            e_ = ("{} posted motion(s) come nearer an enclosure body than its clearance or are not proven clear of it "
                  "(first record {}): refused (not posted)".format(len(sw_["encl_hits"]), sw_["encl_hits"][0]))
            errors.append(e_)
            issues.append(Issue("ENCLOSURE_VIOLATION", "error", None, e_))
        if sw_.get("encl_unproven"):
            w_ = ("WARNING: {} posted motion(s) have no enclosure-body check (no continuous solution of a linear move; "
                  "first record {}): the post gate refuses them".format(len(sw_["encl_unproven"]),
                                                                       sw_["encl_unproven"][0]))
            msgs.append(w_)
            issues.append(Issue("ENCLOSURE_NOT_PROVEN", "warning", None, w_))
    # owner 2026-12-06 ("window + warning"): a cutting run that turns the wrist over 360 deg in total posts with a
    # warning (typed issue, setup sheet, program header); never a refusal on its own
    for iss_ in cut_run_issues(station, recs, robot, tools):
        msgs.append(iss_.message)
        issues.append(iss_)
    # round 6 (spin-fix audit): the samples not reached (or colliding) as typed warnings per step, so the issue list
    # and the setup sheet show them (the post gate refuses them unless the post allows them)
    nr_: Dict[int, int] = {}
    for s_ in segs:
        n_ = int((~np.asarray(s_.ok, bool)).sum())
        if n_:
            nr_[int(s_.step)] = nr_.get(int(s_.step), 0) + n_
    for st_i, n_ in sorted(nr_.items()):
        issues.append(Issue("NOT_REACHED", "warning", st_i, "step {}: {} samples not reached or colliding: not posted "
                            "unless the post allows unreachable samples".format(st_i + 1, n_), float(n_)))
    for e in errors:
        msgs.append("ERROR " + e)
    return Expansion(segs, recs, msgs, errors, station_key(station, program, checked), ops_log,
                     list(offcut_state.get("pieces", [])), typed_issues=issues, collisions=checked,
                     stats={"links_planned": links.planned, "link_plan_s": links.plan_s,
                            "tier3": _tier3_summary([r for r in links.t3 if not r.get("clr") and
                                                     not r.get("refusal")]),
                            "link_refusals": link_refusals, "tool_changes": tc_stats, "upright": up_stats,
                            "link_limits": ll_stats, "table_absorb": absorbed, "limits": enc["stats"],
                            "clearance": _clearance_summary([r for r in links.t3 if r.get("clr")]),
                            "wire_stock_missing": wire_stock_why},
                     collision=collision, body_gaps=gaps, cable=cable, cell_warnings=list(cell_warn), rough_record=rough_rec,
                     left_out_causes=ledger_steps[0], simulated_only=sim_only)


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
    rest = np.nonzero(~hb)[0]
    if len(rest):
        if hasattr(sg, "arm_moves_hit"):
            hb[rest] = sg.arm_moves_hit(QA[rest], QB[rest], EA[rest], EB[rest])
        else:
            for r in rest:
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


def _end_tilt_trim(i, robot, work, F, yaw, links, gb, ga, backend, ends, rmoves, qs, oks, poses, chosen, e_rad, e1m,
                   dwell_after, q, left_out_, causes_, left_at_, trim_, msgs, corners=None):
    """The ends of a roughing step that clear_step_ends could not clear (`ends`): tilted (statue_ops.tilt_step_ends,
    up to the station's end_tilt_max_deg), else trimmed (statue_ops.trim_step_ends). The cut samples trimmed are left
    out with the cause trimmed_near_miss and counted (ClPlan.left_out, causes, left_at, trimmed with an estimate of
    the stone they leave). Returns the step's arrays and counts, changed."""
    from . import statue_ops as SO
    from . import causes as _causes
    lim = math.radians(SO.ROUGH_CUT_JUMP_DEG)
    e_deg = np.degrees(np.asarray(e_rad, float))
    bad_of = {"last": ga.in_collision, "first": gb.in_collision}
    why = {}
    for end in ends:                                        # why: the body and its gap at the end as planned
        k0 = [k for k in range(len(qs)) if oks[k]]
        if k0:
            k0 = k0[-1] if end == "last" else k0[0]
            why[end] = SO.end_gap_text(ga if end == "last" else gb, qs[k0], float(e_rad[k0]))
    tmax = SO.end_tilt_max(links.station)
    rmoves = list(rmoves)
    old = list(rmoves)
    trep = SO.tilt_step_ends(robot, rmoves, qs, oks, chosen, e_deg, yaw, work, F, lim, ends, ga.in_collision,
                             gb.in_collision, SO.rough_sample_bad(backend, ga, [m[0] for m in rmoves], FEED_KINDS),
                             tmax, SO.rough_cut_bad(ga), within_step=True, cut=FEED_KINDS)
    if trep.get("changed"):
        Fr, wk = SO._frames(work, F, yaw)
        poses = list(poses)
        for k in trep["changed"]:
            poses[k] = SO._pose_of(rmoves[k], e_deg[k], yaw, Fr, wk, chosen[k])
            if corners is not None and id(old[k]) in corners:
                corners.add(id(rmoves[k]))                  # a tilted corner stays a corner (posted)
        q = np.asarray(qs[-1], float)
    for end in ends:
        if trep.get(end) == "tilted":
            msgs.append("step {}: {} end tilted {:g} deg (direction {:g} deg from the lead) over {} samples so the "
                        "link clears: no spin or posture cleared it ({})".format(
                            i + 1, end, trep[end + "_tilt_deg"], trep[end + "_tilt_dir_deg"],
                            trep[end + "_tilt_samples"], why.get(end, "")))
    rest = [e for e in ends if trep.get(e) != "tilted"]
    if not rest:
        return qs, oks, rmoves, poses, chosen, e_rad, e1m, dwell_after, q, left_out_, causes_, left_at_, trim_
    tilt_txt = "end_tilt_max_deg not set (no tilt)" if tmax is None or tmax <= 0 else \
        "no tilt up to {:g} deg cleared it".format(tmax)
    tr = SO.trim_step_ends(qs, oks, e_deg, rest, bad_of["last"] if "last" in rest else None,
                           bad_of["first"] if "first" in rest else None)
    lo, hi = tr["lo"], tr["hi"]
    n = len(rmoves)
    for end in rest:
        if tr.get(end) != "trimmed":
            msgs.append("step {}: {} end not cleared: no spin, posture or tilt clears it and no sample of the step "
                        "does ({}; {}): kept, its link is refused".format(i + 1, end, why.get(end, ""), tilt_txt))
    if lo == 0 and hi == n:
        return qs, oks, rmoves, poses, chosen, e_rad, e1m, dwell_after, q, left_out_, causes_, left_at_, trim_
    for end, ks in (("first", range(0, lo)), ("last", range(hi, n))):
        ks = list(ks)
        if not ks:
            continue
        cuts = [k for k in ks if rmoves[k][0] in FEED_KINDS and oks[k]]
        mm3 = 0.0
        if cuts and hasattr(ga, "cut_radius"):
            Q = np.asarray([qs[k] for k in cuts], float)
            tips, axes = ga._part_poses_many(robot.tcp_many(Q), np.asarray(e_rad, float)[cuts])
            mm3 = SO.stone_left_mm3(gb, ga, tips, axes, ga.cut_radius, ga.cut_flute)
        left_at_ = list(left_at_) + [[round(float(v), 6) for v in np.asarray(rmoves[k][1], float)] +
                                     ["trimmed_near_miss"] for k in cuts]
        left_out_ += len(cuts)
        causes_ = _causes.add(causes_, {"total": len(cuts),
                                        "causes": {"trimmed_near_miss": len(cuts)} if cuts else {}})
        trim_ = list(trim_) + [{"where": "{} end (near miss)".format(end), "samples": len(ks),
                                "cut_samples": len(cuts), "cause": "trimmed_near_miss",
                                "stone_left_mm3": round(mm3, 1)}]
        msgs.append("step {}: {} end trimmed: {} samples ({} cuts, cause trimmed_near_miss, about {:.3g} dm3 of "
                    "stone left for the rest machining) so the link clears ({}; {})".format(
                        i + 1, end, len(ks), len(cuts), mm3 / 1e6, why.get(end, ""), tilt_txt))
    rmoves, qs, oks, poses = rmoves[lo:hi], list(qs[lo:hi]), list(oks[lo:hi]), list(poses[lo:hi])
    chosen = list(chosen[lo:hi])
    if e1m is not None:
        e1m = np.asarray(e1m, float)[lo:hi]
    e_rad = np.asarray(e_rad, float)[lo:hi]
    dwell_after = {k - lo: v for k, v in dwell_after.items() if lo <= k < hi}
    q = np.asarray(qs[-1], float)
    return qs, oks, rmoves, poses, chosen, e_rad, e1m, dwell_after, q, left_out_, causes_, left_at_, trim_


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


def wire_guard_points(robot_name: str, robot: Optional[Robot] = None, end_effector: str = "") -> np.ndarray:
    """Points (m, tool0 frame) the below-stock guard checks on a wire step: the flange origin, the two ends of the
    wire, then the corners or rim samples of the bow's rigid bodies. When `end_effector` names a wire_saw file, its
    exact guard_points_m() are returned; otherwise cells/make_cells.py WIRE_TOOLS (or URDF pulley visuals) are used."""
    if end_effector:
        from .. import endeffector as _ee
        key = robot_name + "::" + str(Path(end_effector).resolve())
        if key in _WIRE_GUARD:
            return _WIRE_GUARD[key]
        ee = _ee.load(end_effector)
        if ee.kind == "wire_saw":
            out = ee.guard_points_m()
            _WIRE_GUARD[key] = out
            return out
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
        from . import toolchange as _tc
        # with a tool change: the guards also check each link with the tip this much further (toolchange)
        self.tool_ext_mm = _tc.joint_check_extension_mm(station)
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
        from . import toolchange as _tc
        be = _tc.extended_backend(self.backend, self.robot, self.tool_ext_mm)
        from . import reuse as _reuse
        res = _reuse.link_call(lambda: linkplan.plan_link(self.robot, be, np.asarray(qa, float),
                                                          np.asarray(qb, float), scene, options=opt),
                               self.robot, be, qa, qb, scene, opt)       # W4b: the store, or planned here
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

    def refuse(self, what: str, reason: str, res=None):
        """A refused link: an error. With the planner's result `res` the message leads with its typed failure
        (linkplan.FAIL_*: start invalid, goal invalid, timeout, iteration limit, other) and names the body pair and
        depth of an end in collision; the typed row goes to the record (Expansion.stats["link_refusals"])."""
        self.refused += 1
        f = str(getattr(res, "failure", "") or "")
        if f and not reason.startswith(f):
            reason = "{}: {}".format(f, reason)
        self.errors.append("{}: link refused (not posted): {}".format(what, reason))
        if res is not None and hasattr(res, "typed"):
            self.t3.append(dict(res.typed(), refusal=True, what=str(what)))

    def records(self, res):
        return res.records(self.robot, float(self.station.rapid_speed))

    def link(self, what: str, qa, qb, ea: float, eb: float, linear: bool = False):
        """A replanned link: (samples between the ends, their table angles) with its records posted (the goal
        included), or None when refused (an error stands, nothing is posted)."""
        res = self.plan(qa, qb, ea, eb, linear)
        if not res.ok:
            self.refuse(what, res.reason, res)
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
        # positioner fix 11: the axes of the cell that runs the check (planner.ext_axes). A table joint takes the angle;
        # a fixed table has the part placed at it. Flags that disagree with the cell, or a two-axis positioner (its
        # pose is an (E1, E2) pair, not a table angle), are refused: the first angle counts as a touch.
        from .planner import _axes_refused, ext_axes
        ne, why = ext_axes(be)
        if why or ne >= 2:
            _axes_refused(be, why or "a fixed-table index on a backend with {} external axes: refused".format(ne))
            return math.degrees(float(ea)) or 1e-9
        placed = False
        try:
            for e in np.linspace(ea, eb, n + 1):
                if ne == 1:
                    hit = be.in_collision(q, float(e))
                else:
                    if hasattr(be, "place_part"):
                        be.place_part(work, float(e))
                        placed = True
                    hit = be.in_collision(q)
                if hit:
                    return math.degrees(float(e)) or 1e-9
        finally:
            if placed:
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
                    res.reason + " | no waiting pose (park target, home, home turned 90 deg) is clear", res)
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
                            self.refuse(lab, res.reason, res)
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


# Station fields left out of station_canonical, each proven not to enter a plan or a check verdict (a code search of
# the readers, 2026-12-07). Every other field is in, whatever it holds.
KEY_EXCLUDED = {
    "controller": "the controller profile (program size limits, state, history) is read only at the post itself "
                  "(controller.resolve in post_program, live from the station), never by the expansion or its checks",
    "close_rounds": "the closure's round budget is read only by rough_closure.close_loop, which calls simulate again; "
                    "no plan or check reads it",
}
# an empty enclosure or tool_direction is no enclosure, no cone: every reader tests it for truth (enclosure.present,
# settings, orientation_limits), so {} and None plan alike and keep one key (test_enclosure_fix2)
KEY_EMPTY_AS_NONE = ("enclosure", "tool_direction")
# file references: these fields are paths (relative ones as the station file loaded them); nested entries under these
# keys, or any string ending in one of FILE_EXTS, are paths too. A JSON file's own such entries are followed (relative
# to its folder) at any depth, each file once (a cycle ends there); past FILE_DEPTH levels the key is made never to
# match (fail closed) instead of stopping silently (round 4 stopped at 2 levels)
FILE_FIELDS = ("part_path", "ruled_path", "tool_library", "cell_io", "end_effector")
FILE_KEYS = ("mesh", "file", "path", "stl", "part_path", "ruled_path", "mesh_path")
FILE_EXTS = (".stl", ".obj", ".ply", ".off", ".json", ".csv", ".step", ".stp", ".iges", ".igs", ".3dm", ".npz",
             ".npy", ".urdf", ".dae", ".e57", ".las", ".laz", ".xyz", ".pts", ".gh")
FILE_DEPTH = 64


def _norm(v):
    """A JSON-able copy with string keys (sorted on dump) and arrays as lists (never numpy's shortened text)."""
    if isinstance(v, dict):
        return {str(k): _norm(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, np.ndarray):
        return _norm(v.tolist())
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if hasattr(v, "__dataclass_fields__"):
        return _norm(asdict(v))
    return repr(v)


def _canon_json(v) -> str:
    return json.dumps(_norm(v), sort_keys=True, separators=(",", ":"), allow_nan=True)


def file_sha256(path) -> str:
    """SHA-256 of a file's bytes. Missing or unreadable: a unique value ("unreadable:" + random) that never equals
    another key, so no cached plan stands for it (fail closed)."""
    import hashlib
    import uuid
    # every call reads the bytes: a cache by (path, size, mtime) returned a stale digest for a file rewritten with the
    # same size and time (round 4, files over 1 MB); fail closed costs a read per key
    try:
        p = Path(str(path))
        if not p.is_file():
            raise OSError("not a file")
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except (OSError, ValueError):
        return "unreadable:" + uuid.uuid4().hex


def _is_path_value(key: str, v) -> bool:
    if not isinstance(v, str) or not v.strip() or v.strip() == "default":
        return False
    return str(key).lower() in FILE_KEYS or v.strip().lower().endswith(FILE_EXTS)


def referenced_files(station, program: Optional[Program] = None) -> Dict[str, str]:
    """{where: SHA-256 of the bytes} of every file the station (and the program's steps) references: FILE_FIELDS,
    every nested path entry (fixture and enclosure meshes, a spindle's files, ...), and the files those JSON files
    reference in turn. cell_io "default" is the cell's shipped file. A missing or unreadable file: file_sha256."""
    out: Dict[str, str] = {}
    seen = set()

    def take(where, path, base, depth):
        p = Path(path)
        if not p.is_absolute() and base is not None:
            p = Path(base) / p
        out[where + "=" + str(path)] = file_sha256(p)
        if depth >= FILE_DEPTH and p.suffix.lower() == ".json":
            import uuid
            out[where + ">too deep"] = "unreadable:" + uuid.uuid4().hex       # not followed: never matches
            return
        if p.suffix.lower() == ".json" and p.is_file() and str(p) not in seen:
            seen.add(str(p))
            try:
                inner = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return
            walk(inner, where + ">", p.parent, depth + 1)

    def walk(v, where, base, depth):
        if isinstance(v, dict):
            for k, x in v.items():
                if _is_path_value(k, x):
                    take("{}{}".format(where, k), x.strip(), base, depth)
                else:
                    walk(x, "{}{}.".format(where, k), base, depth)
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                if isinstance(x, str) and _is_path_value("", x):
                    take("{}{}".format(where, i), x.strip(), base, depth)
                else:
                    walk(x, "{}{}.".format(where, i), base, depth)
    d = asdict(station)
    for k in FILE_FIELDS:
        v = d.pop(k, "")
        if k == "cell_io" and v == "default":
            take(k, str(CELLS / "{}_io.json".format(station.robot)), None, 0)
        elif isinstance(v, str) and v.strip() and v.strip() != "default":
            take(k, v.strip(), None, 0)
    for k in KEY_EXCLUDED:
        d.pop(k, None)
    walk(d, "", None, 0)
    if program is not None:
        walk(asdict(program), "program.", None, 0)
    return out


def station_canonical(station, program: Optional[Program] = None) -> str:
    """The station as canonical JSON: every field but KEY_EXCLUDED, sorted keys, fields at their default left out
    (the defaults themselves are hashed in, so a changed default changes every key), an empty enclosure or
    tool_direction as none, and referenced_files (the program's too when given)."""
    import hashlib
    d = _norm(asdict(station))
    dflt = _norm(asdict(Station()))
    for k in KEY_EXCLUDED:
        d.pop(k, None)
        dflt.pop(k, None)
    for k in KEY_EMPTY_AS_NONE:
        if d.get(k) == {}:
            d[k] = None
    d = {k: v for k, v in d.items() if k not in dflt or _canon_json(v) != _canon_json(dflt[k])}
    return _canon_json({"station": d, "defaults": hashlib.sha256(_canon_json(dflt).encode()).hexdigest(),
                        "files": referenced_files(station, program)})


def station_digest(station) -> str:
    """SHA-256 of station_canonical(station): everything an enclosure verdict of the station can depend on."""
    import hashlib
    return hashlib.sha256(station_canonical(station).encode("utf-8")).hexdigest()


def station_key(station: Station, program: Program, collisions: bool = False) -> str:
    """Hash of everything an expansion depends on, so a stale result is never posted: the station, the program
    and whether it was planned with collision checks (a plan without them never stands in for one with them)."""
    import hashlib
    # the whole station (station_canonical: every field, sorted keys, and the bytes of every file it or the program's
    # steps reference), the program, and the collision choice (owner audit round 4, 2026-12-07: a list of fields kept
    # missing some; fail closed)
    blob = station_canonical(station, program) + "\n" + program.name + "\n" + _canon_json(asdict(program)) + \
        "\ncollisions={}".format(int(bool(collisions)))
    if collisions:
        # the collision model of the cells changed on 2026-11-17 (the wire as a body, sampled self-collision
        # exclusions, the table, fixtures and blades) and on 2026-11-24 (COLLISION_MODEL): a plan checked before
        # never stands in for one checked now
        blob += "\ncollision_model={}".format(COLLISION_MODEL)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


# parameter names that hold a file name in a model stack or a fixture (modelstack.TOOLS "path", "image"; fixture
# "mesh"; end-effector body "file"), and the suffixes of the files a stack or a fixture reads (an outline SVG / DXF)
_FILE_KEYS = ("path", "image", "mesh", "file")
_FILE_SUFFIXES = (".stl", ".obj", ".ply", ".off", ".glb", ".gltf", ".3mf", ".npz", ".npy", ".png", ".jpg", ".jpeg",
                  ".tif", ".tiff", ".bmp", ".svg", ".dxf", ".step", ".stp", ".iges", ".igs", ".brep", ".e57", ".las",
                  ".laz", ".xyz", ".pts", ".csv", ".txt", ".json")


def _file_refs(obj, role: str) -> List[Tuple[str, str]]:
    """(role, text) of every file a nested parameter structure names, at any depth: a value under a file key
    (_FILE_KEYS, counted even when the file is missing), a text ending in a file suffix (_FILE_SUFFIXES) or a text
    that names an existing file. Dicts and lists are walked whole (a boolean's operand model, an outline)."""
    out: List[Tuple[str, str]] = []
    if isinstance(obj, dict):
        items = [(str(k), v) for k, v in obj.items()]
    elif isinstance(obj, (list, tuple)):
        items = [(str(k), v) for k, v in enumerate(obj)]
    else:
        return out
    for key, v in items:
        r = "{} {}".format(role, key)
        if isinstance(v, (dict, list, tuple)):
            out += _file_refs(v, r)
            continue
        if isinstance(v, os.PathLike):
            v = os.fspath(v)
        if not isinstance(v, str) or not v.strip() or "\n" in v:
            continue
        t = v.strip()
        try:
            named = key in _FILE_KEYS or t.lower().endswith(_FILE_SUFFIXES) or Path(t).is_file()
        except (OSError, ValueError):
            named = key in _FILE_KEYS
        if named:
            out.append((r, t))
    return out


def _input_files(station: Station) -> List[Tuple[str, str]]:
    """(what, path) of every file a plan of the station reads: the part, the ruled faces, the tool library, the cell
    I/O ("default" = cells/<robot>_io.json), the end effector and the mesh files of its bodies, the files of the part
    model at any depth (_file_refs: sources, modifiers, operand sub-models, outline files), the fixture files, and
    the robot model (its URDF). A relative model or fixture path is taken as given (relative to the working
    directory)."""
    out = []
    for what in ("part_path", "ruled_path", "tool_library", "cell_io", "end_effector"):
        v = str(getattr(station, what, "") or "")
        if what == "cell_io" and v == "default":
            v = str(CELLS / "{}_io.json".format(station.robot))
        if v:
            out.append((what, v))
    ee = str(getattr(station, "end_effector", "") or "")
    if ee:                          # the end effector's mesh bodies (endeffector.EndEffector.mesh_path)
        try:
            bodies = json.loads(Path(ee).read_text(encoding="utf-8")).get("bodies") or []
        except (OSError, ValueError, AttributeError):
            bodies = []             # the file itself is hashed above (missing or unreadable counts as such)
        for k, b in enumerate(bodies):
            f = b.get("file") if isinstance(b, dict) else None
            if f:
                p = Path(str(f))
                out.append(("end_effector body {}".format(k), str(p if p.is_absolute() else Path(ee).parent / p)))
    # the model stack and the fixtures are walked whole (audit 2026-12-05): a boolean's operand sub-model at any
    # depth, an extrude or revolve outline from an SVG / DXF file and any other text that names a file
    pm = getattr(station, "part_model", None) or {}
    if isinstance(pm, dict):
        for k, node in enumerate([pm.get("source") or {}] + list(pm.get("modifiers") or [])):
            if isinstance(node, dict):
                out += _file_refs(node.get("params"), "part_model {}".format(k))
        out += _file_refs({k: v for k, v in pm.items() if k not in ("source", "modifiers")}, "part_model")
    for k, f in enumerate(getattr(station, "fixtures", None) or []):
        out += _file_refs(f, "fixture {}".format(k))
    if station.robot in ROBOTS:
        out.append(("robot_model", str(CELLS / ROBOTS[station.robot][1])))
    return out


def inputs_digest(station: Station) -> str:
    """sha256 over the bytes of every input file of the station (_input_files), each with its role; a missing file
    counts as missing. The plan records it (Expansion.inputs_digest) and the post gate writes it into the program
    header and refuses a plan whose input files changed since (claim C9; the station key holds paths, not bytes)."""
    import hashlib
    h = hashlib.sha256()
    for what, p in _input_files(station):
        h.update(what.encode("utf-8") + b"\0")
        try:
            with open(p, "rb") as f:
                fh = hashlib.sha256()
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    fh.update(chunk)
            h.update(fh.digest())
        except (OSError, ValueError):     # a missing file, or a parameter text that is not a file name
            h.update(b"missing")
        h.update(b"\n")
    return h.hexdigest()


class PostRefused(ValueError):
    """The post gate refused a program. The message says why and how to proceed. `place`: where the studio opens
    the field to fill (a problems_ui.Fix place, e.g. ("station", {"name": "cable_wrist_deg"})), or None.
    `sim_only`: True when the refusal is required cell data that is not entered (cell_data_missing): a post with
    cable_sim_only=True (the studio's "Post SIMULATION ONLY") is not refused for it and carries the banner."""

    def __init__(self, message: str = "", place=None, sim_only: bool = False):
        super().__init__(message)
        self.place = place
        self.sim_only = bool(sim_only)


# the banner of a program posted for simulation while the cell's cable allowance is not entered (owner 2026-12-04)
CABLE_SIM_BANNER = ("SIMULATION ONLY - NOT FOR MACHINING - no cable allowance is entered for this cell; the wrist was "
                    "planned with a simulation placeholder")
# the banners of a program posted for simulation while the turntable's E1 axis data or the body clearance is not
# entered (owner 2026-12-05, claim C5): planned with the E1 placeholders (TABLE_E1_DEFAULTS) or at 0 mm
# the banner of a program exported by the simulation-only path (gate_records simulation_only=True, Session.
# export_simulation): Station.machine_until marks it simulated only
SIMULATION_ONLY_BANNER = ("SIMULATION ONLY - NOT FOR MACHINING - this program is simulated only (Station.machine_until); "
                          "it is not approved for the machine")
E1_SIM_BANNER = ("SIMULATION ONLY - NOT FOR MACHINING - the turntable E1 travel, speed or step is not entered for this "
                 "cell; the table was planned with placeholder values")
CLEARANCE_SIM_BANNER = ("SIMULATION ONLY - NOT FOR MACHINING - no body clearance is entered for this cell; the bodies "
                        "were planned at 0 mm from the stone, the table and the pedestal (contact only)")
# the Station page row of each E1 value (studio Properties, focus_field by label start)
E1_FIELD_LABELS = {"e1_limits_deg": "E1 travel, low", "e1_speed_deg_s": "E1 speed",
                   "e1_max_step_deg": "E1 largest step"}
# the Station page field of the body clearance (the studio has no such control yet: the place names it)
BODY_CLEARANCE_FIELD = "body_clearance"


def table_e1_missing(station: Station) -> List[str]:
    """The E1 values (TABLE_E1_DEFAULTS keys) the station does not set while the table is driven as E1 (the mode
    check_table runs): planned with the placeholders, refused for the machine. [] for every other table mode."""
    mode, _, _ = check_table(station)
    if mode != "e1":
        return []
    return list(table_settings(station.turntable)["placeholders"])


def cell_data_missing(station: Station, cab: Optional[dict] = None) -> List[Tuple[str, str, tuple]]:
    """Required cell data that is not entered, as (what, refusal text, place): the cable allowance (owner 2026-11-24;
    studio.cell_limits.post_refusal), the turntable's E1 travel, speed and step when the table is driven as E1, and
    the body clearance of every body class (owner 2026-12-05, claim C5). Each is planned for simulation (the cable
    placeholder, the E1 placeholders, 0 mm), never posted for the machine. `cab`: cable_settings of the station."""
    if cab is None:
        cab = _cell_limits.cable_settings(getattr(station, "cable_allowance", None), has_table=bool(station.turntable))
    out: List[Tuple[str, str, tuple]] = []
    why = _cell_limits.post_refusal(cab)
    if why:
        out.append(("cable", why, ("station", {"name": _cell_limits.refusal_field(cab)})))
    e1 = table_e1_missing(station)
    if e1:
        ts = table_settings(station.turntable)
        out.append(("e1", "not posted: the turntable E1 {} {} not entered for this cell (the plan used PLACEHOLDER "
                    "values {}, for simulation only; no default is assumed). Enter the table's E1 travel "
                    "(e1_limits_deg [low, high]), speed (e1_speed_deg_s) and largest step per ruling (e1_max_step_deg) "
                    "on the Station page, Turntable".format(
                        ", ".join(e1), "is" if len(e1) == 1 else "are",
                        ", ".join("{} {}".format(k, ts[k]) for k in e1)),
                    ("station", {"label": E1_FIELD_LABELS[e1[0]]})))
    unset = _cell_limits.clearance_missing(getattr(station, "body_clearance", None))
    if unset:
        out.append(("body_clearance", "not posted: no body clearance is entered for {} (the plan kept 0 mm from the "
                    "stone, the table and the pedestal, contact only, for simulation only; no default is assumed). "
                    "Enter the least gap per body class ({}) in the cell data (Station.body_clearance, "
                    "Session.set_body_clearance); 0 mm is a value".format(
                        ", ".join(unset), ", ".join(_cell_limits.BODY_CLASSES)),
                    ("station", {"name": BODY_CLEARANCE_FIELD})))
    return out


_LIMITS: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}


def _joint_limits(robot_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """(lower, upper) joint limits (rad) of a cell robot's URDF, read once."""
    if robot_name not in _LIMITS:
        r = load_robot(robot_name)
        _LIMITS[robot_name] = (np.asarray(r.lower, float).copy(), np.asarray(r.upper, float).copy())
    return _LIMITS[robot_name]


# a posted joint may lie this far outside its limit (rad): the rounding of a limit itself (Session.add_target)
LIMIT_TOL_RAD = 1e-9
LIMIT_TOL_DEG = 1e-9


def limit_violations(lower, upper, records: List[post.Rec], station: Optional[Station] = None) -> List[str]:
    """Every motion record outside a limit a posted program must keep (claim C2), as text: a joint (q, and q_via of a
    circular move) outside [lower, upper] (rad), an E1 value outside the turntable's E1 travel (deg), or an E1 value
    with no turntable in the station (no travel known). Nothing is clamped. The records carry no rail axis; E2 is the
    printing extruder (a volume, no travel)."""
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    tt = getattr(station, "turntable", None) if station is not None else None
    # table values of the wrong type are violations themselves (no travel is read from them, nothing raised raw)
    out: List[str] = table_type_errors(tt) if tt else []
    driven = table_settings(tt)["driven"] if tt and not out else ""
    # an E1 travel exists only for a table driven as E1: an operator or PLC table has no E1 axis (audit 2026-12-05)
    e_lo, e_hi = table_settings(tt)["e1_limits_deg"] if tt and not out and driven == "e1" else (None, None)
    n = 0
    for r in records:
        if r.kind not in ("movej", "movel", "movec"):
            continue
        n += 1
        for key in ("q", "q_via"):
            if r.data.get(key) is None:
                continue
            # a bool is not an angle (True would post as 1 rad, audit 2026-12-05), nor is a text or a ragged list
            # (round 3): refused as a violation, never converted and never a raw ValueError
            raw = np.asarray(r.data[key], dtype=object).ravel()
            flags = [j for j, v in enumerate(raw) if _not_a_number(v)]
            if flags:
                out.append("motion {} ({}): {} axis {} is {!r}, not a number".format(
                    n, r.kind, key, (flags or [0])[0] + 1, raw[(flags or [0])[0]]))
                continue
            # never raveled: [q] or [q[:3], q[3:]] is not a joint list, however many numbers it holds (round 4)
            q = np.asarray(r.data[key], dtype=float)
            if q.shape != lo.shape:
                out.append("motion {} ({}): {} has {} joints, the robot {}".format(n, r.kind, key, q.size, lo.size)
                           if q.ndim == 1 else "motion {} ({}): {} is not a list of {} joints (shape {})".format(
                               n, r.kind, key, lo.size, q.shape))
                continue
            # NaN and inf are outside every limit: named as such, never compared away
            bad = np.flatnonzero(~np.isfinite(q) | ~((q >= lo - LIMIT_TOL_RAD) & (q <= hi + LIMIT_TOL_RAD)))
            for j in bad:
                out.append("motion {} ({}): axis {} at {:.4f} deg, outside its limits {:.4f} .. {:.4f} deg".format(
                    n, r.kind, j + 1, math.degrees(q[j]), math.degrees(lo[j]), math.degrees(hi[j])))
        for key in ("pose", "pose_via"):
            # a posted Cartesian target: a 4x4 matrix of finite numbers, never a bool or a text (audit round 4)
            if r.data.get(key) is None:
                continue
            T_ = number_array(r.data[key])
            if T_ is None or T_.shape != (4, 4) or not np.isfinite(T_).all():
                out.append("motion {} ({}): {} is not a 4x4 matrix of finite numbers (a bool or a text is not a "
                           "number)".format(n, r.kind, key))
        for key in ("e1", "e1_via"):
            if r.data.get(key) is None:
                continue
            v_ = r.data[key]
            if isinstance(v_, (bool, np.bool_)) or not isinstance(v_, (int, float, np.integer, np.floating)):
                out.append("motion {} ({}): {} {!r} is not a number (deg)".format(n, r.kind, key.upper()
                                                                                  .replace("_VIA", " via"), v_))
                continue
            e = float(v_)
            if getattr(station, "positioner", None):
                # a positioner station (merge of dev/paged-posts and dev/positioner, 2026-12-06): E1 is the tilt and E2 the
                # turn, not a turntable's E1: a finite number here; their ranges and cable windows are the positioner
                # gate's (positioner_plan.gate, on every posted record in gate_records), in its words
                if not math.isfinite(e):
                    out.append("motion {} ({}): {} {!r} is not a finite number".format(
                        n, r.kind, key.upper().replace("_VIA", " via"), v_))
            elif not tt:
                out.append("motion {} ({}): E1 {:.4f} deg with no turntable in the station (no E1 travel "
                           "known)".format(n, r.kind, e))
            elif e_lo is None:
                out.append("motion {} ({}): E1 {:.4f} deg with the turntable driven '{}', not as E1 (no E1 "
                           "axis)".format(n, r.kind, e, driven))
            elif not math.isfinite(e) or not (e_lo - LIMIT_TOL_DEG <= e <= e_hi + LIMIT_TOL_DEG):
                out.append("motion {} ({}): E1 at {:.4f} deg, outside the E1 travel {:.4f} .. {:.4f} deg".format(
                    n, r.kind, e, e_lo, e_hi))
        if r.data.get("e2") is not None and not _finite_number(r.data["e2"]):
            # E2 is the printing extruder (a volume, no travel): it must be a finite number
            out.append("motion {} ({}): E2 {!r} is not a finite number".format(n, r.kind, r.data["e2"]))
    return out


def limit_refusal(lower, upper, records: List[post.Rec], station: Optional[Station] = None) -> None:
    """Raise PostRefused when a motion record lies outside a limit (limit_violations): never clamped."""
    bad = limit_violations(lower, upper, records, station)
    if bad:
        raise PostRefused("not posted: {} motion record(s) outside a joint or external-axis limit (lithocam never "
                          "clamps a posted target); first: {}{}".format(
                              len(bad), bad[0], "".join("\n  " + b for b in bad[1:5])))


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


def _axes_hold(p) -> dict:
    """{"axes": "hold"} for a movej / movel step that declares it (params "axes": "hold"): on a positioner station the
    post gate then writes the planned E1 / E2 of the motion before it (positioner_plan.hold_axes). Else {}."""
    return {"axes": "hold"} if p.get("axes") == "hold" else {}


def gate_records(station: Station, expansion: "Expansion", allow_unreachable: bool = False,
                 allow_no_collisions: bool = False, tools: Optional[Dict[str, object]] = None,
                 simulation_only: bool = False, cable_sim_only: bool = False,
                 prog: Optional[Program] = None, io_in_post: bool = False) -> List[post.Rec]:
    """The checks every post runs before writing (the studio's Post and api.Session.post), and the records to
    write: the expansion's records with a gate header (comment records after the start record) that states what
    was checked. Refused (PostRefused): a replayed or stale plan, any error (a failed step, a refused link, a
    missing feed), unreachable or colliding samples unless allow_unreachable, a plan made without collision checks
    unless allow_no_collisions (ruling D11, 2026-11-15), a wet-only tool on stone without a water output in the
    cell I/O (coolant ruling, 2026-11-16; water_gate). `tools`: the tool library (for a tool's wet_only).
    `simulation_only=True` is the explicit export path (Session.export_simulation): it accepts ONLY a program
    that Station.machine_until marks simulated only (any other program is refused) and every other check runs.
    Required cell data not entered (cell_data_missing: the cable allowance, owner 2026-12-04; the turntable's E1
    travel, speed and step when the table is driven as E1, and the body clearance, owner 2026-12-05) refuses a post for
    the machine with the place of the field to fill (PostRefused.place, PostRefused.sim_only); for a simulation-only
    post it is a warning in the header: simulation_only=True, or cable_sim_only=True (the studio's "Post SIMULATION
    ONLY"), which also puts CABLE_SIM_BANNER, E1_SIM_BANNER or CLEARANCE_SIM_BANNER first in the header and _SIMONLY
    on the program name. A motion record outside a joint limit or the E1 travel is refused (limit_refusal, claim C2).
    The header names the plan (station key), the lithocam version and the inputs digest (claim C9); a plan whose station
    key is not the key of `prog` (default: of any program of the station) now, or whose input files changed since it
    was made, is refused. A wire_saw station planned without its stock box (claim C5,
    Expansion.stats["wire_stock_missing"]) is refused the same way (place: the station's stock field); a
    simulation-only post puts WIRE_STOCK_SIM_BANNER first and _SIMONLY on the name. The load diagram (load_check)
    refuses an overloaded or unchecked payload for the machine. Every other check runs."""
    ex = expansion
    if getattr(ex, "mode", "prove") == "inspect":
        from . import inspect_mode
        raise PostRefused(inspect_mode.refusal_text())
    if simulation_only and not getattr(ex, "simulated_only", ""):
        raise PostRefused("not exported: this program is not simulated only (machine_until is not set or names a "
                          "later program); post it with Session.post")
    if getattr(ex, "simulated_only", "") and not simulation_only:
        raise PostRefused("not posted: " + ex.simulated_only)
    if not ex.key:
        raise PostRefused("not posted: {} is replayed only (a posted program or a stale result); generate it, "
                          "then post".format(ex.origin or "this plan"))
    # C9: the plan is of this station and program as they are now (the station key); a station or program changed
    # since (the work frame, the table, the cell data, a step) is stale
    progs = [prog] if prog is not None else list(getattr(station, "programs", None) or [])
    keys_ = {ex.key} | ({ex.source_key} if getattr(ex, "source_key", None) else set())   # a positioner's (expand)
    if not any(station_key(station, p, bool(ex.collisions)) in keys_ for p in progs):
        raise PostRefused("not posted: the station or the program changed since the plan was made (its station key "
                          "{} is not the key of {} now). Generate it again, then post".format(
                              ex.key[:16], "'{}'".format(prog.name) if prog is not None else "any program of the "
                              "station"))
    # the turntable's E1 values as entered now (check_table): one that is not a finite number, or a travel or speed out
    # of order, is refused (a mode the cell cannot run is a planning error of the plan itself)
    table_errors = [e for e in check_table(station)[1] if e.startswith("turntable E1:")]
    if table_errors:
        raise PostRefused("not posted: " + "; ".join(table_errors))
    # the required cell data first (owner's rulings 2026-11-24 cable allowance, 2026-12-05 turntable E1 data and body
    # clearance): with any of it not entered nothing is posted for the machine; the simulation placeholders (cable,
    # E1) and the 0 mm body clearance never reach a machine program (studio.cell_limits, cell_data_missing)
    # an entered body clearance that is not a finite 0 or more (NaN, inf, a text, an unknown class) is refused as a
    # value, never as data not entered: no simulation-only post either (audit 2026-12-05)
    try:
        _cell_limits.clearance_settings(getattr(station, "body_clearance", None))
    except (TypeError, ValueError) as e:
        raise PostRefused("not posted: {}".format(e), place=("station", {"name": BODY_CLEARANCE_FIELD})) from None
    cab_ = _cell_limits.cable_settings(getattr(station, "cable_allowance", None), has_table=bool(station.turntable))
    sim_ok = bool(simulation_only or cable_sim_only)
    # a wire_saw station planned without its stock box (claim C5): the wire guard did not run; for the machine
    # refused with the place of the field, for simulation the banner first in the header
    wire_stock_why = (getattr(ex, "stats", None) or {}).get("wire_stock_missing")
    if not wire_stock_why and _wire_ee(station) is not None:
        # the station itself too: a plan without the stat (a result file saved before the stat was kept) is refused
        wire_stock_why = wire_stock_problem(station.stock)
    if wire_stock_why and not sim_ok:
        raise PostRefused("not posted: Station.stock: {}: the wire saw station needs its stock box, the wire and the "
                          "bow were not checked against the stock. Set the stock box and generate the plan again, or "
                          "post SIMULATION ONLY".format(wire_stock_why), place=("station", {"name": "stock"}))
    missing = cell_data_missing(station, cab_)
    why = next((m[1] for m in missing if m[0] == "cable"), None)
    if missing and not sim_ok:
        raise PostRefused(missing[0][1] + "".join("\n  also " + m[1] for m in missing[1:]), place=missing[0][2],
                          sim_only=True)
    cable_rep = getattr(ex, "cable", None)
    placeholder_plan = cable_rep is not None and not cable_rep.get("postable", True)
    if placeholder_plan and not sim_ok:
        raise PostRefused("not posted: the plan was made with the cable simulation placeholder; generate it again "
                          "with the cable allowance entered", place=("process",), sim_only=True)
    # every simulation-only post carries a SIMULATION ONLY banner (audit 2026-12-05): the export path its own, the
    # cell data banners on either path
    cable_banner = bool(sim_ok and (why or placeholder_plan))
    banners = ([SIMULATION_ONLY_BANNER] if simulation_only else []) + (
        [CABLE_SIM_BANNER] if cable_banner else []) + (
        [{"e1": E1_SIM_BANNER, "body_clearance": CLEARANCE_SIM_BANNER}[m[0]] for m in missing
         if m[0] != "cable"] if sim_ok else [])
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
    # C2: no record outside a joint or E1 limit, on every post path (the plug-in posts do not run write_checked)
    limit_refusal(*_joint_limits(station.robot), ex.records, station)
    refused, wet = water_gate(station, ex.records, tools)
    if refused:
        raise PostRefused(refused)
    # the tool-upright rule (studio.upright, owner 2026-12-05), checked again on the records themselves; then the safe
    # height and approach distance the rule's links need: missing = simulation only
    up_refused = _upright.gate_check(station, ex.records)
    if up_refused:
        raise PostRefused(up_refused)
    up_miss = _upright.fields_missing(getattr(ex, "stats", None))
    if up_miss and not sim_ok:
        raise PostRefused("not posted: no {} entered for this milling program (station or step fields, no default; "
                          "the tool-upright links need them). Enter them, or post SIMULATION ONLY".format(
                              " and no ".join(up_miss)), place=("station", {"name": up_miss[0]}))
    # an EXAMPLE safe height or approach ({"mm", "note": "EXAMPLE ..."}) counts as not entered for a machine post
    # (owner decision 2026-12-06: EXAMPLE values never satisfy a machine post); SIMULATION ONLY with EXAMPLE VALUES
    up_ex = _upright.fields_example(getattr(ex, "stats", None), station)
    if up_ex and not sim_ok:
        raise PostRefused("not posted: the {} of this milling program {} EXAMPLE {}, not entered for this cell (an "
                          "EXAMPLE value counts as not entered for a machine post). Enter them, or post SIMULATION "
                          "ONLY".format(" and the ".join(up_ex), "is an" if len(up_ex) == 1 else "are",
                                        "value" if len(up_ex) == 1 else "values"),
                          place=("station", {"name": up_ex[0]}), sim_only=True)
    up_miss = up_miss + ["{} other than EXAMPLE".format(k) for k in up_ex]
    # the link-move limits and the controlled unwind (studio.link_limits, owner 2026-12-05), on the records alone
    ll_ = _ll.limits(station)
    if ll_["missing"] and not sim_ok:
        raise PostRefused("not posted: no link-move limits entered for this cell ({}; no default). Enter them, or "
                          "post SIMULATION ONLY".format(", ".join(ll_["missing"])),
                          place=("station", {"name": ll_["missing"][0]}))
    ll_why = _ll.gate_check(station, ex.records)
    if ll_why is not None and (not ll_why[1] or not sim_ok):
        raise PostRefused(ll_why[0], place=("station", {"name": _ll.UNWIND_FIELDS["pose"]}) if ll_why[1] else None)
    # the gate's authority (studio.post_validator, owner 2026-12-06): one walk of the records as posted, every rule
    # derived from the posted joints and records, the swept result of every non-cutting motion required when the plan
    # claims collision checks
    from . import post_validator as _pv
    # the records of a fixed-tilt positioner plan are in the frame of the station it was planned as (the faceplate at
    # its tilt, positioner_plan.effective_station, as expand plans it): the validator derives the cutting samples from
    # that frame (until 2026-12-06 the station as entered: its work frame is not the faceplate, so the plan's cuts
    # were read as non-cutting motions without a swept result and the post was refused)
    pv_st = station
    pos_ = getattr(station, "positioner", None)
    if pos_ and pos_.get("fixed_tilt_deg") is None and pos_.get("setup_tilts") is None:
        from . import positioner_plan as _pp_v
        try:
            pv_st = _pp_v.effective_station(station)
        except _pp_v.pz.PositionerRangeError:
            pv_st = station               # the positioner checks below refuse the tilt with its field
    # the robot model of the station is given (round 8: with robot=None the validator never exempts a calibration
    # stream; a fresh model carries no TCP, the stream's tool records give it)
    # on a positioner station a motion whose step declares "axes": "hold" is posted with the planned E1 / E2 of the
    # motion before it (positioner_plan.hold_axes, below): the validator reads it as posted (rc suite 2026-12-07: read
    # bare, it was refused as "E1 given on some motions and not on others" and no hold step posted)
    pv_recs = ex.records
    if pos_:
        from . import positioner_plan as _pp_hold
        pv_recs = _pp_hold.hold_axes(list(ex.records))
    pv_why = _pv.validate(pv_st, pv_recs, robot=load_robot(station.robot), tools=tools,
                          require_swept=bool(ex.collisions), allow_contact=allow_unreachable,
                          io_in_post=io_in_post)
    if pv_why is not None and (not pv_why[1] or not sim_ok):
        raise PostRefused(pv_why[0])
    up_miss = up_miss + [m for m in ll_["missing"] if m not in up_miss] + \
        (["unwind ({})".format(ll_why[0].replace("not posted: ", "", 1))] if ll_why is not None else [])
    # the cell's enclosure, zones and tool-direction cone (studio.enclosure): an error or a violation refuses; EXAMPLE
    # values and the rule turned off without a cone allow SIMULATION ONLY
    from . import enclosure as _encl
    enc_why, enc_place, enc_head, enc_sim = _encl.gate(station, ex, sim_ok)
    if enc_why:
        raise PostRefused(enc_why, place=enc_place)
    up_miss = up_miss + enc_sim
    # the cell's readiness checklist (studio.cell_setup, owner plan 2026-12-05): the one list the Cell setup page and
    # Problems show; a blocking item refuses a machine post (SIMULATION ONLY allowed), a starter value in use puts
    # STARTER VALUES in the header
    from . import cell_setup as _cs
    # every station (owner 2026-12-06); its refusal is raised after every other check
    # below, so a refusal of the plan or of other data is said first
    cs_why, cs_place, cs_head, cs_sim = _cs.gate(station, sim_ok)
    up_miss = up_miss + [m for m in cs_sim if m not in up_miss]
    if up_ex:                                    # the EXAMPLE safe height or approach (SIMULATION ONLY here)
        cs_head = cs_head + [_cs.EXAMPLE_BANNER + ": " + ", ".join(up_ex)]
    if cs_why and (cs_place or ("", {}))[1].get("hard"):
        # an item that is not valid (an unknown spindle preset): the checks below read it (the load diagram reads the
        # spindle), so its hard refusal comes first (merge of cell-setup with wiresaw's load diagram, 2026-12-07)
        raise PostRefused(cs_why, place=cs_place, sim_only=False)
    # C9: the program names its plan (the full station key), its inputs (inputs_digest) and the lithocam version. A
    # plan whose input files changed since it was made is stale (the station key holds their paths, not their bytes)
    digest_now = inputs_digest(station)
    digest_plan = getattr(ex, "inputs_digest", "") or ""
    if digest_plan and digest_plan != digest_now:
        raise PostRefused("not posted: an input file of the plan changed since it was made (inputs digest {} at the "
                          "plan, {} now: part, ruled faces, tool library, cell I/O, end effector or robot model). "
                          "Generate it again, then post".format(digest_plan[:16], digest_now[:16]))
    # the load diagram (wiresaw fixes 9, finding 1): every tool record's payload against the robot's maker diagram,
    # whatever made the record (API, studio, station file, end-effector file, tool library). Overloaded, or a known
    # mass the diagram cannot check (no CoG, out of the diagram): a machine post is refused with the numbers; a
    # simulation-only post says SIMULATION ONLY first
    lc = load_check(station, ex.records)
    load_lines, load_bad, load_refusals = lc.lines, lc.bad, lc.refusals
    if load_refusals and not sim_ok:
        raise PostRefused("not posted: the payload is outside the load diagram of the {}, or cannot be checked "
                          "against it:\n  {}".format(ROBOTS.get(station.robot, (station.robot,))[0],
                                                     "\n  ".join(load_refusals)))
    # a tool record that shares the flange with other mounted loads posts the combined load (wiresaw fixes 11); the
    # motions before the first tool record with a mounted load not known get a PAYLOAD_UNKNOWN record, refused by the
    # KRL and RAPID writers unless allow_unknown_payload (ruling D10), on every file of a split post
    recs0 = [post.Rec(r.kind, dict(r.data, **lc.rewrites[i])) if i in lc.rewrites else r
             for i, r in enumerate(ex.records)]
    unk_rec = [post.Rec("comment", {"text": post.MOUNTED_UNKNOWN.format(t), post.LOAD_HEADER: True,
                                    post.PAYLOAD_UNKNOWN: t}) for t in lc.mounted_unknown]
    # a tool whose payload mass is not filled (None or 0 kg, ruling D10): the machine post is refused by the KRL and
    # RAPID writers (allow_unknown_payload posts a PLACEHOLDER); a simulation-only post says SIMULATION ONLY first
    payload_unfilled = unknown_payload_tools(recs0 + unk_rec) if sim_ok else []
    # the wire saw's stock box, the payload not filled and the load diagram banners (wiresaw fixes 9 to 11), after
    # the SIMULATION ONLY export banner and before the cell data banners
    banners[(1 if simulation_only else 0):(1 if simulation_only else 0)] = (
        ([WIRE_STOCK_SIM_BANNER] if wire_stock_why else []) +
        ([PAYLOAD_SIM_BANNER.format(", ".join(payload_unfilled))] if payload_unfilled else []) +
        ([LOAD_SIM_BANNER.format(", ".join(load_bad))] if load_bad else []))
    from .. import __version__ as _version
    if up_miss:          # the tool-upright, link-limit and enclosure data not entered
        banners.append("SIMULATION ONLY - NOT FOR MACHINING - no {} entered".format(" and no ".join(up_miss)))
    head = list(banners) + cs_head + [
            "lithocam post gate: station key {}".format(ex.key),
            "lithocam version {}".format(_version),
            "inputs digest sha256 {}{}".format(digest_now, "" if digest_plan else
                                               " (taken at the post: the plan recorded none)"),
            "collision check: {}".format("done (Tesseract)" if ex.collisions else
                                         "NOT done; posted with allow_no_collisions")]
    head += load_lines + ["WARNING: " + t for t in load_refusals]
    if wet:
        head.append("coolant: plain {}; wet-only tools {}".format(COOLANT_MEDIUM, ", ".join(wet)))
    # the cell data warnings (studio.cell_limits): a simulation-only post with the body clearance, the E1 axis data
    # or the cable allowance not entered says so (a machine post was refused above)
    _, un_ = _cell_limits.clearance_settings(getattr(station, "body_clearance", None))
    cw = _cell_limits.cable_warnings(cab_) + ([_cell_limits.warning_text(
        "no_body_clearance", classes=", ".join(un_))] if un_ else [])
    cw += [w for w in (getattr(ex, "cell_warnings", None) or []) if w not in cw]
    cw += [m[1].replace("not posted: ", "", 1) for m in missing if m[0] == "e1"]
    head.append(_cell_limits.cable_text(cab_))
    head += enc_head
    if getattr(station, "positioner", None):       # E1 tilt / E2 turn: range and cable window of every record, per axis
        from . import positioner_plan as _positioner_plan
        # positioner fix 8: the energy supply flag and the pose are refused at their own field before the derivation below,
        # which raises the same error type for them (it would name positioner.tilt_deg)
        for _fld, _chk in (("positioner.energy_supply", lambda: _positioner_plan.energy_supply(station.positioner)),
                           ("positioner.pose", lambda: _positioner_plan.pz.pose_matrix(station.positioner.get("pose")))):
            try:
                _chk()
            except _positioner_plan.pz.PositionerRangeError as e_:
                raise PostRefused("not posted: " + str(e_), place=("station", {"name": _fld})) from None
        if station.positioner.get("fixed_tilt_deg") is None and station.positioner.get("setup_tilts") is not None:
            # per-setup tilts (expand_per_setup wrote E1 and E2 on every motion): nothing is rewritten, so a record with
            # one axis missing is refused by the gate (record_problems) and each E1 is checked at its own tilt
            pos_recs = list(ex.records)
        else:
            try:                   # the Session holds the station without its fixed tilt: derive it (E1 = tilt, E2 = table angle)
                _eff_pos = _positioner_plan.effective_station(station)
            except _positioner_plan.pz.PositionerRangeError as e_:
                raise PostRefused("not posted: " + str(e_), place=("station", {"name": "positioner.tilt_deg"}))
            try:                   # positioner fix 7: a fixed tilt that is not a finite real number is refused, never cast
                pos_recs = _positioner_plan.records_for_post(_eff_pos, ex.records)
            except _positioner_plan.pz.PositionerRangeError as e_:
                raise PostRefused("not posted: " + str(e_), place=("station", {"name": "positioner.fixed_tilt_deg"}))
        # a bare motion whose step declares "axes": "hold" gets the planned E1 / E2 it holds; any other bare one is refused
        pos_recs = _positioner_plan.hold_axes(pos_recs)
        head += _positioner_plan.gate(station, pos_recs, sim_ok)
    if placeholder_plan and sim_ok:
        cw.append("the plan was made with the cable simulation placeholder: simulation only")
    head += ["WARNING: " + w for w in cw]
    # owner 2026-12-06 ("window + warning"): each cutting run turning the wrist over 360 deg, in the header
    head += [_pv.cut_run_text(w_) for w_ in _pv.cut_run_twists(station, ex.records, tools=tools)]
    if ex.unreachable:
        head.append("WARNING: {} samples unreachable or colliding; posted with allow_unreachable".format(
            ex.unreachable))
    recs = list(pos_recs if getattr(station, "positioner", None) else ex.records)
    if lc.rewrites:
        # the combined loads of load_check (by index of the plan's records); a record list of another length (a
        # positioner's rewrite) cannot take them by index: refused, never applied to other records
        if len(recs) != len(ex.records):
            raise PostRefused("not posted: the combined payload of the mounted loads cannot be written on the {} "
                              "records of this post ({} planned records)".format(len(recs), len(ex.records)))
        recs = [post.Rec(r.kind, dict(r.data, **lc.rewrites[i])) if i in lc.rewrites else r
                for i, r in enumerate(recs)]
    recs = _gate_axes(station, recs)
    if cs_why:                    # the cell setup checklist (above): not ready for a machine post
        raise PostRefused(cs_why, place=cs_place, sim_only=not bool((cs_place or ("", {}))[1].get("hard")))
    at = 1 if recs and recs[0].kind == "start" else 0
    if banners and at and not str(recs[0].data.get("name", "program")).endswith("_SIMONLY"):
        d = dict(recs[0].data)       # the program, hence module and file name, carries SIMONLY (once)
        d["name"] = str(d.get("name", "program")) + "_SIMONLY"
        recs[0] = post.Rec("start", d)
    # the payload and load diagram lines go on the main program and on every part of a split KRL or RAPID program
    # (post.LOAD_HEADER; a paged post kept them on part 1 only: wiresaw fixes 10, finding 4)
    pay = set(load_lines + ["WARNING: " + t for t in load_refusals] + (
        [PAYLOAD_SIM_BANNER.format(", ".join(payload_unfilled))] if payload_unfilled else []) + (
        [LOAD_SIM_BANNER.format(", ".join(load_bad))] if load_bad else []))
    return recs[:at] + [post.Rec("comment", dict({"text": t}, **({post.LOAD_HEADER: True} if t in pay else {})))
                        for t in head] + unk_rec + recs[at:]


def _gate_axes(station: Station, recs: List[post.Rec]) -> List[post.Rec]:
    """The gate's external axis check (positioner fix 5): the station declares the role of each axis (station_axes); the
    records carry that declaration on their start record (written there when they carry none; a different one is
    refused), and an axis the records write with no declared role, or a planned axis missing on a motion, is refused
    naming the field (Station.axes)."""
    place = ("station", {"name": "axes"})
    try:
        roles = station_axes(station)
    except ValueError as e:
        raise PostRefused("not posted: " + str(e), place=place) from None
    recs = list(recs)
    starts = [i for i, r in enumerate(recs) if r.kind == "start"]     # counted in the records as given (fix 7)
    if len(starts) > 1:          # positioner fix 6: one start record, first; a second one would bring its own axes
        raise PostRefused("not posted: the program has {} start records (records {}); a program has one start record, "
                          "first: generate it again".format(len(starts), ", ".join(str(i) for i in starts)))
    if starts and starts[0] != 0:
        raise PostRefused("not posted: the program's one start record is record {}, not the first (record 0 is a {}); a "
                          "program has one start record, first: generate it again".format(starts[0], recs[0].kind))
    if not recs or recs[0].kind != "start":
        recs.insert(0, post.Rec("start", {"name": "lithocam"}))
    decl = recs[0].data.get("axes")
    bad = post.axis_role_problems(decl, "the start record's axes")
    if bad:                      # positioner fix 6: a declaration that is not a role mapping is a refusal, never a crash
        raise PostRefused("not posted: " + "; ".join(bad) + "; generate it again (Station.axes)", place=place)
    if decl is None:
        if roles:
            recs[0] = post.Rec("start", dict(recs[0].data, axes=dict(roles)))
    elif dict(decl) != roles:
        raise PostRefused("not posted: the program declares the external axes {} and the station {}; generate it again "
                          "(Station.axes)".format(decl, roles), place=place)
    bad = post.external_axis_problems(recs, roles)
    if bad:
        raise PostRefused("not posted: " + "\n  ".join(bad[:8]), place=place)
    return recs


def unknown_payload_tools(records: List[post.Rec]) -> List[str]:
    """Ids of the tool records whose mass is not known (post.payload), and the mounted loads of a PAYLOAD_UNKNOWN
    record (load_check): KRL and RAPID refuse them unless allow_unknown_payload (ruling D10)."""
    out = []
    for r in records:
        if r.kind == "tool" and post.payload(r.data)[0] is None and str(r.data.get("id", "")) not in out:
            out.append(str(r.data.get("id", "")))
        elif r.kind == "comment" and r.data.get(post.PAYLOAD_UNKNOWN) and \
                str(r.data[post.PAYLOAD_UNKNOWN]) not in out:
            out.append(str(r.data[post.PAYLOAD_UNKNOWN]))
    return out


@dataclass
class LoadCheck:
    """What load_check found: header lines, ids refused, refusal texts, the combined payload of each tool record that
    shares the flange with other mounted loads (record index -> payload fields to post), and the mounted loads not
    known for the motions before the first tool record (label with the reason; ruling D10)."""
    lines: List[str] = field(default_factory=list)
    bad: List[str] = field(default_factory=list)
    refusals: List[str] = field(default_factory=list)
    rewrites: Dict[int, Dict[str, object]] = field(default_factory=dict)
    mounted_unknown: List[str] = field(default_factory=list)


def load_gate(station: Station, records: List[post.Rec]) -> Tuple[List[str], List[str], List[str]]:
    """The load diagram check of the post gate: (header lines, ids refused, refusal texts) of load_check."""
    lc = load_check(station, records)
    return lc.lines, lc.bad, lc.refusals


def load_check(station: Station, records: List[post.Rec]) -> LoadCheck:
    """The payload in force at every motion of `records`, checked against the diagram of the station's robot
    (LOAD_DIAGRAM_OF; wiresaw fixes 9 to 11). ONE rule (wiresaw fixes 11, design): mounted_parts(station) are the
    loads on the flange with no tool record (the spindle without a cutter, an end effector of any kind with every
    valid mass case of mass_properties, Station.wire_load). Motions before the first tool record carry all of them;
    a tool record carries its own load plus every mounted part it does not stand for (record key "mounts": "spindle"
    stands for the spindle, "wire" for the bow: Station.wire_load and a wire_saw end effector). A tool record without
    "mounts" (an API record) is the whole payload, as before. Each distinct payload is checked once with
    load_diagram.check_load, margin 0. A mass not known or not a value (None, 0, negative, NaN, inf, 10**400, a bool,
    a text: the reason is named) is ruling D10's: the line says so; a tool record gets the combined unknown load (the
    KRL and RAPID writers refuse it unless allow_unknown_payload) and the motions before the first tool record are
    listed in mounted_unknown (gate_records posts a PAYLOAD_UNKNOWN record the writers refuse the same way). A stated
    inertia that is not three principal moments refuses. A robot without a diagram: one header line, no verdict, the
    combination and D10 still apply."""
    from .. import load_diagram as LD
    did = LOAD_DIAGRAM_OF.get(station.robot)
    lc = LoadCheck()
    if did is None:
        lc.lines.append("load diagram: none on file for the {}; the payload is not checked against a load "
                        "diagram".format(ROBOTS.get(station.robot, (station.robot,))[0]))
    parts0 = mounted_parts(station)
    if "spindle" in parts0 and "ee_spindle" in parts0:
        # Station.spindle and a spindle-kind end-effector file both name the spindle: which one a tool record carries
        # is not known (a set_tool posted the 25 kg preset and dropped the 105 kg file: wiresaw fixes 12), refused
        lc.bad.append("spindle")
        lc.refusals.append("Station.spindle ({}) and the spindle-kind end-effector file {} both name the spindle on "
                           "the flange: the load of a set_tool is not known. Clear Station.spindle to use the file, "
                           "or remove the end effector".format(parts0["spindle"]["label"],
                                                               parts0["ee_spindle"]["label"]))
    seen = set()

    def judge(label, plist, rec=None, idx=None):
        recp = plist[0] if rec is not None else None
        m, c, J3, why = _combine_parts(plist)
        raw_j = rec.data.get("inertia") if rec is not None else None
        bad_j = raw_j is not None and post.payload(rec.data)[2] is None
        key = (label, m, None if c is None else tuple(c), None if J3 is None else repr(J3), why,
               repr(raw_j) if bad_j else None)
        if rec is not None and len(plist) > 1:
            lc.rewrites[idx] = _posted_payload(rec.data, plist, m, c, J3, why)
        elif rec is None and m is None and label not in lc.mounted_unknown:
            lc.mounted_unknown.append("{} ({})".format(label, why) if why else label)
        if key in seen:
            return
        seen.add(key)
        est = " (CoG a PLACEHOLDER estimate)" if recp is not None and rec.data.get("cog_case") == "placeholder" \
            else ""
        if m is None:
            lc.lines.append("load diagram {}: {} payload mass not known{}, not checked (ruling D10)".format(
                did or "none", label, " ({})".format(why) if why else ""))
            return
        if did is None:
            return
        if bad_j:
            Jin = _diag3(raw_j) if len(plist) == 1 else raw_j
        else:
            Jin = J3
        v = LD.check_load(did, m, c, Jin)
        if bad_j and v.ok:            # a 3x3 tensor check_load takes is still no inertia the posts write
            v.refusals.append("{}: the stated inertia {} is not three principal moments in kg m2 (finite, not below "
                              "0): the load is not checked".format(v.diagram_name, LD._show(raw_j)))
        nums = "mass {} kg, Lz {} mm, Lxy {} mm, diagram allows {} kg, rated {:g} kg, margin {} ({})".format(
            _num(v.mass_kg, 2), _num(v.lz_mm, 1), _num(v.lxy_mm, 1), _num(v.diagram_allowed_kg, 1), v.rated_kg,
            "not known" if v.min_margin is None else "{:.2f} %".format(100.0 * v.min_margin), v.diagram_name)
        if v.ok:
            lc.lines.append("load diagram: {}{}: {}: ok".format(label, est, nums))
        else:
            bid = str(rec.data.get("id", "")) if rec is not None else label
            if bid not in lc.bad:
                lc.bad.append(bid)
            lc.refusals.append("{}{}: {} [{}]".format(label, est, "; ".join(v.refusals), nums))

    started = False
    for i, r in enumerate(records):
        if r.kind == "tool":
            started = True
            tid = str(r.data.get("id", ""))
            mounts = r.data.get("mounts")
            rest = [] if mounts is None else [p for k, p in parts0.items() if k not in MOUNT_STANDS_FOR.get(
                str(mounts), (str(mounts),))]
            label = "tool {}".format(tid) + ("" if not rest else " + " + " + ".join(p["label"] for p in rest))
            judge(label, [_record_part("tool " + tid, r.data)] + rest, r, i)
        elif r.kind in ("movej", "movel", "movec") and not started:
            started = True
            plist = list(parts0.values())
            judge(" + ".join(p["label"] for p in plist) + ", motions before the first set_tool step", plist)
    return lc


# the mounted parts a tool record stands for, by its "mounts" key (load_check): the spindle and the bow saw are the
# cell's alternative tool holders (the planner switches the collision bodies to the mounted one: set_tool_mode, a
# tool change swaps them), so a spindle or a wire tool record is the load of the holder it mounts and stands for both;
# an end effector of kind "other" (a counterweight, a camera) stays mounted with every tool
TOOL_HOLDERS = ("spindle", "ee_spindle", "wire_saw", "wire_load")
MOUNT_STANDS_FOR = {"spindle": TOOL_HOLDERS, "wire": TOOL_HOLDERS}


def _diag3(v):
    """Three stated principal moments as the diagonal tensor check_load takes (each entry as stated, so a negative,
    NaN or text is refused there with its reason); anything else as it is."""
    if isinstance(v, (list, tuple, np.ndarray)) and np.ndim(v) == 1 and len(v) == 3:
        return [[v[0], 0.0, 0.0], [0.0, v[1], 0.0], [0.0, 0.0, v[2]]]
    return v


def _part(label: str, mass, cog_mm, inertia3, why: str = "") -> Dict[str, object]:
    return {"label": label, "mass": mass, "cog": cog_mm, "inertia": inertia3, "why": why if mass is None else ""}


def _record_part(label: str, d: Dict[str, object]) -> Dict[str, object]:
    """A tool record's load (post.payload) as a part; a stated mass that is not a value is named, never "not
    entered" (wiresaw fixes 11: -5, NaN, inf, 10**400, a bool or a text read as ruling D10's not entered)."""
    from ..realnum import real_scalar
    m, c, J = post.payload(d)
    why = str(d.get("mass_text") or "")
    raw = d.get("mass")
    f, _ = real_scalar(raw)
    if m is None and not why and raw is not None and not (f is not None and f == 0.0):
        why = "the stated mass {} is not a finite number above 0 kg".format(cog._show(raw))
    return _part(label, m, c, None if J is None else np.diag(J).tolist(), why or "mass not entered")


def payload_spindle(station: Station):
    """(the Spindle whose mass is the payload, reason when it is not known): a spindle-kind end-effector file when
    Station.spindle is not set (its mass_properties, every valid case: wiresaw fixes 11, the file's 105 kg was
    ignored for the default preset), else Station.spindle_model()."""
    if station.spindle in (None, ""):
        ee = _mounted_ee(station)
        if ee is not None and not isinstance(ee, str) and ee.kind == "spindle":
            mp = ee.mass_properties()
            return ee.to_spindle(), ("" if mp["mass"] is not None else str(mp["text"]))
    return station.spindle_model(), ""


def _mounted_ee(station: Station):
    """The station's end-effector file (any kind), None without one, or the load error as a text."""
    path = getattr(station, "end_effector", "")
    if not path:
        return None
    from .. import endeffector as _ee
    try:
        return _ee.load(path)
    except (OSError, ValueError) as e:
        return "the end-effector file {} does not load: {}".format(path, e)


def mounted_parts(station: Station) -> Dict[str, Dict[str, object]]:
    """The loads on the flange with no tool record (load_check), each {label, mass, cog mm, inertia 3x3 or None,
    why}: "spindle" (payload_spindle, no cutter) when Station.spindle is set, or when no end effector and no
    wire_load says what is mounted (a spindle-kind end effector is the spindle); "wire_saw", "other" or "spindle"
    end effector (mass_properties, every valid case) unless Station.wire_load stands for the bow; "wire_load"
    (Station.wire_load, the bow saw with its wire). Nothing is left out because another load is mounted: a spindle
    and a bow both stated are both carried."""
    parts: Dict[str, Dict[str, object]] = {}
    ee = _mounted_ee(station)
    kind = None if ee is None else ("broken" if isinstance(ee, str) else ee.kind)
    explicit = station.spindle not in (None, "")
    wl = station.wire_load
    if explicit or (kind in (None, "spindle") and not (kind is None and wl is not None)):
        sp, why = payload_spindle(station)
        pl = {"mass": None, "mass_text": why} if why else cog.tool_payload(sp, None, 0.0)
        parts["spindle"] = _record_part("{} (the mounted spindle, no cutter)".format(sp.id), pl)
    if kind == "broken":
        parts["other"] = _part("the end effector", None, None, None, ee)
    elif ee is not None and not (kind == "spindle" and not explicit) and not (kind == "wire_saw" and wl is not None):
        mp = ee.mass_properties()
        parts[{"wire_saw": "wire_saw", "spindle": "ee_spindle"}.get(kind, "other")] = _part(
            "{} (the mounted {} end effector)".format(ee.id, kind), mp["mass"], mp["cog"], mp["inertia_kgm2"],
            str(mp["text"]))
    if wl is not None:
        wid = str(wl.get("tool") or "wire") if isinstance(wl, dict) else "wire"
        wpl, werr = cog.wire_payload(wl, wid)
        parts["wire_load"] = _record_part("{} (the mounted bow saw, Station.wire_load)".format(wid),
                                          dict(wpl, mass_text=werr) if werr else wpl)
    return parts


def _combine_parts(plist):
    """(mass, CoG mm, inertia 3x3 or None, why not known) of mounted parts together (load_diagram.combine_loads,
    parallel axes). Any part not known: the whole is not known, each reason named; a part without a CoG: the mass,
    no CoG (check_load refuses); an overflow: not known."""
    from .. import load_diagram as LD
    unknown = [p for p in plist if p["mass"] is None]
    if unknown:
        return None, None, None, "; ".join("{}: {}".format(p["label"], p["why"] or "mass not entered")
                                           for p in unknown)
    if len(plist) == 1:
        p = plist[0]
        return p["mass"], p["cog"], p["inertia"], ""
    if any(p["cog"] is None for p in plist):
        return float(sum(p["mass"] for p in plist)), None, None, ""
    try:
        comb = LD.combine_loads([{"mass_kg": p["mass"], "cog_mm": p["cog"], "inertia_kgm2": p["inertia"]}
                                 for p in plist])
    except ValueError as e:
        return None, None, None, "the mounted loads together: {}".format(e)
    return float(comb["mass_kg"]), [float(v) for v in comb["cog_mm"]], comb["inertia_kgm2"], ""


def _posted_payload(d, plist, m, c, J3, why) -> Dict[str, object]:
    """The tool record's load fields for the controller when other loads stay mounted: the combined load (the KRL and
    RAPID load data carry everything on the flange), or not known with the reason (ruling D10)."""
    others = ", ".join(p["label"] for p in plist[1:])
    if m is None:
        return {"mass": None, "mass_text": why, "cog": None, "inertia": None}
    out = {"mass": m, "cog": c, "inertia": None if J3 is None else [float(v) for v in np.diag(np.asarray(J3, float))],
           "cog_case": "placeholder" if d.get("cog_case") == "placeholder" else (d.get("cog_case") or "combined"),
           "cog_text": "{}; combined with {} (still mounted): {:.3f} kg, CoG {}".format(
               d.get("cog_text") or "tool {}".format(d.get("id", "")), others, m,
               "not known" if c is None else "({:.1f}, {:.1f}, {:.1f}) mm".format(*c))}
    out["inertia_text"] = "" if J3 is None else "combined with {} about the combined CoG".format(others)
    return out

def _num(v: Optional[float], nd: int) -> str:
    return "not known" if v is None else "{:.{}f}".format(v, nd)


CELL_POST_KEYS = ("routines", "fanuc_uframe", "fanuc_utool", "ur_linear_accel")


def cell_post_problems(cp, robot: str) -> List[str]:
    """Reasons Station.cell_post is not valid ([] = valid): a dict of CELL_POST_KEYS; the routines a list the robot's
    native dialect accepts (post.declared_routines: names, argument types num / bool / string, no built-in)."""
    if cp is None:
        return []
    if not isinstance(cp, dict):
        return ["cell_post is a {}, not a dict".format(type(cp).__name__)]
    out = ["cell_post: unknown key {!r} (known: {})".format(k, ", ".join(CELL_POST_KEYS)) for k in cp
           if k not in CELL_POST_KEYS]
    if cp.get("routines") is not None:
        from .. import controller
        try:
            post.declared_routines({"routines": cp["routines"]}, None, controller.native_dialect(robot))
        except ValueError as e:
            out.append("cell_post " + str(e))
    from ..post_fanuc import FRAME_MAX
    for k, lo in (("fanuc_uframe", 0), ("fanuc_utool", 1)):     # the FANUC writer's own ranges (post_fanuc.settings)
        v = cp.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= FRAME_MAX):
            out.append("cell_post {} = {!r} is not a whole number {}..{}".format(k, v, lo, FRAME_MAX))
    la = cp.get("ur_linear_accel")
    if la is not None:
        m_ = la.get("m_s2") if isinstance(la, dict) else None
        try:
            post.ur_accel_value(m_, "m_s2")       # a real number over 0, at most post.UR_ACCEL_MAX (10**400: refused)
            bad_m = False
        except ValueError:
            bad_m = True
        src_ = str(la.get("source") or "").strip() if isinstance(la, dict) else ""
        if not isinstance(la, dict) or set(la) - {"m_s2", "source"} or bad_m or not src_:
            out.append("cell_post ur_linear_accel = {!r} is not {{\"m_s2\": a finite number over 0 and at most {:g}, "
                       "\"source\": the data sheet or how it was measured}}".format(la, post.UR_ACCEL_MAX))
    return out


def _example_source(src) -> bool:
    """A source text that labels its value EXAMPLE or estimated (owner 2026-12-06: such a value never satisfies a
    machine post; SIMULATION ONLY posts it with the EXAMPLE line)."""
    s = str(src or "").lower()
    return "example" in s or "estimated" in s


UR_ACCEL_EXAMPLE_LINEAR = 0.5     # m/s2: the URScript writer's own example tool acceleration, said EXAMPLE when used


def ur_accel(station: Station, records: List[post.Rec], user: Dict[str, object]) -> Tuple[Dict[str, object], List[str]]:
    """The URScript a= of movej (joint, rad/s2) and movel/movep (tool, m/s2) from the cell (readiness item, owner
    starter policy 2026-12-06): Station.joint_accel entered (the least axis value: UR applies a= to the leading axis)
    and Station.cell_post ur_linear_accel with its source. A machine post without them is refused (PostRefused naming
    the field); a SIMULATION ONLY post (program name _SIMONLY) uses the EXAMPLE values and says so in its header. A
    value given as the post's own option (joint_accel, linear_accel) is kept. Returns (options, header lines)."""
    from .. import ratecheck
    # SIMULATION ONLY: the name the gate gave (_SIMONLY) AND a SIMULATION ONLY banner in the header; a program the user
    # named *_SIMONLY posted for the machine has no banner and is a machine post (merge audit 2026-12-07, S2: the
    # name alone posted the EXAMPLE a= unmarked)
    sim = bool(records) and records[0].kind == "start" and \
        str(records[0].data.get("name", "")).endswith("_SIMONLY") and \
        any(r.kind == "comment" and str(r.data.get("text", "")).startswith("SIMULATION ONLY") for r in records[1:40])
    out: Dict[str, object] = {}
    head: List[str] = []
    for k_ in ("joint_accel", "linear_accel"):      # a post option given: checked as the writer does, never 0 or 1e9
        if user.get(k_) is not None:
            try:
                post.ur_accel_value(user[k_], k_)
            except ValueError as e:
                raise PostRefused("not posted: " + str(e)) from None
    if user.get("joint_accel") is None:
        try:
            lim = ratecheck.robot_limits(station.robot, acceleration=getattr(station, "joint_accel", None))
        except (ValueError, OSError, KeyError, TypeError) as e:
            raise PostRefused("not posted: the joint acceleration for the URScript movej a= is not valid: {}".format(e),
                              place=("station", {"name": "joint_accel"})) from None
        a = float(np.min(np.asarray(lim.acceleration, float)))
        if lim.example and not sim:
            raise PostRefused("not posted: no joint acceleration entered for this cell (Station.joint_accel, Cell setup "
                              "page): the URScript movej a= needs it; the {:g} rad/s2 EXAMPLE value never satisfies a "
                              "machine post".format(a), place=("station", {"name": "joint_accel"}), sim_only=True)
        out["joint_accel"] = a
        if lim.example:
            head.append("EXAMPLE VALUES: movej a={:g} rad/s2 is an EXAMPLE joint acceleration, not this cell's".format(a))
    if user.get("linear_accel") is None:
        la = (getattr(station, "cell_post", None) or {}).get("ur_linear_accel")
        if la is None:
            if not sim:
                raise PostRefused("not posted: no tool acceleration entered for this cell (Cell setup page, UR tool "
                                  "acceleration with its source): the URScript movel and movep a= need it; no default",
                                  place=("station", {"name": "cell_post"}), sim_only=True)
            out["linear_accel"] = UR_ACCEL_EXAMPLE_LINEAR
            head.append("EXAMPLE VALUES: movel/movep a={:g} m/s2 is an EXAMPLE tool acceleration, not this "
                        "cell's".format(UR_ACCEL_EXAMPLE_LINEAR))
        else:
            bad_ = cell_post_problems({"ur_linear_accel": la}, station.robot)
            if bad_:
                raise PostRefused("not posted: " + "; ".join(bad_), place=("station", {"name": "cell_post"}))
            if _example_source(la.get("source")):
                if not sim:
                    raise PostRefused("not posted: the UR tool acceleration {:g} m/s2 is an EXAMPLE or estimated value "
                                      "({}); it never satisfies a machine post: enter the data-sheet value or how it "
                                      "was measured (Cell setup page), or post SIMULATION ONLY".format(
                                          float(la["m_s2"]), la.get("source")),
                                      place=("station", {"name": "cell_post"}), sim_only=True)
                head.append("EXAMPLE VALUES: movel/movep a={:g} m/s2 is an EXAMPLE or estimated tool "
                            "acceleration ({}), not this cell's".format(float(la["m_s2"]), la.get("source")))
            out["linear_accel"] = float(la["m_s2"])
    return out, head


def cell_post_options(station: Station, dialect: str) -> Dict[str, object]:
    """The post options the cell holds (Station.cell_post): routines for the native writers (KRL, RAPID, URScript),
    the FANUC frame numbers for FANUC TP. A value that is not valid refuses the post (PostRefused), never dropped."""
    cp = getattr(station, "cell_post", None)
    bad = cell_post_problems(cp, station.robot)
    if bad:
        raise PostRefused("not posted: " + "; ".join(bad), place=("station", {"name": "cell_post"}))
    import copy
    cp = cp or {}
    out: Dict[str, object] = {}
    if cp.get("routines") is not None and dialect in ("krl", "rapid", "urscript"):
        out["routines"] = copy.deepcopy(cp["routines"])
    if dialect == "fanuc":
        for k in ("fanuc_uframe", "fanuc_utool"):
            if cp.get(k) is not None:
                out[k] = copy.deepcopy(cp[k])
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
    base_frame: object = None          # the base frame the Cartesian read-back used (studio.pagebundle reads again)
    io: object = None                  # the cell I/O option the post used (the I/O read-back of a bundle)
    gripper_call: object = None        # the gripper statement option the post used (its I/O belongs to the record)
    speed: object = None               # the link-speed and branch read-back options the post used (readback_lines)
    verify: object = None              # the independent checker's report (lithocam.verify.checker.Report), None: not run
    options: object = None             # the writer options the post used (the motion settings read-back of a bundle)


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


def rapid_confdata(robot: Robot, robot_key: str):
    """(conf, why): conf(q) -> [cf1, cf4, cf6, cfx] of the joints q (rad) by ABB's confdata rule for six-axis serial
    robots (RAPID reference, data type confdata): cf1, cf4, cf6 the quadrant floor(deg / 90) of axes 1, 4, 6; cfx = 4
    x (wrist centre behind axis 1) + 2 x (wrist centre behind the lower arm) + (axis 5 negative). "In front" is the side
    the wrist centre is on at all axes 0 (ABB: confdata [0, 0, 0, 0] there); axis 5 at 0 counts as positive. Only for an
    ABB arm (key irb*) with a vertical axis 1 and a spherical wrist (axes 4, 5, 6 meet in the wrist centre): any other
    robot gives (None, why), and a RAPID robtarget of it is refused, never posted with a guessed cfx."""
    if not str(robot_key).lower().startswith("irb"):
        return None, "{} is not an ABB arm: ABB's confdata rule (cfx) is not known for it".format(robot_key)
    if robot.dof != 6:
        return None, "{} has {} axes: confdata is stated here for six-axis arms only".format(robot_key, robot.dof)

    def frames(q):
        tf = robot.link_transforms(np.asarray(q, float))
        out = []
        for j in robot.active[:6]:
            F = tf[j.parent] @ j.origin
            out.append((F[:3, 3].copy(), F[:3, :3] @ (np.asarray(j.axis, float) / np.linalg.norm(j.axis))))
        return out

    def line_dist(p, a, n):
        d = p - a
        return float(np.linalg.norm(d - (d @ n) * n))
    z0 = np.zeros(6)
    for q_t in (z0, np.radians([20.0, -30.0, 40.0, 50.0, 60.0, 70.0])):
        f = frames(q_t)
        w = f[4][0]
        if abs(abs(float(f[0][1][2])) - 1.0) > 1e-9:
            return None, "{}: axis 1 is not vertical: the confdata rule is not stated for it".format(robot_key)
        if line_dist(w, f[3][0], f[3][1]) > 1e-6 or line_dist(w, f[5][0], f[5][1]) > 1e-6:
            return None, "{}: axes 4, 5 and 6 do not meet in one point (no spherical wrist)".format(robot_key)
    f0 = frames(z0)
    h0 = f0[4][0] - f0[0][0]
    h0 = h0 - (h0 @ f0[0][1]) * f0[0][1]
    if float(np.linalg.norm(h0)) < 1e-6:
        return None, "{}: the wrist centre lies on axis 1 at all axes 0".format(robot_key)
    h0 = h0 / np.linalg.norm(h0)
    s0 = float(np.cross(f0[2][0] - f0[1][0], f0[4][0] - f0[1][0]) @ f0[1][1])
    if abs(s0) < 1e-9:
        return None, "{}: the wrist centre lies on the lower arm at all axes 0".format(robot_key)
    from .kinematics import axis_angle

    def conf(q):
        q = np.asarray(q, float)
        f = frames(q)
        w = f[4][0]
        fwd = axis_angle(f0[0][1], float(q[0])) @ h0             # the forward side turns with axis 1
        behind1 = float((w - f[0][0]) @ fwd) < 0.0
        behind_arm = float(np.cross(f[2][0] - f[1][0], w - f[1][0]) @ f[1][1]) * s0 < 0.0
        neg5 = float(q[4]) < 0.0
        qd = np.degrees(q)
        return [int(math.floor(qd[0] / 90.0)), int(math.floor(qd[3] / 90.0)), int(math.floor(qd[5] / 90.0)),
                4 * int(behind1) + 2 * int(behind_arm) + int(neg5)]
    return conf, ""


def write_checked(station: Station, robot: Robot, records: List[post.Rec], dialect: str, unreachable_ok: int = 0,
                  production: bool = True, **options) -> Posted:
    """Write `records` (gate_records) in a native dialect and read the program back: the joint targets and, with
    the table driven as E1, the table angles must equal the plan, and every Cartesian target must equal the
    planned pose and be reached by the planned joints with the TCP the program has in force (cartesian_readback).
    Refused (PostRefused) on any difference or when the writer refuses (an option or a record it cannot post).
    `unreachable_ok`: FK mismatches tolerated (the unreachable samples of a plan posted with allow_unreachable,
    whose joints are the last IK iterate). `options`: post.write options; the cell's post_options are the
    defaults. A motion record outside a joint limit or the turntable's E1 travel is refused (limit_refusal, claim C2),
    never clamped. The controller profile of the station (lithocam.controller) gives the split limits and naming for KRL
    and RAPID and its state goes into the header: an edited profile without a recorded dry run is refused unless
    allow_unverified_controller; a profile without a line limit posts one file and asks when that file is longer
    than post.MAX_LINES_DEFAULT unless allow_unsplit. `production=False` is the dry run itself (no header, no
    acknowledgement). Any other exception of the writer or its read-back (IndexError, OSError, ...) is PostRefused with
    the reason too: none escapes raw (audit 2026-12-05 round 4)."""
    try:
        return _write_checked(station, robot, records, dialect, unreachable_ok, production, **options)
    except PostRefused:
        raise
    except Exception as e:          # noqa: BLE001 - a crash of the writer or the read-back is a refusal
        raise PostRefused("not posted ({}): {}: {}".format(dialect, type(e).__name__, e)) from None


def _write_checked(station: Station, robot: Robot, records: List[post.Rec], dialect: str, unreachable_ok: int = 0,
                   production: bool = True, **options) -> Posted:
    from .. import controller
    allow_unv = bool(options.pop("allow_unverified_controller", False))
    allow_unsplit = bool(options.pop("allow_unsplit", False))
    # C2: no posted record outside a joint or E1 limit, whoever built the records (never clamped)
    limit_refusal(robot.lower, robot.upper, records, station)
    if "krl_generation" in options:
        raise PostRefused("not posted: krl_generation is a station setting (Session.set_generation, Station, "
                          "Controller generation), not a post option: the program header and the dry run package "
                          "state the generation the station is set to")
    try:
        popts, chead = controller.resolve(station, dialect, options, production, allow_unv)
    except controller.ControllerError as e:
        raise PostRefused("not posted: " + str(e)) from None
    opts = dict(post_options(station.robot, dialect))
    opts.update(cell_post_options(station, dialect))   # the cell's routines and FANUC frames (Station.cell_post)
    opts.update(dict(popts, **options))
    if dialect == "urscript":           # a= from the cell, never the writer's default (ur_accel)
        acc_, acc_head = ur_accel(station, records, dict(popts, **options))
        opts.update(acc_)
        chead = list(chead) + acc_head
    if opts.get("bundle_header"):
        # a paged program carries the cell setup's banner lines on every file (pagebundle.with_file_banners): the split
        # keeps room for them
        from . import cell_setup as _cs
        nb = len(_cs.file_banners(station, records))
        if nb:
            opts["extra_lines_per_file"] = int(opts.get("extra_lines_per_file") or 0) + nb
    if dialect == "fanuc" and opts.get("fanuc_stamp") is None:
        # the /ATTR stamp the program is written with, so the read-back checks it too (audit 2026-12-06 round 4)
        import datetime as _dt
        now = _dt.datetime.now()
        opts["fanuc_stamp"] = (now.strftime("%y-%m-%d"), now.strftime("%H:%M:%S"))
    warn = opts.setdefault("warnings", [])
    from .. import ratecheck
    if dialect == "rapid" and "axis_speed_rad_s" not in opts:
        # the link speed of joint moves posts as a time (post._rapid_files); the axis top speeds from the URDF
        opts["axis_speed_rad_s"] = list(np.asarray(ratecheck.robot_limits(station.robot).velocity, float))
    try:                                                   # the axis top speeds for the link-speed read-back
        vmax_ = list(np.asarray(ratecheck.robot_limits(station.robot).velocity, float))
    except (ValueError, OSError, KeyError):
        vmax_ = None
    if dialect == "rapid" and opts.get("rapid_conf") is None:
        # every MoveL robtarget carries the confdata of its planned joints and runs with ConfL \On (post._rapid_files);
        # a robot whose confdata rule is not known has its linear moves refused, never posted with a guessed cfx
        conf_, why_ = rapid_confdata(robot, str(station.robot))
        if conf_ is not None:
            opts["rapid_conf"] = conf_
        elif any(r.kind == "movel" and r.data.get("pose") is not None for r in records):
            raise PostRefused("not posted (rapid): the program has linear moves (MoveL robtargets) and {}; post it "
                              "in another dialect".format(why_))
    if dialect == "rapid" and "axis_range_rad" not in opts:
        # the first joint move's time from the farthest start inside the axis limits (its start is not known)
        opts["axis_range_rad"] = [[float(a), float(b)] for a, b in zip(robot.lower, robot.upper)]
    from ..verify import checker as _vc
    # the independent checker (lithocam.verify.checker; owner decision 2026-12-07: experimental, off by default,
    # LITHOCAM_VERIFY=1 runs it): the header says whether it runs, and its result after it ran (below). The controller
    # dry run (production=False) has no header and never runs it
    vhead = [_vc.header_line()] if production else []
    if chead or vhead:
        at = 1 if records and records[0].kind == "start" else 0
        records = list(records[:at]) + [post.Rec("comment", {"text": t}) for t in list(chead) + vhead] + \
            list(records[at:])
    if dialect != "gcode":          # the alpha banner (owner decision 2026-12-07); the G-code writer heads every file
        records = post.with_alpha(records)      # with it itself (post._gc_header)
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
    speed_ = {"axis_speed_rad_s": opts.get("axis_speed_rad_s"), "axis_range_rad": opts.get("axis_range_rad"),
              "rapid_conf": opts.get("rapid_conf"), "vmax": vmax_}
    # round 9 (audit paged_round8_audit.md: speeds, zones, $LOAD, $TOOL = LC_TCP, BAS, ConfL, TPReadNum, C_DIS, a
    # rogue DEF and URScript lines read back PASS): every statement of every file is the writer's for these records,
    # in order. The writer is run again here on its own (not through write_files), so a fault between the writer
    # and the files, or a line added to them, refuses. The motion, E1 and I/O read-backs below stay independent.
    pages = None
    if len(files) > 1 and dialect in ("krl", "rapid"):
        nm = str(records[0].data.get("name", "lithocam")) if records and records[0].kind == "start" else "lithocam"
        pages = post.part_names(opts, nm, len(files) - 1)
    lines = readback_lines(robot, records, text, dialect, opts.get("base_frame"), unreachable_ok, opts.get("io"),
                           opts.get("gripper_call"), speed_, fanuc=opts if dialect == "fanuc" else None, pages=pages,
                           opts=opts)
    why = _unaccounted_files(records, files, dialect, opts)     # after the independent read-backs (see above)
    if why:
        raise PostRefused("not posted: the posted program is not the writer's for the plan: " + why)
    lines.append("statements: PASS (every line the writer's for the records)")
    vrep = None
    if production and _vc.enabled():
        # the independent checker: its own read-back, collision scene and rules; any finding refuses the post and
        # saves a reproducer (qms/records/verify_findings)
        vrep = _vc.run_post(station, robot, records, files, dialect, unreachable_ok, opts.get("base_frame"))
        if vrep is None or not vrep.ok:
            raise PostRefused(vrep.text() if vrep is not None else "not posted: the independent checker gave no report")
        lines.append("independent checker: PASS ({}; {:.1f} s)".format("; ".join(vrep.lines),
                                                                       vrep.cost.get("total_s", 0.0)))
        # its result in the header (owner decision 2026-12-07), with the NEAR warnings after it
        near = [_vc.result_line(vrep)] + _vc.near_header(vrep)
        if near:
            # a gap within the posted resolution of its clearance: a WARNING in the header too, never a silent pass.
            # The same records with the warning comments after the checker's line, written again; the motions read
            # back unchanged, and (merge 2026-12-06) the text written again passes every read-back and the statement
            # accounting again
            back = post.joint_targets(text, dialect)
            k = next(i for i, r in enumerate(records) if r.kind == "comment" and r.data.get("text") == vhead[0])
            records = list(records[:k + 1]) + [post.Rec("comment", {"text": t}) for t in near] + list(records[k + 1:])
            try:
                files = post.write_files(records, dialect, **opts)
            except ValueError as e:
                raise PostRefused("not posted ({}): {}".format(dialect, e)) from None
            text = "".join(files)
            again = post.joint_targets(text, dialect)
            if len(again) != len(back) or (back and float(np.max(np.abs(np.asarray(again) - np.asarray(back)))) > 0):
                raise PostRefused("not posted: the program written again with the checker's NEAR warning does not "
                                  "read back equal")
            pages = None
            if len(files) > 1 and dialect in ("krl", "rapid"):
                nm = str(records[0].data.get("name", "lithocam")) if records and records[0].kind == "start"                     else "lithocam"
                pages = post.part_names(opts, nm, len(files) - 1)
            readback_lines(robot, records, text, dialect, opts.get("base_frame"), unreachable_ok, opts.get("io"),
                           opts.get("gripper_call"), speed_, fanuc=opts if dialect == "fanuc" else None, pages=pages,
                           opts=opts)
            why = _unaccounted_files(records, files, dialect, opts)
            if why:
                raise PostRefused("not posted: the posted program is not the writer's for the plan: " + why)
            warn += near[1:]
    why = post.alpha_refusal(files)     # the header rule: every file carries the alpha banner (owner decision 2026-12-07)
    if why:
        raise PostRefused("not posted ({}): {}".format(dialect, why))
    return Posted(text, list(files), lines, list(warn), list(chead), opts.get("base_frame"), opts.get("io"),
                  opts.get("gripper_call"), speed_, vrep, {k: v for k, v in opts.items() if k != "warnings"})


def readback_speed(station: Station, robot: Robot, dialect: str) -> dict:
    """The link-speed and arm-branch read-back options (Posted.speed) of a station as write_checked derives them: the
    axis top speeds of the robot's URDF, its axis ranges and, for RAPID, its confdata rule. For a read-back of a program
    whose Posted carries none (a bundle read back from disk), so those checks still run."""
    from .. import ratecheck
    try:
        vmax = list(np.asarray(ratecheck.robot_limits(station.robot).velocity, float))
    except (ValueError, OSError, KeyError):
        vmax = None
    out = {"vmax": vmax, "axis_speed_rad_s": vmax,
           "axis_range_rad": [[float(a), float(b)] for a, b in zip(robot.lower, robot.upper)], "rapid_conf": None}
    if dialect == "rapid":
        out["rapid_conf"] = rapid_confdata(robot, str(station.robot))[0]
    return out


def _unaccounted_files(records: List[post.Rec], files: List[str], dialect: str, opts: Dict) -> str:
    """"" when `files` are exactly the native writer's texts for `records` and `opts`, else the first difference."""
    o = dict(opts, warnings=[])
    try:
        recs = post._prepared(list(records), dialect, o)
        if dialect in post.FILE_WRITERS:
            want = [post.ascii_program(t, dialect, []) for t in post.FILE_WRITERS[dialect](recs, o)]
        else:
            want = [post.ascii_program(post.WRITERS[dialect](recs, o), dialect, [])]
    except ValueError as e:
        return "the writer refuses the records again: {}".format(e)
    if len(files) != len(want):
        return "{} files posted, the writer writes {}".format(len(files), len(want))
    for k, (g, w) in enumerate(zip(files, want), start=1):
        gl, wl = post.program_lines(g, "posted file"), w.split("\n")
        for j, (a, b) in enumerate(zip(gl, wl), start=1):
            if a != b:
                return "file {} line {}: {!r} is not the writer's {!r}".format(k, j, a.strip(), b.strip())
        if len(gl) != len(wl):
            return "file {} has {} lines, the writer's {}".format(k, len(gl), len(wl))
    return ""


def readback_lines(robot: Robot, records: List[post.Rec], text: str, dialect: str, base_frame=None,
                   unreachable_ok: int = 0, io=None, gripper_call=None, speed=None, fanuc=None,
                   pages=None, opts=None) -> List[str]:
    """The read-back of write_checked on a program text (every file joined in the order the robot runs them): the
    joint targets, E1 and every Cartesian target against the plan, sample for sample, and for KRL and RAPID every I/O
    and wait statement against the plan's I/O (post.compare_io: signal, value, order, place in the motion stream,
    nothing extra or missing; `io`, `gripper_call`: the cell I/O and gripper statement options the post used, so the
    I/O of a gripper template is matched to its gripper record). Returns one PASS line per check; raises
    PostRefused on any difference. studio.pagebundle runs it on a bundle read back from disk. speed: the link-speed
    and arm-branch read-back options the post used (Posted.speed: axis top speeds, axis ranges, RAPID confdata).
    FANUC TP: every line of the program against the plan (post_fanuc.readback with `fanuc`, the writer options of the
    post). Also every motion's speed, blend or zone, acceleration and load for URScript, KRL and RAPID
    (post.compare_motion_settings against the plan with the writer options `opts`; None: the cell's post_options with
    `base_frame`), and URScript I/O and calls with the plan's events (ur-semantic round 5)."""
    spd = dict(speed or {})
    vmax_ = spd.get("vmax")
    if dialect == "fanuc":
        from .. import post_fanuc
        try:
            return post_fanuc.readback(records, text, dict(fanuc or {}, io=io, gripper_call=gripper_call))
        except ValueError as e:
            raise PostRefused("not posted: the FANUC program does not read back equal to the plan: {}".format(e)) \
                from None
    lines = []
    if dialect == "urscript":                # every line one of lithocam's own URScript forms (audit round 4)
        bad = post.ur_grammar(text)
        if bad:
            raise PostRefused("not posted: {} line(s) are not lithocam's URScript, first: {}".format(len(bad), bad[0]))
        lines.append("URScript grammar: PASS (every line one of lithocam's line forms)")
    if dialect in ("krl", "rapid", "urscript"):   # claim C3 (posted = plan) for I/O too; URScript from round 5
        n_io, why = post.compare_io(records, text, dialect, io, gripper_call, pages)
        if why:
            raise PostRefused("not posted: the posted I/O does not read back equal to the plan: " + why)
        lines.append("I/O: PASS ({} I/O and wait events, signal, value, order and place)".format(n_io))
    back = post.joint_targets(text, dialect)
    want = [x.data["q"] for x in records if x.kind in ("movej", "movel")]
    err = float(np.max(np.abs(np.asarray(back) - np.asarray(want)))) if back and len(back) == len(want) else None
    if len(back) != len(want) or (err is not None and err > 1e-5):
        raise PostRefused("not posted: the posted joint targets do not read back equal to the plan ({} read, {} "
                          "planned{})".format(len(back), len(want), "" if err is None else
                                              ", largest difference {:.2e} rad".format(err)))
    lines.append("joint targets: PASS ({} motions)".format(len(want)))
    lin_bad = _upright.readback_linear(records, text, dialect)     # linear moves post as linear (studio.upright)
    if lin_bad:
        raise PostRefused("not posted: the motion types do not read back equal to the plan: " + lin_bad)
    if dialect in _upright.KIND_DIALECTS:
        lines.append("motion types: PASS (linear moves posted as linear moves)")
    if dialect == "rapid":                                          # the link speed posted as a time
        sp_bad = _ll.readback_rapid_speed(records, text, spd["axis_speed_rad_s"], spd.get("axis_range_rad"))
        if sp_bad:
            raise PostRefused("not posted: the link speed does not read back: " + sp_bad)
        lines.append("link speed: PASS (joint moves timed at the link speed)")
    elif dialect in ("krl", "urscript"):                            # $VEL_AXIS or movej v at or below the link speed
        sp_bad = _ll.readback_link_speed(records, text, dialect, vmax_)
        if sp_bad:
            raise PostRefused("not posted: the link speed does not read back: " + sp_bad)
        lines.append("link speed: PASS (joint moves at or below the link speed)")
    br_bad = _ll.readback_branch(records, text, dialect, robot,     # the planned arm configuration is pinned
                                 rapid_conf=spd.get("rapid_conf") if dialect == "rapid" else None)
    if br_bad:
        raise PostRefused("not posted: the arm configuration does not read back pinned to the plan: " + br_bad)
    if dialect in _upright.KIND_DIALECTS:
        lines.append("arm configuration: PASS (joint targets, axis targets or quadrants of the planned joints)")
    want_e1 = [x.data.get("e1") for x in records if x.kind in ("movej", "movel")]
    if any(v is not None for v in want_e1):               # the table is a coordinated axis: E1 reads back too
        got = post.external_axes(text, dialect)
        if len(got) != len(want_e1) or any((g is None) != (w is None) or (g is not None and abs(g - w) > 1e-3)
                                           for g, w in zip(got, want_e1)):
            raise PostRefused("not posted: the posted E1 values do not read back equal to the plan")
        lines.append("E1: PASS ({} values)".format(sum(v is not None for v in got)))
    elif dialect in ("krl", "rapid") and any(v is not None for v in post.external_axes(text, dialect)):
        # round 9: the plan has no table axis, so the program names none (an added E1 180.0 read back PASS)
        raise PostRefused("not posted: the posted program moves an external axis E1 the plan does not use")
    want_e2 = [x.data.get("e2") for x in records if x.kind in ("movej", "movel")]
    if dialect in ("krl", "rapid") and all(v is None for v in want_e2) and \
            any(v is not None for v in post.external_axes(text, dialect, "E2")):
        raise PostRefused("not posted: the posted program moves an external axis E2 the plan does not use")
    if dialect in ("urscript", "krl", "rapid"):
        n, bad_text, bad_fk = cartesian_readback(robot, records, text, dialect, base_frame)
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
    if dialect == "urscript":   # F1: URControl skips a movep target too close to the previous one, without a message
        Bi = np.linalg.inv(np.asarray(base_frame, dtype=float)) if base_frame is not None else np.eye(4)
        T0i = np.linalg.inv(np.asarray(robot.tcp_offset, dtype=float))

        def joint_xyz(q, tcp):
            return (Bi @ robot.tcp_many(np.array([q], dtype=float))[0] @ T0i @
                    (tcp if tcp is not None else np.eye(4)))[:3, 3]
        long_rv = post.ur_long_rotvecs(text)       # F3: URSim ends such a pose 2(|v| - pi) off the posted rotation
        if long_rv:
            raise PostRefused("not posted: {} pose(s) with a rotation vector longer than pi, first: {}".format(
                len(long_rv), long_rv[0]))
        # the robot model's measured minimum (never below it, whatever the options say)
        model_step, step_src = post.UR_MOVEP_MIN_STEP_BY_MODEL.get(getattr(robot, "name", ""), (
            post.UR_MOVEP_MIN_STEP_M, post.UR_MOVEP_MIN_STEP_SOURCE))
        min_step = max(model_step, post.ur_movep_min_step(opts))
        short = post.ur_short_movep(text, joint_xyz, min_step, step_src)
        if short:
            raise PostRefused("not posted: {} movep target(s) the controller may skip, first: {}".format(
                len(short), short[0]))
        lines.append("movep steps: PASS (every movep target {:.0f} um or more from the previous target); rotation "
                     "vectors: PASS (every pose literal <= pi)".format(min_step * 1e6))
    if dialect in ("krl", "rapid", "urscript"):   # round 5 (SECURITY.md S1): against the plan, not a writer run
        if opts is None:
            opts = dict(post_options(getattr(robot, "name", ""), dialect))
            if base_frame is not None:
                opts["base_frame"] = base_frame
        n_mv, why = post.compare_motion_settings(records, text, dialect, opts)
        if why:
            raise PostRefused("not posted: the posted motion settings do not read back equal to the plan: " + why)
        lines.append("motion settings: PASS ({} motions: speed, blend or zone, acceleration and load as planned)"
                     .format(n_mv))
    return lines
