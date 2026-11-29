# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Headless programming API: build, check, simulate and post a robot program from Python, with no window.

Written for scripts and for language models that write code. Every call checks its input and, when something is
wrong, raises ApiError with a message that names the bad value and lists the valid ones, so a caller can correct
itself from the message alone.

    from lithocam.studio import api
    s = api.Session("ur10e", material="granite")
    s.load_part("dome.stl")                       # mm, z up; the stock box follows the part
    s.set_work_frame([0.7, 0.0, 0.0])             # metres, robot base frame
    s.add_target("approach", joints=[0, -90, 90, -90, -90, 0])
    p = s.program("Main")
    p.add("set_tool", tool="W7")
    p.add("movej", target="approach")
    p.add("raster", tool="W7", stepover=4.0, feed=600.0)
    r = s.simulate("Main", collisions=True)       # r.ok, r.errors, r.issues, r.messages, r.unreachable
    text = s.post("Main", "urscript")             # posts r; refuses while r.errors stand
    s.save("station.lcs.json")                    # the studio opens the same file

Discover what exists with api.steps(), api.step("raster"), s.tools(), api.robots(), api.dialects().
Units: lengths in mm and angles in degrees in step parameters and targets given by joints; frames and poses in
metres (4x4 matrices). The station file is the program: everything a Session holds is in Session.station.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import post
from . import catalog, program, sheet


class ApiError(ValueError):
    """Bad input. The message says what is wrong and what is allowed."""


# ---------------------------------------------------------------- discovery
def robots() -> Dict[str, str]:
    """Robot ids and names."""
    return {k: v[0] for k, v in program.ROBOTS.items()}


def dialects(plugins: bool = False) -> List[str]:
    """lithocam's own dialects; with plugins=True also the plug-in posts (lithocam.posts_compat), whose details are
    in posts_compat.info(name)."""
    if not plugins:
        return list(post.WRITERS)
    from .. import posts_compat
    return list(post.WRITERS) + posts_compat.names()


def steps(category: Optional[str] = None) -> List[Dict[str, object]]:
    """The step catalogue: id, label, category, status (done / partial / planned), tool family, parameters."""
    return [step(s.id) for s in catalog.STEPS if category is None or s.category == category]


def step(kind: str) -> Dict[str, object]:
    spec = _spec(kind)
    return {"id": spec.id, "label": spec.label, "category": spec.category, "status": spec.status,
            "tool_family": spec.tool_family, "doc": spec.doc,
            "params": [{"key": k, "label": lab, "type": t, "default": d, "unit": u} for k, lab, t, d, u in spec.params]}


def _spec(kind: str) -> catalog.StepSpec:
    if kind not in catalog.BY_ID:
        near = [s.id for s in catalog.STEPS if kind.lower() in s.id or kind.lower() in s.label.lower()]
        raise ApiError("unknown step '{}'. {}Valid steps: {}".format(
            kind, "Did you mean: {}. ".format(", ".join(near)) if near else "", ", ".join(catalog.BY_ID)))
    return catalog.BY_ID[kind]


# ---------------------------------------------------------------- program and session
@dataclass
class Result:
    ok: bool
    errors: List[str]
    messages: List[str]
    unreachable: int
    samples: int
    max_joint_step_deg: float
    expansion: object = field(repr=False, default=None)
    # program.Issue records: code, severity (error / warning / info), step (0-based), message, value, limit.
    # Every error-severity issue is in `errors` too, and posting is refused while one stands.
    issues: List[object] = field(default_factory=list)
    collision: str = ""       # which collision path produced the plan ("" = planned without collision checks)

    @property
    def pieces(self) -> List[Dict[str, object]]:
        """Pieces freed by the wire cuts (lithocam.offcut): id, step, face, volume_mm3, mass_kg, com_mm, support,
        margin_mm, state, tip_dir_world, closes_kerf, fall, contacts, min_clearance_mm, the stops it got."""
        return list(getattr(self.expansion, "pieces", []) or [])

    def summary(self) -> str:
        head = "OK" if self.ok else "NOT OK"
        return "{}: {} samples, {} unreachable or colliding, largest joint step {:.2f} deg, {} error(s)".format(
            head, self.samples, self.unreachable, self.max_joint_step_deg, len(self.errors))


class ProgramBuilder:
    """Adds checked steps to one program of a Session."""

    def __init__(self, session: "Session", prog: program.Program):
        self.session = session
        self.prog = prog

    @property
    def name(self) -> str:
        return self.prog.name

    def add(self, kind: str, label: str = "", at: Optional[int] = None, **params) -> int:
        """Append (or insert at index `at`) a step; returns its index. Unknown parameters, wrong types, unknown
        tools, tools that do not fit the step and unknown targets raise ApiError."""
        spec = _spec(kind)
        st = program.Step(kind, self.session._check_params(spec, params), label)
        if at is None:
            self.prog.steps.append(st)
            return len(self.prog.steps) - 1
        if not 0 <= at <= len(self.prog.steps):
            raise ApiError("at={} is outside 0..{}".format(at, len(self.prog.steps)))
        self.prog.steps.insert(at, st)
        return at

    def remove(self, index: int):
        self._index(index)
        del self.prog.steps[index]

    def set(self, index: int, **params):
        """Change parameters of an existing step."""
        st = self.prog.steps[self._index(index)]
        st.params.update(self.session._check_params(st.spec, params, partial=True))

    def move(self, index: int, to: int):
        st = self.prog.steps.pop(self._index(index))
        self.prog.steps.insert(max(0, min(to, len(self.prog.steps))), st)

    def list(self) -> List[Dict[str, object]]:
        return [{"index": i, "kind": s.kind, "title": s.title(), "params": dict(s.params)}
                for i, s in enumerate(self.prog.steps)]

    def _index(self, index: int) -> int:
        if not -len(self.prog.steps) <= index < len(self.prog.steps):
            raise ApiError("step index {} is outside 0..{}".format(index, len(self.prog.steps) - 1))
        return index % len(self.prog.steps)


class Session:
    def __init__(self, robot: str = "ur10e", material: str = "granite", station: Optional[program.Station] = None,
                 tool_library: str = ""):
        if station is None:
            if robot not in program.ROBOTS:
                raise ApiError("unknown robot '{}'. Valid robots: {}".format(robot, ", ".join(program.ROBOTS)))
            station = program.Station(robot=robot, material=material, programs=[])
            station.work_xyz = [1.6, 0.0, 0.3] if robot.startswith("kr") else [0.7, 0.0, 0.0]
        self.station = station
        self.path = ""                         # station file (open / save); results are saved beside it
        self.part = None                       # (tris mm, TriMesh)
        self.model_result = None               # modelstack.ModelResult of Station.part_model (studio.model_api)
        self._robot = None
        self._tools = None
        if tool_library:
            self.load_tools(tool_library)
        if station.part_path and Path(station.part_path).exists():
            self.load_part(station.part_path, keep_stock=True)

    # files
    @staticmethod
    def open(path) -> "Session":
        s = Session(station=program.Station.load(path))
        s.path = str(path)
        return s

    def save(self, path) -> str:
        """Write the station file; part, ruled-face and tool-library paths are stored relative to it."""
        path = Path(path)
        self.path = str(path)
        st = program.Station.from_json(self.station.to_json())
        for k in ("part_path", "ruled_path", "tool_library"):
            v = getattr(st, k)
            if v:
                try:
                    setattr(st, k, str(Path(v).resolve().relative_to(path.resolve().parent)).replace("\\", "/"))
                except ValueError:
                    pass
        path.write_text(st.to_json(), encoding="utf-8")
        return str(path)

    def to_dict(self) -> Dict[str, object]:
        return json.loads(self.station.to_json())

    # cell
    @property
    def robot(self):
        cal = getattr(self, "calibration", None)
        if self._robot is None or self._robot_name != self.station.robot or getattr(self, "_robot_cal", None) is not cal:
            r = program.load_robot(self.station.robot)
            self._robot = cal.apply_to_robot(r) if cal is not None else r
            self._robot_name = self.station.robot
            self._robot_cal = cal
        return self._robot

    def set_work_frame(self, xyz: Sequence[float], rpy_deg: Sequence[float] = (0.0, 0.0, 0.0)):
        """Work frame origin (m) and roll-pitch-yaw (deg) in the robot base frame."""
        self.station.work_xyz = _vec(xyz, 3, "xyz")
        self.station.work_rpy = _vec(rpy_deg, 3, "rpy_deg")

    # cell calibration (lithocam.calib, lithocam.urcal, lithocam.scanpose; docs/CALIBRATION.md)
    def set_calibration(self, path=None, urcontrol=None) -> Dict[str, object]:
        """Plan on the calibrated arm: a UR controller calibration.conf (and optionally its urcontrol.conf for the
        nominal DH). simulate and post then use joints for the calibrated chain. None returns to the nominal model.
        Held by the session only (not saved in the station file)."""
        from .. import urcal
        if path is None:
            self.calibration = None
            return {"calibration": None}
        if not self.station.robot.startswith("ur"):
            raise ApiError("a UR controller calibration fits a UR robot; this station has '{}'".format(
                self.station.robot))
        try:
            cal = urcal.read_calibration(path, urcontrol)
            cal.apply_to_robot(program.load_robot(self.station.robot))
        except (OSError, ValueError) as e:
            raise ApiError("calibration {}: {}".format(path, e)) from None
        self.calibration = cal
        return {"calibration": str(path), "deltas": cal.deltas}

    def calibrate_tcp(self, flange_poses, method: str = "pivot") -> Dict[str, object]:
        """Tool tip in the flange frame (mm) from 4 or more flange poses touching one pin: each pose
        [x, y, z, rx, ry, rz] (mm, rotation vector rad, as the UR pendant shows it with a zero TCP) or a 4x4 in
        metres. method 'pivot' (least squares) or 'sphere'. The result is reported, not applied: put it in the
        spindle preset or Station.tool_length."""
        from .. import calib
        from .calib_ops import pose_from_ur
        if method not in ("pivot", "sphere"):
            raise ApiError("method is 'pivot' or 'sphere' (got '{}')".format(method))
        F = []
        for v in flange_poses:
            a = np.asarray(v, dtype=float)
            F.append(pose_from_ur(a) if a.shape == (6,) else a.reshape(4, 4))
        F = np.array(F)
        F[:, :3, 3] *= 1000
        try:
            fit = (calib.tcp_sphere if method == "sphere" else calib.tcp_pivot)(F)
        except ValueError as e:
            raise ApiError(str(e)) from None
        return fit.to_dict()

    def calibrate_work_frame(self, nominal, probed, method: str = "pairs", probed_frame: str = "controller",
                             apply: bool = True) -> Dict[str, object]:
        """Work frame from points known in the work frame (nominal, mm) and the same points probed on the robot
        (mm): 'pairs', 'icp' (any order) or 'three' (origin, +x, xy). probed_frame 'controller' (pendant numbers;
        on the UR10e turned 180 deg about z from the studio base) or 'studio'. apply=True sets the station's work
        frame. Returns the frame, residuals (mm) and the similarity scale (probe-tip diagnostic)."""
        from .. import calib
        from .kinematics import matrix_rpy
        if probed_frame not in ("controller", "studio"):
            raise ApiError("probed_frame is 'controller' or 'studio' (got '{}')".format(probed_frame))
        P = np.asarray(probed, dtype=float).reshape(-1, 3)
        if probed_frame == "controller":
            B = np.linalg.inv(program.CONTROLLER_BASE.get(self.station.robot, np.eye(4)))
            P = P @ B[:3, :3].T + B[:3, 3] * 1000
        try:
            fit = calib.work_frame_from_points(None if nominal is None else np.asarray(nominal, float), P, method)
        except ValueError as e:
            raise ApiError(str(e)) from None
        xyz = (fit.T[:3, 3] / 1000).tolist()
        rpy = [math.degrees(a) for a in matrix_rpy(fit.T[:3, :3])]
        if apply:
            self.set_work_frame(xyz, rpy)
        return dict(fit.to_dict(), xyz_m=xyz, rpy_deg=rpy, applied=bool(apply))

    def scan_poses(self, standoff: float = 300.0, elevations: Sequence[float] = (20.0, 50.0), per_ring: int = 8,
                   azimuth0: float = 180.0, sector: float = 360.0, sensor=None, collisions: bool = False,
                   clearance: float = 50.0) -> Dict[str, object]:
        """Sensor poses on rings around the part (or the stock box), reach- and collision-checked (see the cal_scan
        step), the joints chosen inside the cell's cable allowance as the step chooses them (studio.wrist_poses; a
        view with no solution inside it has the status "cable"). sensor: 4x4 (m) sensor frame in tool0, None =
        identity. collisions=True checks with Tesseract, else against the part box and the floor. Returns the counts
        and, per view, status, joints (deg) and pose."""
        from .. import scanpose
        from .calib_ops import CalInputError, _to_base, scan_inputs
        try:                                  # the same checks as the step: finite, in range, never corrected
            sc = scan_inputs(standoff, elevations, per_ring, azimuth0, sector, clearance)
            if sensor is not None:
                sensor = np.asarray(sensor, dtype=float)
                if sensor.shape != (4, 4) or not np.all(np.isfinite(sensor)):
                    raise CalInputError("sensor: a 4x4 frame of finite numbers (m)")
        except (CalInputError, TypeError, ValueError) as e:
            raise ApiError(str(e)) from None
        if self.part is not None:
            P = np.asarray(self.part[0], float).reshape(-1, 3)
        elif self.station.stock:
            s = self.station.stock
            P = np.array([[x, y, z] for x in (s["xmin"], s["xmax"]) for y in (s["ymin"], s["ymax"])
                          for z in (s["zmin"], s["zmax"])], float)
        else:
            raise ApiError("scan poses need a part (load_part) or a stock box (set_stock)")
        work = self.station.work_frame()
        Pb = _to_base(work, P)
        c, rad = scanpose.bounding_sphere(Pb)
        yaw = math.degrees(math.atan2(work[1, 0], work[0, 0]))
        views = scanpose.ring_viewpoints(c, rad, sc["standoff"] / 1000, sc["elevations"], sc["per_ring"],
                                         sc["azimuth0"] + yaw, sc["sector"])
        backend = None
        if collisions:
            from .planner import make_backend
            backend = make_backend(self.station, program.CELLS)
            if backend is None:
                raise ApiError("collisions=True needs tesseract-robotics (pip install tesseract-robotics)")
            from .. import cellscene
            from .calib_ops import collision_scene
            cellscene.prepare(backend, self.station)          # table, floor, fixtures
            # the tool mode as the cal_scan step selects it (the first tool a step names, else the spindle)
            collision_scene(self._tool_map(), None, list(self.station.programs or []), backend, work, 0.0)
        home = program.HOME.get(self.station.robot, [0.0] * self.robot.dof)
        from . import wrist_poses
        try:
            wrist = wrist_poses.WristChoice.of_station(self.station, self.robot, seeds=[home])
        except ValueError as e:
            raise ApiError(str(e)) from None
        plan = scanpose.plan_scan(self.robot, views, sensor, home, [home], backend=backend,
                                  part_box=(Pb.min(axis=0), Pb.max(axis=0)), clearance=sc["clearance"] / 1000,
                                  wrist=wrist)
        return dict(plan.summary(), views=[
            {"status": s, "joints_deg": None if q is None else np.degrees(q).tolist(),
             "pose": None if T is None else np.asarray(T).tolist()}
            for s, q, T in zip(plan.status, plan.joints, plan.poses)])

    def set_turntable(self, diameter: float = 0.8, height: float = 0.04, enabled: bool = True):
        self.station.turntable = {"diameter": float(diameter), "height": float(height)} if enabled else None

    def set_collision_prefilter(self, enabled: bool = True):
        """The distance-field prefilter of the part's collision check (docs/COLLISION.md): on by default; off checks
        every pose on the full Tesseract scene (slower, the same answers). Stored in the station as
        collision_part {"prefilter": false}; LITHOCAM_COLLISION_FIELD=0 turns it off for every station."""
        cp = dict(self.station.collision_part or {})
        if enabled:
            cp.pop("prefilter", None)
        else:
            cp["prefilter"] = False
        self.station.collision_part = cp or None

    def set_cable_allowance(self, value) -> Dict[str, object]:
        """The cell's cable allowance (studio.cell_limits: a limit measured on the cell, or the five dressing
        measurements; the turntable's entry). Checked first (ApiError names the problem). Returns what is in use:
        the text, the flags, the warnings and whether it permits posting."""
        from . import cell_limits
        try:
            cab = cell_limits.cable_settings(value, has_table=bool(self.station.turntable))
        except ValueError as e:
            raise ApiError(str(e)) from None
        self.station.cable_allowance = value or None
        return {"text": cell_limits.cable_text(cab), "flags": list(cab["flags"]), "postable": cab["postable"],
                "warnings": cell_limits.cable_warnings(cab)}

    def set_body_clearance(self, value) -> Dict[str, object]:
        """The least gap per rigid body class (studio.cell_limits: shank, holder, spindle, arm) from the stone, the
        table and the pedestal, mm. Checked first (ApiError names the problem)."""
        from . import cell_limits
        try:
            table, unset = cell_limits.clearance_settings(value)
        except ValueError as e:
            raise ApiError(str(e)) from None
        self.station.body_clearance = value or None
        return {"text": cell_limits.clearance_text(table, unset), "unset": unset}

    def set_end_effector(self, path, robot_check: bool = True) -> Dict[str, object]:
        """Mount a user-defined end-effector file (lithocam.endeffector) on the station: loaded and validated
        first (ApiError lists the problems), then stored as Station.end_effector. Returns the validation report."""
        from .. import endeffector
        try:
            ee = endeffector.load(path)
        except (endeffector.EndEffectorError, OSError, ValueError) as e:
            raise ApiError("end-effector file {}: {}".format(path, e)) from None
        rep = endeffector.validate(ee, self.station.robot if robot_check else None)
        if not rep.ok:
            raise ApiError("end-effector file {}: {}".format(path, "; ".join(rep.errors)))
        self.station.end_effector = str(Path(path).resolve())
        return {"id": ee.id, "kind": ee.kind, "warnings": list(rep.warnings)}

    def set_material(self, material: str):
        from .. import cutting_data
        known = sorted({e.material for e in cutting_data.TABLE})
        if material not in known:
            raise ApiError("unknown material '{}'. Known: {}".format(material, ", ".join(known)))
        self.station.material = material

    def load_part(self, path, stock_margin: float = 5.0, keep_stock: bool = False, stride: int = 1):
        """Load the part: an STL (mm, z up) or a height-field .npz (a relief slab, see studio.cam.load_part;
        stride > 1 plans on a coarser grid). The stock box follows the part unless keep_stock and one is set."""
        from . import cam
        p = Path(path)
        if not p.exists():
            raise ApiError("part file not found: {}".format(p))
        if p.suffix.lower() not in (".stl", ".npz"):
            raise ApiError("part file must be .stl or a height-field .npz (got '{}')".format(p.name))
        if int(stride) < 1:
            raise ApiError("stride must be an integer >= 1 (got {!r})".format(stride))
        try:
            tris = cam.load_part(p, stride=int(stride))
        except ValueError as e:
            raise ApiError(str(e)) from None
        self.part = (tris, cam.trimesh(tris))
        self.station.part_path = str(p.resolve())
        self.station.part_model = None         # a file part replaces a model stack (studio.model_api)
        self.model_result = None
        if not (keep_stock and self.station.stock):
            self.station.stock = cam.stock_box(tris, stock_margin)

    def set_stock(self, xmin, xmax, ymin, ymax, zmin, zmax):
        if not (xmin < xmax and ymin < ymax and zmin < zmax):
            raise ApiError("stock box needs min < max on every axis")
        self.station.stock = dict(xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, zmin=zmin, zmax=zmax)

    # tools
    def load_tools(self, csv_path):
        from .core import lc
        self._tools = {t.id: t for t in lc.read_tool_library(str(csv_path)).tools}
        self.station.tool_library = str(Path(csv_path).resolve())

    def _tool_map(self):
        if self._tools is None:
            from .core import lc
            if self.station.tool_library:
                self._tools = {t.id: t for t in lc.read_tool_library(self.station.tool_library).tools}
            else:
                self._tools = {t.id: t for t in list(lc.stone_tool_library().tools) +
                               list(lc.wood_tool_library().tools)}
        return self._tools

    def tools(self, family: str = "") -> List[Dict[str, object]]:
        """Tools in the library (id, name, kind, diameter mm, operations); `family` filters by operation."""
        from .core import lc
        out = []
        for t in self._tool_map().values():
            ops = [str(o) for o in lc.tool_operations(t.kind)]
            if family and family not in ops:
                continue
            out.append({"id": t.id, "name": t.name, "kind": lc.tool_kind_name(t.kind),
                        "diameter": float(t.diameter), "operations": ops})
        return out

    # targets
    def add_target(self, name: str, joints: Optional[Sequence[float]] = None, pose=None) -> Dict[str, object]:
        """A named position: joints in degrees, or a TCP pose (4x4, m, robot base) solved by IK from home."""
        if not name or not str(name).replace("_", "").isalnum():
            raise ApiError("target names use letters, digits and _ (got '{}')".format(name))
        r = self.robot
        if joints is not None:
            q = np.radians(_vec(joints, r.dof, "joints"))
            if np.any(q < r.lower - 1e-9) or np.any(q > r.upper + 1e-9):
                raise ApiError("joints {} are outside the limits {} .. {} deg".format(
                    list(np.round(np.degrees(q), 2)), list(np.round(np.degrees(r.lower), 1)),
                    list(np.round(np.degrees(r.upper), 1))))
            T = r.tcp(q)
        elif pose is not None:
            T = np.asarray(pose, dtype=float)
            if T.shape != (4, 4):
                raise ApiError("pose must be a 4x4 matrix (metres, robot base frame)")
            q, ok = program.solve_start(r, T, program.HOME.get(self.station.robot, [0.0] * r.dof))
            if not ok:
                raise ApiError("pose of target '{}' is out of reach".format(name))
        else:
            raise ApiError("give joints (deg) or pose (4x4, m)")
        return self.station.add_target(q, T, "", name)

    def targets(self) -> List[Dict[str, object]]:
        return list(self.station.targets)

    # programs
    def program(self, name: str = "Main") -> ProgramBuilder:
        """The program with this name, created when missing."""
        for p in self.station.programs:
            if p.name == name:
                return ProgramBuilder(self, p)
        p = program.Program(name, [])
        self.station.programs.append(p)
        return ProgramBuilder(self, p)

    def programs(self) -> List[str]:
        return [p.name for p in self.station.programs]

    def _prog(self, name) -> program.Program:
        for p in self.station.programs:
            if p.name == name:
                return p
        raise ApiError("no program '{}'. Programs: {}".format(name, ", ".join(self.programs()) or "(none)"))

    def _check_params(self, spec, params, partial=False) -> Dict[str, object]:
        from .core import lc
        known = {k: (t, d, u) for k, _, t, d, u in spec.params}
        if spec.tool_family:
            known.setdefault("tool", ("tool", "", ""))
        out = {}
        for k, v in params.items():
            if k not in known:
                raise ApiError("step '{}' has no parameter '{}'. Parameters: {}".format(
                    spec.id, k, ", ".join("{} ({}{})".format(n, t, ", " + u if u else "")
                                          for n, (t, _, u) in known.items()) or "(none)"))
            t = known[k][0]
            if t == "float":
                v = _num(v, k)
            elif t == "int":
                if isinstance(v, bool) or int(_num(v, k)) != _num(v, k):
                    raise ApiError("{} must be an integer (got {!r})".format(k, v))
                v = int(v)
            elif t == "bool":
                if not isinstance(v, bool):
                    raise ApiError("{} must be true or false (got {!r})".format(k, v))
            elif t.startswith("choice:"):
                ch = t[7:].split("|")
                if v not in ch:
                    raise ApiError("{} must be one of {} (got {!r})".format(k, ", ".join(ch), v))
            elif t == "joints":
                v = None if v is None else _vec(v, self.robot.dof, k)
            elif t == "pose":
                if v is not None:
                    v = np.asarray(v, dtype=float)
                    if v.shape != (4, 4):
                        raise ApiError("{} must be a 4x4 matrix (metres, robot base frame)".format(k))
                    v = v.tolist()
            elif t == "target":
                if v and self.station.target(str(v)) is None:
                    raise ApiError("no target '{}'. Targets: {}".format(
                        v, ", ".join(x["name"] for x in self.station.targets) or "(none; use add_target)"))
            elif t == "selection":
                v = "" if v is None else str(v)
                if v and v not in (self.station.selections or {}):
                    raise ApiError("no selection '{}'. Selections: {}".format(
                        v, ", ".join(self.station.selections or {}) or "(none; use Session.select)"))
            elif t == "tool":
                tools = self._tool_map()
                if v and v not in tools:
                    raise ApiError("no tool '{}' in the library. Use Session.tools() to list them".format(v))
                fam = spec.tool_family
                if v and fam and fam != "any" and fam not in [str(o) for o in lc.tool_operations(tools[v].kind)]:
                    fits = [t["id"] for t in self.tools(fam)]
                    raise ApiError("tool {} cannot do '{}' (needs a '{}' tool). Tools that fit: {}".format(
                        v, spec.id, fam, ", ".join(fits[:30]) or "(none in this library)"))
            out[k] = v
        return out

    # run
    def simulate(self, program_name: str = "Main", collisions: bool = False, q0=None) -> Result:
        """Expand the program into joint motion; collisions=True plans with Tesseract (needs tesseract-robotics)."""
        prog = self._prog(program_name)
        st = self.station
        # a model stack is evaluated first; named selections are resolved on the part again and refill their steps.
        # A selection that does not resolve raises ApiError: it is never skipped (studio.model_api)
        self._ensure_model_part()
        self.apply_selections(program_name)
        needs_part = any(s.kind in _generators() for s in prog.steps)
        if needs_part and self.part is None:
            raise ApiError("program '{}' has machining steps; load a part first (load_part)".format(program_name))
        backend = None
        if collisions:
            from .planner import deferred_backend      # built inside expand, after the CAM jobs went out (SP3c)
            backend = deferred_backend(st, program.CELLS)
            if backend is None:
                raise ApiError("collisions=True needs tesseract-robotics (pip install tesseract-robotics)")
        ex = program.expand(st, self.robot, prog, self._tool_map(), self.part, q0, backend=backend)
        self._last = ex
        return _result(ex)

    # saved results and replay (studio.result, studio.replay; docs/STUDIO.md)
    def save_result(self, program_name: str = "Main", path=None, stock: bool = False, cell_mm: float = 2.0) -> str:
        """Save the solved plan of a program for replay without planning again: joints, table angle, tools, step
        boundaries, links, flags and post records, plus the stock run with stock=True (a stock simulation on a
        `cell_mm` grid, which takes a while). Uses the last simulation when the station and program are unchanged
        since, else simulates. Default path: <station>.<program>.lcr.npz beside the station file (Session.open or
        save sets it). Returns the path written."""
        from . import livestock, process, result
        prog = self._prog(program_name)
        if path is None:
            if not self.path:
                raise ApiError("no station file to save beside: give path=, or Session.save(...) the station first")
            path = result.default_path(self.path, program_name)
        ex = getattr(self, "_last", None)
        if ex is None or ex.key != program.station_key(self.station, prog, bool(ex.collisions)):
            ex = self.simulate(program_name).expansion
        run = process.simulate_stock(self.station, self.robot, ex, self._tool_map(), cell_mm=cell_mm) if stock \
            else None
        return result.save(path, self.station, prog, ex, run, livestock.signature(self.station, prog))

    def open_result(self, path, allow_stale: bool = False):
        """A saved result (studio.result.Loaded: .expansion, .stock_run, .stale, .reasons) checked against this
        station and its program of the saved name. A result made from another station or program raises ApiError,
        or with allow_stale loads marked stale (replay only: its key is "", never posted)."""
        from . import result
        try:
            return result.open_result(path, self.station, allow_stale=allow_stale)
        except result.StaleResult as e:
            raise ApiError(str(e) + " (open_result(..., allow_stale=True) replays it without posting)") from None
        except (OSError, ValueError, KeyError) as e:
            raise ApiError("result {}: {}".format(path, e)) from None

    def replay(self, path, dialect: str = "", q0=None) -> Result:
        """A posted RAPID, KRL or URScript program read back into a joint (and E1) trajectory on this station's
        robot (studio.replay). Result.expansion steps through it like a simulation (replay.Player); it is never
        posted. `dialect` defaults from the file suffix (.mod rapid, .src krl, .script urscript)."""
        from . import replay
        try:
            ex = replay.load_program(path, self.station, self.robot, dialect, q0=q0)
        except (OSError, ValueError) as e:
            raise ApiError("replay {}: {}".format(path, e)) from None
        return _result(ex)

    def post(self, program_name: str = "Main", dialect: str = "", path=None, allow_unreachable: bool = False,
             allow_generated_only: bool = False, *, result=None, collisions: Optional[bool] = None,
             allow_no_collisions: bool = False, allow_unknown_payload: bool = False,
             allow_placeholder_cog: bool = False, allow_unverified_controller: bool = False,
             allow_unsplit: bool = False, options: Optional[Dict[str, object]] = None) -> str:
        """Program text for the robot controller, through the post gate (program.gate_records, write_checked).

        Which plan is posted: `result` (a Result of simulate(), or its expansion) when given; else the last
        simulation when the station and program are unchanged since; else a new simulation with `collisions`.
        `collisions` is a required, recorded choice when nothing is cached: True plans with Tesseract, False
        without. A plan made without collision checks is refused unless allow_no_collisions=True; the choice is
        written into the program header. Refused also while errors stand (a failed step is an error) or, unless
        allow_unreachable, any sample is unreachable or colliding. KRL and RAPID refuse a tool whose mass is not
        known unless allow_unknown_payload (a PLACEHOLDER line is posted, ruling D10). The read-back checks must
        pass. A tool whose centre of gravity is a PLACEHOLDER estimate (studio.cog) is refused unless
        allow_placeholder_cog; a controller profile edited without a recorded dry run unless
        allow_unverified_controller (written into the header); a robot whose profile has no line limit posts one
        file and is refused above post.MAX_LINES_DEFAULT lines unless allow_unsplit (lithocam.controller).
        `options`: writer options (post.write), e.g. blend_mm, max_lines (overrides the profile for this post),
        allow_unknown_payload.
        `dialect` may also name a plug-in post of the robot's controller family (posts_compat.for_native); one
        without a read-back parser is refused unless allow_generated_only (check its program on the controller's
        simulator before use). With `path`, the program is written there; a split program or a plug-in post's
        other files are written beside it.
        Leftover gate: while the current leftover map of this plan (stock_run, then leftover_map(stage=...)) shows
        a gouge beyond the stage tolerance the post is refused, naming the depth, the area and the stock cell.
        Without a map, with a stale stock run, or with a stock cell coarser than the tolerance nothing is blocked
        by this gate and Session.last_leftover_check["message"] states "no leftover check was run". No flag
        overrides it."""
        native = program.ROBOTS[self.station.robot][2]
        dialect = dialect or native
        if dialect not in post.WRITERS:
            from .. import posts_compat
            if posts_compat.is_post(dialect):
                return self._post_plugin(program_name, dialect, native, path, allow_unreachable,
                                         allow_generated_only, result, collisions, allow_no_collisions, options)
            raise ApiError("unknown dialect '{}'. Valid: {}".format(dialect, ", ".join(post.WRITERS)))
        if dialect not in (native, "cl"):
            raise ApiError("the {} runs '{}' programs; '{}' is for another controller. Use '{}' or 'cl' (neutral "
                           "text)".format(program.ROBOTS[self.station.robot][0], native, dialect, native))
        ex = self._plan_to_post(program_name, result, collisions)
        # leftover gate (lithocam.leftovermap.post_gate): a gouge beyond the stage tolerance in the current leftover
        # map of this plan refuses the post; no map, a stale one or a cell coarser than the tolerance does not
        # block and Session.last_leftover_check says "no leftover check was run"
        self._leftover_gate(program_name, ex)
        opts = dict(options or {})
        for flag, on in (("allow_unknown_payload", allow_unknown_payload), ("allow_placeholder_cog",
                         allow_placeholder_cog), ("allow_unverified_controller", allow_unverified_controller),
                         ("allow_unsplit", allow_unsplit)):
            if on:
                opts[flag] = True
        try:
            recs = program.gate_records(self.station, ex, allow_unreachable, allow_no_collisions, self._tool_map())
            done = program.write_checked(self.station, self.robot, recs, dialect,
                                         unreachable_ok=ex.unreachable if allow_unreachable else 0, **opts)
        except program.PostRefused as e:
            raise ApiError(str(e)) from None
        self.last_post = done
        if path:
            _write_files(path, done.files, dialect)
        return done.text

    # ---------------------------------------------------------------- controller profile (lithocam.controller)
    @property
    def controller(self) -> Dict[str, object]:
        """The station's controller profile (a copy): limits, state, history, dry run record."""
        from .. import controller
        return controller.of_station(self.station)

    def _set_profile(self, prof) -> Dict[str, object]:
        self.station.controller = prof
        return self.controller

    def set_controller(self, *, allow_change_limits: bool = False, change_note: str = "", **fields
                       ) -> Dict[str, object]:
        """Change the controller profile: max_lines, max_bytes, module_naming, note, source. Needs
        allow_change_limits=True (a wrong limit makes the controller refuse a module or cut a program mid-path). The
        state becomes 'edited' and the history records what changed; run dry_run() before production."""
        from .. import controller
        try:
            return self._set_profile(controller.change(self.controller, fields,
                                                       allow_change_limits=allow_change_limits, note=change_note))
        except controller.ControllerError as e:
            raise ApiError(str(e)) from None

    def set_generation(self, generation: str, *, note: str = "") -> Dict[str, object]:
        """Choose the KUKA controller generation ("KR C2", "KR C4"; "KR C5" has no sourced suggestion): the profile
        becomes the suggestion of that generation (state suggested), the switch is recorded in the history with the
        limits it replaced, and a dry run that had passed for the other generation is cleared. A KRL post needs a
        generation (no silent assumption): choose one here, or state it for the robot or the cell I/O file."""
        from .. import controller
        try:
            return self._set_profile(controller.set_generation(self.controller, generation, note=note))
        except controller.ControllerError as e:
            raise ApiError(str(e)) from None

    def restore_controller(self) -> Dict[str, object]:
        """Back to the suggested default of the robot (the history stays)."""
        from .. import controller
        return self._set_profile(controller.restore(self.controller))

    def export_controller(self, path) -> str:
        """Write the profile (state, history, dry run) to a JSON file one shop can reuse on other stations."""
        from .. import controller
        controller.export_profile(self.controller, path)
        return str(path)

    def import_controller(self, path, *, allow_change_limits: bool = False, max_lines: Optional[int] = None
                          ) -> Dict[str, object]:
        """Load a profile file. The state becomes 'edited' unless the file records a passed dry run for this robot
        model and dialect. `max_lines` overrides the file's value after loading. Needs allow_change_limits=True."""
        from .. import controller
        try:
            prof = controller.import_profile(self.controller, path, allow_change_limits=allow_change_limits)
            if max_lines is not None:
                prof = controller.change(prof, {"max_lines": max_lines}, allow_change_limits=allow_change_limits,
                                         note="override after loading {}".format(Path(path).name))
        except controller.ControllerError as e:
            raise ApiError(str(e)) from None
        return self._set_profile(prof)

    def dry_run(self, path=None):
        """Build and read back the dry run package for the profile (studio.dryrun): at least three parts, no
        cutting, no spindle or water. With `path`, the files are written there (parts beside the main file, all named
        DRY_RUN_...). Returns the studio.dryrun.DryRun; the profile remembers the package so record_dry_run can
        refer to it."""
        from .. import controller
        from . import dryrun
        try:
            d = dryrun.build(self.station, self.robot)
            self.station.controller = controller.record_package(self.controller, d.info())
        except controller.ControllerError as e:
            raise ApiError(str(e)) from None
        if path:
            _write_files(path, d.files, d.dialect)
        return d

    def record_dry_run(self, outcome: str, where: str, *, module: Optional[int] = None, note: str = ""
                       ) -> Dict[str, object]:
        """Record the result of loading the dry run package on a controller or its simulator: outcome 'loaded and
        ran' (sets the state 'dry-run passed') or 'refused' (with the module number). `where`: the simulator name or
        the controller."""
        from .. import controller
        try:
            return self._set_profile(controller.record_dry_run(self.controller, outcome, where, module=module,
                                                                note=note))
        except controller.ControllerError as e:
            raise ApiError(str(e)) from None

    def _plan_to_post(self, program_name, result, collisions) -> program.Expansion:
        """The expansion Session.post posts (see post)."""
        prog = self._prog(program_name)
        if result is not None:
            ex = getattr(result, "expansion", result)
            if not isinstance(ex, program.Expansion):
                raise ApiError("result must be a Result from simulate() or its expansion (got {})".format(
                    type(result).__name__))
            if collisions is not None and ex.collisions is not None and bool(collisions) != bool(ex.collisions):
                raise ApiError("the given result was planned with collisions={}, not {}".format(
                    bool(ex.collisions), bool(collisions)))
            if not ex.key or ex.key != program.station_key(self.station, prog, bool(ex.collisions)):
                raise ApiError("the given result is stale or from another program (the station or '{}' changed "
                               "since, or it is a replay): simulate again, then post".format(program_name))
            return ex
        last = getattr(self, "_last", None)
        if last is not None and last.key and last.collisions is not None and \
                (collisions is None or bool(collisions) == bool(last.collisions)) and \
                last.key == program.station_key(self.station, prog, bool(last.collisions)):
            return last
        if collisions is None:
            raise ApiError("collisions is a required choice: post(..., collisions=True) plans with Tesseract; "
                           "collisions=False plans without and needs allow_no_collisions=True; or pass result= "
                           "from simulate()")
        return self.simulate(program_name, collisions=bool(collisions)).expansion

    def _post_plugin(self, program_name, dialect, native, path, allow_unreachable, allow_generated_only,
                     result=None, collisions=None, allow_no_collisions=False, options=None) -> str:
        from .. import posts_compat
        info = posts_compat.info(dialect)
        if info.native != native:
            raise ApiError("the {} runs '{}' programs; plug-in post '{}' is for {}. Plug-in posts for this robot: "
                           "{}".format(program.ROBOTS[self.station.robot][0], native, dialect, info.controller,
                                       ", ".join(posts_compat.for_native(native)) or "none"))
        if native == "krl":                 # a KRL post of either family needs the generation, and must be its own
            from .. import controller
            prof = self.controller
            if controller.generation_missing(prof):
                raise ApiError("not posted: " + controller.generation_message(prof))
            if info.generation and info.generation != prof["generation"]:
                raise ApiError("plug-in post '{}' is written for {}, this station is set to {}: choose {} or switch "
                               "the generation (Session.set_generation)".format(
                                   dialect, info.generation, prof["generation"],
                                   ", ".join(posts_compat.for_generation(native, prof["generation"])) or "none"))
        if info.validation != "parsed" and not allow_generated_only:
            raise ApiError("plug-in post '{}' is generated only (no read-back parser): pass allow_generated_only=True "
                           "and check the program on the controller's simulator before use".format(dialect))
        ex = self._plan_to_post(program_name, result, collisions)
        self._leftover_gate(program_name, ex)
        try:
            recs = program.gate_records(self.station, ex, allow_unreachable, allow_no_collisions, self._tool_map())
        except program.PostRefused as e:
            raise ApiError(str(e)) from None
        res = posts_compat.post_program(recs, dialect, **dict(program.post_options(self.station.robot, native),
                                                              **dict(options or {})))
        if info.validation == "parsed" and res.readback != "PASS":
            raise ApiError("internal: the plug-in post's program does not read back equal to the plan: " +
                           res.readback)
        import types
        self.last_post = types.SimpleNamespace(
            text=res.text(), files=res.files, dialect=dialect, validation=info.validation,
            readback=["plug-in read-back ({}): {}".format(info.validation, res.readback)])
        if path:
            p = Path(path)
            p.write_bytes(res.files[res.main])
            for rel, data in res.files.items():
                if rel != res.main:
                    q = p.parent / rel
                    q.parent.mkdir(parents=True, exist_ok=True)
                    q.write_bytes(data)
        return res.text()

    def setup_sheet(self, program_name: str = "Main", stock: bool = False, path=None) -> str:
        """Markdown setup sheet of the program: per cutting step the tool, feed, spindle speed, path lengths,
        estimated time and, with stock=True, the removed volume (a stock simulation, which takes a while). Simulates
        first; a program with errors still gets a sheet, with the errors listed. See studio.sheet."""
        r = self.simulate(program_name)
        run = None
        if stock:
            from . import process
            run = process.simulate_stock(self.station, self.robot, r.expansion, self._tool_map())
        text = sheet.setup_sheet(self.station, r.expansion, self._prog(program_name), self._tool_map(), run)
        if path:
            Path(path).write_text(text, encoding="utf-8")
        return text

    # scan registration and comparison (lithocam.scanreg; docs/SCAN_COMPARE.md). Units mm, work frame.
    def load_scan(self, path) -> Dict[str, object]:
        """A scan: mesh (STL, OBJ, PLY, GLB) or point cloud (PLY without faces, XYZ, PTS, CSV, TXT), in mm."""
        from .. import scanreg
        try:
            self.scan = scanreg.load_surface(path)
        except (OSError, ValueError) as e:
            raise ApiError("scan {}: {}".format(path, e)) from None
        self.scan_T = np.eye(4)
        return self.scan.summary()

    def load_milled(self, path, step: int = -1) -> Dict[str, object]:
        """The milled result as simulated: a Z-map run (.npz, studio.process.zmap_stock), stock after `step`."""
        from .. import scanreg
        try:
            self.milled = scanreg.zmap_surface(path, step)
        except (OSError, ValueError, KeyError, IndexError) as e:
            raise ApiError("milled run {}: {}".format(path, e)) from None
        return self.milled.summary()

    def milled_from_stock(self, program_name: str = "Main", cell_mm: float = 2.0) -> Dict[str, object]:
        """The milled result from a voxel (SDF) stock simulation of the program (takes a while)."""
        from .. import scanreg
        from . import process
        run = process.simulate_stock(self.station, self.robot, self.simulate(program_name).expansion,
                                     self._tool_map(), cell_mm=cell_mm)
        _, V, F = run.frames[-1]
        self.milled = scanreg.mesh_surface(V=V, F=F, name="milled (voxel stock {:g} mm)".format(cell_mm))
        return self.milled.summary()

    def register_scan(self, method: str = "auto", pairs=None) -> Dict[str, object]:
        """Put the scan on the design: 'auto' (coarse PCA search + ICP), 'pairs' (3+ [(scan xyz, design xyz)] picked
        pairs, Kabsch + ICP) or 'icp'. Returns the 4x4 transform (scan -> work frame, mm) and the fit numbers."""
        from .. import scanreg
        if getattr(self, "scan", None) is None:
            raise ApiError("load a scan first (load_scan)")
        try:
            r = scanreg.register(self.scan, self._surface("design"), method, pairs)
        except ValueError as e:
            raise ApiError(str(e)) from None
        self.scan_T, self.registration = r.T, r
        return r.to_dict()

    def compare(self, a: str = "scan", b: str = "design", tolerance: float = 0.1, cover=None) -> Dict[str, object]:
        """Deviation of surface `a` from surface `b` (each design, milled or scan): both directions, Hausdorff,
        mean, RMS, p95, p99, max above and below (+ = a above b). The scan is used as registered."""
        from .. import scanreg
        return scanreg.public(self._compare(a, b, tolerance, cover))

    def _compare(self, a, b, tolerance=0.1, cover=None):
        from .. import scanreg
        if a == b:
            raise ApiError("compare two different surfaces (got '{}' twice)".format(a))
        return scanreg.compare(self._surface(a), self._surface(b), _num(tolerance, "tolerance"), cover)

    def _surface(self, which: str):
        from .. import scanreg
        if which == "design":
            if self.part is None:
                raise ApiError("no design: load_part first")
            if getattr(self, "_design", (None, None))[0] is not self.part[0]:
                self._design = (self.part[0], scanreg.mesh_surface(self.part[0], name="design"))
            return self._design[1]
        if which == "milled":
            if getattr(self, "milled", None) is None:
                raise ApiError("no milled result: load_milled(RUN.npz) or milled_from_stock(PROGRAM)")
            return self.milled
        if which == "scan":
            if getattr(self, "scan", None) is None:
                raise ApiError("no scan: load_scan(PATH)")
            return self.scan.transformed(self.scan_T)
        raise ApiError("surfaces are design, milled and scan (got '{}')".format(which))


# scanned blank (load_blank, fit_blank, use_blank) and estimate / compare_routes: studio/stone_api.py
from . import stone_api as _stone_api  # noqa: E402
_stone_api.register(Session, __import__(__name__, fromlist=["_"]))
# stone planning (plan, joint_sets, kinematic_screen, piece_equilibrium): studio/stoneplan_api.py
from . import stoneplan_api as _stoneplan_api  # noqa: E402
_stoneplan_api.register(Session, __import__(__name__, fromlist=["_"]))
# model stack and named selections (model, detect, select, apply_selections): studio/model_api.py
from . import model_api as _model_api  # noqa: E402
_model_api.register(Session, __import__(__name__, fromlist=["_"]))

WIRE_FRAMES =[("z", "y", "-x"), ("z", "x", "y"), ("z", "-y", "x"), ("z", "-x", "-y")]


def export_wire_cnc(session: "Session", machine_path, out_dir, feed: float, faces: str = "all",
                    frame: Optional[Sequence[str]] = None, offset: Sequence[float] = (200.0, 0.0, 1000.0),
                    dxf: bool = True) -> Dict[str, object]:
    """CNC diamond wire saw export (lithocam.wiresaw_cnc) of the station's ruled faces labelled 'wire': one job per
    face group, ISO G-code files (+ DXF of the wire-centre path). The machine definition JSON names the layout
    (xy, xyc, xyuv), axis letters, kerf mode (CAM offset or G41/G42) and M-codes. Every file is read back and
    checked (wire start before the first cut, wire stop at the end, positive feeds)."""
    from .. import wiresaw_cnc as wc
    from ..wirepath import load_ruled_json
    if not session.station.ruled_path:
        raise ApiError("the station has no ruled-face JSON (Station.ruled_path)")
    try:
        mc = wc.MachineDef.load(machine_path)
    except (OSError, ValueError) as e:
        raise ApiError("machine definition {}: {}".format(machine_path, e)) from None
    rep = load_ruled_json(session.station.ruled_path)
    fs = [f for f in rep.faces if f.label == "wire" and len(f.rulings) >= 2
          and (getattr(f, "coverage", None) is None or f.coverage >= 1.0)]   # partly ruled faces are refused
    if faces != "all":
        keep = {int(s) for s in str(faces).replace(";", ",").split(",") if s.strip()}
        fs = [f for f in fs if f.index in keep]
    if not fs:
        raise ApiError("no wire faces selected")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written, summaries, refused = [], [], []
    for f in fs:
        plan, why = None, []
        # frame: which part axes become (trolley, depth, height); without one, the clamping orientations that make
        # the rulings advance along the trolley are tried in turn (the part is re-clamped between faces)
        for fr in ([tuple(frame)] if frame else WIRE_FRAMES):
            try:
                setup = wc.ruled_face_setup(f, mc, frame=fr, offset=tuple(offset), feed=float(feed),
                                            name="face{}".format(f.index))
                plan = wc.plan_job(wc.WireJob(name="face{}".format(f.index), setups=[setup], feed=float(feed)), mc)
                summaries.append(dict(plan.summary(), face=f.index, clamped=",".join(fr)))
                break
            except wc.WireSawError as e:
                why.append("{}: {}".format(",".join(fr), e))
        if plan is None:
            refused.append("face {}: {}".format(f.index, " | ".join(why)))
            continue
        try:
            for k, text in enumerate(wc.gcode_files(plan)):
                wc.check_program(text, mc, "face {}".format(f.index))
                fn = out / "{}_face{}{}.nc".format(mc.name, f.index, "" if k == 0 else "_{}".format(k + 1))
                fn.write_text(text, encoding="utf-8")
                written.append(str(fn))
            if dxf:
                fn = out / "{}_face{}.dxf".format(mc.name, f.index)
                fn.write_text(wc.write_dxf(plan), encoding="utf-8")
                written.append(str(fn))
        except wc.WireSawError as e:
            refused.append("face {}: {}".format(f.index, e))
    return {"files": written, "summary": summaries, "refused": refused}


def _write_files(path, files: Sequence[str], dialect: str) -> List[str]:
    """Write a posted program: the main file to `path`, the other files of a split program beside it, each named
    after the module or routine it holds (KRL and RAPID need the file name to match). Returns the paths."""
    p = Path(path)
    p.write_text(files[0], encoding="utf-8")
    out = [str(p)]
    for k, text in enumerate(files[1:], start=1):
        name = post.program_name(text, dialect) or "{}_p{}".format(p.stem, k)
        q = p.with_name(name + p.suffix)
        q.write_text(text, encoding="utf-8")
        out.append(str(q))
    return out


def _result(ex) -> Result:
    q = ex.joints()
    step = float(np.degrees(np.max(np.abs(np.diff(q, axis=0))))) if len(q) > 1 else 0.0
    return Result(not ex.errors and ex.unreachable == 0, list(ex.errors), list(ex.messages), ex.unreachable,
                  len(q), step, ex, list(getattr(ex, "issues", [])), str(getattr(ex, "collision", "") or ""))


def _generators():
    from . import cam
    return set(cam.GENERATORS) | {"wire_ruled", "polish"}


def _num(v, name) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)):
        raise ApiError("{} must be a number (got {!r})".format(name, v))
    if not math.isfinite(float(v)):
        raise ApiError("{} must be finite".format(name))
    return float(v)


def _vec(v, n, name) -> List[float]:
    try:
        out = [float(x) for x in v]
    except (TypeError, ValueError):
        raise ApiError("{} must be a list of {} numbers (got {!r})".format(name, n, v)) from None
    if len(out) != n:
        raise ApiError("{} needs {} values (got {})".format(name, n, len(out)))
    return out


def station_schema() -> Dict[str, object]:
    """JSON Schema of the station file (the program format the studio and this API share)."""
    step_ids = list(catalog.BY_ID)
    mat4 = {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
            "minItems": 4, "maxItems": 4}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "lithocam station",
        "type": "object",
        "required": ["robot", "programs"],
        "properties": {
            "robot": {"enum": list(program.ROBOTS)},
            "work_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
                         "description": "work frame origin, m, robot base"},
            "work_rpy": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
                         "description": "deg"},
            "part_path": {"type": "string"}, "ruled_path": {"type": "string"}, "tool_library": {"type": "string"},
            "stock": {"type": ["object", "null"], "properties": {k: {"type": "number"} for k in
                                                                 ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")}},
            "tool_length": {"type": "number"}, "spindle": {"type": ["object", "string", "null"]},
            "material": {"type": "string"}, "robot_factor": {"type": "number"},
            "turntable": {"type": ["object", "null"]},
            "link_planning": {"type": ["object", "null"], "description": "links between cuts (lithocam.linkplan); "
                              "keys and defaults: program.LINK_PLANNING_DEFAULTS",
                              "properties": {"enabled": {"type": "boolean"}, "replan": {"enum": ["failing", "all"]},
                                             "tiers": {"type": "array", "items": {"enum": [1, 2, 3]}},
                                             "engine": {"enum": ["rrtc", "ompl", "auto"]},
                                             "budget_s": {"type": "number"}, "seed": {"type": "integer"},
                                             "clearance_mm": {"type": "number"}, "retract_mm": {"type": "number"},
                                             "law": {"enum": ["trapezoid", "quintic"]}}},
            "collision_part": {"type": ["object", "null"], "description": "collision geometry of the part and its "
                               "check (planner.make_backend): mode mesh (default) or pieces (convex voxel-cell hulls) "
                               "for an STL part; prefilter (default true): the distance-field prefilter of a part "
                               "made of convex pieces (docs/COLLISION.md)",
                               "properties": {"mode": {"enum": ["mesh", "pieces"]}, "cell_mm": {"type": "number"},
                                              "max_pieces": {"type": "integer"}, "max_points": {"type": "integer"},
                                              "prefilter": {"type": "boolean"}}},
            "tool_extensions": {"type": ["object", "null"], "additionalProperties": {"type": "number"},
                                "description": "tool id -> extension holder projection, mm (added to its TCP)"},
            "path_tolerance_mm": {"type": "number", "minimum": 0,
                                  "description": "approximate positioning: C_DIS / zone / blend radius, mm"},
            "joint_accel": {"type": ["number", "array", "null"], "description": "rad/s2 for the rate check"},
            "controller": {"type": ["object", "null"], "description": "controller profile (lithocam.controller): program "
                           "size limits, state suggested | edited | dry-run passed, history, dry run record; null = "
                           "the suggested default of the robot"},
            "part_model": {"type": ["object", "null"], "description": "the part as a model stack "
                           "(lithocam.modelstack): units mm, a source and ordered modifiers; null = the file part_path",
                           "properties": {"version": {"const": 1}, "units": {"const": "mm"},
                                          "source": {"type": "object", "required": ["kind"]},
                                          "modifiers": {"type": "array", "items": {
                                              "type": "object", "required": ["kind"],
                                              "properties": {"kind": {"type": "string"}, "params": {"type": "object"},
                                                             "enabled": {"type": "boolean"},
                                                             "label": {"type": "string"}}}}}},
            "selections": {"type": ["object", "null"], "description": "named selections of edges and face groups "
                           "(lithocam.edgeselect.Selection records); a step names one in its parameter `selection`",
                           "additionalProperties": {"type": "object", "required": ["kind", "ids", "params", "part"]}},
            "ruled_for": {"type": ["string", "null"], "description": "geometry hash of the part the ruled-face JSON "
                          "was made for (Session.set_ruled_path); null: the model stack's source, or no stack"},
            "ruled_cleared": {"type": ["object", "null"], "description": "set when a model stack changed the part "
                              "and ruled_path was cleared: path, ruled_for, part_hash, reference_hash, basis, reason. "
                              "The wire and disc ruled steps are errors until the faces are made again "
                              "(Session.restore_ruled_path, Session.set_ruled_path)"},
            "targets":{"type": "array", "items": {"type": "object", "required": ["name", "joints", "pose"],
                                                   "properties": {"name": {"type": "string"},
                                                                  "joints": {"type": "array", "items": {"type": "number"}},
                                                                  "pose": mat4, "tool": {"type": "string"}}}},
            "programs": {"type": "array", "items": {
                "type": "object", "required": ["name", "steps"],
                "properties": {"name": {"type": "string"}, "steps": {"type": "array", "items": {
                    "type": "object", "required": ["kind"],
                    "properties": {"kind": {"enum": step_ids}, "params": {"type": "object"},
                                   "label": {"type": "string"}}}}}}},
        },
    }


def compare_cli(args: Sequence[str]) -> Dict[str, object]:
    """compare STATION SCAN [--milled RUN.npz] [--step K] [--tol MM] [--method auto|icp] [--report OUT.md]:
    register the scan on the station's part, then compare scan vs design and, with a milled run, milled vs design
    and scan vs milled."""
    a = list(args)
    if len(a) < 2:
        raise ApiError("compare needs STATION SCAN")

    def opt(name, default):
        if name in a:
            i = a.index(name)
            if i + 1 >= len(a):
                raise ApiError("{} needs a value".format(name))
            return a[i + 1]
        return default
    from .. import scanreg
    s = Session.open(a[0])
    tol = float(opt("--tol", 0.1))
    s.load_scan(a[1])
    out = {"engine": scanreg.engine(), "scan": s.scan.summary()}
    out["registration"] = s.register_scan(opt("--method", "auto"))
    res = {"scan vs design": s._compare("scan", "design", tol)}
    if opt("--milled", None):
        out["milled"] = s.load_milled(opt("--milled", None), int(opt("--step", -1)))
        res["milled vs design"] = s._compare("milled", "design", tol)
        res["scan vs milled"] = s._compare("scan", "milled", tol)
    out["comparisons"] = {k: scanreg.public(v) for k, v in res.items()}
    if opt("--report", None):
        out["report"] = scanreg.write_report(opt("--report", None), "Scan comparison: " + Path(a[0]).name, res,
                                             s.registration)
    return out


def main(argv=None) -> int:
    """python -m lithocam.studio.api steps|schema|check STATION [PROGRAM]|post STATION PROGRAM DIALECT OUT
    --collisions|--no-collisions [--allow-unknown-payload]|
    sheet STATION PROGRAM OUT.md|compare STATION SCAN [--milled RUN.npz] [--step K] [--tol MM] [--method M]
    [--report OUT.md]"""
    import sys
    a = list(sys.argv[1:] if argv is None else argv)
    try:
        if not a or a[0] == "steps":
            print(json.dumps(steps(), indent=1, default=str))
        elif a[0] == "schema":
            print(json.dumps(station_schema(), indent=1))
        elif a[0] == "check":
            coll = "--collisions" in a
            a = [x for x in a if x != "--collisions"]
            s = Session.open(a[1])
            names = a[2:] or s.programs()
            import time
            out = {}
            for n in names:
                t0 = time.perf_counter()
                out[n] = s.simulate(n, collisions=coll).summary() + ", {:.1f} s{}".format(
                    time.perf_counter() - t0, "" if coll else " (no collision checks)")
            print(json.dumps(out, indent=1))
        elif a[0] == "post":
            flags = [x for x in a[5:]]
            if ("--collisions" in flags) == ("--no-collisions" in flags):
                raise ApiError("post needs --collisions (plan with Tesseract) or --no-collisions (plan without; "
                               "recorded in the program header)")
            s = Session.open(a[1])
            opts = {"allow_unknown_payload": True} if "--allow-unknown-payload" in flags else {}
            ml = None
            for f in flags:
                if f.startswith("--max-lines="):
                    ml = int(f.split("=", 1)[1])
            for f in flags:                # the KUKA controller generation: the explicit choice (KR C2 or KR C4)
                if f.startswith("--generation="):
                    s.set_generation(f.split("=", 1)[1], note="--generation on the command line")
            prof = [f.split("=", 1)[1] for f in flags if f.startswith("--controller-profile=")]
            if prof:                       # the flag is the explicit act of loading limits (allow_change_limits)
                s.import_controller(prof[0], allow_change_limits=True, max_lines=ml)
            elif ml is not None:
                s.set_controller(max_lines=ml, allow_change_limits=True, change_note="--max-lines on the command line")
            s.post(a[2], a[3], path=a[4], collisions="--collisions" in flags,
                   allow_no_collisions="--no-collisions" in flags, allow_placeholder_cog=
                   "--allow-placeholder-cog" in flags, allow_unverified_controller=
                   "--allow-unverified-controller" in flags, allow_unsplit="--allow-unsplit" in flags, options=opts)
            print(json.dumps({"written": a[4]}))
        elif a[0] == "sheet":
            if len(a) != 4:
                raise ApiError("sheet needs STATION PROGRAM OUT.md")
            Session.open(a[1]).setup_sheet(a[2], path=a[3])
            print(json.dumps({"written": a[3]}))
        elif a[0] == "compare":
            print(json.dumps(compare_cli(a[1:]), indent=1, default=float))
        elif a[0] in ("gcode", "print"):            # robot printing (studio/print_ops.py, docs/PRINTING.md)
            from . import print_ops
            print(json.dumps(print_ops.cli(a), indent=1, default=str))
        else:
            raise ApiError("commands: steps, schema, check STATION [PROGRAM], post STATION PROGRAM DIALECT OUT "
                           "--collisions|--no-collisions [--allow-unknown-payload] [--allow-placeholder-cog] "
                           "[--generation=KR_C2|KR_C4] [--controller-profile=FILE] [--max-lines=N] [--allow-unverified-controller] "
                           "[--allow-unsplit], "
                           "sheet STATION PROGRAM OUT.md, compare STATION SCAN [--milled RUN.npz] [--step K] "
                           "[--tol MM] [--method auto|icp] [--report OUT.md], gcode FILE [FEATURE], "
                           "print STATION PROGRAM")
    except ApiError as e:
        print(json.dumps({"error": str(e)}))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
