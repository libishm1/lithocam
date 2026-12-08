# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""User-defined end effectors: one shareable JSON file per tool on the flange (schema "lithocam.end_effector/1").

A file holds collision bodies (boxes, cylinders, spheres, closed meshes), optional display meshes, named TCP frames,
the wire of a wire saw (guide points, travel direction, wire diameter, span) or the collet of a spindle, the mass
data, and the cell I/O sections the tool needs. Units are fixed by the schema version: mm, degrees, kg. Frames are xyz
then rpy (roll x, pitch y, yaw z about fixed axes, the URDF origin convention). All frames are in the flange frame
(tool0) unless `mount.origin` moves the whole tool.

Design and reasons: outputs/2026-11-17/end_effector/DESIGN.md in the author's workspace. Collision rules:

  rigid bodies    checked against everything (part, table, turntable, fixtures, the robot), the tool's own bodies,
                  tool0, the flange and the link the flange is on excepted (the tool is bolted to them).
  cutting bodies  checked against everything except the part (the cut; the CAM kernel and the stock simulation own
                  that contact).
  the wire        of a wire saw: a cylinder between the two guides, a cutting body. Its diameter is the wire tool's,
                  else the file's; without either it is checked as its centre line (a 0.1 mm cylinder) and the
                  validator warns. It is never left out.

Nothing physical is invented: a missing mass stays missing (the post then asks, as for every tool, ruling D10), a
missing diameter is reported.

  load(path) -> EndEffector          read and check the schema (EndEffectorError lists every problem)
  validate(ee, robot=None) -> Report schema plus geometry rules (closed meshes, TCP within reach, mass, wire)
  EndEffector.attach(cell)           the bodies into a Tesseract cell (lithocam.robot.Cell)
  apply_to_backend(backend, ee)      the same for a studio CellBackend (and the spindle model for the cutter)
  self_test(ee, robot)               the tool against the robot over sampled wrist poses (the editor's button)
  from_spindle(spindle), from_bow(robot)   the shipped spindle presets and bow saws as files
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..load_diagram import _bad_inertia
from ..realnum import real_array, real_scalar

HERE = Path(__file__).resolve().parent
SCHEMA_PATH = HERE / "schema.json"
LIBRARY = HERE / "library"
SCHEMA_ID = "lithocam.end_effector/1"
WIRE_LINE_MM = 0.1        # the wire's centre line when no diameter is stated (a line, not a wire size)
MOUNT_LINKS = ("tool0", "flange", "wrist_3_link", "link_6")   # the tool is bolted to these (as Cell.attach_tool)
TOL_MM = 0.5


def _filled(v) -> bool:
    """A stated mass or density that counts: a finite real number above 0 (realnum.real_scalar: not a bool, a text,
    bytes, a bytearray or a 0-d array, as load_diagram and post: wiresaw fixes 7, finding 2; not 10**400)."""
    f, _ = real_scalar(v)
    return f is not None and f > 0.0


def _cog3(v) -> Optional[List[float]]:
    """A stated centre of gravity that counts: exactly three finite real numbers (realnum.real_array: int, float or a
    numpy real scalar; not a bool, a text or a nested list; not 10**400) as a list, a tuple or a 1-d real array; else
    None."""
    a, _ = real_array(v, (3,))
    return None if a is None else [float(x) for x in a]


def _inertia3x3(v) -> Tuple[Optional[List[List[float]]], str]:
    """(3x3 list, "") of a stated inertia tensor that counts (load_diagram._bad_inertia: 3 rows of 3 finite real
    numbers, no negative diagonal moment, symmetric, positive semi-definite), else (None, reason) (wiresaw fixes 7,
    finding 1: diag(-500), a bool row and NaN passed as stated, a flat 9 or a text raised raw errors)."""
    bad = _bad_inertia("mass.inertia_kgm2", v)
    if bad:
        return None, bad[0]
    a, _ = real_array(v, (3, 3))
    return a.tolist(), ""


def _not_entered(v) -> bool:
    """None or a real 0: a mass datum not filled in (ruling D10), never a bad value."""
    f, _ = real_scalar(v)
    return v is None or (f is not None and f == 0.0)


def _stated_mass_problems(bodies, m) -> List[str]:
    """[reason] for every stated mass datum that is present but not a value: a body's mass_kg or density_kg_m3,
    mass.total_kg or mass.density_kg_m3 that is not a finite real number above 0, a mass.cog_mm that is not three
    finite real numbers, a mass.inertia_kgm2 that is not an inertia tensor (load_diagram._bad_inertia). None and 0
    are not entered and are no problem (wiresaw fixes 8, finding 1)."""
    out: List[str] = []
    for k, b in enumerate(bodies):
        for key in ("mass_kg", "density_kg_m3"):
            v = b.get(key)
            if not _not_entered(v) and not _filled(v):
                out.append("body {} {} is not a finite number above 0 ({})".format(
                    b.get("name", k), key, _show(v)))
    # per-body data are all or none: a body that states its mass while another does not dropped the stated mass and
    # fell back to the volume case (wiresaw fixes 9, finding 3); the same for a body density with no density for the
    # others (neither their own nor mass.density_kg_m3)
    names = [str(b.get("name", k)) for k, b in enumerate(bodies)]
    for key, cover in (("mass_kg", False), ("density_kg_m3", _filled(m.get("density_kg_m3")))):
        has = [n for n, b in zip(names, bodies) if _filled(b.get(key))]
        lack = [n for n, b in zip(names, bodies) if _not_entered(b.get(key))]
        if has and lack and not cover:
            out.append("body {} states {} but body {} does not: per-body {} are all or none".format(
                ", ".join(has[:3]) + (" ..." if len(has) > 3 else ""), key,
                ", ".join(lack[:3]) + (" ..." if len(lack) > 3 else ""), key))
    for key in ("total_kg", "density_kg_m3"):
        v = m.get(key)
        if not _not_entered(v) and not _filled(v):
            out.append("mass.{} is not a finite number above 0 ({})".format(key, _show(v)))
    if m.get("cog_mm") is not None and _cog3(m.get("cog_mm")) is None:
        out.append("mass.cog_mm is not three finite numbers ({})".format(_show(m.get("cog_mm"))))
    if m.get("inertia_kgm2") is not None:
        _, why = _inertia3x3(m.get("inertia_kgm2"))
        if why:
            out.append(why)
    return out


def _show(v, n: int = 60) -> str:
    r = repr(v)
    return r if len(r) <= n else r[:n] + "..."


class EndEffectorError(ValueError):
    pass


class EndEffectorMeshMissing(FileNotFoundError):
    """A mesh body's file of the end effector is missing or holds no mesh: Tesseract would attach an empty body and every
    check would pass through it, so the body is refused. code END_EFFECTOR_MESH_MISSING; place = the station's
    end-effector file field (the body named)."""
    code = "END_EFFECTOR_MESH_MISSING"

    def __init__(self, path, body: str, why: str = "is missing"):
        super().__init__("end-effector body {}: the mesh file {} {}: it cannot be collision geometry".format(body, path, why))
        self.path, self.body = str(path), str(body)
        self.place = ("station", {"name": "end_effector", "body": str(body)})
SIZE_FIELDS = {"box": ("size",), "cylinder": ("diameter", "length"), "sphere": ("diameter",), "mesh": ("scale",)}

# The bound of every length in an end-effector file (sizes, origins, scaled mesh vertices; mm) and of a mesh scale:
# 1e6 mm (1 km), far beyond any tool a robot flange carries. It is a validity bound on the numbers, not a physical
# value: nothing is filled with it. Within it every volume (<= 1e18 mm3) and every inertia the sizes give is finite
# whatever the order of the sizes (wiresaw fixes 11: [1e-100, 1e155, 1e155] passed, [1e155, 1e155, 1e-100] did not).
MAX_LENGTH_MM = 1e6


def origin_problems(o, what: str) -> List[str]:
    """[reason] unless `o` is an origin {"xyz": 3 finite real numbers within MAX_LENGTH_MM mm, "rpy": 3 finite real
    numbers in degrees}, either key optional (10**400 raised a raw OverflowError: wiresaw fixes 11)."""
    if o is None:
        return []
    if not isinstance(o, dict):
        return ["{} origin is not an object {{xyz, rpy}} ({})".format(what, _show(o))]
    out: List[str] = []
    for key, bound in (("xyz", MAX_LENGTH_MM), ("rpy", None)):
        if key not in o:
            continue
        a, _ = real_array(o[key], (3,))
        if a is None or (bound is not None and not bool(np.all(np.abs(a) <= bound))):
            out.append("{} origin {} is not three finite numbers{} ({})".format(
                what, key, "" if bound is None else " within {:g} mm".format(bound), _show(o[key])))
    return out


def body_size_problems(b) -> List[str]:
    """[reason] for each size of a body that is not a finite real number above 0 and at most MAX_LENGTH_MM (realnum:
    no NaN, inf, bool, text or 10**400; a box size is three of them; a mesh scale only when stated, at most
    MAX_LENGTH_MM), and for a body origin that is not one (origin_problems). A 1e200 mm diameter raised a raw
    OverflowError in body_volume (wiresaw fixes 10, coordinator); a finite 1e155 mm box passed (wiresaw fixes 11)."""
    nm, s = b.get("name", "?"), b.get("shape")
    out: List[str] = []
    for key in SIZE_FIELDS.get(s, ()):
        v = b.get(key)
        if key == "scale" and "scale" not in b:       # a stated scale of None is no scale (a raw TypeError: fixes 12)
            continue
        if key == "size":
            a, _ = real_array(v, (3,))
            if a is None or not bool(np.all(a > 0.0)) or not bool(np.all(a <= MAX_LENGTH_MM)):
                out.append("body {} size is not three finite sizes above 0 mm and at most {:g} mm ({})".format(
                    nm, MAX_LENGTH_MM, _show(v)))
            continue
        f, _ = real_scalar(v)
        if f is None or not 0.0 < f <= MAX_LENGTH_MM:
            out.append("body {} {} is not a finite {} above 0 and at most {:g}{} ({})".format(
                nm, key, "factor" if key == "scale" else "size", MAX_LENGTH_MM, "" if key == "scale" else " mm",
                _show(v)))
    return out + origin_problems(b.get("origin"), "body {}".format(nm))


def _checked_mesh(path, scale: float, what: str) -> Tuple[np.ndarray, np.ndarray]:
    """read_mesh, then every scaled vertex finite and within MAX_LENGTH_MM mm, else EndEffectorError naming the body
    (a 1e308 scale gave non-finite guard points: wiresaw fixes 11)."""
    with np.errstate(over="ignore", invalid="ignore"):
        V, F = read_mesh(path, scale)
    if not (bool(np.all(np.isfinite(V))) and float(np.max(np.abs(V), initial=0.0)) <= MAX_LENGTH_MM):
        raise EndEffectorError("{}: the scaled mesh vertices are not finite numbers within {:g} mm".format(
            what, MAX_LENGTH_MM))
    return V, F


def _sizes(b) -> List[float]:
    """The checked sizes of a body (SIZE_FIELDS, floats), else EndEffectorError naming the body and the field."""
    bad = body_size_problems(b)
    if bad:
        raise EndEffectorError("; ".join(bad))
    s = b["shape"]
    if s == "box":
        return [float(x) for x in b["size"]]
    if s == "mesh":
        return [float(b.get("scale", 1.0))]
    return [float(b[k]) for k in SIZE_FIELDS[s]]


@dataclass
class Report:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


# ----------------------------------------------------------------------------- frames
def rpy_matrix(rpy_deg) -> np.ndarray:
    r, p, y = np.radians(np.asarray(rpy_deg, float))
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def frame(o) -> np.ndarray:
    """4x4 (mm) of {"xyz": mm, "rpy": deg}; EndEffectorError for an origin that is not one (origin_problems)."""
    bad = origin_problems(o, "an")
    if bad:
        raise EndEffectorError("; ".join(bad))
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(o.get("rpy", (0, 0, 0)))
    T[:3, 3] = np.asarray(o.get("xyz", (0, 0, 0)), float)
    return T


def to_origin(T) -> Dict[str, List[float]]:
    """{"xyz", "rpy"} of a 4x4 (mm); rpy in degrees, rounded to 1e-9."""
    T = np.asarray(T, float)
    R = T[:3, :3]
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(pitch)) > 1e-9:
        roll, yaw = math.atan2(R[2, 1], R[2, 2]), math.atan2(R[1, 0], R[0, 0])
    else:                                            # gimbal lock: yaw carries the rotation
        roll, yaw = 0.0, math.atan2(-R[0, 1], R[1, 1])
    clean = lambda v: [0.0 if abs(x) < 1e-12 else round(float(x), 9) for x in v]   # noqa: E731
    return {"xyz": clean(T[:3, 3]), "rpy": clean(np.degrees([roll, pitch, yaw]))}


# ----------------------------------------------------------------------------- meshes
def read_mesh(path: Path, scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """(V mm, F) of an STL or OBJ file, welded."""
    from lithocam import statue
    path = Path(path)
    if path.suffix.lower() == ".obj":
        V, F = [], []
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.split()
            if s and s[0] == "v":
                V.append([float(x) for x in s[1:4]])
            elif s and s[0] == "f":
                idx = [int(t.split("/")[0]) for t in s[1:]]
                F += [[idx[0] - 1, idx[k] - 1, idx[k + 1] - 1] for k in range(1, len(idx) - 1)]
        tris = np.asarray(V, float)[np.asarray(F, int)]
    else:
        from lithocam.studio import cam
        tris = cam.load_stl(str(path))
    return statue.weld(np.asarray(tris, float) * float(scale))


def mesh_closed(F: np.ndarray) -> Tuple[bool, str]:
    """Every edge in exactly two faces, once in each direction (closed and consistently oriented)."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    und = np.sort(E, axis=1)
    _, cnt = np.unique(und, axis=0, return_counts=True)
    if np.any(cnt != 2):
        return False, "{} edges are not shared by exactly two faces (open or non-manifold)".format(int(np.sum(cnt != 2)))
    _, dcnt = np.unique(E, axis=0, return_counts=True)
    if np.any(dcnt != 1):
        return False, "faces are not consistently oriented"
    return True, ""


def mesh_volume(V, F) -> Tuple[float, np.ndarray]:
    """Volume (mm3) and centroid (mm) of a closed mesh (divergence theorem)."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    v = np.einsum("ij,ij->i", A, np.cross(B, C)) / 6.0
    vol = float(v.sum())
    if abs(vol) < 1e-12:
        return 0.0, V.mean(axis=0)
    return abs(vol), ((A + B + C) / 4.0 * v[:, None]).sum(axis=0) / vol


# ----------------------------------------------------------------------------- schema
def schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def schema_errors(d: dict) -> List[str]:
    from lithocam.robotlib import _check
    errs: List[str] = []
    _check(d, schema(), "", errs)
    return errs


# ----------------------------------------------------------------------------- the end effector
@dataclass
class EndEffector:
    data: dict
    base_dir: Optional[Path] = None

    @property
    def id(self) -> str:
        return str(self.data["id"])

    @property
    def kind(self) -> str:
        return str(self.data["kind"])

    def mount(self) -> np.ndarray:
        return frame((self.data.get("mount") or {}).get("origin") or {"xyz": [0, 0, 0], "rpy": [0, 0, 0]})

    def tcp(self, name: Optional[str] = None) -> np.ndarray:
        """A TCP frame in the flange frame (mm); the first one when name is None."""
        rows = self.data["tcp"]
        row = rows[0] if name is None else next((t for t in rows if t["name"] == name), None)
        if row is None:
            raise KeyError("no TCP '{}' in {}".format(name, self.id))
        return self.mount() @ frame(row["origin"])

    def wire_line(self) -> Tuple[np.ndarray, np.ndarray]:
        """The wire's two guide points in the flange frame (mm)."""
        w = self.data["wire"]
        M = self.mount()
        return tuple((M @ np.r_[np.asarray(w[k], float), 1.0])[:3] for k in ("guide_a", "guide_b"))

    def wire_frame_m(self) -> np.ndarray:
        """4x4 wire TCP frame in the flange frame (metres): x along guide_a -> guide_b, z along the wire travel
        component perpendicular to x, origin at the wire TCP (default the first TCP)."""
        if self.kind != "wire_saw":
            raise EndEffectorError("{} is a {}, not a wire_saw".format(self.id, self.kind))
        w = self.data["wire"]
        a, b = self.wire_line()
        x = (b - a) / np.linalg.norm(b - a)
        tr = self.mount()[:3, :3] @ np.asarray(w["travel"], dtype=float)
        z = tr - float(np.dot(tr, x)) * x
        z /= np.linalg.norm(z)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
        T[:3, 3] = self.tcp(w.get("tcp"))[:3, 3] * 1e-3
        return T

    def guard_points_m(self) -> np.ndarray:
        """Points (m, tool0 frame) for the below-stock guard on a wire_saw: flange origin [0], the wire's two guide
        points [1:3] (matching studio.program.WIRE_GUARD_WIRE = 3), then every rigid body's corners or rim samples."""
        if self.kind != "wire_saw":
            raise EndEffectorError("{} is a {}, not a wire_saw".format(self.id, self.kind))
        a, b = self.wire_line()
        pts: List[List[float]] = [[0.0, 0.0, 0.0], (a * 1e-3).tolist(), (b * 1e-3).tolist()]
        angles = np.radians(np.arange(0.0, 360.0, 15.0))
        ca, sa = np.cos(angles), np.sin(angles)
        for bd in self.data["bodies"]:
            if bd.get("role") == "cutting":
                continue
            z = _sizes(bd)                        # EndEffectorError naming the body, never a raw OverflowError
            T = self.body_frame(bd).copy()
            T[:3, 3] *= 1e-3
            s = bd["shape"]
            if s == "box":
                hx, hy, hz = (v * 0.5e-3 for v in z)
                loc = np.array([[sx * hx, sy * hy, sz * hz]
                                for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)])
            elif s == "cylinder":
                r, hl = z[0] * 0.5e-3, z[1] * 0.5e-3
                ring = np.c_[r * ca, r * sa]
                loc = np.vstack([np.c_[ring, np.full(len(angles), z0)] for z0 in (-hl, hl)])
            elif s == "sphere":
                r = z[0] * 0.5e-3
                loc = np.array([[r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0], [0, 0, r], [0, 0, -r]], float)
            else:
                V, _ = _checked_mesh(self.mesh_path(bd["file"]), z[0], "body {}".format(bd.get("name", "?")))
                lo, hi = V.min(0) * 1e-3, V.max(0) * 1e-3
                loc = np.array([[x0, y0, z0] for x0 in (lo[0], hi[0]) for y0 in (lo[1], hi[1]) for z0 in (lo[2], hi[2])])
            pts.extend((loc @ T[:3, :3].T + T[:3, 3]).tolist())
        return np.asarray(pts, dtype=float)

    def wire_diameter(self, tool_diameter_mm: float = 0.0) -> Tuple[float, str]:
        """(diameter used for the wire body, why): the mounted wire tool's, else the file's, else the centre line."""
        if tool_diameter_mm and tool_diameter_mm > 0:
            return float(tool_diameter_mm), "the wire tool's diameter"
        d = (self.data.get("wire") or {}).get("diameter_mm")
        if d:
            return float(d), "the end-effector file's wire diameter"
        return WIRE_LINE_MM, "no wire diameter stated: the wire is checked as its centre line"

    def mesh_path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() or self.base_dir is None else self.base_dir / p

    # ------------------------------------------------------------------ geometry and mass
    def body_frame(self, b) -> np.ndarray:
        return self.mount() @ frame(b["origin"])

    def body_volume(self, b) -> Tuple[float, np.ndarray]:
        """(volume mm3, centroid in the flange frame mm). Sizes that are not finite sizes above 0, or a volume or
        centroid that overflows a float, or a mesh whose volume is not finite and above 0: EndEffectorError naming the
        body (never a raw OverflowError)."""
        z = _sizes(b)
        T = self.body_frame(b)
        s = b["shape"]
        nm = b.get("name", "?")
        with np.errstate(over="ignore", invalid="ignore"):
            if s == "box":
                v = z[0] * z[1] * z[2]
                c = np.zeros(3)
            elif s == "cylinder":
                v = math.pi / 4 * z[0] * z[0] * z[1]
                c = np.zeros(3)
            elif s == "sphere":
                v = math.pi / 6 * z[0] * z[0] * z[0]
                c = np.zeros(3)
            else:
                V, F = _checked_mesh(self.mesh_path(b["file"]), z[0], "body {}".format(nm))
                v, c = mesh_volume(V, F)
                if not (math.isfinite(v) and v > 0.0):
                    raise EndEffectorError("body {}: the mesh volume {!r} mm3 is not a finite volume above 0".format(
                        nm, v))
            c = (T @ np.r_[c, 1.0])[:3]
        if not (math.isfinite(v) and bool(np.all(np.isfinite(c)))):
            raise EndEffectorError("body {}: its volume or centroid overflows a float".format(nm))
        return v, c

    def mass_properties(self) -> Dict[str, object]:
        """{"mass": kg or None, "cog": mm (flange frame) or None, "case", "text"}. Never invented:

        per-body   every body states mass_kg
        density    every body has a density (its own or mass.density_kg_m3): mass = volume x density
        stated     mass.total_kg and mass.cog_mm
        volume     mass.total_kg only: spread over the bodies by volume (uniform density, said so in the text)
        unknown    none of these: mass None (the post asks, ruling D10)
        A mass or density counts only as a finite number above 0. A stated mass datum that is present but not a value
        (a negative, NaN, inf, a bool, a text, 10**400; a cog_mm that is not three finite numbers; an inertia that is
        not an inertia tensor) makes ALL the stated mass data not filled: the case is "unknown", the text says why, and
        no other case is used in its place (wiresaw fixes 8, finding 1: a bad inertia fell back to the volume case and
        passed an overloaded bow). None and 0 are "not entered" (ruling D10) and only those let the next case run."""
        bodies = self.data["bodies"]
        m = self.data.get("mass")
        if m is not None and not isinstance(m, dict):
            # a "mass" that is no object raised a raw AttributeError (wiresaw fixes 9, finding 4)
            bad = ["mass is not an object {{total_kg, cog_mm, density_kg_m3, inertia_kgm2, source}} ({})".format(
                _show(m))]
            m = {}
        else:
            m = m or {}
            bad = []
        bad += _stated_mass_problems(bodies, m)
        if bad:
            return {"mass": None, "cog": None, "inertia_kgm2": None, "case": "unknown",
                    "text": "the stated mass data are not used: {}; the mass is not known, so the machine post is "
                            "refused (SIMULATION ONLY for simulation): correct the end-effector file".format(
                                "; ".join(bad))}
        # a body size that is not a size, or volumes that overflow: unknown with the body and field named (a 1e200 mm
        # diameter raised a raw OverflowError here: wiresaw fixes 10, coordinator)
        try:
            vols = [self.body_volume(b) for b in bodies]
        except EndEffectorError as e:
            return self._unknown("the body sizes cannot give the mass: {}".format(e))
        if all(_filled(b.get("mass_kg")) for b in bodies):
            ms = [float(b["mass_kg"]) for b in bodies]
            return self._combine(ms, vols, "per-body", "from the stated mass of every body")
        rho = m.get("density_kg_m3") if _filled(m.get("density_kg_m3")) else None
        if all(_filled(b.get("density_kg_m3")) or rho for b in bodies):
            ms = [float(b.get("density_kg_m3") if _filled(b.get("density_kg_m3")) else rho) * v * 1e-9
                  for b, (v, _) in zip(bodies, vols)]
            return self._combine(ms, vols, "density", "volume x stated density per body")
        # every value left is valid or not entered (None or 0): _stated_mass_problems refused the rest above
        J = None if m.get("inertia_kgm2") is None else _inertia3x3(m.get("inertia_kgm2"))[0]
        if _filled(m.get("total_kg")) and m.get("cog_mm") is not None:
            return {"mass": float(m["total_kg"]), "cog": _cog3(m["cog_mm"]), "inertia_kgm2": J,
                    "case": "stated",
                    "text": "stated mass and centre of gravity ({})".format(m.get("source") or "no source given")}
        if _filled(m.get("total_kg")):
            vt = sum(v for v, _ in vols)
            if not (math.isfinite(vt) and vt > 0.0):
                return self._unknown("the bodies' volume ({:g} mm3) cannot share the stated total mass".format(vt))
            ms = [float(m["total_kg"]) * v / vt for v, _ in vols]
            return self._combine(ms, vols, "volume", "stated total mass spread by volume (uniform density assumed)" +
                                 ("; mass.inertia_kgm2 is about the stated centre of gravity, which is not entered: "
                                  "not used" if J is not None else ""))
        return {"mass": None, "cog": None, "inertia_kgm2": None, "case": "unknown",
                "text": "mass not stated: the program asks for it before posting (allow_unknown_payload)"}

    @staticmethod
    def _unknown(why: str) -> Dict[str, object]:
        return {"mass": None, "cog": None, "inertia_kgm2": None, "case": "unknown",
                "text": "{}: the mass is not known, so the machine post is refused (SIMULATION ONLY for "
                        "simulation): correct the end-effector file".format(why)}

    @classmethod
    def _combine(cls, ms, vols, case, text):
        # finite stated values can overflow the sum or the moments (two bodies of 1e308 kg gave mass inf and CoG NaN,
        # case per-body): not a load, case unknown (wiresaw fixes 9, finding 2)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            M = float(sum(ms))
            cog = sum(mi * c for mi, (_, c) in zip(ms, vols)) / M if M > 0 else None
        if not (math.isfinite(M) and M > 0.0 and cog is not None and bool(np.all(np.isfinite(cog)))):
            return cls._unknown("the {} mass ({}) gives mass {:g} kg and a centre of gravity that is not finite: it "
                                "overflows a float".format(case, text, M))
        return {"mass": M, "cog": [float(x) for x in cog], "inertia_kgm2": None, "case": case, "text": text}

    def wire_load(self, tool: str) -> Optional[Dict[str, object]]:
        """Station.wire_load dict for wire tool `tool` from mass_properties of a wire_saw, every valid case (per-body,
        density, stated, volume; a per-body 105 kg bow was posted as not known: wiresaw fixes 11), else None."""
        if self.kind != "wire_saw":
            raise EndEffectorError("{} is a {}, not a wire_saw".format(self.id, self.kind))
        mp = self.mass_properties()
        if mp["mass"] is None or mp["cog"] is None or mp["case"] == "unknown":
            return None
        src = (self.data.get("mass") or {}).get("source") if isinstance(self.data.get("mass"), dict) else None
        out: Dict[str, object] = {"tool": str(tool), "mass_kg": mp["mass"], "cog_mm": mp["cog"],
                                  "note": "end-effector file {}: {} ({})".format(self.id, src or "stated",
                                                                                mp["case"])}
        if mp.get("inertia_kgm2") is not None:
            out["inertia_kgm2"] = mp["inertia_kgm2"]
        return out

    # ------------------------------------------------------------------ studio spindle model
    def to_spindle(self):
        """A studio Spindle for the cutter placement and the payload: the collet frame as a side-mounted TCP
        (Spindle.tcp_flange), collet data, and mass and COG from mass_properties (0 / None when unknown). The
        spindle's bodies enter the collision cell from this file (attach), not from the Spindle."""
        from lithocam.studio import spindles
        if self.kind != "spindle":
            raise EndEffectorError("{} is a {}, not a spindle".format(self.id, self.kind))
        s = self.data["spindle"]
        C = self.mount() @ frame(s["collet_frame"])
        o = to_origin(C)
        roll, pitch, yaw = o["rpy"]
        mp = self.mass_properties()
        return spindles.Spindle(
            self.id, self.data["name"], collet=str(s.get("collet", "")), max_collet_mm=float(s.get("max_collet_mm")
                                                                                              or 0.0),
            max_rpm=float(s.get("max_rpm") or 0.0), mass_kg=float(mp["mass"] or 0.0), control=str(s.get("control", "")),
            source="end-effector file " + self.id, tcp_flange=tuple(o["xyz"]) + (yaw, pitch, roll),
            cog_mm=None if mp["cog"] is None else tuple(mp["cog"]))

    # ------------------------------------------------------------------ collision cell
    def link_prefix(self) -> str:
        return {"wire_saw": "wiresaw", "spindle": "spindle"}.get(self.kind, "ee_" + self.id)

    def attach(self, cell, wire_tool_diameter_mm: float = 0.0) -> List[str]:
        """Put the tool into a lithocam.robot.Cell. A wire saw replaces the cell's own bow (the URDF links wiresaw_*)
        with links wiresaw_<body> and wiresaw_wire, so Cell.set_wire_tool and CellBackend.set_tool_mode switch it as
        before; a spindle replaces the link "spindle" (one link holding every body). Returns notes."""
        from tesseract_robotics.tesseract_common import AllowedCollisionMatrix
        from tesseract_robotics.tesseract_environment import (AddLinkCommand, ModifyAllowedCollisionsCommand,
                                                              ModifyAllowedCollisionsType_ADD, RemoveLinkCommand)
        from tesseract_robotics.tesseract_scene_graph import Joint, JointType_FIXED, Link
        from lithocam.robot import TIP, Isometry3d
        notes: List[str] = []
        env = cell.env
        names = {str(n) for n in env.getLinkNames()}
        prefix = self.link_prefix()
        old = [n for n in names if n == prefix or n.startswith(prefix + "_")] if self.kind != "other" else \
            [n for n in names if n.startswith(prefix + "_")]
        for n in old:
            env.applyCommand(RemoveLinkCommand(n))
        groups: Dict[str, list] = {}
        for b in self.data["bodies"]:
            ln = prefix if self.kind == "spindle" and b.get("role", "rigid") == "rigid" else \
                prefix + "_" + b["name"]
            groups.setdefault(ln, []).append(b)
        if self.kind == "spindle" and any(b.get("role") == "cutting" for b in self.data["bodies"]):
            raise EndEffectorError("a spindle file holds no cutting bodies: the cutter comes from the tool table")
        cutting = {ln for ln, bs in groups.items() if all(b.get("role", "rigid") == "cutting" for b in bs)}
        if self.kind == "wire_saw":
            a, bpt = self.wire_line()
            d, why = self.wire_diameter(wire_tool_diameter_mm)
            notes.append("wire: {:g} mm ({})".format(d, why))
            groups[prefix + "_wire"] = [self._wire_body(a, bpt, d)]
            cutting.add(prefix + "_wire")
        added = []
        for ln, bs in groups.items():
            lk = Link(ln)
            for b in bs:
                for c, v in self._shapes(b):
                    lk.collision.push_back(c)
                    lk.visual.push_back(v)
            j = Joint(ln + "_joint")
            j.parent_link_name = TIP
            j.child_link_name = ln
            j.type = JointType_FIXED
            j.parent_to_joint_origin_transform = Isometry3d.Identity()
            if not env.applyCommand(AddLinkCommand(lk, j)):
                raise RuntimeError("could not attach " + ln)
            added.append(ln)
        names = {str(n) for n in env.getLinkNames()}
        acm = AllowedCollisionMatrix()
        mount = list(MOUNT_LINKS) + [r["link"] for r in (self.data.get("mount") or {}).get("allow_links", [])]
        for i, ln in enumerate(added):
            for other in added[i + 1:]:
                acm.addAllowedCollision(ln, other, "one rigid tool")
            for other in mount:
                if other in names:
                    acm.addAllowedCollision(ln, other, "mounted")
            if ln in cutting and "part" in names:
                acm.addAllowedCollision(ln, "part", "cutting body: the cut")
            if self.kind == "spindle":
                for other in ("cutter_body", "cutter_tip", "cutter_holder"):
                    if other in names:
                        acm.addAllowedCollision(ln, other, "mounted")
        env.applyCommand(ModifyAllowedCollisionsCommand(acm, ModifyAllowedCollisionsType_ADD))
        cell._mgr = None
        self._cutting_links = cutting
        return notes

    def _wire_body(self, a, b, d):
        a, b = np.asarray(a, float), np.asarray(b, float)
        z = (b - a) / np.linalg.norm(b - a)
        x = np.cross([0.0, 0.0, 1.0], z) if abs(z[2]) < 0.9 else np.cross([1.0, 0.0, 0.0], z)
        x /= np.linalg.norm(x)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
        T[:3, 3] = (a + b) / 2
        o = to_origin(np.linalg.inv(self.mount()) @ T)
        return {"name": "wire", "shape": "cylinder", "diameter": float(d), "length": float(np.linalg.norm(b - a)),
                "origin": o, "role": "cutting"}

    def _shapes(self, b):
        """(Collision, Visual) pairs of one body, metres, in the tool0 frame."""
        from tesseract_robotics.tesseract_geometry import Box, Cylinder, Sphere, createConvexMeshFromPath
        from tesseract_robotics.tesseract_scene_graph import Collision, Visual
        from lithocam.robot import _iso
        z = _sizes(b)                             # EndEffectorError naming the body, never a raw OverflowError
        T = self.body_frame(b).copy()
        T[:3, 3] /= 1000.0
        s = b["shape"]
        if s == "box":
            gs = [Box(*[v / 1000 for v in z])]
        elif s == "cylinder":
            gs = [Cylinder(z[0] / 2000, z[1] / 1000)]
        elif s == "sphere":
            gs = [Sphere(z[0] / 2000)]
        else:
            sc = z[0] / 1000
            p = self.mesh_path(b["file"])
            if not p.is_file():                       # Tesseract would attach an empty body: refused
                raise EndEffectorMeshMissing(p, b.get("name", "?"))
            ms = createConvexMeshFromPath(str(p), np.array([sc, sc, sc]))
            gs = [ms[i] for i in range(len(ms))]
            if not gs:
                raise EndEffectorMeshMissing(p, b.get("name", "?"), "holds no mesh")
        out = []
        for g in gs:
            c, v = Collision(), Visual()
            c.geometry, v.geometry = g, g
            c.origin = _iso(T)
            v.origin = c.origin
            out.append((c, v))
        return out


# ----------------------------------------------------------------------------- load and validate
def load(path, check: bool = True) -> EndEffector:
    """Read an end-effector file. With `check` the schema errors raise EndEffectorError (geometry rules: validate)."""
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    if check:
        errs = schema_errors(d)
        if errs:
            raise EndEffectorError("{}: {}".format(path.name, "; ".join(errs)))
    return EndEffector(d, path.parent)


def from_dict(d: dict, base_dir=None) -> EndEffector:
    errs = schema_errors(d)
    if errs:
        raise EndEffectorError("; ".join(errs))
    return EndEffector(d, None if base_dir is None else Path(base_dir))


def _point_in_body(ee: EndEffector, b, p) -> bool:
    """p (the file's own frame, before mount.origin, mm) strictly inside a primitive body; meshes by their bounding
    box (conservative)."""
    q = (np.linalg.inv(frame(b["origin"])) @ np.r_[p, 1.0])[:3]
    s = b["shape"]
    eps = 1e-6
    if s == "box":
        return bool(np.all(np.abs(q) < np.asarray(b["size"]) / 2 - eps))
    if s == "cylinder":
        return bool(math.hypot(q[0], q[1]) < b["diameter"] / 2 - eps and abs(q[2]) < b["length"] / 2 - eps)
    if s == "sphere":
        return bool(np.linalg.norm(q) < b["diameter"] / 2 - eps)
    V, _ = _checked_mesh(ee.mesh_path(b["file"]), float(b.get("scale", 1.0)), "body {}".format(b.get("name", "?")))
    return bool(np.all(q > V.min(0) + eps) and np.all(q < V.max(0) - eps))


def reach_bound_mm(robot: str) -> Optional[float]:
    """An upper bound of the arm's reach from its base (mm): the sum of the joint-origin offsets of the cell URDF."""
    import xml.etree.ElementTree as ET
    from lithocam.studio import program
    if robot not in program.ROBOTS:
        return None
    root = ET.parse(str(program.CELLS / program.ROBOTS[robot][1])).getroot()
    tot = 0.0
    for j in root.iter("joint"):
        o = j.find("origin")
        if o is not None and not j.find("child").get("link").startswith("wiresaw"):
            tot += float(np.linalg.norm([float(v) for v in o.get("xyz", "0 0 0").split()]))
    return 1000.0 * tot


def validate(ee: EndEffector, robot: Optional[str] = None, cell_io: Optional[dict] = None) -> Report:
    """Schema errors, then the geometry rules: bodies have their sizes and closed meshes; TCP names unique and every TCP
    within the arm's reach bound; a spindle has its collet frame; a wire saw has two distinct guides, a travel
    direction square to the wire, a span that matches, guides on their guide bodies, no rigid body across the wire,
    a TCP on the wire; the mass is known or the user is told it will be asked; the I/O sections exist in the cell's
    I/O file when one is given."""
    rep = Report(errors=schema_errors(ee.data))
    if rep.errors:
        return rep
    d = ee.data
    names = [b["name"] for b in d["bodies"]]
    if len(set(names)) != len(names):
        rep.errors.append("body names repeat")
    for b in d["bodies"]:
        s, nm = b["shape"], b["name"]
        need = {"box": ("size",), "cylinder": ("diameter", "length"), "sphere": ("diameter",), "mesh": ("file",)}[s]
        miss = [k for k in need if b.get(k) in (None, "")]
        if miss:
            rep.errors.append("body {}: {} needs {}".format(nm, s, ", ".join(miss)))
            continue
        bad_size = body_size_problems(b)          # NaN, inf, 10**400 or an overflowing volume (wiresaw fixes 10)
        if bad_size:
            rep.errors += bad_size
            continue
        if s == "box" and min(b["size"]) <= 0 or s in ("cylinder", "sphere") and b["diameter"] <= 0 or \
                s == "cylinder" and b["length"] <= 0:
            rep.errors.append("body {}: sizes must be > 0".format(nm))
        if s == "mesh":
            p = ee.mesh_path(b["file"])
            if not p.is_file():
                rep.errors.append("body {}: mesh file {} not found".format(nm, p))
                continue
            try:
                V, F = _checked_mesh(p, float(b.get("scale", 1.0)), "body {}".format(nm))
            except EndEffectorError as e:
                rep.errors.append(str(e))
                continue
            ok, why = mesh_closed(F)
            vol = mesh_volume(V, F)[0]
            if not ok:
                rep.errors.append("body {}: mesh is not closed: {}".format(nm, why))
            elif not (math.isfinite(vol) and vol > 0):          # NaN or inf passed "<= 0" (wiresaw fixes 11)
                rep.errors.append("body {}: mesh has no finite volume above 0 ({!r} mm3)".format(nm, vol))
    # the mount and TCP origins: finite and bounded (10**400 raised a raw OverflowError: wiresaw fixes 11)
    rep.errors += origin_problems((d.get("mount") or {}).get("origin"), "mount")
    for t in d.get("tcp") or []:
        rep.errors += origin_problems(t.get("origin") if isinstance(t, dict) else t, "TCP {}".format(
            t.get("name", "?") if isinstance(t, dict) else "?"))
    J = (d.get("mass") or {}).get("inertia_kgm2") if isinstance(d.get("mass"), dict) else None
    if J is not None and _inertia3x3(J)[1]:
        rep.errors.append("mass.inertia_kgm2 must be a symmetric positive semi-definite 3x3 matrix of finite "
                          "numbers in kg m2 about the centre of gravity ({})".format(_inertia3x3(J)[1]))
        return rep
    if rep.errors:
        return rep                       # the rules below need every body complete
    tcps = [t["name"] for t in d["tcp"]]
    if len(set(tcps)) != len(tcps):
        rep.errors.append("TCP names repeat")
    if robot:
        R = reach_bound_mm(robot)
        for t in d["tcp"]:
            dist = float(np.linalg.norm(ee.tcp(t["name"])[:3, 3]))
            if R is not None and dist > R:
                rep.errors.append("TCP {} is {:.0f} mm from the flange, beyond the {} reach bound {:.0f} mm (units?)"
                                  .format(t["name"], dist, robot, R))
    if ee.kind == "spindle" and "spindle" not in d:
        rep.errors.append("a spindle needs the 'spindle' section (collet frame)")
    if ee.kind != "spindle" and "spindle" in d:
        rep.warnings.append("'spindle' section on a {}: not used".format(ee.kind))
    if ee.kind == "wire_saw":
        _validate_wire(ee, rep)
    elif "wire" in d:
        rep.errors.append("'wire' section on a {}: only a wire saw has a wire".format(ee.kind))
    J = (d.get("mass") or {}).get("inertia_kgm2") if isinstance(d.get("mass"), dict) else None
    if J is not None:
        A = np.asarray(J, float)
        sc = max(1e-12, float(np.max(np.abs(A)))) if np.all(np.isfinite(A)) else 0.0
        if not np.all(np.isfinite(A)) or not np.allclose(A, A.T, rtol=0.0, atol=1e-9 * sc) or \
                float(np.min(np.linalg.eigvalsh(A))) < -1e-9 * sc:
            rep.errors.append("mass.inertia_kgm2 must be a symmetric positive semi-definite 3x3 matrix of finite "
                              "numbers in kg m2 about the centre of gravity")
    mp = ee.mass_properties()
    if mp["mass"] is None:
        rep.warnings.append("mass and centre of gravity not stated: {}".format(mp["text"]))
    elif mp["case"] == "volume":
        rep.warnings.append("centre of gravity computed with uniform density: {}".format(mp["text"]))
    req = (d.get("io") or {}).get("requires", [])
    if cell_io is not None:
        for k in req:
            if k not in cell_io:
                rep.errors.append("the cell I/O file has no '{}' section this tool needs".format(k))
    return rep


def _validate_wire(ee: EndEffector, rep: Report) -> None:
    w = ee.data.get("wire")
    if not w:
        rep.errors.append("a wire saw needs the 'wire' section (guides, travel)")
        return
    a, b = (np.asarray(w[k], float) for k in ("guide_a", "guide_b"))
    L = float(np.linalg.norm(b - a))
    if L < 1.0:
        rep.errors.append("wire guides coincide")
        return
    u = (b - a) / L
    t = np.asarray(w["travel"], float)
    if np.linalg.norm(t) < 1e-9:
        rep.errors.append("wire travel direction is zero")
    elif abs(float(u @ t) / np.linalg.norm(t)) > 1e-3:
        rep.errors.append("wire travel direction is not square to the wire")
    if w.get("span_mm") and abs(w["span_mm"] - L) > TOL_MM:
        rep.errors.append("wire span {:g} mm differs from the guide distance {:.2f} mm".format(w["span_mm"], L))
    if not w.get("diameter_mm"):
        rep.warnings.append("no wire diameter: the wire tool's diameter is used, else the wire is checked as its "
                            "centre line")
    bodies = {x["name"]: x for x in ee.data["bodies"]}
    gb = w.get("guide_bodies") or []
    for name, g in zip(gb, (a, b)):
        bd = bodies.get(name)
        if bd is None:
            rep.errors.append("guide body {} is not a body".format(name))
        elif bd["shape"] == "cylinder":
            q = (np.linalg.inv(frame(bd["origin"])) @ np.r_[g, 1.0])[:3]
            if abs(math.hypot(q[0], q[1]) - bd["diameter"] / 2) > TOL_MM or abs(q[2]) > bd["length"] / 2 + TOL_MM:
                rep.errors.append("guide on {} is not on its rim (radius {:.2f} mm, rim {:.2f} mm)".format(
                    name, math.hypot(q[0], q[1]), bd["diameter"] / 2))
    for s in np.linspace(0.02, 0.98, 49):
        p = a + (b - a) * s
        for x in ee.data["bodies"]:
            if x["name"] in gb or x.get("role") == "cutting":
                continue
            if _point_in_body(ee, x, p):
                rep.errors.append("the wire passes through body {} (at {:.0f} percent of the span)".format(
                    x["name"], 100 * s))
                break
        else:
            continue
        break
    on = [tn for tn in [tt["name"] for tt in ee.data["tcp"]]
          if np.linalg.norm(np.cross(frame(next(t for t in ee.data["tcp"] if t["name"] == tn)["origin"])[:3, 3] - a,
                                     u)) <= TOL_MM]
    want = w.get("tcp")
    if want and want not in on:
        rep.errors.append("wire TCP {} is not on the wire line".format(want))
    if not on:
        rep.errors.append("no TCP lies on the wire line (the wire targets need one)")


# ----------------------------------------------------------------------------- the studio backend
def apply_to_backend(backend, ee: EndEffector, wire_tool_diameter_mm: float = 0.0) -> List[str]:
    """Put `ee` into a studio CellBackend (studio.planner): attach its bodies, and for a spindle make the backend's
    spindle model this file's (the cutter bodies are placed from its collet frame). The tool mode the backend had is
    applied again to the new links. The planner's make_backend can call this when a station names an end-effector
    file (one line, left for after the 2026-11-17 planner work merges)."""
    notes = ee.attach(backend.cell, wire_tool_diameter_mm)
    if ee.kind == "spindle":
        backend.spindle = ee.to_spindle()
        backend._cutter_key = None                  # set_cutter places the cutter again from the new collet frame
    mode = getattr(backend, "_tool_mode", None)
    if mode is not None:
        backend._tool_mode = None
        backend.set_tool_mode(mode)
    return notes


def self_test(ee: EndEffector, robot: str, samples: int = 400, seed: int = 0) -> Dict[str, object]:
    """The collision self-test of the editor: the tool attached to the bare cell, checked against the robot at the
    home pose and at `samples` seeded wrist poses (the last three joints over their limits, the first three at home).
    Returns {"home_free", "home_pairs", "pairs": {(tool link, robot link): count}, "samples"}."""
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    from lithocam.robot import Cell
    from lithocam.studio import program
    c = Cell(robot)
    ee.attach(c)
    if ee.kind == "wire_saw":
        c.set_wire_tool(True)
    else:
        c.set_wire_tool(False)
    q0 = np.asarray(program.HOME.get(robot, np.zeros(6)), float)
    c.in_collision(q0)
    mgr = c.env.getDiscreteContactManager()
    mgr.setActiveCollisionObjects(c.env.getActiveLinkNames())
    mine = {str(n) for n in c.env.getLinkNames() if str(n).startswith(ee.link_prefix())}

    def pairs(q):
        c._solver.setState(c.joint_names, q)
        st = c._solver.getState()
        mgr.setCollisionObjectsTransform(st.link_transforms)
        res = ContactResultMap()
        mgr.contactTest(res, ContactRequest(ContactTestType_ALL))
        vec = ContactResultVector()
        res.flattenMoveResults(vec)
        out = set()
        for i in range(len(vec)):
            k = (str(vec[i].link_names[0]), str(vec[i].link_names[1]))
            if (k[0] in mine) != (k[1] in mine):
                out.add(k if k[0] in mine else (k[1], k[0]))
        return out
    home = pairs(q0)
    rng = np.random.default_rng(seed)
    lim = c.limits
    cnt: Dict[Tuple[str, str], int] = {}
    for _ in range(int(samples)):
        q = q0.copy()
        q[3:] = lim[3:, 0] + rng.random(len(q) - 3) * (lim[3:, 1] - lim[3:, 0])
        for k in pairs(q):
            cnt[k] = cnt.get(k, 0) + 1
    return {"home_free": not home, "home_pairs": sorted(home), "pairs": cnt, "samples": int(samples)}


# ----------------------------------------------------------------------------- exporters of the shipped tools
def from_spindle(sp) -> dict:
    """A studio spindle preset (studio.spindles.Spindle) as an end-effector dict: its cylinders (Spindle.solids) as
    bodies, the collet frame, collet data, and the masses it states (none invented)."""
    if sp.tcp_flange is not None:
        raise EndEffectorError("{}: a side-mounted preset has a TCP but no body sizes: nothing to export".format(sp.id))
    bodies = []
    per = dict(sp.body_masses_kg or {})
    for name, dia, ln, F in sp.solids():
        T = np.asarray(F, float).copy()
        T[:3, 3] += T[:3, 2] * ln / 2                 # cylinder centre (Spindle.solids: from the base along z)
        b = {"name": name, "shape": "cylinder", "diameter": float(dia), "length": float(ln), "origin": to_origin(T),
             "role": "rigid"}
        if per.get(name):
            b["mass_kg"] = float(per[name])
        bodies.append(b)
    C = np.asarray(sp.collet_frame(), float)
    d = {"schema": SCHEMA_ID, "id": sp.id, "name": sp.name, "kind": "spindle",
         "units": {"length": "mm", "angle": "deg", "mass": "kg"},
         "source": "exported from lithocam.studio.spindles.PRESETS['{}'] ({})".format(sp.id, sp.source),
         "bodies": bodies,
         "tcp": [{"name": "collet_face", "origin": to_origin(C),
                  "note": "the cutter tip is this frame plus the tool's stickout along z"}],
         "spindle": {"collet_frame": to_origin(C), "collet": sp.collet,
                     "max_collet_mm": float(sp.max_collet_mm) if sp.max_collet_mm else None,
                     "min_rpm": None, "max_rpm": float(sp.max_rpm) if sp.max_rpm else None,
                     "stickout_min_mm": None, "stickout_max_mm": None, "control": sp.control},
         "mass": {"total_kg": float(sp.mass_kg) if sp.mass_kg else None,
                  "cog_mm": None if sp.cog_mm is None else [float(v) for v in sp.cog_mm],
                  "density_kg_m3": None, "source": "the preset's stated values"},
         "io": {"requires": ["spindle"]}}
    return d


def from_bow(robot: str) -> dict:
    """The diamond-wire bow saw of a shipped cell (cells/make_cells.py WIRE_TOOLS, the geometry its URDF is built
    from) as an end-effector dict: frame, pulleys and drive motor as rigid bodies, the wire between the pulley bottoms
    along tool x at the bow depth, travel along tool z (program.wire_target puts tool0 that depth behind the wire)."""
    from importlib import util
    from lithocam.studio import program
    spec = util.spec_from_file_location("lithocam_make_cells_ee", str(program.CELLS / "make_cells.py"))
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    t = mod.WIRE_TOOLS[robot]
    bodies = []
    for name, kind, size, xyz, rpy in mod.wire_tool_parts(t):
        if name == "wire":
            continue                      # the wire is the file's `wire` section (attach adds it as a body)
        T = np.eye(4)
        T[:3, :3] = rpy_matrix(np.degrees(rpy))
        T[:3, 3] = np.asarray(xyz, float) * 1000
        b = {"name": name, "shape": kind, "origin": to_origin(T), "role": "rigid"}
        if kind == "box":
            b["size"] = [round(float(v) * 1000, 9) for v in size]
        else:
            b["diameter"], b["length"] = round(float(size[0]) * 2000, 9), round(float(size[1]) * 1000, 9)
        bodies.append(b)
    h, dpt = float(t["half"]) * 1000, float(t["depth"]) * 1000
    span = 2 * h
    return {"schema": SCHEMA_ID, "id": "bow_saw_{}".format(int(round(span))),
            "name": "Diamond-wire bow saw, {:g} mm wire span (example size)".format(span),
            "kind": "wire_saw", "units": {"length": "mm", "angle": "deg", "mass": "kg"},
            "source": "exported from cells/make_cells.py WIRE_TOOLS['{}'] (example geometry; no mass stated)".format(
                robot),
            "bodies": bodies,
            "tcp": [{"name": "wire_mid", "origin": {"xyz": [0.0, 0.0, dpt], "rpy": [0.0, 0.0, 0.0]},
                     "note": "middle of the wire; x along the wire, z the travel into the cut"}],
            "wire": {"guide_a": [-h, 0.0, dpt], "guide_b": [h, 0.0, dpt], "travel": [0.0, 0.0, 1.0],
                     "diameter_mm": None, "span_mm": span, "guide_bodies": ["pulley_a", "pulley_b"],
                     "tcp": "wire_mid"},
            "mass": {"total_kg": None, "cog_mm": None, "density_kg_m3": None, "source": "not stated"},
            "io": {"requires": ["wire"]}}


def write(d: dict, path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    return path
