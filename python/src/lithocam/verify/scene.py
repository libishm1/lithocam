# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The independent checker's own collision scene (lithocam.verify.checker). No Qt, no Tesseract.

Shared with the planner: only the robot's kinematic model (studio.kinematics via program.load_robot, for the link
frames) and the geometry loaders (the cell URDF and its STL files, cam.load_stl / load_heightfield for the part,
cellscene.station_obstacles and enclosure.settings for the station's obstacles, the spindle and cutter dimensions of
studio.spindles, the clearance table of cell_limits.clearance_settings). No collision verdict, no contact manager and
no distance code of the planner is used: every distance here is proven by lithocam.verify.exactdist (a float GJK
proposes, rationals verify).

Bodies (moving, on a robot link frame): the convex hull vertices of each link's collision geometry (the cells' URDFs
say tesseract:make_convex), the spindle cylinders, the cutter's rigid bodies (shank above the flutes, holder,
extension) and its cutting part, the wire bow links. Cylinders are an outer prism (contains it) and an inner prism
(inside it): CLEAR is proven on the outer, contact on the inner (exactdist.cylinder_polytopes).

Obstacles (fixed, or carried by the turntable): the part (an STL as its triangles, a height-field relief as convex
tiles of its grid), the turntable top, the table, floor, fixtures and enclosure bodies. Each pair keeps the clearance
the planner claims to keep: the body class clearance against the obstacle class (Station.body_clearance) and an
enclosure body's own clearance_mm, whichever is larger. The stock extra of studio.stock_guard is not added (a smaller
gap than the planner keeps: the checker can only find fewer contacts, never a false one by it).

Pairs not checked (stated in the checker's report): the cutting part and the wire against the part (the cut), robot
link against robot link (the SRDF's matrix), the robot's static base against fixed obstacles (static, checked once by
the planner's set-up), fixtures and the table against the part (the stone stands on them).
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import exactdist as X

CYL_N = 256                 # sides of a cylinder's prisms (the outer prism is at most r (1/cos(pi/256) - 1) = 7.5e-5 r out)
TOOL_ALLOWED = ("tool0", "flange", "wrist_3_link", "link_6")   # the mount: tool bodies may touch these links
TOOL_LINKS = ("spindle", "cutter_body", "cutter_tip", "cutter_holder")
RELIEF_TILE_MM = 10.0       # a height-field part is cut into tiles about this wide (the hull of each tile's grid points)


# ------------------------------------------------------------------------------------------------ small helpers
def _rpy(r, p, y) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def rz(a: float) -> np.ndarray:
    T = np.eye(4)
    c, s = math.cos(a), math.sin(a)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def box_vertices(size, T=None) -> np.ndarray:
    hx, hy, hz = (float(v) / 2.0 for v in size)
    V = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)], float)
    return V if T is None else V @ np.asarray(T, float)[:3, :3].T + np.asarray(T, float)[:3, 3]


def cylinder(radius: float, length: float, T) -> Tuple[np.ndarray, np.ndarray]:
    """(outer, inner) vertex sets of a cylinder of `length` centred at T's origin along T's z."""
    return X.cylinder_polytopes(float(radius), 0.5 * float(length), np.asarray(T, float), n=CYL_N)


def sphere(radius: float, T) -> Tuple[np.ndarray, np.ndarray]:
    """(outer, inner) of a sphere at T's origin: the outer cube (contains it) and the inner octahedron (inside it)."""
    r = float(radius)
    c = np.asarray(T, float)[:3, 3]
    outer = box_vertices((2 * r + 2 * X.CYL_EPS,) * 3) + c
    ri = max(r - X.CYL_EPS, 0.0)
    inner = np.array([[ri, 0, 0], [-ri, 0, 0], [0, ri, 0], [0, -ri, 0], [0, 0, ri], [0, 0, -ri]], float) + c
    return outer, inner


def hull_vertices(V: np.ndarray) -> np.ndarray:
    """The vertices of conv(V) (scipy when it imports; else all of V, the same hull)."""
    V = np.unique(np.asarray(V, float).reshape(-1, 3), axis=0)
    if len(V) < 5:
        return V
    try:
        from scipy.spatial import ConvexHull
        return V[ConvexHull(V).vertices]
    except Exception:  # noqa: BLE001 - a flat or degenerate set: every point (the hull is the same)
        return V


class Body:
    """A moving convex body on robot link `link`: outer and inner vertex sets in the link frame (m)."""
    __slots__ = ("name", "link", "cls", "kind", "outer", "inner", "reach")

    def __init__(self, name, link, cls, kind, outer, inner=None):
        self.name, self.link, self.cls, self.kind = name, link, cls, kind
        self.outer = np.ascontiguousarray(outer, float).reshape(-1, 3)
        self.inner = self.outer if inner is None else np.ascontiguousarray(inner, float).reshape(-1, 3)
        self.reach = float(np.max(np.linalg.norm(self.outer, axis=1))) if len(self.outer) else 0.0


class Obstacle:
    """Fixed convex pieces (world frame at table angle 0, m). `on_table`: turns with the table about the vertical axis
    through the work origin. `oclass`: stock, table or pedestal (cell_limits). `own_mm`: its own clearance."""

    def __init__(self, name, oclass, pieces, on_table=False, own_mm=0.0, touches_part=False):
        self.name, self.oclass, self.on_table, self.own_mm = name, oclass, bool(on_table), float(own_mm or 0.0)
        self.touches_part = bool(touches_part)
        self.pieces = [(np.ascontiguousarray(o, float).reshape(-1, 3), np.ascontiguousarray(i, float).reshape(-1, 3))
                       for o, i in pieces]
        self.lo = np.array([p[0].min(0) for p in self.pieces]) if self.pieces else np.zeros((0, 3))
        self.hi = np.array([p[0].max(0) for p in self.pieces]) if self.pieces else np.zeros((0, 3))


# ------------------------------------------------------------------------------------------------ robot geometry
def _cells_dir() -> Path:
    from lithocam.studio import program
    return Path(program._cells_dir())


def urdf_collision(robot_name: str) -> Dict[str, List[Tuple[np.ndarray, np.ndarray]]]:
    """{link: [(outer, inner) in the link frame]} from the cell URDF's collision elements (own parser)."""
    from lithocam.studio import cam
    d = _cells_dir()
    root = ET.parse(str(d / (robot_name + ".urdf"))).getroot()
    out: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for lk in root.findall("link"):
        items = []
        for c in lk.findall("collision"):
            o = c.find("origin")
            T = np.eye(4)
            if o is not None:
                T[:3, :3] = _rpy(*[float(v) for v in (o.get("rpy") or "0 0 0").split()])
                T[:3, 3] = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
            g = c.find("geometry")
            if g is None:
                continue
            m, b, cy, sp = g.find("mesh"), g.find("box"), g.find("cylinder"), g.find("sphere")
            if m is not None:
                fn = m.get("filename", "")
                p = Path(fn.replace("package://cells/", str(d) + "/")) if fn.startswith("package://") else Path(fn)
                if not p.is_absolute():
                    p = d / p
                sc = np.array([float(v) for v in (m.get("scale") or "1 1 1").split()])
                tri = np.asarray(cam.load_stl(str(p)), float).reshape(-1, 3) * sc
                V = hull_vertices(tri)
                V = V @ T[:3, :3].T + T[:3, 3]
                items.append((V, V))
            elif b is not None:
                V = box_vertices([float(v) for v in b.get("size").split()], T)
                items.append((V, V))
            elif cy is not None:
                items.append(cylinder(float(cy.get("radius")), float(cy.get("length")), T))
            elif sp is not None:
                items.append(sphere(float(sp.get("radius")), T))
        if items:
            out[lk.get("name")] = items
    return out


_URDF_MEMO: Dict[str, dict] = {}


def robot_bodies(robot_name: str, robot) -> List[Body]:
    """The arm's links (moving ones only) and the wire bow links, as Bodies."""
    if robot_name not in _URDF_MEMO:
        _URDF_MEMO.clear()
        _URDF_MEMO[robot_name] = urdf_collision(robot_name)
    geo = _URDF_MEMO[robot_name]
    moving = moving_links(robot)
    out = []
    for link, items in geo.items():
        if link not in moving:
            continue
        kind = "wire" if link.startswith("wiresaw") else "arm"
        for k, (o, i) in enumerate(items):
            out.append(Body("{}#{}".format(link, k) if len(items) > 1 else link, link,
                            None if kind == "wire" else "arm", kind, o, i))
    return out


def moving_links(robot) -> set:
    """Links an arm joint moves (below the first active joint in the tree)."""
    act = {j.name for j in robot.active}
    children: Dict[str, List] = {}
    for j in robot.joints:
        children.setdefault(j.parent, []).append(j)
    out = set()

    def walk(link, moved):
        if moved:
            out.add(link)
        for j in children.get(link, []):
            walk(j.child, moved or j.name in act)
    walk(robot.root, False)
    return out


def chain_of(robot, link: str) -> List:
    """The joints from the root to `link` in order."""
    by_child = {j.child: j for j in robot.joints}
    path = []
    cur = link
    while cur in by_child:
        path.append(by_child[cur])
        cur = by_child[cur].parent
    return path[::-1]


def reach_factors(robot, link: str, reach: float) -> np.ndarray:
    """R (dof,): a point of a body on `link` at most `reach` m from the link origin moves at most sum_i R_i |dq_i| on
    a straight joint move (R_i: the joint-origin offsets from joint i to the link plus `reach`; the distance of the
    point from joint i's axis cannot exceed it; a prismatic joint moves it by |dq_i|)."""
    path = chain_of(robot, link)
    act = [j.name for j in robot.active]
    R = np.zeros(len(act))
    for k, j in enumerate(path):
        if j.name not in act:
            continue
        i = act.index(j.name)
        if j.kind == "prismatic":
            R[i] = 1.0
            continue
        R[i] = sum(float(np.linalg.norm(jj.origin[:3, 3])) for jj in path[k + 1:]) + float(reach)
    return R


def tool_bodies(station, tool, tool_tcp, wire: bool) -> Tuple[List[Body], List[str]]:
    """The spindle stack and the cutter's bodies on tool0 for `tool` (None: the spindle only), or nothing for a wire
    tool (its bow is in the cell URDF). Returns (bodies, notes)."""
    from lithocam.studio import spindles
    notes: List[str] = []
    if wire:
        return [], notes
    try:
        sp = station.spindle_model()
    except Exception as e:  # noqa: BLE001
        return [], ["spindle model not loaded ({}): no spindle bodies".format(e)]
    out = []
    for k, (nm, d, ln, F) in enumerate(sp.solids()):
        M = np.asarray(F, float).copy()
        M[:3, 3] = M[:3, 3] / 1000.0 + M[:3, 2] * float(ln) / 2000.0
        o, i = cylinder(float(d) / 2000.0, float(ln) / 1000.0, M)
        out.append(Body("spindle:{}".format(nm or k), "tool0", "spindle", "tool", o, i))
    if tool is None:
        return out, notes
    if float(getattr(station, "tool_length", 0.0) or 0.0) > 0:
        notes.append("tool {}: a tool length override: the cutter is not collision geometry".format(
            getattr(tool, "id", "?")))
        return out, notes
    ext_mm = float((getattr(station, "tool_extensions", None) or {}).get(str(getattr(tool, "id", "")), 0.0) or 0.0)
    try:
        body = spindles.collision_cutter(tool, spindles.stickout(tool), ext_mm, ())
    except Exception as e:  # noqa: BLE001
        return out, notes + ["tool {}: no cutter bodies ({})".format(getattr(tool, "id", "?"), e)]
    notes += list(body.notes)
    B = np.asarray(sp.collet_frame(), float)

    def frame(z0, ln):
        M = B.copy()
        M[:3, 3] = (M[:3, 3] + M[:3, 2] * (float(z0) + float(ln) / 2.0)) / 1000.0
        return M
    for nm, d, z0, ln in body.rigid:
        link = "cutter_holder" if nm in ("holder", "extension") else "cutter_body"
        o, i = cylinder(float(d) / 2000.0, float(ln) / 1000.0, frame(z0, ln))
        out.append(Body("{}:{}".format(link, nm), "tool0", "holder" if link == "cutter_holder" else "shank",
                        "tool", o, i))
    for nm, shape, d, z0, ln in body.cutting:
        if shape == "sphere":
            M = B.copy()
            M[:3, 3] = (M[:3, 3] + M[:3, 2] * float(z0)) / 1000.0
            o, i = sphere(float(d) / 2000.0, M)
        else:
            o, i = cylinder(float(d) / 2000.0, float(ln) / 1000.0, frame(z0, ln))
        out.append(Body("cutter_tip:{}".format(nm), "tool0", None, "cutting", o, i))
    return out, notes


# ------------------------------------------------------------------------------------------------ obstacles
def _class_of(name: str) -> str:
    if name == "part":
        return "stock"
    if name.startswith("turntable") or name == "table":
        return "table"
    return "pedestal"


def part_obstacle(station) -> Tuple[Optional[Obstacle], List[str]]:
    """The part at table angle 0 (W = the work frame): an STL as its triangles, a .npz relief as convex tiles."""
    from lithocam.studio import cam
    path = str(getattr(station, "part_path", "") or "")
    if not path:
        return None, ["no part file: the part is not checked"]
    W = np.asarray(station.work_frame(), float)
    if path.lower().endswith(".npz"):
        H, meta = cam.load_heightfield(path)
        ny, nx = H.shape
        width = float(meta["width_mm"])
        depth = float(meta.get("height_mm", 0.0) or 0.0) or width * (ny - 1) / (nx - 1)
        dx, dy = width / (nx - 1), depth / (ny - 1)
        k = max(1, int(round(RELIEF_TILE_MM / min(dx, dy))))
        Z = float(meta.get("base_mm", 35.0)) + H
        pieces = []
        for j0 in range(0, ny - 1, k):
            j1 = min(j0 + k, ny - 1)
            for i0 in range(0, nx - 1, k):
                i1 = min(i0 + k, nx - 1)
                jj, ii = np.mgrid[j0:j1 + 1, i0:i1 + 1]
                P = np.column_stack([ii.ravel() * dx, jj.ravel() * dy, Z[jj, ii].ravel()])
                P = np.vstack([P, [[i0 * dx, j0 * dy, 0.0], [i1 * dx, j0 * dy, 0.0], [i1 * dx, j1 * dy, 0.0],
                                   [i0 * dx, j1 * dy, 0.0]]]) / 1000.0
                P = hull_vertices(P) @ W[:3, :3].T + W[:3, 3]
                pieces.append((P, P))
        return Obstacle("part", "stock", pieces, on_table=bool(getattr(station, "turntable", None))), []
    if not path.lower().endswith(".stl"):
        return None, ["part {} is not an STL or a relief: not checked".format(Path(path).name)]
    tri = np.asarray(cam.load_stl(path), float).reshape(-1, 3, 3) / 1000.0
    tri = tri @ W[:3, :3].T + W[:3, 3]
    return Obstacle("part", "stock", [(t, t) for t in tri], on_table=bool(getattr(station, "turntable", None))), []


def _mesh_pieces(path, scale_to_m: float, T) -> List[Tuple[np.ndarray, np.ndarray]]:
    from lithocam.studio import cam
    tri = np.asarray(cam.load_stl(str(path)), float).reshape(-1, 3, 3) * float(scale_to_m)
    tri = tri @ np.asarray(T, float)[:3, :3].T + np.asarray(T, float)[:3, 3]
    return [(t, t) for t in tri]


def station_obstacles(station) -> Tuple[List[Obstacle], List[str]]:
    """The turntable top and the station's table, floor, fixtures and enclosure bodies (cellscene's list, read as
    geometry), each as convex pieces in the world frame at table angle 0."""
    from lithocam import cellscene
    notes: List[str] = []
    out: List[Obstacle] = []
    W = np.asarray(station.work_frame(), float)
    tt = getattr(station, "turntable", None)
    if tt:
        d, h = float(tt.get("diameter", 0.8)), float(tt.get("height", 0.04))
        if str(tt.get("driven", "operator")) == "e1":
            T = np.eye(4)
            T[:3, 3] = W[:3, 3] + [0.0, 0.0, -h / 2 - 0.002]
            o, i = cylinder(d / 2, h, T)
            out.append(Obstacle("turntable_e1_link", "table", [(o, i)], on_table=True))
        else:
            T = np.eye(4)
            T[:3, 3] = W[:3, 3] + [0.0, 0.0, -h / 2 - 0.002]
            V = box_vertices((d, d, h), T)
            out.append(Obstacle("turntable", "table", [(V, V)], on_table=False))
    obs, warn = cellscene.station_obstacles(station)
    notes += [w for w in warn]
    for ob in obs:
        T = np.asarray(ob["T"], float)
        own = float(ob.get("clearance_mm") or 0.0)
        if ob.get("box") is not None:
            V = box_vertices(ob["box"], T)
            pieces = [(V, V)]
        elif ob.get("capsule") is not None:
            r, L = (float(v) for v in ob["capsule"])
            o, _ = cylinder(r, L + 2 * r, T)          # the capsule inside a prism of its full length (outer)
            _, i = cylinder(r, L, T)                  # its cylinder part (inner)
            pieces = [(o, i)]
        elif ob.get("mesh"):
            try:
                pieces = _mesh_pieces(ob["mesh"], float(ob.get("scale", 0.001)), T)
            except Exception as e:  # noqa: BLE001
                notes.append("obstacle {}: mesh not read ({}): not checked".format(ob["name"], e))
                continue
        else:
            continue
        on_table = ob.get("parent") == "turntable" and bool(tt) and str(tt.get("driven", "operator")) == "e1"
        if ob.get("parent") == "turntable" and tt and not on_table:
            on_table = True                           # an operator-turned table: the fixture turns with the part
        out.append(Obstacle(str(ob["name"]), _class_of(str(ob["name"])), pieces, on_table=on_table, own_mm=own,
                            touches_part=bool(ob.get("touches_part"))))
    return out, notes


# ------------------------------------------------------------------------------------------------ the scene
class Scene:
    """Everything the checker tests at one configuration (q, table angle), with the tool in force."""

    def __init__(self, station, robot, robot_name: str):
        from lithocam.studio import cell_limits
        self.station, self.robot = station, robot
        self.notes: List[str] = []
        self.arm = robot_bodies(robot_name, robot)
        part, n1 = part_obstacle(station)
        obs, n2 = station_obstacles(station)
        self.notes += n1 + n2
        self.obstacles = ([part] if part is not None else []) + obs
        tab, unset = cell_limits.clearance_settings(getattr(station, "body_clearance", None))
        self.clearance = {k: float(v) / 1000.0 for k, v in tab.items()}
        W = np.asarray(station.work_frame(), float)
        self.axis_o = W[:3, 3].copy()                 # the table axis: vertical through the work origin
        self.part_W = W
        self.tools: Dict[Tuple[str, bool], List[Body]] = {}
        self.factors: Dict[str, np.ndarray] = {}
        self.table_reach = 0.0
        for ob in self.obstacles:
            if ob.on_table and ob.pieces:
                P = np.vstack([p[0] for p in ob.pieces])
                self.table_reach = max(self.table_reach, float(np.max(np.linalg.norm(P[:, :2] - self.axis_o[:2],
                                                                                    axis=1))))

    def bodies_for(self, tool, tool_id: str, wire: bool) -> List[Body]:
        key = (str(tool_id), bool(wire))
        if key not in self.tools:
            tb, notes = tool_bodies(self.station, tool, None, wire)
            self.notes += [n for n in notes if n not in self.notes]
            arm = [b for b in self.arm if (b.kind != "wire" or wire)]
            self.tools[key] = arm + tb
        return self.tools[key]

    def factor(self, b: Body) -> np.ndarray:
        k = b.name + "@" + b.link
        if k not in self.factors:
            self.factors[k] = reach_factors(self.robot, b.link, b.reach)
        return self.factors[k]

    def gap(self, b: Body, ob: Obstacle) -> Optional[float]:
        """The clearance (m) the pair keeps, or None when the pair is not checked."""
        if ob.oclass == "stock" and b.kind in ("cutting", "wire"):
            return None                              # the cut
        own = ob.own_mm / 1000.0
        if b.cls is None:
            return own
        return max(self.clearance.get((b.cls, ob.oclass), 0.0), own)

    def table_T(self, yaw: float) -> np.ndarray:
        """World pose of a table-carried obstacle at table angle yaw (rad): the turn about the vertical axis through
        the work origin."""
        T = np.eye(4)
        T[:3, 3] = self.axis_o
        Ti = np.eye(4)
        Ti[:3, 3] = -self.axis_o
        return T @ rz(yaw) @ Ti
