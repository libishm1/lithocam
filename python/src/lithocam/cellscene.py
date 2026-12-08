# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Fixed obstacles of a station in the collision cell, and the one-time static check (2026-11-17).

The owner's rule: no contact, ever, with the table, the turntable, the wire or bow, or the robot itself. The robot
cells hold the arm and its bow; the studio backend (studio.planner.CellBackend) adds the part and the turntable. This
module adds what stands still around them:

  table     a fixed work table when the station has no turntable. Stated: Station.table {"size_mm": [x, y, z],
            "origin": {"xyz": mm, "rpy": deg}} (the box centre in the work frame). Not stated but a stock box is: a
            slab under the stock footprint, its top program.BELOW_STOCK_MM under the stock bottom (the through-cut bed
            the link guard already allows), as thick as the stock is high. The real table is at least that large;
            its true extent is the user's to state, and the plan says so. Neither: no table, and a WARNING.
  floor     Station.floor_z_mm (robot base frame, mm): a box whose top is that plane, reaching twice the arm's reach
            bound in x and y (endeffector.reach_bound_mm) and one reach bound down. Not stated: no floor body.
  fixtures  Station.fixtures: [{"name", "size_mm": [x, y, z] or "mesh": path (+ "scale"), "origin": {"xyz": mm,
            "rpy": deg} (work frame), "on_turntable": bool}]. Their contact with the part is allowed (a clamp holds
            the stone); everything else against them is checked. on_turntable: the fixture rides on the moving
            table link (turntable_e1_link of a table driven as E1, the turn link of a positioner), so it turns with
            E1 / E2 in every check. "mounted_on": "plate" (with on_turntable) declares a fixture clamped into that
            plate: their contact is allowed, that pair only; a fixture overlapping the plate without it is an error
            naming the fixture (prepare).

On a positioner station the work frame of the table and the fixtures is the faceplate at E1 = E2 = 0 (the same on
every backend: fixed tilt, both axes free, any tilt per setup); a fixture on the turntable sits at that place on the
faceplate and moves with it.

  enclosure Station.enclosure bodies (studio.enclosure, owner plan 2026-12-05): fence, wall, roof, riser, tool rack,
            extraction hood and duct, dress-pack zone, splash wall, sump, load station; boxes, planes (as slabs),
            meshes, capsules, fence panels in the robot base frame. Each keeps its own clearance_mm from every moving
            body: a pair margin of the cell (robot.Cell.obstacle_clearance_mm), so the sampled and the swept checks
            keep it. Links named "encl_...".
            Without a positioner or a table driven as E1, the carrier is read from the scene graph (table_link,
            carrier): on a turntable with no external axis (turned by the operator or through I/O) the fixture rides
            on the part link; a table kind with no one carrier link is refused (ValueError).

Fail closed (owner decision 2026-12-06): when prepare() reports errors the cell gives no verdict and no certificate.
prepare() leaves them on the cell (Cell.scene_errors) and every robot.Cell check raises SceneError while they stand;
callers stop on them (refuse()) or report them, never a clear result. Warnings are printed and the work goes on.

The robot's base link and these obstacles, the part and a fixed turntable are all static, and Bullet checks only pairs
with a moving link. static_check() therefore tests the robot's static links against every fixed obstacle once, when
the cell is set up (the robot standing on the floor or on its riser excepted).

prepare(backend, station) puts the station's body clearances on the cell, does both and returns (errors, warnings);
it is idempotent per backend and station. Call it wherever a collision backend is built for a station:
studio.program._expand, worker.tasks, studio.app, studio.api.
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

OBSTACLE_PREFIXES = ("table", "floor", "fixture_", "encl_")


class FixtureMeshMissing(FileNotFoundError, RuntimeError):     # RuntimeError: the certs side's type (merge)
    """A fixture's mesh file is missing or holds no mesh: Tesseract would add an empty fixture and every check would pass
    through it, so the cell is not built. code FIXTURE_MESH_MISSING; place = the fixture entry of the station."""
    code = "FIXTURE_MESH_MISSING"

    def __init__(self, path, fixture: str, why: str = "is missing"):
        # "no geometry": the certs side's words for the same refusal (merge 2026-12-07), kept with the typed code
        super().__init__("fixture {}: the mesh file {} {} (no geometry): it cannot be collision geometry".format(
            fixture, path, why))
        self.path, self.fixture = str(path), str(fixture)
        self.place = ("station", {"name": "fixtures", "fixture": str(fixture)})


class SceneError(RuntimeError):
    """The station's cell has set-up errors (prepare): no collision verdict and no certificate comes from it."""


def refuse(errors) -> None:
    """Raise SceneError when prepare() reported errors (fail closed: never a clear verdict from such a cell)."""
    errors = [str(e) for e in (errors or [])]
    if errors:
        raise SceneError("the station's collision cell has {} set-up error(s), so it gives no collision verdict and "
                         "no certificate: {}".format(len(errors), "; ".join(errors)))


def _frame_mm(o) -> np.ndarray:
    from .endeffector import frame
    return frame(o or {"xyz": [0, 0, 0], "rpy": [0, 0, 0]})


def scene_frame(station) -> np.ndarray:
    """The work frame of the station's table and fixtures (4x4, m, robot base frame): Station.work_frame(), or on a
    positioner station the faceplate at E1 = E2 = 0 of the positioner at its pose."""
    pos = getattr(station, "positioner", None)
    if not pos:
        return station.work_frame()
    from . import positioner as pz
    W = pz.pose_matrix(pos.get("pose")) @ pz.faceplate_frame(pz.load(pos["model"]), 0.0, 0.0)
    return _mm_to_m(W)


def station_obstacles(station) -> Tuple[List[dict], List[str]]:
    """([{"name", "box": (x, y, z) m or None, "mesh": path or None, "scale": file units to m, "T": 4x4 m (robot
    base frame), "T_work": 4x4 m (work frame), "parent": "world" or "turntable", "touches_part": bool}], warnings)."""
    from .studio import program
    W = scene_frame(station)
    out, warn = [], []
    tt = getattr(station, "turntable", None) or getattr(station, "positioner", None)   # the stone stands on it
    table = getattr(station, "table", None)
    s = getattr(station, "stock", None)
    if table:
        T = W @ _mm_to_m(_frame_mm(table.get("origin")))
        out.append({"name": "table", "box": tuple(float(v) / 1000 for v in table["size_mm"]), "mesh": None,
                    "T": T, "parent": "world", "touches_part": True})
    elif not tt and isinstance(s, dict) and all(k in s for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")):
        top = float(s["zmin"]) - float(program.BELOW_STOCK_MM)
        th = float(s["zmax"]) - float(s["zmin"])
        if th > 0:
            c = np.eye(4)
            c[:3, 3] = [(s["xmin"] + s["xmax"]) / 2, (s["ymin"] + s["ymax"]) / 2, top - th / 2]
            out.append({"name": "table", "box": ((s["xmax"] - s["xmin"]) / 1000, (s["ymax"] - s["ymin"]) / 1000,
                                                 th / 1000), "mesh": None, "T": W @ _mm_to_m(c), "parent": "world",
                        "touches_part": True})
            warn.append("WARNING: table modelled as the stock footprint, top {:g} mm under the stock bottom (the "
                        "through-cut bed); state Station.table for its real size".format(program.BELOW_STOCK_MM))
    elif not tt:
        warn.append("WARNING: no table modelled (no turntable, no stock box, no Station.table): contact with the "
                    "table is not checked")
    fz = getattr(station, "floor_z_mm", None)
    if fz is not None:
        from .endeffector import reach_bound_mm
        R = (reach_bound_mm(station.robot) or 3000.0) / 1000.0
        T = np.eye(4)
        T[:3, 3] = [0.0, 0.0, float(fz) / 1000 - R / 2]
        out.append({"name": "floor", "box": (4 * R, 4 * R, R), "mesh": None, "T": T, "parent": "world",
                    "touches_part": True})
    for k, f in enumerate(getattr(station, "fixtures", None) or []):
        name = "fixture_" + "".join(ch if ch.isalnum() else "_" for ch in str(f.get("name") or k))
        L = _mm_to_m(_frame_mm(f.get("origin")))
        box = tuple(float(v) / 1000 for v in f["size_mm"]) if f.get("size_mm") else None
        if box is None and not f.get("mesh"):
            warn.append("WARNING: fixture {} has neither size_mm nor mesh: not collision geometry".format(name))
            continue
        mount = f.get("mounted_on")
        if mount is not None and mount not in MOUNTS:
            raise ValueError("fixture {}: mounted_on {!r} is not known; the one mount is \"plate\" (clamped to the "
                             "turntable plate it rides on)".format(name, mount))
        if mount == "plate" and not f.get("on_turntable"):
            raise ValueError("fixture {}: mounted_on \"plate\" needs on_turntable true (it rides on the plate it is "
                             "clamped to)".format(name))
        out.append({"name": name, "box": box, "mesh": f.get("mesh"), "scale": float(f.get("scale", 1.0)) / 1000,
                    "T": W @ L, "T_work": L, "parent": "turntable" if f.get("on_turntable") else "world",
                    "touches_part": bool(f.get("touches_part", True)), "mounted_on": mount})
    if getattr(station, "enclosure", None):
        from .studio import enclosure
        out += enclosure.settings(station)["obstacles"]    # bodies with an error are left out (the plan refuses)
    return out, warn


# fixture "mounted_on" values: "plate" = clamped to the turntable plate it rides on. Its contact with that plate (the
# moving table link) is allowed, that pair only. Any other fixture overlapping that plate is an error naming it.
MOUNTS = ("plate",)


def _mm_to_m(T) -> np.ndarray:
    T = np.asarray(T, float).copy()
    T[:3, 3] /= 1000.0
    return T


def _mesh_vertices(g):
    try:
        return g.getVertices()
    except Exception:  # noqa: BLE001 - a geometry without vertices counts as none
        return []


def _add(cell, ob: dict, parent_link: str, rel: np.ndarray):
    """Add obstacle `ob` as a link fixed to `parent_link` at `rel` (4x4, m, in the parent link's frame)."""
    from tesseract_robotics.tesseract_environment import AddLinkCommand
    from tesseract_robotics.tesseract_geometry import Box, Capsule, createMeshFromPath
    from tesseract_robotics.tesseract_scene_graph import Collision, Joint, JointType_FIXED, Link, Visual
    from .robot import _iso, geometry_fault, is_binary_stl, stl_fault
    lk = Link(ob["name"])
    file_checked = False
    if ob["box"] is not None:
        geoms = [Box(*ob["box"])]                        # a size 0 or less is refused below (geometry_fault)
    elif ob.get("capsule") is not None:
        geoms = [Capsule(*ob["capsule"])]                # a size 0 or less is refused below (geometry_fault)
    else:
        sc = float(ob.get("scale", 0.001))
        if not os.path.isfile(str(ob["mesh"])):        # Tesseract would load an empty fixture: refused
            raise FixtureMeshMissing(ob["mesh"], ob["name"])
        if not (math.isfinite(sc) and sc > 0):
            # a negative scale mirrors the mesh (its faces turn inside out), 0 shrinks it to a point (certs round 9
            # audit, S2): refused, as a box of size 0 or less
            raise RuntimeError("fixture {}: mesh scale {!r} must be finite and over 0".format(ob["name"],
                                                                                         ob.get("scale")))
        bad = stl_fault(ob["mesh"], sc)                  # every vertex of a binary STL, read with numpy
        file_checked = is_binary_stl(ob["mesh"])
        if bad:
            raise RuntimeError("fixture {}: unsound collision geometry in {}: {}".format(ob["name"], ob["mesh"], bad))
        ms = createMeshFromPath(str(ob["mesh"]), np.array([sc, sc, sc]))
        geoms = [ms[i] for i in range(len(ms))]
        if not geoms or not any(len(_mesh_vertices(g)) for g in geoms):
            # Tesseract gives no mesh, and no error, for a missing or unreadable file: never a link that collides with
            # nothing (certs audit of 2026-12-06, round 7)
            raise FixtureMeshMissing(ob["mesh"], ob["name"], "holds no mesh")
    # every element sound (finite, a size over 0, vertices not on one line): never a link that collides with nothing
    # or wrongly (audit of 2026-12-06 round 8; the check above alone let a mesh with some vertices pass)
    bad = geometry_fault(geoms, file_checked)
    if bad:
        raise RuntimeError("fixture {}: unsound collision geometry: {}".format(ob["name"], bad))
    for g in geoms:
        c, v = Collision(), Visual()
        c.geometry, v.geometry = g, g
        lk.collision.push_back(c)
        lk.visual.push_back(v)
    j = Joint(ob["name"] + "_joint")
    j.parent_link_name = parent_link
    j.child_link_name = ob["name"]
    j.type = JointType_FIXED
    j.parent_to_joint_origin_transform = _iso(rel)
    if not cell.env.applyCommand(AddLinkCommand(lk, j)):
        raise RuntimeError("could not add obstacle " + ob["name"])
    cell.obstacles.append(ob["name"])
    cell._mgr = None


def _mesh_hash(path) -> Optional[str]:
    """SHA-256 of a fixture mesh file's contents, read on every call (a cache keyed by size and mtime kept a mesh
    rewritten in place with both unchanged: audit of 2026-12-06), None when it cannot be read."""
    import hashlib
    if not path:
        return None
    h = hashlib.sha256()
    try:
        with open(str(path), "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()


def _scene_key(obs, station, cell, carrier) -> str:
    """Everything that shapes the obstacles apply() adds: each obstacle as added (name, box, mesh path and content
    hash, scale, pose, parent, touches_part), each fixture entry as stated (every field: a new one counts too), whether
    the part is there (its allowed pairs), the cell's external axes, the carrier link a turntable fixture rides on and
    its rest pose, and the obstacle links the cell holds with their parent links. A changed fixture, an axis added or a
    carrier renamed after prepare never reuses the old scene (audits of 2026-12-06)."""
    names = {str(n) for n in cell.env.getLinkNames()}
    rows = [[o["name"], o["box"], str(o["mesh"]), _mesh_hash(o["mesh"]), o.get("scale"),
             np.round(o["T"], 9).tolist(), o["parent"], bool(o["touches_part"])] for o in obs]
    fx = json.dumps(list(getattr(station, "fixtures", None) or []), sort_keys=True, default=str)
    sg = cell.env.getSceneGraph()
    held = []
    for n in sorted(n for n in names if n.startswith(OBSTACLE_PREFIXES)):
        inb = sg.getInboundJoints(n)
        held.append([n, str(inb[0].parent_link_name) if len(inb) else None])
    ext = [str(j) for j in (getattr(cell, "ext_joints", None) or [])]
    car = None if carrier is None else [carrier[0], np.round(carrier[1], 9).tolist()]
    return json.dumps([rows, fx, "part" in names, ext, car, held], default=str)


def table_link(cell) -> Optional[str]:
    """The moving link that carries the part on this cell, which a fixture with on_turntable rides on: read from the
    scene graph, not from a link name. The nearest link above the part that an external axis moves (the turn plate of
    a two-axis positioner, turntable_e1_link of a one-axis table); without a part, the one external-axis link no other
    external axis hangs under (the leaf of the chain). None when the cell has no external axis (a fixed table stands
    still: the fixture stays on the world). Raises ValueError when the carrier is not one link (axes that branch, or
    a part on no external axis while the cell has some): that table kind is not known here. Without a part only a
    turning axis (revolute, continuous) can be the table: a slide (a rail) carries the robot or a carriage, never a
    turn plate, so a cell whose axes are all slides is refused. Two-axis positioner cells with their faceplate frame
    are built on dev/positioner (cellscene turn_link); the merge keeps this rule."""
    ext = [str(j) for j in (getattr(cell, "ext_joints", None) or [])]
    if not ext:
        return None
    from tesseract_robotics.tesseract_scene_graph import JointType_CONTINUOUS, JointType_REVOLUTE
    sg = cell.env.getSceneGraph()
    moved = {str(sg.getJoint(j).child_link_name) for j in ext}
    turning = {str(sg.getJoint(j).child_link_name) for j in ext
               if int(sg.getJoint(j).type) in (int(JointType_REVOLUTE), int(JointType_CONTINUOUS))}

    def above(link):
        out, cur = [], link
        while True:
            inb = sg.getInboundJoints(cur)
            if not len(inb):
                return out
            cur = str(inb[0].parent_link_name)
            out.append(cur)
    names = {str(n) for n in cell.env.getLinkNames()}
    if "part" in names:
        up = [a for a in above("part") if a in moved]
        if up:
            return up[0]
        raise ValueError("on_turntable: the part rides on no external axis of this cell ({}), so no table link "
                         "carries it; this table kind is not known".format(", ".join(ext)))
    if not turning:
        raise ValueError("on_turntable: the external axes of this cell ({}) are all slides, which carry no turn plate, "
                         "and no part says which link carries the table; this table kind is not known".format(
                             ", ".join(ext)))
    leaves = sorted(c for c in turning if not any(c in above(o) for o in turning if o != c))
    if len(leaves) != 1:
        raise ValueError("on_turntable: the external axes of this cell ({}) end in {} links ({}), not one table "
                         "plate; this table kind is not known".format(", ".join(ext), len(leaves), ", ".join(leaves)))
    return leaves[0]


def carrier(backend, station, obs) -> Optional[Tuple[str, np.ndarray]]:
    """(link, its pose at rest) a fixture with on_turntable rides on, or None (no such fixture, or no turntable and no
    external axis: a fixed table stands still, the fixture stays on the world). With an external axis: table_link, at
    every axis 0. A turntable with no external axis (the operator or I/O turns it; the backend places the part at
    each setup's angle, planner.CellBackend.place_part): the part link, at the table's angle 0 (the part at the work
    origin, no turn), so the fixture turns with the part. Raises ValueError for a table kind it cannot carry: there
    no part (nothing turns with the table), or a part placed other than turned about z at the work origin."""
    if not any(o["parent"] == "turntable" for o in obs):
        return None
    cell = backend.cell
    if getattr(cell, "ext_joints", None):
        link = table_link(cell)
        ext = [str(j) for j in cell.ext_joints]
        s0 = cell.env.getState(ext, np.zeros(len(ext)))         # held: a temporary state's map is freed at once
        return link, np.asarray(s0.link_transforms[link].matrix(), dtype=float).copy()
    if not getattr(station, "turntable", None):
        return None
    names = {str(n) for n in cell.env.getLinkNames()}
    if "part" not in names:
        raise ValueError("on_turntable: the turntable has no external axis (it is turned at each setup) and the cell "
                         "has no part to turn with it, so a fixture on it has no place at the table's angle; this "
                         "table kind is not known (load the part, or mount the fixture on the world)")
    st = cell.env.getState()
    T = np.asarray(st.link_transforms["part"].matrix(), dtype=float).copy()
    W = np.asarray(station.work_frame(), dtype=float)
    P = np.eye(4)
    P[:3, 3] = W[:3, 3]                                       # place_part(work, 0): the work origin, m
    if not (np.allclose(T[:3, 3], P[:3, 3], atol=1e-9) and np.allclose(T[2, :3], [0.0, 0.0, 1.0], atol=1e-9)):
        raise ValueError("on_turntable: the part is not placed as turned about z at the work origin, so the turntable "
                         "angle it stands at is not known; this table kind is not known")
    return "part", P


def _full_key(obs, station, cell, car) -> str:
    """_scene_key (certs) with what the enclosure and positioner sides add to an obstacle: its file's SHA-256
    (studio.program.file_sha256, a missing file never matches), its capsule, its own clearance and mounted_on."""
    from .studio.program import file_sha256
    extra = [[o["name"], file_sha256(o["mesh"]) if o.get("mesh") else None, o.get("mounted_on"), o.get("capsule"),
              o.get("clearance_mm")] for o in obs]
    return json.dumps([_scene_key(obs, station, cell, car), extra], default=str)


def forget_scene(cell) -> None:
    """Drop the scene key, the static check's key and every warm contact manager of the cell: the next prepare
    rebuilds the obstacles and checks them again, and no manager of a half built scene answers."""
    cell._scene_key = None
    cell._static_checked = None
    drop = getattr(cell, "drop_contact_managers", None)
    if drop is not None:
        drop()
    else:
        cell._mgr = None


def apply(backend, station) -> List[str]:
    """Add the station's fixed obstacles to the backend's cell (once per backend and station). Returns warnings."""
    cell = getattr(backend, "cell", None)
    if cell is None:
        return []
    obs, warn = station_obstacles(station)
    # the link a fixture on the turntable rides on (refused before the old scene is taken down); a positioner's
    # fixtures ride its turn link at the faceplate (positioner_info, below)
    info = getattr(backend, "positioner_info", None)
    car = None if info else carrier(backend, station, obs)
    key = _full_key(obs, station, cell, car)
    if getattr(cell, "_scene_key", None) == key:
        return warn
    # the scene is taken down from here: no key stands until it is built in full (audit of 2026-12-06 round 8: a
    # failure half way kept the old key, so a later prepare with the old station matched it and kept the half scene)
    forget_scene(cell)
    # the enclosure bodies' own clearances (pair margins of every contact manager built after this)
    if hasattr(cell, "obstacle_clearance_mm"):
        cell.obstacle_clearance_mm = {o["name"]: float(o["clearance_mm"]) for o in obs
                                      if o.get("clearance_mm") is not None}
    from tesseract_robotics.tesseract_environment import RemoveLinkCommand
    names = {str(n) for n in cell.env.getLinkNames()}
    for n in list(names):
        if n.startswith(OBSTACLE_PREFIXES):
            cell.env.applyCommand(RemoveLinkCommand(n))
            if n in cell.obstacles:
                cell.obstacles.remove(n)
    names = {str(n) for n in cell.env.getLinkNames()}
    cell.obstacles[:] = [n for n in cell.obstacles if n in names]    # links removed with a carrier are gone
    cell._plate_fixtures = {}                    # fixture on a moving table link -> (that link, mounted_on)
    for ob in obs:
        plate = None
        if ob["parent"] == "turntable" and info:
            # the turn link of the positioner (E1 and E2 move it): the fixture at its work-frame place on the faceplate
            # (faceplate_m is the faceplate in the turn link frame), so it tilts and turns with the stone
            plate = info["turn_link"]
            _add(cell, ob, plate, np.asarray(info["faceplate_m"], dtype=float) @ ob["T_work"])
        elif ob["parent"] == "turntable" and car is not None:
            # the fixture's pose T is its place at rest (every external axis 0, the table at angle 0): it rides on the
            # carrier link at that offset (certs: read from the scene graph). On a plate its contact with the plate is
            # allowed only when declared "mounted_on": "plate" (positioner rule; an undeclared overlap is an error)
            _add(cell, ob, car[0], np.linalg.inv(car[1]) @ ob["T"])
            if car[0] != "part":
                plate = car[0]
        else:
            _add(cell, ob, "world", ob["T"])
        if plate is not None:
            cell._plate_fixtures[ob["name"]] = (plate, ob.get("mounted_on"))
            if ob.get("mounted_on") == "plate":   # declared clamped to the plate: that one pair allowed, nothing else
                cell.allow_collision(ob["name"], plate, "mounted_on plate (declared in Station.fixtures)")
        if ob["touches_part"] and "part" in names:
            cell.allow_collision(ob["name"], "part", "the stone stands on it or is clamped by it")
    cell._mgr = None
    cell._scene_key = _full_key(obs, station, cell, car)         # the scene as it now stands (its obstacle links)
    return warn


def _robot_static_links(cell) -> List[str]:
    """Links of the robot that no joint of the arm moves (base_link), with collision geometry."""
    active = {str(n) for n in cell.env.getActiveLinkNames()}
    out = []
    for n in [str(x) for x in cell.env.getLinkNames()]:
        if n in active or n in cell.obstacles or n in ("world", "part") or n.startswith(("turntable", "wiresaw")):
            continue
        if len(cell.env.getLink(n).collision):
            out.append(n)
    return out


def static_check(backend) -> List[str]:
    """Errors for the robot's static links (its base) touching a fixed obstacle: the part, a fixed turntable, the
    table, a fixture. The robot standing on the floor is not an error."""
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    cell = getattr(backend, "cell", None)
    if cell is None:
        return []
    errs = _plate_overlaps(cell)
    robot = set(_robot_static_links(cell))
    if not robot:
        return errs
    fixed = [n for n in (cell.obstacles + ["turntable"]) if n != "floor" and not n.startswith("encl_riser")]
    names = [str(n) for n in cell.env.getLinkNames()]
    fixed = [n for n in fixed if n in names]
    if not fixed:
        return errs
    return errs + _robot_touches(cell, robot, fixed)


def _plate_overlaps(cell) -> List[str]:
    """Errors for a fixture riding on a turntable plate that overlaps that plate without "mounted_on": "plate" (they move
    together, so the overlap would be a contact on every check). A mounted fixture's pair is allowed (not reported)."""
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    pf = {k: v for k, v in (getattr(cell, "_plate_fixtures", None) or {}).items() if v[1] != "plate"}
    if not pf:
        return []
    # the set-up's own check reads the raw environment: the guarded one refuses while a prepare is in progress. Touching
    # the plate is a contact too (robot.TOUCH_TOL_MM; orchestrator decision 2026-12-07: a fixture may touch its plate
    # only when declared "mounted_on": "plate"), so a fixture standing on the plate undeclared is a set-up error here
    # rather than a contact on every check
    from tesseract_robotics.tesseract_common import CollisionMarginData
    from .robot import TOUCH_TOL_M
    mgr = getattr(cell, "_tenv", cell.env).getDiscreteContactManager()
    mgr.setCollisionMarginData(CollisionMarginData(TOUCH_TOL_M))
    mgr.setActiveCollisionObjects(sorted(pf))
    st = cell.env.getState()                     # kept alive while its transforms are used
    mgr.setCollisionObjectsTransform(st.link_transforms)
    res = ContactResultMap()
    mgr.contactTest(res, ContactRequest(ContactTestType_ALL))
    vec = ContactResultVector()
    res.flattenMoveResults(vec)
    out = set()
    for i in range(len(vec)):
        a, b = str(vec[i].link_names[0]), str(vec[i].link_names[1])
        for fx, other in ((a, b), (b, a)):
            if fx in pf and other == pf[fx][0]:
                deep = -1000.0 * float(vec[i].distance)
                out.add("fixture {} {} the turntable plate ({}){}: it is a contact on every check. Declare "
                        "\"mounted_on\": \"plate\" for a fixture clamped into or standing on the plate, or move it "
                        "clear of the plate".format(
                            fx, "overlaps" if deep > 0 else "touches", other,
                            " by {:.1f} mm".format(deep) if deep > 0 else
                            " (gap {:.3f} mm, within the touch tolerance)".format(-deep)))
    return sorted(out)


def _robot_touches(cell, robot, fixed) -> List[str]:
    from tesseract_robotics.tesseract_collision import (ContactRequest, ContactResultMap, ContactResultVector,
                                                        ContactTestType_ALL)
    from tesseract_robotics.tesseract_common import CollisionMarginData
    from .robot import TOUCH_TOL_M
    # the set-up's own check reads the raw environment: the guarded one refuses while a prepare is in progress
    mgr = getattr(cell, "_tenv", cell.env).getDiscreteContactManager()
    mgr.setActiveCollisionObjects(sorted(robot))          # the base checked against everything, once
    # each pair at its body clearance plus the touch tolerance, as every other check (Cell.margin_data): the base is
    # an arm link and keeps the arm clearance (touch-is-hit audit, S2: a fixture 5 mm from base_link with arm-pedestal
    # 30 mm passed set-up); touching is a hit (robot.TOUCH_TOL_MM)
    md = CollisionMarginData(TOUCH_TOL_M)
    gap = {}
    for r in robot:
        for o in fixed:
            gap[(r, o)] = float(cell.pair_gap_mm(r, o)) if hasattr(cell, "pair_gap_mm") else 0.0
            if gap[(r, o)] > 0:
                md.setCollisionMargin(r, o, gap[(r, o)] / 1000.0 + TOUCH_TOL_M)
    mgr.setCollisionMarginData(md)
    st = cell.env.getState()
    mgr.setCollisionObjectsTransform(st.link_transforms)
    res = ContactResultMap()
    mgr.contactTest(res, ContactRequest(ContactTestType_ALL))
    vec = ContactResultVector()
    res.flattenMoveResults(vec)
    errs = set()
    for i in range(len(vec)):
        a, b = str(vec[i].link_names[0]), str(vec[i].link_names[1])
        if a in robot and b in fixed or b in robot and a in fixed:
            r, o = (a, b) if a in robot else (b, a)
            d = 1000.0 * float(vec[i].distance)
            g = gap.get((r, o), 0.0)
            if d < 0:
                errs.add("the robot's {} touches the fixed {} ({:.1f} mm deep): the station places it into the robot "
                         "base".format(r, o, -d))
            else:
                errs.add("the robot's {} is {:.3f} mm from the fixed {}, at or under its clearance {:g} mm plus the "
                         "touch tolerance: the station places it against the robot base".format(r, d, o, g))
    return sorted(errs)


def prepare(backend, station) -> Tuple[List[str], List[str]]:
    """The station's body clearances on the cell (studio.stock_guard.apply_clearance, as every planned step sets
    them), apply(), then static_check(): (errors, warnings). A backend without a cell (numpy IK) gives nothing. Every
    cell built for a station (the parent's, a worker's, the jog check's, the scan's) is set up by this one call, so
    none of them checks a pose without the clearances the planner keeps (audit of 2026-12-05)."""
    if getattr(backend, "cell", None) is None or not getattr(backend, "checks_collision", True):
        return [], []
    cell = backend.cell
    # the cell refuses every check and every contact manager from here until this prepare completes: one that stops
    # half way (an exception, an interrupt) leaves it refused (audit of 2026-12-06 round 7: KeyboardInterrupt left a
    # stripped cell answering clear)
    cell._preparing = True
    try:
        from .studio import stock_guard
        stock_guard.apply_clearance(backend, station, 0.0)
        warn = apply(backend, station)
        errs = _static_result(backend)
    except BaseException as e:
        # any failure of the set-up (a body clearance it cannot read, a refused table kind, a mesh with no geometry,
        # a failed command, an interrupt): the cell stays refused (fail closed)
        cell._setup_errors = ["the cell could not be set up for the station: {}: {}".format(type(e).__name__, e)]
        cell.scene_errors = list(cell._setup_errors)
        # and the next prepare builds everything again, whatever station it has (audit of 2026-12-06 round 8)
        forget_scene(cell)
        raise
    cell._setup_errors = []
    # fail closed (owner decision 2026-12-06): while errors stand every check of this cell raises SceneError
    cell.scene_errors = list(errs)
    cell._preparing = False
    return list(errs), warn


def _static_key(cell) -> str:
    """The scene key and where every fixed body static_check reads stands now (the obstacles, a fixed turntable,
    the part): a body moved since the last check (a fixture riding on the part that place_part turned) is checked
    again (audit of 2026-12-06 round 6: a clamp turned 200 mm into base_link kept the old result)."""
    names = {str(n) for n in cell.env.getLinkNames()}
    st = cell.env.getState()
    poses = [[n, np.round(np.asarray(st.link_transforms[n].matrix(), dtype=float), 9).tolist()]
             for n in sorted(set(cell.obstacles + ["turntable", "part"]) & names)]
    # the clearances too: static_check keeps each pair at its body clearance
    gaps = [sorted([list(k), v] for k, v in dict(getattr(cell, "body_clearance", {}) or {}).items()),
            sorted(dict(getattr(cell, "stock_extra_mm", {}) or {}).items())]
    return json.dumps([getattr(cell, "_scene_key", None), poses, gaps])


def _static_result(backend) -> List[str]:
    """static_check's errors for the scene as it stands, run again only when _static_key changed."""
    cell = backend.cell
    key = _static_key(cell)
    if getattr(cell, "_static_checked", None) != key:
        cell._static_errors = static_check(backend)
        cell._static_checked = key
    return list(cell._static_errors)


def recheck(backend) -> List[str]:
    """After the part was placed again (planner.CellBackend.place_part, a setup's table angle): when an obstacle
    rides on the part (a fixture on an operator or I/O turntable), the robot base is checked against it at the new
    place and the cell's scene_errors follow (a clamp turned into the base refuses every check; turned out again,
    the cell answers). The part itself counts too: an asymmetric part turned into the base refuses (audit of
    2026-12-06 round 7). A cell never prepared, or with no part obstacle and nothing riding on it, is left as it is;
    set-up errors of a failed prepare stay."""
    cell = getattr(backend, "cell", None)
    if cell is None or getattr(cell, "_scene_key", None) is None:
        return list(getattr(cell, "scene_errors", []) or [])
    sg = cell.env.getSceneGraph()
    names = {str(n) for n in cell.env.getLinkNames()}

    def rides(n):
        inb = sg.getInboundJoints(n)
        return len(inb) and str(inb[0].parent_link_name) == "part"
    if not ("part" in names and "part" in cell.obstacles) and \
            not any(rides(n) for n in cell.obstacles if n in names):
        return list(cell.scene_errors)
    errs = _static_result(backend)
    cell.scene_errors = list(getattr(cell, "_setup_errors", []) or []) + errs
    return list(cell.scene_errors)
