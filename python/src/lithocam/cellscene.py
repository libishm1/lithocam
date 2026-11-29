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
            the stone); everything else against them is checked.

The robot's base link and these obstacles, the part and a fixed turntable are all static, and Bullet checks only pairs
with a moving link. static_check() therefore tests the robot's static links against every fixed obstacle once, when
the cell is set up (the robot standing on the floor excepted).

prepare(backend, station) does both and returns (errors, warnings); it is idempotent per backend and station. Call it
wherever a collision backend is built for a station: studio.program._expand, worker.tasks, studio.app, studio.api.
"""
from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

OBSTACLE_PREFIXES = ("table", "floor", "fixture_")


def _frame_mm(o) -> np.ndarray:
    from .endeffector import frame
    return frame(o or {"xyz": [0, 0, 0], "rpy": [0, 0, 0]})


def station_obstacles(station) -> Tuple[List[dict], List[str]]:
    """([{"name", "box": (x, y, z) m or None, "mesh": path or None, "scale": file units to m, "T": 4x4 m (robot
    base frame), "parent": "world" or "turntable", "touches_part": bool}], warnings)."""
    from .studio import program
    W = station.work_frame()
    out, warn = [], []
    tt = getattr(station, "turntable", None)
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
        T = W @ _mm_to_m(_frame_mm(f.get("origin")))
        box = tuple(float(v) / 1000 for v in f["size_mm"]) if f.get("size_mm") else None
        if box is None and not f.get("mesh"):
            warn.append("WARNING: fixture {} has neither size_mm nor mesh: not collision geometry".format(name))
            continue
        out.append({"name": name, "box": box, "mesh": f.get("mesh"), "scale": float(f.get("scale", 1.0)) / 1000,
                    "T": T, "parent": "turntable" if f.get("on_turntable") else "world",
                    "touches_part": bool(f.get("touches_part", True))})
    return out, warn


def _mm_to_m(T) -> np.ndarray:
    T = np.asarray(T, float).copy()
    T[:3, 3] /= 1000.0
    return T


def _add(cell, ob: dict, parent_link: str, parent_T: np.ndarray):
    from tesseract_robotics.tesseract_environment import AddLinkCommand
    from tesseract_robotics.tesseract_geometry import Box, createMeshFromPath
    from tesseract_robotics.tesseract_scene_graph import Collision, Joint, JointType_FIXED, Link, Visual
    from .robot import _iso
    lk = Link(ob["name"])
    if ob["box"] is not None:
        geoms = [Box(*ob["box"])]
    else:
        sc = float(ob.get("scale", 0.001))
        ms = createMeshFromPath(str(ob["mesh"]), np.array([sc, sc, sc]))
        geoms = [ms[i] for i in range(len(ms))]
    for g in geoms:
        c, v = Collision(), Visual()
        c.geometry, v.geometry = g, g
        lk.collision.push_back(c)
        lk.visual.push_back(v)
    j = Joint(ob["name"] + "_joint")
    j.parent_link_name = parent_link
    j.child_link_name = ob["name"]
    j.type = JointType_FIXED
    j.parent_to_joint_origin_transform = _iso(np.linalg.inv(parent_T) @ ob["T"])
    if not cell.env.applyCommand(AddLinkCommand(lk, j)):
        raise RuntimeError("could not add obstacle " + ob["name"])
    cell.obstacles.append(ob["name"])
    cell._mgr = None


def apply(backend, station) -> List[str]:
    """Add the station's fixed obstacles to the backend's cell (once per backend and station). Returns warnings."""
    cell = getattr(backend, "cell", None)
    if cell is None:
        return []
    obs, warn = station_obstacles(station)
    key = json.dumps([[o["name"], o["box"], str(o["mesh"]), np.round(o["T"], 9).tolist(), o["parent"]]
                      for o in obs])
    if getattr(cell, "_scene_key", None) == key:
        return warn
    from tesseract_robotics.tesseract_environment import RemoveLinkCommand
    names = {str(n) for n in cell.env.getLinkNames()}
    for n in list(names):
        if n.startswith(OBSTACLE_PREFIXES):
            cell.env.applyCommand(RemoveLinkCommand(n))
            if n in cell.obstacles:
                cell.obstacles.remove(n)
    names = {str(n) for n in cell.env.getLinkNames()}
    tt_link = next((n for n in names if n.endswith("_link") and n.startswith("turntable_e1")), None)
    for ob in obs:
        if ob["parent"] == "turntable" and tt_link is not None:
            from .robot import _iso  # noqa: F401
            # the E1 joint origin is the work frame at angle 0 (planner.CellBackend: add_rotary_table at work xyz)
            P = np.eye(4)
            P[:3, 3] = station.work_frame()[:3, 3]
            _add(cell, ob, tt_link, P)
        else:
            _add(cell, ob, "world", np.eye(4))
        if ob["touches_part"] and "part" in names:
            cell.allow_collision(ob["name"], "part", "the stone stands on it or is clamped by it")
    cell._mgr = None
    cell._scene_key = key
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
    robot = set(_robot_static_links(cell))
    if not robot:
        return []
    fixed = [n for n in (cell.obstacles + ["turntable"]) if n != "floor"]
    names = [str(n) for n in cell.env.getLinkNames()]
    fixed = [n for n in fixed if n in names]
    if not fixed:
        return []
    mgr = cell.env.getDiscreteContactManager()
    mgr.setActiveCollisionObjects(sorted(robot))          # the base checked against everything, once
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
            errs.add("the robot's {} touches the fixed {} ({:.1f} mm deep): the station places it into the robot "
                     "base".format(r, o, -1000.0 * float(vec[i].distance)))
    return sorted(errs)


def prepare(backend, station) -> Tuple[List[str], List[str]]:
    """apply() then static_check(): (errors, warnings). A backend without a cell (numpy IK) gives nothing."""
    if getattr(backend, "cell", None) is None or not getattr(backend, "checks_collision", True):
        return [], []
    warn = apply(backend, station)
    key = getattr(backend.cell, "_scene_key", None)
    if getattr(backend.cell, "_static_checked", None) == key:
        return list(getattr(backend.cell, "_static_errors", [])), warn
    errs = static_check(backend)
    backend.cell._static_checked = key
    backend.cell._static_errors = errs
    return errs, warn
