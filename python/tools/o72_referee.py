# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""O72 referee: the least distance between the rigid tool bodies (spindle, holder) at a posted roughing pose and the
stone left after the setup, from one trusted query: Tesseract's discrete contact manager (Bullet, the cell's own
manager plugin) on the stone as an octree of boxes.

Stone geometry. The tesseract-robotics 0.35 binding exposes tesseract_geometry.Octree but no constructor of the
octomap OcTree it needs ("No constructor defined"), so an Octree cannot be built from our voxels in Python. The
referee therefore builds the same object by hand: an octree of the voxel stone (a node fully stone becomes one box,
a mixed node is split in 8, an empty node is dropped), each leaf a tesseract_geometry.Box, all in one collision
object. That is what Tesseract's Octree with OctreeSubType_BOX hands to Bullet (one box per occupied leaf), so the
query is the same. A box is convex, so a body inside the stone reads a negative distance (penetration), which a
triangle mesh of the voxel surface would not give (Bullet reads the distance to the nearest triangle).

Voxel to box: every stone node of the stock grid (cell c) stands for the cube of side c centred on it. The
StockModel of the guard takes the ball of radius h = c sqrt(3) / 2 about the node instead, so the guard's stone is
up to h - c / 2 thicker than the referee's (resolution stated per row).

Run (offline, the recorded Rough run of 7faf38b):
    python tools/o72_referee.py [--setups 1,5] [--out D:/code_ws/outputs/2026-12-02/planner_math/o72_referee.json]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

STONE = "o72_stone"


# ------------------------------------------------------------------ the octree of a voxel grid (pure numpy)
def octree_boxes(mask: np.ndarray, origin, cell: float, min_leaf: int = 1) -> List[Tuple[np.ndarray, float]]:
    """Leaves of the octree of a boolean grid: [(centre (3,) mm, side mm)], cubes whose union is exactly the union of
    the cubes of side `cell` about the True nodes (node i at origin + i cell). A node block fully True is one cube;
    a mixed block is split in 8; an empty one is dropped. min_leaf > 1 is not used (exact leaves only)."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    n = 1
    while n < max(m.shape):
        n *= 2
    pad = np.zeros((n, n, n), bool)
    pad[:m.shape[0], :m.shape[1], :m.shape[2]] = m
    # summed-volume table: the count of True nodes in any block in O(1)
    S = np.zeros((n + 1, n + 1, n + 1), np.int64)
    S[1:, 1:, 1:] = pad.cumsum(0).cumsum(1).cumsum(2)

    def count(i, j, k, s):
        a, b, c = i + s, j + s, k + s
        return int(S[a, b, c] - S[i, b, c] - S[a, j, c] - S[a, b, k] + S[i, j, c] + S[i, b, k] + S[a, j, k]
                   - S[i, j, k])

    o = np.asarray(origin, float)
    out = []
    stack = [(0, 0, 0, n)]
    while stack:
        i, j, k, s = stack.pop()
        cnt = count(i, j, k, s)
        if cnt == 0:
            continue
        if cnt == s * s * s:
            ctr = o + (np.array([i, j, k], float) + (s - 1) / 2.0) * cell
            out.append((ctr, s * float(cell)))
            continue
        h = s // 2
        for di in (0, h):
            for dj in (0, h):
                for dk in (0, h):
                    stack.append((i + di, j + dj, k + dk, h))
    return out


# ------------------------------------------------------------------ the Tesseract query
def _iso(T):
    from tesseract_robotics.tesseract_common import Isometry3d
    return Isometry3d(np.asarray(T, dtype=np.float64))


def empty_manager():
    """A Bullet discrete contact manager of an environment with one empty link (the Tesseract plugin the cells use)."""
    from tesseract_robotics.tesseract_common import GeneralResourceLocator
    from tesseract_robotics.tesseract_environment import Environment
    from lithocam import robot as _robot
    _robot._ensure_resource_path()            # package://cells/... (the cells' contact manager plugin file)
    urdf = ('<?xml version="1.0"?><robot name="o72" xmlns:tesseract="http://ros.org/wiki/tesseract" '
            'tesseract:make_convex="false"><link name="base_link"/><link name="o72_anchor"/><joint name="o72_fixed" '
            'type="fixed"><parent link="base_link"/><child link="o72_anchor"/></joint></robot>')
    srdf = ('<?xml version="1.0"?><robot name="o72"><contact_managers_plugin_config '
            'filename="package://cells/contact_manager_plugins.yaml"/></robot>')
    env = Environment()
    if not env.init(urdf, srdf, GeneralResourceLocator()):
        raise RuntimeError("cannot build the empty referee environment")
    return env.getDiscreteContactManager(), env


def min_distance(manager, bodies: Sequence[Tuple[str, object, np.ndarray]], boxes, stone_pose_mm: np.ndarray,
                 band_mm: float = 200.0) -> Dict[str, float]:
    """Least signed distance (mm, negative = penetration) from each tool body to the stone boxes, by the manager's
    contactTest. bodies: [(name, tesseract geometry in metres, world pose 4x4 in metres)]; boxes: octree_boxes of
    the stone in the stone frame (mm); stone_pose_mm: the stone frame in the world (mm). A body farther than band_mm
    reads +inf (no contact pair within the margin)."""
    from tesseract_robotics import tesseract_collision as C
    from tesseract_robotics import tesseract_geometry as G
    from tesseract_robotics.tesseract_common import CollisionMarginData, VectorIsometry3d
    shapes = G.GeometriesConst() if hasattr(G, "GeometriesConst") else []
    poses = VectorIsometry3d()
    for c, s in boxes:
        shapes.append(G.Box(s / 1000.0, s / 1000.0, s / 1000.0))
        T = np.eye(4)
        T[:3, 3] = np.asarray(c, float) / 1000.0
        poses.append(_iso(T))
    names = []
    if len(boxes):
        manager.addCollisionObject(STONE, 0, shapes, poses, True)
        Ts = np.asarray(stone_pose_mm, float).copy()
        Ts[:3, 3] /= 1000.0
        manager.setCollisionObjectsTransform(STONE, _iso(Ts))
    for nm, geom, Tw in bodies:
        sh = G.GeometriesConst() if hasattr(G, "GeometriesConst") else []
        sh.append(geom)
        ps = VectorIsometry3d()
        ps.append(_iso(np.eye(4)))
        oname = "o72_body_" + nm
        manager.addCollisionObject(oname, 0, sh, ps, True)
        manager.setCollisionObjectsTransform(oname, _iso(Tw))
        names.append(oname)
    out = {nm: math.inf for nm, _, _ in bodies}
    if not len(boxes):
        return out
    from tesseract_robotics.tesseract_common import VectorString
    act = VectorString()
    for o in names:
        act.append(o)
    manager.setActiveCollisionObjects(act)
    manager.setCollisionMarginData(CollisionMarginData(band_mm / 1000.0))
    res = C.ContactResultMap()
    manager.contactTest(res, C.ContactRequest(C.ContactTestType_ALL))
    vec = C.ContactResultVector()
    res.flattenMoveResults(vec)
    for k in range(len(vec)):
        a, b = str(vec[k].link_names[0]), str(vec[k].link_names[1])
        if STONE not in (a, b):
            continue
        o = b if a == STONE else a
        if not o.startswith("o72_body_"):
            continue
        nm = o[len("o72_body_"):]
        out[nm] = min(out[nm], float(vec[k].distance) * 1000.0)
    for o in names + [STONE]:
        try:
            manager.removeCollisionObject(o)
        except Exception:  # noqa: BLE001
            pass
    return out


def stack_cylinders(stack, tip_mm, axis, names: Optional[Sequence[str]] = None):
    """The guard's tool stack (stock_guard.tool_stack rows (name, class, r, t0, t1) mm along the axis from the tip)
    as Tesseract cylinders in the world (metres): [(name, Cylinder, 4x4)]."""
    from tesseract_robotics import tesseract_geometry as G
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    x = np.cross(a, [1.0, 0, 0])
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(a, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(a, x)
    out = []
    for k, (nm, cls, r, t0, t1) in enumerate(stack):
        if names is not None and nm not in names:
            continue
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2] = x, y, a
        T[:3, 3] = (np.asarray(tip_mm, float) + a * 0.5 * (t0 + t1)) / 1000.0
        out.append(("{}:{}".format(k, nm), G.Cylinder(r / 1000.0, (t1 - t0) / 1000.0), T))
    return out


def column_rule(stone_pts: np.ndarray, tip, axis, stack, cell: float) -> Dict[str, float]:
    """The height-map holder rule of statue.rough_setup on a point set: per body (class holder / spindle / shank),
    the body's lowest face height t0 above the tip less the highest stone point within r + c / 2 of the axis (the
    rule's dilation by r / c + 0.5 pixels), along the axis. Positive = the rule calls it clear."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    v = np.asarray(stone_pts, float) - np.asarray(tip, float)
    t = v @ a
    lat = np.linalg.norm(v - t[:, None] * a, axis=1)
    out = {}
    for k, (nm, cls, r, t0, t1) in enumerate(stack):
        sel = lat <= r + 0.5 * cell
        top = float(t[sel].max()) if sel.any() else -math.inf
        out["{}:{}".format(k, nm)] = t0 - top
    return out


# ------------------------------------------------------------------ the recorded run
RUN = "D:/robot_ws/oss/lithocam_wt/planner10_runs/"
ST = RUN + "close_pack_plane20_7faf38b/round_06.lcs.json"      # the station of the recorded run (bench.json)
REC = RUN + "rough_pack_plane20_7faf38b/round_06.Rough.lcr.npz"


def run(setups: Sequence[int], out_path: Optional[str], crop_mm: float = 350.0):
    from lithocam.studio import api, planner, program, result as R, statue_ops as SO
    t0 = time.perf_counter()
    s = api.Session.open(ST)
    station, robot, part = s.station, s.robot, s.part
    tools = s._tool_map()
    prog = next(p for p in station.programs if p.name == "Rough")
    rough_steps = [i for i, st in enumerate(prog.steps) if st.kind == "statue_rough"]
    be = planner.make_backend(station, program.CELLS)
    from lithocam import cellscene             # table, floor, fixtures and clearances, as the planner's cell has
    serr, swarn = cellscene.prepare(be, station)
    print("cell: cellscene.prepare: {} errors, {} warnings".format(len(serr), len(swarn)), *(serr + swarn), sep="\n  ",
          flush=True)
    cellscene.refuse(serr)                     # fail closed: no verdict from a cell with set-up errors
    be.set_tool_mode("spindle")
    tool = tools["R20"]
    robot.tcp_offset = station.tool_tcp(tool)
    be.set_cutter(tool, 0.0, [], False)
    segs = R.load(REC).expansion.segments
    tris = part[0] if isinstance(part, (tuple, list)) else part
    from lithocam import statue as S
    mq = S.MeshQuery(*SO._mesh(tris)[1], 4.0)
    print("loaded {:.0f} s".format(time.perf_counter() - t0), flush=True)
    rows = []
    mgr, _env = empty_manager()
    for n in setups:
        p = dict(prog.steps[rough_steps[n]].params)
        gb, ga, why = SO.rough_guards(be, robot, station.work_frame(), np.eye(4), 0.0, station, part, tool, p)
        ss = [sg for sg in segs if sg.label.startswith("Rough R20 setup {} ".format(n + 1))]
        if ga is None or not ss:
            print("setup", n + 1, "no guard or no segments:", why)
            continue
        Q = np.concatenate([np.asarray(sg.q, float)[np.asarray(sg.feed, bool) & np.asarray(sg.ok, bool)]
                            for sg in ss])
        E = np.concatenate([np.asarray(sg.e1, float)[np.asarray(sg.feed, bool) & np.asarray(sg.ok, bool)]
                            for sg in ss])
        if not len(Q):
            continue
        # the stock values (the planner's leftover: <= 0 uncut, > 0 cleared or air) before and after the setup
        gp = {k: v for k, v in p.items() if k not in ("tool", SO.ROUGH_STONE_KEY, SO._stock_guard.REF_KEY)}
        su = SO.parse_setups(gp.get("setups", ""))
        ch = SO._rough_chain(tris, tool, station.stock, su, *[gp.get(k, d) for k, d in (
            ("stepdown", 10.0), ("stepover", 8.0), ("allowance", 2.0), ("cell", 0.0), ("spindle", ""),
            ("table_radius", 0.0), ("table_height", 40.0), ("clearance", 20.0), ("stock_cell", 0.0),
            ("facing_deg", 180.0), ("blank", ""))])
        idx = int(gp.get("index", 0))
        f_after = SO.rough_stock_at(ch, idx + 1)
        f_before = SO.rough_stock_at(ch, idx)
        f_blank = SO.rough_stock_at(ch, 0)
        model = ga.model
        stone = model.stone_all if hasattr(model, "stone_all") else model.stone
        tips, axes = ga._part_poses_many(robot.tcp_many(Q), E)
        mb, gmin, bb = ga.gaps_at(tips, axes)
        names = [x[0] for x in ga.stack]
        picks = [len(Q) - 1]                                   # the last posted cut
        order = np.argsort(mb)
        picks += [int(order[0])]                               # the worst
        clear = np.nonzero(mb >= 5.0)[0]
        if len(clear):
            picks.append(int(clear[-1]))                       # a control: the last cut the guard calls clear
        for kind, i in zip(("last", "worst", "control"), picks):
            tip, ax = tips[i], axes[i]
            # the voxel guard per body (gap less clearance; the body's balls, pad included)
            per = {}
            for k, (nm, cls, r, a0, a1) in enumerate(ga.stack):
                sel = ga._body == k
                P = tip[None, :] + ax[None, :] * ga._t[sel][:, None]
                nd = ga._r[sel] + ga._pad_of()[sel] + ga._need[sel]
                g = model.lower_bound(P, nd) - ga._r[sel] - ga._pad_of()[sel]
                per["{}:{}".format(k, nm)] = {"gap": float(g.min()), "need": float(ga._need[sel][0])}
            # the stone near the tool, cropped, as an octree of boxes (part frame)
            lo_t, hi_t = min(x[3] for x in ga.stack), max(x[4] for x in ga.stack)
            ends = np.array([tip + ax * lo_t, tip + ax * hi_t])
            rmax = max(x[2] for x in ga.stack)
            lo = np.floor((ends.min(0) - rmax - crop_mm - model.origin) / model.cell).astype(int)
            hi = np.ceil((ends.max(0) + rmax + crop_mm - model.origin) / model.cell).astype(int) + 1
            lo = np.maximum(lo, 0)
            hi = np.minimum(hi, model.shape)
            sub = stone[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            org = model.origin + lo * model.cell
            boxes = octree_boxes(sub, org, model.cell)
            bodies = stack_cylinders(ga.stack, tip, ax)
            tref = time.perf_counter()
            d = min_distance(mgr, bodies, boxes, np.eye(4))
            tref = time.perf_counter() - tref
            # the same query on the planner's uncut stone only (stock value < 0 after the setup): the nodes the
            # model adds as stone because their cleared distance bound is under h (0 <= f < h) left out
            fsub = f_after[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            d_uncut = min_distance(mgr, bodies, octree_boxes(fsub < 0, org, model.cell), np.eye(4))
            # the height-map holder rule on the same voxel stone (nodes of the crop)
            pts = org + np.argwhere(sub) * model.cell
            col = column_rule(pts, tip, ax, ga.stack, model.cell)
            # what the stone in contact is: the nodes inside each body cylinder, by their stock values
            skin = {}
            for k, (nm, cls, r, a0, a1) in enumerate(ga.stack):
                v = pts - tip
                t = v @ ax
                lat = np.linalg.norm(v - t[:, None] * ax, axis=1)
                ins = (lat <= r) & (t >= a0) & (t <= a1)
                if not ins.any():
                    continue
                ii = tuple((np.argwhere(sub)[ins] + lo).T)
                fa, fb, f0 = f_after[ii], f_before[ii], f_blank[ii]
                dd, _, fid, W = SO.guard_closest(mq, pts[ins], 400.0)
                okd = np.isfinite(dd) & (fid >= 0)
                dpart = None
                if okd.any():
                    sd = SO.guard_side(mq, pts[ins][okd], dd[okd], fid[okd], W[okd])
                    dpart = [round(float(np.min(sd)), 1), round(float(np.max(sd)), 1)]
                skin["{}:{}".format(k, nm)] = {
                    "nodes_inside": int(ins.sum()),
                    "uncut_after (f<0)": int((fa < 0).sum()),
                    "zero_after (f=0: cleared, not known swept)": int((fa == 0).sum()),
                    "small_after (0<f<h)": int(((fa > 0) & (fa < model.h)).sum()),
                    "in_blank (f0<0)": int((f0 < 0).sum()),
                    "stone_before_setup (fb<0)": int((fb < 0).sum()),
                    "part_signed_distance_min_max_mm": dpart,
                    "deepest_axial_mm": float(t[ins].max() - a0)}
            row = {"setup": n + 1, "kind": kind, "sample": int(i), "q_deg": np.degrees(Q[i]).round(2).tolist(),
                   "e_deg": round(float(np.degrees(E[i])), 2),
                   "voxel_guard_margin_mm": round(float(mb[i]), 1), "voxel_guard_body": names[bb[i]],
                   "voxel_guard_per_body": per, "heightmap_rule_mm": col, "tesseract_mm": d,
                   "tesseract_uncut_only_mm": d_uncut,
                   "stack": [[nm, cls, round(r, 1), round(a0, 1), round(a1, 1)] for nm, cls, r, a0, a1 in ga.stack],
                   "guard_ball_radius_mm": {"{}:{}".format(k, x[0]): round(float(ga._r[ga._body == k].max()), 1)
                                            for k, x in enumerate(ga.stack)},
                   "octree": {"leaf_mm": model.cell, "boxes": len(boxes), "guard_ball_h_mm": round(model.h, 2),
                              "query_s": round(tref, 2)},
                   "stone_inside": skin}
            rows.append(row)
            print(json.dumps(row), flush=True)
    if out_path:
        with open(out_path, "w") as fh:
            json.dump(rows, fh, indent=1, default=float)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--setups", default="1,5", help="roughing setups (1-based), comma separated")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    run([int(x) - 1 for x in a.setups.split(",")], a.out or None)


if __name__ == "__main__":
    main()
