# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Soundness and speed of the convex voxel-cell pieces of a closed mesh part (planner.mesh_collision_pieces) against
the same part as one triangle mesh, in a Tesseract cell (needs tesseract-robotics).

    python python/tools/bench_statue_pieces.py [--level 6] [--cell 25] [--samples 400] [--robot irb6700]

The part is a synthetic dense closed mesh: an icosphere (subdivision `level`; level 6 = 81,920 triangles, 7 =
327,680) displaced radially by bumps and folds, so it has concave folds narrower than a piece. Configurations come
from tool poses near the surface: a surface point, the axis within 70 deg of the normal, the tip from 40 mm inside to
150 mm outside along the axis, every IK branch. Each configuration is checked on both scenes (discrete), and each
pair of a configuration and a neighbour 2 deg per joint away (continuous). Soundness: no configuration or motion the
triangle mesh finds in contact is free on the pieces. Prints one JSON line with the counts and checks per second.
"""
import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "src"))


def icosphere(level: int):
    """Unit icosphere (closed, manifold), `level` midpoint subdivisions: 20 * 4^level triangles."""
    t = (1.0 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = np.array(V, float)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    F = np.array(F, np.int64)
    for _ in range(int(level)):
        E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        uE, inv = np.unique(E, axis=0, return_inverse=True)
        mid = V[uE[:, 0]] + V[uE[:, 1]]
        mid /= np.linalg.norm(mid, axis=1, keepdims=True)
        m = len(V) + inv.reshape(3, -1).T                    # midpoint of edges (01, 12, 20) per face
        V = np.vstack([V, mid])
        a, b, c = F[:, 0], F[:, 1], F[:, 2]
        F = np.vstack([np.c_[a, m[:, 0], m[:, 2]], np.c_[b, m[:, 1], m[:, 0]], np.c_[c, m[:, 2], m[:, 1]],
                       np.c_[m[:, 0], m[:, 1], m[:, 2]]])
    return V, F


def bumpy_part(level: int = 6, radius: float = 300.0, height: float = 700.0):
    """A closed star-shaped part standing on z = 0: the icosphere stretched to `height`, displaced radially by bumps
    and sharp folds (concave grooves a few cm wide)."""
    V, F = icosphere(level)
    th = np.arctan2(V[:, 1], V[:, 0])
    ph = np.arccos(np.clip(V[:, 2], -1, 1))
    r = 1.0 + 0.10 * np.sin(5 * th) * np.sin(3 * ph) - 0.12 * np.abs(np.sin(9 * th + 2 * ph)) ** 0.3 \
        + 0.04 * np.sin(23 * th) * np.sin(17 * ph)
    P = V * r[:, None]
    P[:, :2] *= radius
    P[:, 2] = (P[:, 2] - P[:, 2].min()) / np.ptp(P[:, 2]) * height
    return P, F


def write_stl(path, V, F):
    T = np.asarray(V, np.float32)[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, T
    with open(path, "wb") as f:
        f.write(b"lithocam bench part".ljust(80, b" "))
        f.write(np.uint32(len(F)).tobytes())
        f.write(rec.tobytes())


def configurations(be, station, V, F, n, seed=7):
    """Joint configurations of tool poses near the part surface (see the module text), and the tool tip of each."""
    from lithocam import statue as S
    from lithocam.studio import program
    rng = np.random.default_rng(seed)
    C, N, A = S.face_geometry(V, F)
    tcp = station.spindle_model().tcp(80.0)
    inv_tcp = np.linalg.inv(tcp)
    W = station.work_frame()
    out = []
    tries = 0
    while len(out) < n and tries < 40 * n:
        tries += 1
        k = rng.choice(len(F), p=A / A.sum())
        nrm = N[k] / np.linalg.norm(N[k])
        a = nrm + rng.normal(size=3) * 0.8
        a /= np.linalg.norm(a)
        if a @ nrm < math.cos(math.radians(70.0)):
            continue
        tip = C[k] + a * rng.uniform(-40.0, 150.0)
        T = program.tool_pose(W, tip, a, rng.uniform(0, 2 * math.pi)) @ inv_tcp
        for q in be.ik(T)[:2]:
            out.append(np.asarray(q, float))
    return out[:n]


def run(level=6, cell=25.0, samples=400, robot="irb6700", spindle="irb6700_example", work=(2.0, 0.0, 0.3),
        swept=True, verbose=True):
    from lithocam.studio import planner, program
    V, F = bumpy_part(level)
    t0 = time.perf_counter()
    pieces, info = planner.mesh_collision_pieces(V, F, cell)
    t_pieces = time.perf_counter() - t0
    res = {"triangles": int(len(F)), "pieces": info, "pieces_s": round(t_pieces, 2)}
    with tempfile.TemporaryDirectory() as d:
        stl = str(Path(d) / "part.stl")
        write_stl(stl, V, F)
        obj = str(Path(d) / "pieces.obj")
        planner._write_pieces_obj(obj, pieces)
        st = program.Station(robot=robot, work_xyz=list(work), spindle=spindle)
        raw = planner.CellBackend(robot, program.CELLS, st.spindle_model(), stl, st.work_frame())
        hul = planner.CellBackend(robot, program.CELLS, st.spindle_model(), obj, st.work_frame(), part_convex=True)
        for be in (raw, hul):
            be.set_tool_mode("spindle")                             # a cell with a wire bow: the spindle cuts
        Q = configurations(raw, st, V, F, samples)
        res["configurations"] = len(Q)
        hits = {}
        for name, be in (("mesh", raw), ("pieces", hul)):
            be.in_collision(Q[0])                                   # build the contact managers first
            t0 = time.perf_counter()
            hits[name] = np.array([bool(be.in_collision(q)) for q in Q])
            dt = time.perf_counter() - t0
            res["discrete_" + name + "_per_s"] = round(len(Q) / dt, 1)
            res["discrete_" + name + "_ms"] = round(1000 * dt / len(Q), 3)
        res["discrete_contacts_mesh"] = int(hits["mesh"].sum())
        res["discrete_contacts_pieces"] = int(hits["pieces"].sum())
        res["discrete_freed_by_pieces"] = int((hits["mesh"] & ~hits["pieces"]).sum())     # must be 0
        res["discrete_extra_on_pieces"] = int((~hits["mesh"] & hits["pieces"]).sum())     # conservative rejects
        if swept:
            rng = np.random.default_rng(11)
            pairs = [(q, q + np.radians(rng.choice([-2.0, 2.0], size=len(q)))) for q in Q]
            sh = {}
            for name, be in (("mesh", raw), ("pieces", hul)):
                be.in_collision_swept(*pairs[0])
                t0 = time.perf_counter()
                sh[name] = np.array([bool(be.in_collision_swept(a, b)) for a, b in pairs])
                dt = time.perf_counter() - t0
                res["swept_" + name + "_per_s"] = round(len(pairs) / dt, 1)
                res["swept_" + name + "_ms"] = round(1000 * dt / len(pairs), 3)
            res["swept_contacts_mesh"] = int(sh["mesh"].sum())
            res["swept_contacts_pieces"] = int(sh["pieces"].sum())
            res["swept_freed_by_pieces"] = int((sh["mesh"] & ~sh["pieces"]).sum())       # must be 0
            res["swept_extra_on_pieces"] = int((~sh["mesh"] & sh["pieces"]).sum())
    if verbose:
        print(json.dumps(res))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--level", type=int, default=6)
    ap.add_argument("--cell", type=float, default=25.0)
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--robot", default="irb6700")
    ap.add_argument("--no-swept", action="store_true")
    a = ap.parse_args()
    run(a.level, a.cell, a.samples, a.robot, swept=not a.no_swept)
