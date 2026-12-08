# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Stanford bunny in stone: diamond-wire cuts take a blank down to the bunny's convex hull, then 3+2 indexed milling
(turntable plus a tilted spindle) roughs with a flat cutter and finishes with two ball cutters.

    python examples/bunny_wire_and_mill.py --fetch OUT_DIR [--height 200] [--cuts twoview|hull] [--run]
    python examples/bunny_wire_and_mill.py PATH/bun_zipper.ply OUT_DIR [...]

The bunny is not part of this repository and is not under the Apache-2.0 licence. --fetch downloads
https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz (about 4.9 MB) once into a user cache folder
(%LOCALAPPDATA%/lithocam/data on Windows, $XDG_CACHE_HOME/lithocam or ~/.cache/lithocam elsewhere) and reads only
bunny/reconstruction/bun_zipper.ply from it. Source: Stanford University Computer Graphics Laboratory, Stanford 3D
Scanning Repository. The Stanford terms do not allow commercial use without permission. For an Apache-2.0 part
that runs the same pipeline see examples/stone_finial.py.

The scan is open underneath. lithocam.meshfix.fill_holes closes its boundary loops at load, so the part is a solid.

Writes to OUT_DIR:
  bunny.stl            the scaled, closed bunny (z up, mm, sitting on z = 0)
  bunny_cuts_<robot>.json   the wire cuts as ruled faces (the studio's wire step plans them)
  tools.csv            the cutters and the wire of this example (example sizes; see the names)
  bunny_ur10e.lcs.json, bunny_kr120.lcs.json   studio stations: program WireBlank, then Mill
  bunny_wire_stock.stl the stock after the wire cuts (Manifold)
With --run it also expands both programs on both robots (Tesseract when installed) and writes the posted programs
(bunny_<program>_<robot>.<ext>).

Open a station:  python -m lithocam.studio OUT_DIR/bunny_ur10e.lcs.json
"""
import argparse
import json
import math
import os
import struct
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

BUNNY_URL = "https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz"
BUNNY_MEMBER = "bunny/reconstruction/bun_zipper.ply"
BUNNY_CREDIT = """Stanford bunny: Stanford University Computer Graphics Laboratory, Stanford 3D Scanning Repository
  (http://graphics.stanford.edu/data/3Dscanrep/).
  Reconstruction: G. Turk and M. Levoy, "Zippered Polygon Meshes from Range Images", Proc. SIGGRAPH 94,
  pp. 311-318, 1994.
  The Stanford terms do not allow commercial use without permission. The mesh is not part of lithocam and is
  not covered by its Apache-2.0 licence."""


def cache_dir():
    """User cache folder for downloaded data, outside the repository."""
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        d = Path(os.environ["LOCALAPPDATA"]) / "lithocam" / "data"
    else:
        d = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "lithocam"
    if ROOT in d.resolve().parents:
        raise RuntimeError("the cache folder {} lies inside the repository".format(d))
    return d


def ply_header_ok(data):
    """True when the bytes start with an ASCII PLY header that declares vertices and faces."""
    head = data[:2048]
    if not (head.startswith(b"ply\n") or head.startswith(b"ply\r\n")):
        return False
    end = head.find(b"end_header")
    if end < 0:
        return False
    h = head[:end]
    return b"format ascii 1.0" in h and b"element vertex" in h and b"element face" in h


def fetch_bunny(url=BUNNY_URL, timeout=60.0):
    """Path of bun_zipper.ply in the user cache; downloads and extracts it on the first call. Only the one member
    is read, by name, and written to a fixed file name: no archive path ever reaches the file system."""
    d = cache_dir() / "stanford_bunny"
    ply = d / "bun_zipper.ply"
    if ply.is_file() and ply_header_ok(ply.read_bytes()[:2048]):
        print("using cached", ply)
        return ply
    d.mkdir(parents=True, exist_ok=True)
    tgz = d / "bunny.tar.gz"
    part = d / "bunny.tar.gz.part"
    import urllib.request
    print("downloading", url)
    req = urllib.request.Request(url, headers={"User-Agent": "lithocam-example"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "wb") as f:
        total = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            total += len(chunk)
            if total > 64 << 20:
                raise RuntimeError("download larger than 64 MB; stopped")
            f.write(chunk)
    os.replace(part, tgz)
    with tarfile.open(tgz, "r:gz") as tf:
        try:
            m = tf.getmember(BUNNY_MEMBER)
        except KeyError:
            raise RuntimeError("{} not found in {}".format(BUNNY_MEMBER, tgz))
        if not m.isfile() or m.size > 32 << 20:
            raise RuntimeError("{} is not a regular file of plausible size".format(BUNNY_MEMBER))
        data = tf.extractfile(m).read()
    if not ply_header_ok(data):
        raise RuntimeError("{} does not start with an ASCII PLY header".format(BUNNY_MEMBER))
    tmp = d / "bun_zipper.ply.part"
    tmp.write_bytes(data)
    os.replace(tmp, ply)
    tgz.unlink()
    print("saved", ply, "({:.1f} MB)".format(len(data) / 1e6))
    return ply


def load_bunny(path, height):
    """The bunny scan, z up, scaled to `height` mm, centred on x, y and sitting on z = 0, with its holes closed."""
    from lithocam import meshfix
    V, F = read_ply(path)
    V = V[:, [0, 2, 1]] * np.array([1.0, -1.0, 1.0])     # y-up scan -> z up
    V *= height / (V[:, 2].max() - V[:, 2].min())
    V -= [(V[:, 0].max() + V[:, 0].min()) / 2, (V[:, 1].max() + V[:, 1].min()) / 2, V[:, 2].min()]
    n_open = len(meshfix.boundary_loops(meshfix.orient_faces(F)))
    V, F = meshfix.fill_holes(V, F)
    rep = meshfix.check_closed(V, F)
    print("closed {} holes: {} vertices, {} triangles, V-E+F = {}, manifold3d {}, volume {:.2f} dm3".format(
        n_open, rep["vertices"], rep["faces"], rep["euler"], rep["manifold_status"], rep["volume"] / 1e6))
    if not rep["manifold_ok"]:
        raise RuntimeError("the closed bunny is not a manifold: {}".format(rep))
    return V, F


def read_ply(path):
    """Vertices and triangles of an ASCII PLY (the Stanford scans)."""
    lines = Path(path).read_text().splitlines()
    nv = nf = 0
    k = 0
    while lines[k].strip() != "end_header":
        w = lines[k].split()
        if w[:2] == ["element", "vertex"]:
            nv = int(w[2])
        if w[:2] == ["element", "face"]:
            nf = int(w[2])
        k += 1
    k += 1
    V = np.array([[float(s) for s in lines[k + i].split()[:3]] for i in range(nv)])
    F = []
    for i in range(nf):
        w = [int(s) for s in lines[k + nv + i].split()]
        F += [(w[1], w[1 + j], w[2 + j]) for j in range(1, w[0] - 1)]
    return V, np.array(F)


def write_stl(path, tris):
    tris = np.asarray(tris, dtype=np.float32)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    with open(path, "wb") as f:
        f.write(b"lithocam".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for nn, t in zip(n, tris):
            f.write(struct.pack("<12fH", *nn, *t.reshape(-1), 0))


def cut_planes(hull_pts, blank_lo, blank_hi, clearance):
    """Planes tangent to the convex hull (plus clearance) that remove material from the blank: 8 around, 8 tilted
    upwards at 45 degrees, and the top. Each: (outward normal, offset)."""
    corners = np.array([[x, y, z] for x in (blank_lo[0], blank_hi[0]) for y in (blank_lo[1], blank_hi[1])
                        for z in (blank_lo[2], blank_hi[2])])
    normals = []
    for k in range(8):
        a = math.radians(45 * k)
        normals.append([math.cos(a), math.sin(a), 0.0])
    for k in range(8):
        a = math.radians(45 * k + 22.5)
        normals.append([math.cos(a) / math.sqrt(2), math.sin(a) / math.sqrt(2), 1 / math.sqrt(2)])
    normals.append([0.0, 0.0, 1.0])
    out = []
    for n in np.array(normals):
        h = float(np.max(hull_pts @ n)) + clearance
        if np.max(corners @ n) > h + 1.0:            # the plane cuts the blank
            out.append((n, h))
    return out


def plane_rulings(n, h, lo, hi, spacing, overhang):
    """Rulings of a planar wire cut across the blank box: the wire runs along the most horizontal direction of the
    plane, rulings step across the plane; endpoints overhang the blank's section."""
    d = np.cross(n, [0.0, 0.0, 1.0])
    if np.linalg.norm(d) < 1e-6:
        d = np.array([1.0, 0.0, 0.0])
    d /= np.linalg.norm(d)
    s = np.cross(n, d)
    # section of the box by the plane: intersect the 12 box edges
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    pts = []
    for a, b in edges:
        fa, fb = c[a] @ n - h, c[b] @ n - h
        if fa * fb < 0:
            t = fa / (fa - fb)
            pts.append(c[a] + t * (c[b] - c[a]))
    if len(pts) < 3:
        return []
    pts = np.array(pts)
    o = n * h
    us, vs = (pts - o) @ d, (pts - o) @ s
    out = []
    for v in np.arange(vs.min() + spacing / 2, vs.max(), spacing):
        p0 = o + d * (us.min() - overhang) + s * v
        p1 = o + d * (us.max() + overhang) + s * v
        out.append({"p0": p0.tolist(), "p1": p1.tolist(), "normal": n.tolist()})
    return out


def silhouette(pts2d_tris, close_r, clearance):
    """Outline of a mesh projected onto a plane, as a manifold3d CrossSection: the union of the projected
    triangles (Clipper2), closed by close_r (notches narrower than 2 close_r are filled: a wire of radius below
    close_r can follow every concave corner left) and offset outwards by clearance."""
    import manifold3d as mf
    polys = []
    for t in pts2d_tris:
        a = (t[1, 0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[1, 1] - t[0, 1]) * (t[2, 0] - t[0, 0])
        if abs(a) > 1e-9:
            polys.append((t if a > 0 else t[::-1]).tolist())
    cs = mf.CrossSection(polys, mf.FillRule.NonZero)
    cs = cs.offset(close_r, mf.JoinType.Round, 2.0, 64).offset(-close_r, mf.JoinType.Round, 2.0, 64)
    return cs.offset(clearance, mf.JoinType.Round, 2.0, 64).simplify(0.05)


def open_profile(cs, v_floor, spacing):
    """The outline's largest contour without the part below v_floor (the table side), resampled every `spacing`
    mm: points (u, v) and outward unit normals, from one end on the table, over the top, to the other end."""
    loop = max(cs.to_polygons(), key=lambda p: abs(_area(np.asarray(p))))
    P = np.asarray(loop, dtype=float)
    if _area(P) < 0:
        P = P[::-1]                                       # counter-clockwise: outward normal = (dy, -dx)
    low = P[:, 1] < v_floor
    if not low.any():
        raise ValueError("the outline never reaches the table side")
    k = int(np.argmax(low))                               # rotate so the run above the floor is contiguous
    while low[k]:
        k = (k + 1) % len(P)
    P, low = np.roll(P, -k, axis=0), np.roll(low, -k)
    P = P[:int(np.argmax(low))]
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    t = np.linspace(0, s[-1], max(3, int(s[-1] / spacing) + 1))
    Q = np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]
    d = np.gradient(Q, axis=0)
    N = np.c_[d[:, 1], -d[:, 0]]
    return Q, N / np.linalg.norm(N, axis=1, keepdims=True)


def _area(P):
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def profile_face(index, Q, N, view, lo, hi, overhang, lead, spacing, yaw_deg):
    """Ruled face of a profile cut: one wire line per outline point, perpendicular to the view plane, with
    straight lead-in and lead-out rulings from outside the blank. view 'side': outline in (x, z), wire along y;
    'front': outline in (y, z), wire along x."""
    def ruling(u, v, nu, nv):
        if view == "side":
            return {"p0": [u, lo[1] - overhang, v], "p1": [u, hi[1] + overhang, v], "normal": [nu, 0.0, nv]}
        return {"p0": [lo[0] - overhang, u, v], "p1": [hi[0] + overhang, u, v], "normal": [0.0, nu, nv]}
    rs = []
    for k in range(lead, 0, -1):                          # come in along the first point's normal
        u, v = Q[0] + N[0] * spacing * k
        rs.append(ruling(u, v, *N[0]))
    rs += [ruling(u, v, nu, nv) for (u, v), (nu, nv) in zip(Q, N)]
    for k in range(1, lead + 1):                          # leave along the last point's normal
        u, v = Q[-1] + N[-1] * spacing * k
        rs.append(ruling(u, v, *N[-1]))
    return {"index": index, "label": "wire", "ordered": True, "yaw_deg": yaw_deg, "rulings": rs}


def extrude_outline(cs, view, length):
    """The outline extruded through the part (a prism along the wire direction), as a Manifold."""
    m = cs.extrude(length).translate((0.0, 0.0, -length / 2))      # (u, v, w), w along the wire
    if view == "side":   # (u, v, w) -> (x, y, z) = (u, -w, v)
        M = [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0]]
    else:                # (u, v, w) -> (x, y, z) = (w, u, v)
        M = [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]]
    return m.transform(M)


TOOLS_CSV = """# bunny example tools: example sizes (not from a datasheet); cutting data left unset
id,name,kind,material,bond,diameter,flute_length,shank_diameter,stickout,source
WIRE7,diamond wire 7.2 mm beads (example),diamond_wire,diamond,sintered,7.2,0,0,0,docs/TOOLING.md S18 (bead size)
R12,diamond finger bit D12 roughing (example size),flat_end_mill,diamond,sintered,12,30,12,45,example
B8,diamond ball nose D8 finishing (example size),ball_end_mill,diamond,electroplated,8,20,8,40,example
B4,diamond ball nose D4 detail (example size),ball_end_mill,diamond,electroplated,4,12,6,32,example
P100,resin polishing pads 50-3000 grit (example size),polishing_pad,diamond,resin,100,0,0,0,docs/TOOLING.md S8
"""


def station(robot, work, home, stock, stem="bunny", what="the bunny's convex hull"):
    setups = [(0, 0), (0, 40), (90, 40), (180, 40), (270, 40)]
    mill = [{"kind": "comment", "params": {"text": "3+2 indexed milling: rough from the top, finish from 5 setups"},
             "label": ""},
            {"kind": "movej", "params": {"joints": home, "speed": 50.0}, "label": "Home"},
            {"kind": "setup", "params": {"stock_margin": 0.0, "yaw": 0.0, "tilt": 0.0}, "label": "Setup top"},
            {"kind": "rough_plane", "params": {"tool": "R12", "stepdown": 8.0, "stepover": 7.0, "allowance": 1.5,
                                               "clearance": 15.0}, "label": "Rough R12"}]
    for yaw, tilt in setups:
        if tilt:
            mill.append({"kind": "setup", "params": {"stock_margin": 0.0, "yaw": float(yaw), "tilt": float(tilt)},
                         "label": "Setup table {} deg, tilt {} deg".format(yaw, tilt)})
            mill.append({"kind": "rough_plane", "params": {"tool": "R12", "stepdown": 8.0, "stepover": 7.0,
                                                           "allowance": 1.5, "clearance": 15.0},
                         "label": "Rough R12 (table {})".format(yaw)})
    for yaw, tilt in setups:
        mill.append({"kind": "setup", "params": {"stock_margin": 0.0, "yaw": float(yaw), "tilt": float(tilt)},
                     "label": "Setup table {} deg, tilt {} deg".format(yaw, tilt)})
        mill.append({"kind": "raster", "params": {"tool": "B8", "stepover": 2.5, "allowance": 0.3, "clearance": 15.0},
                     "label": "Semi-finish B8 (table {}, tilt {})".format(yaw, tilt)})
    mill.append({"kind": "setup", "params": {"stock_margin": 0.0, "yaw": 0.0, "tilt": 0.0}, "label": "Setup top"})
    mill.append({"kind": "raster", "params": {"tool": "B4", "stepover": 1.2, "clearance": 15.0},
                 "label": "Finish B4 (top)"})
    mill.append({"kind": "rest", "params": {"tool": "B4"}, "label": "Rest machining B4 (planned)"})
    mill.append({"kind": "polish", "params": {"tool": "P100"}, "label": "Polish 50-3000 grit (planned)"})
    mill.append({"kind": "movej", "params": {"joints": home, "speed": 50.0}, "label": "Home"})
    wire = [{"kind": "comment", "params": {"text": "Wire the blank down to " + what}, "label": ""},
            {"kind": "set_tool", "params": {"tool": "WIRE7"}, "label": ""},
            {"kind": "movej", "params": {"joints": home, "speed": 50.0}, "label": "Home"},
            {"kind": "setup", "params": {"stock_margin": 0.0, "yaw": 0.0, "tilt": 0.0}, "label": "Turntable setup"},
            {"kind": "wire_ruled", "params": {"faces": "all", "max_step_deg": 30.0}, "label": "Wire cuts"},
            {"kind": "movej", "params": {"joints": home, "speed": 50.0}, "label": "Home"}]
    return {"robot": robot, "work_xyz": work, "work_rpy": [0.0, 0.0, 0.0], "part_path": stem + ".stl",
            "stock": stock, "tool_library": "tools.csv", "tool_length": 0.0, "spindle": None,
            "ruled_path": stem + "_cuts.json",
            "turntable": {"diameter": 0.6, "height": 0.04}, "material": "marble", "robot_factor": 1.0,
            "programs": [{"name": "WireBlank", "steps": wire}, {"name": "Mill", "steps": mill}]}


CELLS = {"ur10e": ([0.55, -0.25, 0.0], [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]),
         "kr120": ([1.45, -0.45, 0.0], [0.0, -90.0, 90.0, 0.0, 28.6, 0.0])}


TABLE_RADIUS = 300.0      # mm, the example turntable (diameter 0.6 m in station())
MATERIAL = "marble"       # the stations' material; its density comes from lithocam.materials_mechanics


def freed_pieces(blank, faces, wire_r, limit_kg=None, split_waste=False, quiet=False):
    """Cut the wire faces in order into a voxel model of the blank (lithocam.offcut) and report the pieces each one
    frees: mass, centre of mass, support, stability and fall zone (no robot here; the studio's wire step checks the
    robot). With split_waste and a mass limit, plunge cuts that slice each heavier piece are inserted before the cut
    that frees it (offcut.slice_faces) and checked the same way. Returns (faces, pieces, lines); the faces include the
    slicing cuts (ordered ruled faces, index 100 + k, the table angle of the cut they precede)."""
    from lithocam import offcut
    seq = offcut.CutSequence(blank, offcut.Support(0.0, TABLE_RADIUS), density=MATERIAL, wire_radius=wire_r)
    lines = ["offcut: blank model {:.1f} mm grid; density {} kg/m3 ({})".format(
        seq.occ.cell, "{:g}".format(seq.density_value) if seq.density_value else "unknown", seq.density_source)]
    out, pieces, extra = [], [], 0
    for f in faces:
        rs = offcut.rulings_of(f)
        ordered = bool(f.get("ordered", False))
        if split_waste and limit_kg:
            sl, why = offcut.slice_faces(seq, rs, ordered, limit_kg, first_index=100 + extra)
            lines += ["face {}: {}".format(f["index"], w) for w in why]
            for s in sl:
                s["yaw_deg"] = f.get("yaw_deg")
                s["slice"] = True
                rep = seq.cut(offcut.rulings_of(s), True)
                for p in rep.pieces:
                    lines.append("slice {} before face {} frees {} (unexpected)".format(s["index"], f["index"],
                                                                                    p.summary()))
                out.append(s)
            extra += len(sl)
        rep = seq.cut(rs, ordered)
        for p in rep.pieces:
            z = rep.zones[p.id]
            over = limit_kg is not None and p.mass_kg is not None and p.mass_kg > limit_kg
            lines.append("face {} frees {}; {}{}{}".format(
                f["index"], p.summary(), z.summary(), "; closes the kerf (wedges)" if rep.closes_kerf[p.id] else "",
                "; OVER the {:g} kg limit".format(limit_kg) if over else ""))
            pieces.append({"face": f["index"], "id": p.id, "mass_kg": p.mass_kg, "volume_mm3": p.volume_mm3,
                           "state": p.state(), "margin_mm": p.margin_mm, "fall": z.summary(),
                           "closes_kerf": rep.closes_kerf[p.id], "over_limit": over})
        seq.remove()                                   # the operator takes the pieces away after each cut
        out.append(f)
    if not quiet:
        for ln in lines:
            print("   ", ln)
    return out, pieces, lines


def _slices_by_face(faces_all):
    """{face index: [slicing faces cut just before it]} from the face list freed_pieces returns."""
    out, run = {}, []
    for f in faces_all:
        if f.get("slice"):
            run.append(f)
        else:
            out[f["index"]] = run
            run = []
    return out


def _with_slices(faces, sliced):
    """The robot's faces with the slicing cuts (from freed_pieces) inserted before the face each one precedes, at
    that face's table angle."""
    out = []
    for f in faces:
        for s in sliced.get(f["index"], []):
            out.append(dict(s, yaw_deg=f.get("yaw_deg")))
        out.append(f)
    return out


def build_stations(V, F, out, stem, cuts="twoview", what=None, robots=None, margin=12.0, split_waste=False,
                   piece_mass_limit_kg=None):
    """Everything after the part mesh: write OUT/<stem>.stl, plan the wire blank (two-view silhouette profiles or
    planes on the convex hull), cut the stock with Manifold, write the tool library and one studio station per
    robot (programs WireBlank and Mill). V (n x 3, mm, z up, on z = 0) and F (m x 3) must bound a solid.
    The pieces each wire cut frees are reported (lithocam.offcut); with split_waste and piece_mass_limit_kg the wire
    program slices every heavier piece before it frees, and the stations' wire step refuses pieces over the limit.
    Returns a summary dict."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    what = what or ("the {}'s convex hull" if cuts == "hull" else "the {}'s side and front outlines").format(stem)
    cells = {k: v for k, v in CELLS.items() if robots is None or k in robots}
    tris = V[F]
    write_stl(out / "{}.stl".format(stem), tris)
    lo, hi = V.min(0), V.max(0)
    blank_lo, blank_hi = lo - [margin, margin, 0.0], hi + [margin, margin, margin]
    print("{} {:.0f} x {:.0f} x {:.0f} mm, {} triangles; blank {:.0f} x {:.0f} x {:.0f} mm".format(
        stem, *(hi - lo), len(tris), *(blank_hi - blank_lo)))

    import manifold3d as mf
    hull = mf.Manifold.hull_points(V.tolist())
    hull_pts = np.asarray(hull.to_mesh().vert_properties)[:, :3]
    blank = mf.Manifold.cube(tuple(blank_hi - blank_lo)).translate(tuple(blank_lo))
    stock = blank
    if cuts == "hull":
        planes = cut_planes(hull_pts, blank_lo, blank_hi, clearance=3.0)
        faces = []
        for k, (n, h) in enumerate(planes):
            rs = plane_rulings(n, h, blank_lo, blank_hi, spacing=18.0, overhang=15.0)
            if len(rs) >= 2:
                faces.append({"index": k, "label": "wire", "rulings": rs})
        print("pieces freed by the {} planar cuts (lithocam.offcut):".format(len(faces)))
        faces, pieces, _ = freed_pieces(blank, faces, 3.6, piece_mass_limit_kg, split_waste)
        for name in cells:
            (out / "{}_cuts_{}.json".format(stem, name)).write_text(json.dumps(
                {"faces": faces, "rules": {"source": "planar cuts tangent to the convex hull + 3 mm"}, "scale": 1.0},
                indent=1))
        big = 2000.0
        for n, h in planes:   # keep the side of each plane that holds the part
            half = mf.Manifold.cube((big, big, big)).translate((-big / 2, -big / 2, -big))   # z <= 0
            half = _rotate_to(half, n)                                                         # n . x <= 0
            stock = stock ^ half.translate(tuple((n * h).tolist()))                            # n . x <= h
    else:   # two-view: side and front silhouettes, each an open profile from the table over the top
        rw = 3.6                                           # wire radius (7.2 mm beads)
        side = silhouette(tris[:, :, [0, 2]], close_r=rw + 2.0, clearance=3.0)
        front = silhouette(tris[:, :, [1, 2]], close_r=rw + 2.0, clearance=3.0)
        Qs, Ns = open_profile(side, v_floor=2.0, spacing=6.0)
        Qf, Nf = open_profile(front, v_floor=2.0, spacing=6.0)
        pieces, sliced = [], None
        for name, (work, _) in cells.items():
            phi = math.degrees(math.atan2(-work[1], -work[0]))   # direction from the part to the robot base
            faces = [profile_face(0, Qs, Ns, "side", blank_lo, blank_hi, 15.0, 4, 6.0, phi),
                     profile_face(1, Qf, Nf, "front", blank_lo, blank_hi, 15.0, 4, 6.0, phi - 90.0)]
            if sliced is None:            # the same cuts on every robot, only the table angle differs: check once
                print("pieces freed by the side and front profile cuts (lithocam.offcut):")
                faces_all, pieces, _ = freed_pieces(blank, faces, rw, piece_mass_limit_kg, split_waste)
                sliced = _slices_by_face(faces_all)
            faces = _with_slices(faces, sliced)
            (out / "{}_cuts_{}.json".format(stem, name)).write_text(json.dumps(
                {"faces": faces, "rules": {"source": "two-view silhouette profiles, closed by {:.1f} mm, +3 mm "
                                                     "clearance".format(rw + 2.0)}, "scale": 1.0}, indent=1))
        span = float(np.max(blank_hi - blank_lo)) * 3
        stock = stock ^ extrude_outline(side, "side", span) ^ extrude_outline(front, "front", span)
        print("side profile {} points, front profile {} points (6 mm spacing)".format(len(Qs), len(Qf)))
    sv = stock.to_mesh()
    write_stl(out / "{}_wire_stock.stl".format(stem),
              np.asarray(sv.vert_properties)[:, :3][np.asarray(sv.tri_verts)])
    print("{} cuts: blank {:.2f} dm3 -> after wire {:.2f} dm3 (convex hull {:.2f} dm3)".format(
        cuts, blank.volume() / 1e6, stock.volume() / 1e6, hull.volume() / 1e6))
    (out / "tools.csv").write_text(TOOLS_CSV)
    s_lo, s_hi = np.asarray(sv.vert_properties)[:, :3].min(0), np.asarray(sv.vert_properties)[:, :3].max(0)
    stock_box = {"xmin": s_lo[0], "xmax": s_hi[0], "ymin": s_lo[1], "ymax": s_hi[1], "zmin": 0.0, "zmax": s_hi[2]}
    stock_box = {k: float(v) for k, v in stock_box.items()}
    stations = []
    for name, (work, home) in cells.items():
        st = station(name, work, home, stock_box, stem=stem, what=what)
        st["ruled_path"] = "{}_cuts_{}.json".format(stem, name)
        if piece_mass_limit_kg:
            for s in st["programs"][0]["steps"]:
                if s["kind"] == "wire_ruled":
                    s["params"]["piece_mass_limit_kg"] = float(piece_mass_limit_kg)
        path = out / "{}_{}.lcs.json".format(stem, name)
        path.write_text(json.dumps(st, indent=1))
        stations.append(path)
    print("wrote", ", ".join(sorted(p.name for p in out.iterdir() if p.name.startswith(stem) or p.name == "tools.csv")))
    return {"size": (hi - lo).tolist(), "blank_volume": blank.volume(), "stock_volume": stock.volume(),
            "hull_volume": hull.volume(), "stations": stations, "pieces": pieces}


def main():
    ap = argparse.ArgumentParser(description="Stanford bunny in stone: wire blank, then 3+2 milling.")
    ap.add_argument("paths", nargs="+", metavar="PATH", help="PLY OUT_DIR, or OUT_DIR alone with --fetch")
    ap.add_argument("--fetch", action="store_true",
                    help="download the Stanford bunny into the user cache (once) and use it")
    ap.add_argument("--height", type=float, default=200.0, help="bunny height, mm")
    ap.add_argument("--run", action="store_true", help="expand and post both programs on both robots")
    ap.add_argument("--cuts", choices=["twoview", "hull"], default="twoview",
                    help="twoview: side and front silhouette profiles (default); hull: planes on the convex hull")
    add_waste_args(ap)
    a = ap.parse_args()
    if a.fetch:
        if len(a.paths) != 1:
            ap.error("with --fetch give only OUT_DIR")
        ply, out = fetch_bunny(), Path(a.paths[0])
    else:
        if len(a.paths) != 2:
            ap.error("give PLY OUT_DIR, or use --fetch OUT_DIR to download the bunny")
        ply, out = Path(a.paths[0]), Path(a.paths[1])
    print(BUNNY_CREDIT)
    V, F = load_bunny(ply, a.height)
    build_stations(V, F, out, "bunny", a.cuts, split_waste=a.split_waste, piece_mass_limit_kg=a.piece_mass_limit)
    if a.run:
        run(out, "bunny")


def add_waste_args(ap):
    ap.add_argument("--piece-mass-limit", type=float, default=None, metavar="KG",
                    help="largest freed piece your lifting means take, kg (no default: set it for your shop); the "
                         "wire step refuses heavier pieces")
    ap.add_argument("--split-waste", action="store_true",
                    help="slice every freed piece heavier than --piece-mass-limit before the cut that frees it")


def _rotate_to(m, n):
    """Rotate a Manifold so its +z axis points along n (rotation as Euler XYZ degrees via a matrix)."""
    z = np.array([0.0, 0.0, 1.0])
    n = np.asarray(n, float) / np.linalg.norm(n)
    v = np.cross(z, n)
    c = float(z @ n)
    if np.linalg.norm(v) < 1e-12:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + K + K @ K * (1 / (1 + c))
    M = np.zeros((3, 4))
    M[:, :3] = R
    return m.transform(M.tolist())


def post_gated(st, robot, ex, tools, out, stem):
    """Post a plan through the post gate and the read-back (program.gate_records, then program.write_checked) and
    write its files only when both passed (owner rule C3: no runnable file after a failed or missing read-back).
    Choices stated, not hidden: a plan without collision checks posts with allow_no_collisions (recorded in the
    header); the example spindles state no mass, so KRL and RAPID carry a PLACEHOLDER load (ruling D10). Returns
    (paths written, "") or ([], the refusal) with nothing written."""
    from lithocam import post
    from lithocam.studio import program
    dialect = program.ROBOTS[st.robot][2]
    ext = post.EXTENSIONS[dialect]
    try:
        for old in [Path(out) / (stem + ext)] + list(Path(out).glob(stem + "_p*" + ext)):
            if old.exists():        # an older run's program is never left beside a refused one (audit 2026-12-05)
                old.unlink()
    except OSError as e:            # a read-only or locked older program: refused with the reason (audit round 5)
        return [], "not posted: an older program could not be removed ({}: {})".format(type(e).__name__, e)
    try:
        recs = program.gate_records(st, ex, allow_no_collisions=not ex.collisions, tools=tools)
        done = program.write_checked(st, robot, recs, dialect, allow_unknown_payload=True,
                                     allow_placeholder_cog=True, bundle_header=True)
    except Exception as e:          # noqa: BLE001 - a refusal, or any crash of the gate or writer (audit round 5)
        # parts named after the routine (<program>_p<k>) are not this stem's: kept, and named in the reason
        why = str(e) if isinstance(e, program.PostRefused) else "not posted: {}: {}".format(type(e).__name__, e)
        name = next((r.data.get("name", "") for r in (getattr(ex, "records", None) or []) if r.kind == "start"), "")
        note = program.older_program_note(Path(out) / (stem + ext), name)
        return [], why + (" " + note if note else "")
    # every file through the one program writer: all or none, read back before it is moved into place (round 4)
    from lithocam.studio import pagebundle, progwrite
    try:
        if len(done.files) > 1:     # paged: one program folder <out>/<stem>/, read back whole (studio.pagebundle)
            b = pagebundle.post_bundle(st, robot, recs, done, dialect, Path(out) / stem, getattr(ex, "key", "") or "",
                                       {}, 0, stem)
            return [Path(b.folder) / b.wrapper] + [Path(b.folder) / p.file for p in b.pages], ""
        return [Path(p) for p in progwrite.write_files([(Path(out) / (stem + ext), done.files[0])], stem)], ""
    except program.PostRefused as e:
        return [], str(e)
    except Exception as e:          # noqa: BLE001
        return [], "not posted: {}: {}".format(type(e).__name__, e)


def run(out, stem="bunny", robots=("ur10e", "kr120")):
    """Expand and post every program of OUT/<stem>_<robot>.lcs.json (Tesseract planning when installed) through
    the post gate and the read-back (post_gated): a refused program is printed with its reason, no file written."""
    from lithocam.studio import cam, planner, program
    from lithocam.studio.core import lc
    out = Path(out)
    for name in robots:
        st = program.Station.load(out / "{}_{}.lcs.json".format(stem, name))
        tools = {t.id: t for t in lc.read_tool_library(st.tool_library).tools}
        tris = cam.load_stl(st.part_path)
        part = (tris, cam.trimesh(tris))
        for prog in st.programs:
            robot = program.load_robot(name)
            be = planner.make_backend(st, program.CELLS)
            ex = program.expand(st, robot, prog, tools, part, backend=be)
            paths, why = post_gated(st, robot, ex, tools, out, "{}_{}_{}".format(stem, prog.name, name))
            if why:
                print("{} {}: {} samples, {} not converged or colliding; NOT POSTED, no program file: {}".format(
                    name, prog.name, len(ex.joints()), ex.unreachable, why))
            else:
                print("{} {}: {} samples; posted and read back to {}".format(
                    name, prog.name, len(ex.joints()), ", ".join(p.name for p in paths)))
            for m in ex.messages:
                print("   ", m)


if __name__ == "__main__":
    main()
