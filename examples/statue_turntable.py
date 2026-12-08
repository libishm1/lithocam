# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A full statue with undercuts, milled on a robot with a turntable, from roughing to fine detail: two simulated
demos of one plan (lithocam.statue, studio/statue_ops.py).

    python examples/statue_turntable.py --fetch OUT_DIR [--robots irb6700,ur10e] [--no-run] [--glb LOCAL.glb]
                                         [--studio-examples]

The statue is not part of this repository. --fetch downloads the Smithsonian Open Access 3D model (CC0) once into
the user cache (%LOCALAPPDATA%/lithocam/data/si_washington on Windows, $XDG_CACHE_HOME/lithocam/si_washington or
~/.cache/lithocam/si_washington elsewhere) and checks its SHA-256. --glb seeds the cache from a local copy of the
same file (the hash is checked too). Credit: see CREDIT below.

Two stations, one per robot:

  ABB IRB 6700-200/2.60, statue 1.0 m tall in marble. The table is a coordinated external axis E1 (RAPID): roughing
  turns it per setup, finishing and detail turn it with every move so the arm works on the side facing it.
  UR10e, statue scaled down to what the arm reaches from a placement chosen by a reach check (printed), in sandstone
  (a soft stone; lithocam's material list has no foam). The table is indexed by the cell PLC: per index the program
  stops the spindle, requests the angle on an output and waits for the done input (studio "Table driven by: PLC
  through I/O", docs/CELL_IO.md). Every port is a placeholder.

Programs per station: WireBlank (diamond-wire cuts along the side and front silhouettes plus a clearance turn the
block into a blank, as in examples/bunny_wire_and_mill.py; the IRB 6700 cell carries the same example bow as the
KR120 cell), Rough (z-level roughing per setup on the leftover of the wire cuts), Finish (5-axis ball on the mesh),
Detail (a tool ladder over the whole statue: each smaller ball, then the tapered ball, works only where the balls
before it left more than the leftover limit (their generated passes), with rest slices and pencil passes, then V-tool
tracing of the valley lines still left). Finishing slices are spaced from the scallop formula for a 1 mm cusp. Feeds
and spindle speeds are EXAMPLE values set on every cutting step. The tools are example sizes
(examples/data/statue_tools.csv); the extension holder of the IRB 6700 ladder comes from a maker datasheet
(examples/data/statue_tooling.csv, which also lists the tooling options that are skipped and why).

Unless --no-run, every program is expanded headless (lithocam.studio.api) with collision checks off and on
(Tesseract), the stock is simulated through all programs in order (lithocam.studio.process tool models on a voxel
stock), RAPID and URScript are posted and read back, and OUT_DIR/statue_summary.json holds per stage: unreachable
samples, collisions, leftover volume and thickness over the part, gouge, cycle time, number of setups or table indices,
and `coverage_posted`: the surface the posted ball reached (1 mm finished, 6.5 mm reached; base contact face left out;
statue.coverage_from_program, RAPID only). `setup_plan` is the 3+2 accessibility cover computed before any toolpath:
a planning estimate, not the cut. With Tesseract the statue is a collision obstacle as convex voxel-cell pieces
(station collision_part, planner.mesh_collision_pieces): each hull contains its piece of the statue.

Decimation: the 150 000-triangle scan is decimated for planning with manifold3d Manifold.simplify at a tolerance of
`decimate_mm` (per cell below); the station part file is the decimated mesh. The decimated mesh is not the part: at
0.6 mm it lies up to 1.150 mm inside the scan (measured 2026-11-21). The scan itself is written beside the station
(`statue_<robot>_reference.stl`) and the finishing, rest and trace steps name it as their `reference`: the cutter
guard, the posted chord check and the leftover areas are taken against the scan, the passes are generated on the
planning mesh (studio/statue_ops.py). The planning mesh itself is one-sided by default (`--plan-mesh one-sided`):
the scan is not decimated (with `--machinable` it gets the closing, which only adds material, and the loose fill
pieces are left out), so a path planned on it leaves stock and never cuts into the scan. `--plan-mesh decimated`
plans on the decimated mesh as before. `--check-on planning` restores the old reading (everything against the
decimated mesh).

Indexed finishing (`--finishing-index N`, default 0 = off): with the table as E1 the finishing steps are replaced by
one setup and one step per used table position of N (statue_ops.indexed_program); see docs/STATUE_MILLING.md.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

URL = ("https://3d-api.si.edu/content/document/3d_package:789cf90a-4387-4ac1-9e96-c7d6a7b9d26f/resources/"
       "george-washington-greenough-statue-(1840)-150k-4096.glb")
SHA256 = "818F69AA466C6524420B0A130FDF2DAAF637ACD965BC8147C2AFE983ACE2874F"
GLB_NAME = "george-washington-greenough-150k-4096.glb"
CREDIT = ("George Washington, Horatio Greenough, 1840, marble. Smithsonian American Art Museum. "
          "3D model: Smithsonian Open Access, CC0.")
TOOLS = ROOT / "examples" / "data" / "statue_tools.csv"
TOOLING = ROOT / "examples" / "data" / "statue_tooling.csv"     # holder and extension options (maker datasheets)
SCALLOP = 1.0         # mm: the cusp target of the finishing and rest balls (ruling S1); the stepovers follow from it
LEFTOVER = 1.0        # mm: a face the balls before left more than this is worked by the next tool of the ladder
# the statue as a collision obstacle: conservative convex voxel-cell pieces instead of the triangle mesh (planner.
# mesh_collision_pieces; on a 328 k triangle test part 32x faster discrete and 35x faster swept checks, no contact lost)
COLLISION_PART = {"mode": "pieces", "cell_mm": 25.0}
# Cable allowance of the example cell: EXAMPLE lengths, NOT a measurement of any real cell. Through the rule of
# studio.cell_limits (cable study of 2026-11-24): allowed max(|axis 4|, |axis 6|, |axis 4 + axis 6|) = 0.75 x
# min(rating x L, (180/pi) x (L - D0 - h x b) / (R + r)), b the axis 5 bend with the pack outside (no rating given: the
# vendor figure, flagged). L 1.4 m and r 43 mm are the dress pack of Hermansson et al. 2016 (Procedia CIRP 43, their
# pack, used here only as example sizes); D0 0.9 m, R 100 mm and h 153 mm (R + r + a 10 mm clamp offset, the study's
# layout) are round example values: 150.2 deg at a straight wrist. The pack is stated on top of the forearm
# (outside_bend_sign +1: on this robot model the pack is on the outside of the bend when axis 5 is positive), an
# EXAMPLE statement (owner's decision of 2026-11-28; a real cell has one side, and the side is not chosen by how
# much of the example it lets through). The rule, its 0.75 and the 55 deg cap toward the pack are unchanged: the
# outside bend gets less twist (150.2 deg straight, about 78 deg at 90 deg), a bend toward the pack over 55 deg is
# refused. The table is declared to carry no cable (an EXAMPLE statement). Only the IRB 6700 cell has the example; the UR10e cell has no cable data, so its
# programs are planned but not posted until a user enters them.
EXAMPLE_CABLE = {
    "irb6700": {"geometry": {"free_length_m": 1.4, "clamp_distance_m": 0.9, "forearm_radius_m": 0.10,
                             "pack_radius_m": 0.043, "bend_height_m": 0.153, "torsion_deg_per_m": 180.0,
                             "outside_bend_sign": 1,
                             "note": "EXAMPLE lengths, EXAMPLE torsion rating and EXAMPLE pack side (on top of the "
                                     "forearm), not a measurement of any real cell nor a data sheet value"},
                "table": {"no_cable": True, "turned_by": "continuous axis",
                          "note": "EXAMPLE statement, not a check of any real table"}},
}
# UR10e home with the base turned 90 deg: the usual [0, -90, 90, -90, -90, 0] holds tool0 at (0.69, 0.17, 0.68) m,
# over the statue on the table at 0.75 m, and touches it at some table angles (spindle at 300-320 deg, wire bow at
# 100-160 deg); turned, it is clear at every angle
HOME = {"irb6700": [0.0, 0.0, 0.0, 0.0, 30.0, 0.0], "ur10e": [90.0, -90.0, 90.0, -90.0, -90.0, 0.0]}

# Per cell: the placement (work frame, m), the statue height and why, tools, stepovers (mm) and example feeds.
CELLS = {
    "irb6700": dict(
        material="marble", height=1000.0, spindle="irb6700_example", work=[2.0, 0.0, 0.30], table="e1",
        decimate_mm=0.6, plan_cell=5.0, stock_cell=6.0, field_cell=4.0, sim_cell=5.0, margin=15.0,
        wire=dict(clearance=8.0, spacing=25.0, overhang=12.0),
        rough=dict(tool="R20", stepdown=25.0, stepover=16.0, allowance=3.0, feed=1500.0, rpm=6000.0),
        finish=dict(tool="B16", stepover=12.0, step=6.0, allowance=0.0, feed=2000.0, rpm=8000.0, bands=6, spins=4),
        # the ladder after the finishing ball, each tool where the ones before left more than LEFTOVER: a 12 mm ball
        # on the extension holder of statue_tooling.csv (option ext_erm20: the ER32 nut and the spindle body 102.5 mm
        # further back), the sourced 6 mm ball on the slim ERM 11 extension (option ball6, 131 mm; feed and speed at
        # the top of its page's ranges, 150-300 mm/min, 8000-10000 rpm), then the long tapered ball
        ladder=[dict(tool="B12", option="ext_erm20", step=3.0, feed=1500.0, rpm=10000.0, scallop=SCALLOP),
                dict(tool="B6W", option="ball6", step=2.0, feed=300.0, rpm=10000.0, scallop=SCALLOP),
                dict(tool="TB2L", stepover=2.5, step=2.5, feed=900.0, rpm=14000.0)],
        trace=dict(tool="V30", step=1.5, min_curvature=0.08, min_length=5.0, feed=600.0, rpm=16000.0)),
    "ur10e": dict(
        material="sandstone", height=None, spindle="cm_pds", work=None, table="io",
        decimate_mm=0.3, plan_cell=2.5, stock_cell=3.0, field_cell=2.0, sim_cell=2.5, margin=8.0,
        wire=dict(clearance=4.0, spacing=10.0, overhang=10.0),
        rough=dict(tool="R10", stepdown=10.0, stepover=8.0, allowance=1.5, feed=1200.0, rpm=9000.0),
        finish=dict(tool="B6", stepover=6.0, step=3.0, allowance=0.0, feed=1200.0, rpm=12000.0, spins=4),
        ladder=[dict(tool="TB1L", stepover=1.2, step=1.2, feed=600.0, rpm=12000.0)],
        trace=dict(tool="V30", step=0.8, min_curvature=0.18, min_length=2.5, feed=400.0, rpm=12000.0)),
}
# --coarse: a quick demo pass of the same plan (wider steps, fewer finishing bands); the default is the reference.
# The finishing stepover follows from SCALLOP in both (the stepover values here are used only with SCALLOP = 0).
COARSE = {
    "irb6700": dict(wire=dict(spacing=40.0), rough=dict(stepdown=40.0, stepover=18.0),
                    finish=dict(stepover=24.0, step=10.0, bands=3),
                    ladder=[dict(step=5.0), dict(step=3.0), dict(stepover=5.0, step=5.0)],     # one entry per rung
                    trace=dict(step=3.0)),
    "ur10e": dict(wire=dict(spacing=20.0), rough=dict(stepdown=20.0, stepover=9.0),
                  finish=dict(stepover=12.0, step=6.0), ladder=[dict(stepover=2.5, step=2.5)],
                  trace=dict(step=1.6)),
}
UR_HEIGHTS = (350.0, 400.0, 450.0, 500.0, 550.0)
# sub-region mode (--region-z, --region-box): Finish, rest and detail only inside these regions, [(name, region text
# of statue_ops._region_mask: 'zmin,zmax' or 'xmin,ymin,zmin,xmax,ymax,zmax' mm)]; None = the whole statue
REGIONS = None
# ladder scope (2026-11-16): a rung step is kept only where its expected gain in finished area per machining hour
# (statue_ops.rung_value) reaches MIN_GAIN cm2/h; 0 keeps every rung (the old ladder). RUNG_VALUES records each
# rung step's estimate and whether it was kept.
MIN_GAIN = 0.0
PROFILE = None              # --tolerance-profile (lithocam.studio.tolerance); None: the steps keep their own values
RUNG_VALUES = []
CHECK_ON = "scan"           # --check-on: "scan" = the statue steps name the scan as their reference mesh
PLAN_MESH = "one-sided"     # --plan-mesh: "one-sided" = the scan is not decimated (never inside the scan)
FINISHING_INDEX = 0         # --finishing-index N: finishing from N table positions (0 = off, the table as E1)
# the table turns each tool axis this far off the robot direction: aimed straight at the robot, a horizontal axis
# lines the forearm up with the tool and puts the wrist at its singularity (IRB 6700 finishing band at z 333-667 mm,
# 1200 samples: 17 % unreachable at 0 deg, 4 % at 25, 1.5 % at 40, 0.9 % at 55; UR10e indexed: 6.2 % at 0, 3.2 % at 50)
FACING_OFFSET = 50.0
WRITE_CACHE = True          # the reference pass writes the part, cuts and blank the studio example stations use
UR_WORKS = ([0.75, 0.0, 0.0], [0.85, 0.0, 0.0], [0.85, 0.0, -0.20], [0.95, 0.0, -0.10])
TILTS = (0.0, 30.0, 50.0, 70.0, 90.0, 105.0, 120.0)
UR_SECTOR = 45.0
# placeholder PLC handshake for the indexed table (the done input and request output are slots to set for the cell)
UR_TABLE_IO = {"angle": {"register": 0, "type": "float"}, "request": [{"do": 4, "value": True}],
               "done": {"di": 4, "value": True}, "release": [{"do": 4, "value": False}],
               "note": "PLACEHOLDER: request output, done input and angle register; set for your cell"}


# ---------------------------------------------------------------- the statue
def data_dir() -> Path:
    from lithocam.statue import cache_dir
    d = cache_dir() / "si_washington"
    if ROOT in d.resolve().parents:
        raise RuntimeError("the cache folder {} lies inside the repository".format(d))
    return d


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def fetch_statue(local=None, timeout=120.0) -> Path:
    """Path of the statue GLB in the user cache: kept when its hash matches, else copied from `local` or downloaded,
    and checked against SHA256 before it is used."""
    d = data_dir()
    glb = d / GLB_NAME
    if glb.is_file() and sha256(glb) == SHA256:
        print("using cached", glb)
        return glb
    d.mkdir(parents=True, exist_ok=True)
    part = d / (GLB_NAME + ".part")
    if local:
        shutil.copyfile(local, part)
        print("copied", local)
    else:
        import urllib.request
        print("downloading", URL)
        req = urllib.request.Request(URL, headers={"User-Agent": "lithocam-example"})
        with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "wb") as f:
            total = 0
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                total += len(chunk)
                if total > 32 << 20:
                    raise RuntimeError("download larger than 32 MB; stopped")
                f.write(chunk)
    got = sha256(part)
    if got != SHA256:
        part.unlink()
        raise RuntimeError("SHA-256 mismatch: got {}, expected {}".format(got, SHA256))
    os.replace(part, glb)
    print("saved", glb, "(SHA-256 checked)")
    return glb


def load_statue(glb, height):
    """The full-resolution statue: welded, z up (the face towards -y), `height` mm tall, centred on the table axis,
    base on z = 0."""
    from lithocam import glb as glbmod, meshfix, statue as S
    V, F = S.weld(glbmod.load_glb(glb))
    V = S.place_on_table(S.y_up_to_z_up(V), height)
    rep = meshfix.check_closed(V, F)
    if not rep["manifold_ok"]:
        raise RuntimeError("the statue mesh is not a closed manifold: {}".format(rep))
    return V, F


def write_stl(path, V, F):
    T = np.asarray(V, np.float32)[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(F), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, T
    with open(path, "wb") as f:
        f.write(b"lithocam statue (decimated)".ljust(80, b" "))
        f.write(np.uint32(len(F)).tobytes())
        f.write(rec.tobytes())


def facing_deg(work_xyz) -> float:
    """Direction from the table axis to the robot base, deg in the work frame (work_rpy = 0)."""
    return math.degrees(math.atan2(-work_xyz[1], -work_xyz[0]))


# ---------------------------------------------------------------- reach check (UR10e placement and statue size)
def reach_fraction(robot_name, V, F, work, spindle, tool, n=80, seed=3):
    """Fraction of n surface samples (area weighted) the arm reaches with the tool along the normal leaned 0.3
    towards +z (tilt at most 110 deg), the table turned so that axis faces the robot; spins every 90 deg tried."""
    from lithocam import statue as S
    from lithocam.studio import program
    rng = np.random.default_rng(seed)
    C, N, A = S.face_geometry(V, F)
    idx = rng.choice(len(F), size=n, p=A / A.sum())
    st = program.Station(robot=robot_name, work_xyz=list(work), spindle=spindle)
    robot = program.load_robot(robot_name)
    robot.tcp_offset = st.tool_tcp(tool)
    fac = facing_deg(work)
    W = st.work_frame()
    ok = 0
    q = np.radians(HOME[robot_name])
    for k in idx:
        a = N[k] + 0.3 * np.array([0, 0, 1.0])
        a = S._clamp_tilt((a / np.linalg.norm(a))[None, :], 110.0)[0]
        tb = S.table_for_axis(a, fac)
        Wt = W.copy()
        Wt[:3, :3] = W[:3, :3] @ S.rot_z(tb)
        got = False
        for spin in np.radians(np.arange(0, 360, 90)):
            T = program.tool_pose(Wt, C[k], a, spin)
            qq, good = program.solve_start(robot, T, q, tries=2)
            if good:
                got = True
                break
        ok += got
    return ok / n


def reach_block(robot_name, V, work, spindle, tool, margin, n=60, seed=5):
    """Fraction of n points spread through the block round the statue (roughing visits all of it) that the arm
    reaches with the roughing tool tilted 30, 50, 70 or 90 deg towards itself, at a random table angle."""
    from lithocam import statue as S
    from lithocam.studio import program
    rng = np.random.default_rng(seed)
    lo, hi = V.min(0) - [margin, margin, 0.0], V.max(0) + margin
    P = lo + rng.random((n, 3)) * (hi - lo)
    st = program.Station(robot=robot_name, work_xyz=list(work), spindle=spindle)
    robot = program.load_robot(robot_name)
    robot.tcp_offset = st.tool_tcp(tool)
    fac = facing_deg(work)
    W = st.work_frame()
    q = np.radians(HOME[robot_name])
    ok = 0
    for p in P:
        a = S.facing_axis(0.0, float(rng.choice([30.0, 50.0, 70.0, 90.0])), fac)
        pp = S.rot_z(float(rng.uniform(0, 360))) @ p
        got = False
        for spin in np.radians(np.arange(0, 360, 90)):
            qq, good = program.solve_start(robot, program.tool_pose(W, pp, a, spin), q, tries=2)
            if good:
                got = True
                break
        ok += got
    return ok / n


def choose_ur_cell(glb, tools):
    """Statue height and work frame for the UR10e, tallest first: the first height for which one placement reaches
    every sampled surface point with the finishing tool (normal leaned up, table facing) and 95 % of the points spread
    through the block with the roughing tool at the setup tilts (the reach check is printed). A check of surface
    points alone passed at every height tried and left the roughing of the block corners out of reach."""
    from lithocam import statue as S
    rows = []
    best = None
    c = CELLS["ur10e"]
    for h in sorted(UR_HEIGHTS, reverse=True):
        V, F = load_statue(glb, h)
        Vd, Fd = S.decimate(V, F, 2.0)
        for w in UR_WORKS:
            fr = reach_fraction("ur10e", Vd, Fd, w, c["spindle"], tools[c["finish"]["tool"]], n=50)
            fb = reach_block("ur10e", Vd, w, c["spindle"], tools[c["rough"]["tool"]], c["margin"]) if fr >= 0.99 \
                else None
            rows.append((h, w, fr, fb))
            print("  UR10e reach check: statue {:.0f} mm, table at {} m: surface {:.0%}, block {}".format(
                h, w, fr, "-" if fb is None else "{:.0%}".format(fb)))
            if fb is not None and fb >= 0.95:
                best = (h, w, fr, fb)
                break
        if best is not None:
            break
    if best is None:
        best = max(rows, key=lambda r: (r[3] or 0.0, r[2], -r[0]))
    return best, rows


# ---------------------------------------------------------------- diamond-wire blank
def wire_blank(name, cell, Vd, Fd, stock, out):
    """Two-view diamond-wire blank (examples/bunny_wire_and_mill.py): the side (x, z) and front (y, z) silhouettes of
    the part, closed by the wire radius + 2 mm and offset by the clearance, each cut as one ordered ruled face from the
    table over the top; the blank is the block cut by both prisms (Manifold). Writes OUT/statue_cuts_<robot>.json and
    the blank STL (OUT and the user cache). Returns the program steps, paths and volumes."""
    sys.path.insert(0, str(ROOT / "examples"))
    import bunny_wire_and_mill as pipe
    import manifold3d as mf
    w = cell["wire"]
    rw = 3.6                                            # wire radius (7.2 mm beads, the WIRE7 tool)
    tris = Vd[Fd]
    lo = np.array([stock["xmin"], stock["ymin"], stock["zmin"]])
    hi = np.array([stock["xmax"], stock["ymax"], stock["zmax"]])
    side = pipe.silhouette(tris[:, :, [0, 2]], close_r=rw + 2.0, clearance=w["clearance"])
    front = pipe.silhouette(tris[:, :, [1, 2]], close_r=rw + 2.0, clearance=w["clearance"])
    Qs, Ns = pipe.open_profile(side, v_floor=2.0, spacing=w["spacing"])
    Qf, Nf = pipe.open_profile(front, v_floor=2.0, spacing=w["spacing"])
    phi = facing_deg(cell["work"])
    # cut order and table angles so the waste falls sideways, not towards the robot: each face is cut with its wire
    # pointing at the robot (side face: the wire along part y, table phi - 90; front face: along part x, table phi),
    # so the pieces it frees lie left and right of the robot's line of sight
    faces = [pipe.profile_face(0, Qs, Ns, "side", lo, hi, w["overhang"], 3, w["spacing"], phi - 90.0),
             pipe.profile_face(1, Qf, Nf, "front", lo, hi, w["overhang"], 3, w["spacing"], phi)]
    # each face starts and ends at the table; rulings rising outside the block before the first and after the last
    # lift the wire clear of the table, so the joint moves to and from home stay above it; 180 mm, because with the
    # bow rolled down the UR10e flange sits up to ~150 mm under the wire (the first lead ruling at 120 mm put it 24 mm
    # under the table top)
    def up(r, dz):
        return dict(r, p0=[r["p0"][0], r["p0"][1], r["p0"][2] + dz], p1=[r["p1"][0], r["p1"][1], r["p1"][2] + dz])
    lift = (6, 5, 4, 3, 2, 1)
    for f in faces:
        rs = f["rulings"]
        f["rulings"] = [up(rs[0], 30.0 * k) for k in lift] + rs + [up(rs[-1], 30.0 * k) for k in lift[::-1]]
    ruled = "statue_cuts_{}.json".format(name)
    (out / ruled).write_text(json.dumps({"faces": faces, "rules": {"source": "two-view silhouette profiles, closed by "
                                         "{:.1f} mm, +{:g} mm clearance".format(rw + 2.0, w["clearance"])},
                                         "scale": 1.0}, indent=1), encoding="utf-8")
    if WRITE_CACHE:
        shutil.copyfile(out / ruled, data_dir() / ruled)
    block = mf.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))
    span = float(np.max(hi - lo)) * 3
    blank = block ^ pipe.extrude_outline(side, "side", span) ^ pipe.extrude_outline(front, "front", span)
    bm = blank.to_mesh()
    Vb = np.asarray(bm.vert_properties)[:, :3]
    Fb = np.asarray(bm.tri_verts, dtype=np.int64)
    stl = "statue_{}_wire_blank.stl".format(name)
    write_stl(out / stl, Vb, Fb)
    if WRITE_CACHE:
        write_stl(data_dir() / stl, Vb, Fb)
    from lithocam import meshfix
    part_v = abs(meshfix.signed_volume(Vd, Fd))
    print("  wire blank: block {:.1f} dm3 -> blank {:.1f} dm3 (part {:.1f} dm3); {} + {} rulings at {:g} mm".format(
        block.volume() / 1e6, blank.volume() / 1e6, part_v / 1e6, len(faces[0]["rulings"]),
        len(faces[1]["rulings"]), w["spacing"]))
    steps = [{"kind": "comment", "params": {"text": "Diamond wire: side and front silhouettes of the statue, + {:g} mm"
                                            .format(w["clearance"])}, "label": ""},
             {"kind": "set_tool", "params": {"tool": "WIRE7"}, "label": ""},
             {"kind": "movej", "params": {"joints": HOME[name], "speed": 50.0}, "label": "Home"},
             {"kind": "setup", "params": {"stock_margin": 0.0, "yaw": 0.0, "tilt": 0.0}, "label": "Turntable setup"},
             ]
    # one wire step per face, home between them: the joint move from the end of one face (the wire at the table on
    # the far side) to the start of the next would otherwise swing the bow through the table. The moves from home
    # into a face and back go through the link planner (studio.program, lithocam.linkplan) when the straight joint
    # move would take the wire or the bow under the table. (A fixed "over the block" joint position used before
    # put the UR10e bow beam into its forearm, 2.9 mm deep, and the planner refused every link from it.)
    for f in faces:
        steps += [{"kind": "wire_ruled", "params": {"faces": str(f["index"]), "max_step_deg": 30.0, "feed": 60.0,
                                                    "rolls": "-60,-30,0,30,60", "table_window_deg": 20.0,
                                                    "table_step_deg": 10.0},
                   "label": "Wire: {} profile (example feed)".format("side" if f["index"] == 0 else "front")},
                  {"kind": "movej", "params": {"joints": HOME[name], "speed": 50.0}, "label": "Home"}]
    return {"steps": steps, "ruled_name": ruled, "blank_path": (out / stl).resolve(), "blank_name": stl,
            "block_dm3": round(block.volume() / 1e6, 3), "blank_dm3": round(blank.volume() / 1e6, 3),
            "wire_removed_dm3": round((block.volume() - blank.volume()) / 1e6, 3),
            "left_for_milling_dm3": round((blank.volume() - part_v) / 1e6, 3), "part_dm3": round(part_v / 1e6, 3),
            "rulings": [len(f["rulings"]) for f in faces], "spacing_mm": w["spacing"],
            "clearance_mm": w["clearance"]}


def offcut_hook(stock, station, after):
    """After a wire cut: the freed pieces in the stock and their fall zones (lithocam.offcut, built separately). When
    the module is not there yet the hook reports itself pending; no fallback analysis is written here."""
    try:
        from lithocam import offcut
    except ImportError:
        return {"after": after, "status": "pending: lithocam.offcut is not available yet"}
    tt = station.turntable or {}
    try:
        support = offcut.Support(table_z=0.0, table_radius=500.0 * float(tt.get("diameter", 0.8)))
        dens = offcut.density_for(station.material)[0]
        pieces = offcut.analyse(stock, support, gravity=(0.0, 0.0, -1.0), density=dens)
    except Exception as e:   # noqa: BLE001  (the module is new; report, do not stop the demo)
        return {"after": after, "status": "offcut.analyse failed: {}".format(e)}
    rows = []
    for pc in pieces:
        row = {"id": int(pc.id), "volume_dm3": round(float(pc.volume_mm3) / 1e6, 3),
               "mass_kg": None if pc.mass_kg is None else round(float(pc.mass_kg), 1),
               "density_source": pc.density_source, "stable": bool(pc.stable), "falls": bool(pc.falls),
               "margin_mm": float(pc.margin_mm), "support": list(pc.support),
               "tip_dir_world": None if pc.tip_dir_world is None else np.round(pc.tip_dir_world, 3).tolist()}
        try:
            fz = offcut.fall_zone(pc, table=support)
            row["fall_zone_contacts"] = [{k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                          for k, v in c.items()} for c in fz.contacts]
            row["fall_zone"] = fz.summary()
        except Exception as e:   # noqa: BLE001
            row["fall_zone"] = "offcut.fall_zone failed: {}".format(e)
        rows.append(row)
    big = max(rows, key=lambda r: r["volume_dm3"]) if rows else None
    return {"after": after, "status": "ok", "pieces": len(rows),
            "largest_volume_dm3": big["volume_dm3"] if big else 0.0, "largest_mass_kg": big["mass_kg"] if big else None,
            "pieces_with_fall_contacts": sum(1 for r in rows if r.get("fall_zone_contacts")), "rows": rows}


def _blank_of(station):
    """The wire blank mesh (V, F) named by the station's roughing steps, or None."""
    from lithocam import statue as S
    from lithocam.studio import cam
    for prog in station.programs:
        for s in prog.steps:
            if s.kind == "statue_rough" and s.params.get("blank"):
                return S.weld(cam.load_stl(S.expand_data_path(s.params["blank"])))
    return None


def wire_offcuts(path, name, cell, V, F):
    """The wire stage alone (Tesseract IK, no collision checks) and the offcut hook after each face."""
    from lithocam.studio import api, planner, program
    s = api.Session.open(path)
    be = planner.make_backend(s.station, program.CELLS)
    ex = program.expand(s.station, s.robot, s._prog("WireBlank"), s._tool_map(), s.part,
                        backend=IKOnly(be) if be else None)
    stock, _ = stock_stages(s.station, s.robot, [("WireBlank", ex)], s._tool_map(), cell["sim_cell"], V, F,
                            _blank_of(s.station))
    return {"wire_stage_stock": stock["stages"], "offcuts": stock["offcuts"]}


def cl_time(moves, feed, rapid_mm_s=100.0) -> float:
    """Seconds along CL moves: feeds at `feed` mm/min, plunges at half, rapids at rapid_mm_s (no acceleration)."""
    t = 0.0
    for a, b in zip(moves, moves[1:]):
        L = float(np.linalg.norm(np.asarray(b[1]) - np.asarray(a[1])))
        v = feed / 60.0 if b[0] == "feed" else feed / 120.0 if b[0] == "plunge" else rapid_mm_s
        t += L / v
    return t


def rough_times(st, tris, tools, wire):
    """Roughing time (CL estimate) from the wire blank and from the full block, the same setups and tool."""
    from lithocam.studio import cam
    out = {}
    steps = [s for s in st["programs"][1]["steps"] if s["kind"] == "statue_rough"]
    for key, blank in (("from_wire_blank", str(wire["blank_path"])), ("from_block", "")):
        secs, feed_m = 0.0, 0.0
        for s in steps:
            p = dict(s["params"], blank=blank)
            tool = tools[p.pop("tool")]
            mv = cam.GENERATORS["statue_rough"](tris, None, tool, st["stock"], **p)
            secs += cl_time(mv, float(p["feed"]))
            feed_m += cam.path_length(mv)[0] / 1000
        out[key] = {"seconds": round(secs, 1), "feed_m": round(feed_m, 1)}
    return out


# ---------------------------------------------------------------- stations
def cell_name(cell) -> str:
    return next(k for k, c in CELLS.items() if c["spindle"] == cell["spindle"])


def _steps_finishing(kind, c, cell, params, tris, tool, sectors_fn):
    """Steps of a finishing-type stage: one step with the table as E1, or one setup and step per table index."""
    out = []
    regions = params.pop("regions", None)
    if regions:                       # sub-region mode: one step per region (head above a z, a fold box), home between
        params.pop("bands", None)
        if cell["table"] != "e1":
            raise ValueError("the sub-region mode is written for the table as E1 (IRB 6700)")
        out.append({"kind": "setup", "params": {"stock_margin": 0.0, "yaw": 0.0, "tilt": 0.0}, "label": "Table 0 deg"})
        for name, reg in regions:
            out.append({"kind": kind, "params": dict(params, table="e1", region=reg),
                        "label": "{} region {} (table as E1)".format(c, name)})
            out.append({"kind": "movej", "params": {"joints": HOME[cell_name(cell)], "speed": 50.0}, "label": "Home"})
        return out
    if cell["table"] == "e1":
        out.append({"kind": "setup", "params": {"stock_margin": 0.0, "yaw": 0.0, "tilt": 0.0}, "label": "Table 0 deg"})
        bands = params.pop("bands", None)
        if not bands:
            out.append({"kind": kind, "params": dict(params, table="e1"), "label": "{} (table as E1)".format(c)})
            return out
        for z0, z1 in bands:          # one step per height band: the planner solves each band on its own
            out.append({"kind": kind, "params": dict(params, table="e1", region="{:.3f},{:.3f}".format(z0, z1)),
                        "label": "{} z {:.0f}-{:.0f} mm (table as E1)".format(c, z0, z1)})
            out.append({"kind": "movej", "params": {"joints": HOME[cell_name(cell)], "speed": 50.0}, "label": "Home"})
        return out
    params.pop("bands", None)
    for a in sectors_fn(kind, params):
        out.append({"kind": "setup", "params": {"stock_margin": 0.0, "yaw": float(a), "tilt": 0.0},
                    "label": "Table index {:.0f} deg".format(a)})
        out.append({"kind": kind, "params": dict(params, table="index", table_deg=float(a), sector_deg=UR_SECTOR),
                    "label": "{} (index {:.0f} deg)".format(c, a)})
        out.append({"kind": "movej", "params": {"joints": HOME["ur10e"], "speed": 50.0}, "label": "Home"})
    return out


def _chain_of(steps, tools):
    """The `previous` entries of finishing-type steps (statue_ops: kind, tool geometry, the step's parameters), one
    per distinct plan (index-table steps of one tool share one plan)."""
    from lithocam.studio import statue_ops
    out, seen = [], set()
    skip = ("tool", "table", "table_deg", "sector_deg", "feed", "rpm", "spins", "tolerance", "e1_rate", "e1_min",
            "e1_max", "clearance", "facing_offset")
    for s_ in steps:
        if s_["kind"] not in ("statue_finish5", "statue_rest"):
            continue
        p = {k: v for k, v in s_["params"].items() if k != "tool"}
        key = json.dumps({k: v for k, v in p.items() if k not in skip}, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        out.append({"kind": s_["kind"], "tool": statue_ops.tool_spec(tools[s_["params"]["tool"]]), "params": p})
    return out


def tooling_report(cell, tools):
    """The tooling options of statue_tooling.csv (status, reason, extension) and the long-reach deflection check
    (statue.long_reach_check) of the finishing ball at its stickout, at 120 and 160 mm, and of each ladder tool on
    its extension holder. The engagement: the scallop stepover times the roughing allowance (an upper estimate)."""
    from lithocam import statue as S
    from lithocam.studio import spindles
    f = cell["finish"]
    fin = tools[f["tool"]]
    so = spindles.stickout(fin)
    ae = float(S.scallop_stepover(float(fin.diameter) / 2, SCALLOP))
    ap = float(cell["rough"]["allowance"])
    rows = []
    for o in S.tooling_options(TOOLING, tools):
        rows.append({k: o[k] for k in ("option", "description", "holder", "holder_part_no", "tool", "status",
                                       "reason", "projection_mm", "sources")} | {"extension": o["extension"]})
    checks = {"{}_{:g}mm".format(fin.id, L): S.long_reach_check(cell["material"], fin, L, (), ae, ap, f["feed"],
                                                                f["rpm"], baseline_stickout=so)
              for L in (so, 120.0, 160.0)}
    opts = {o["option"]: o for o in S.tooling_options(TOOLING, tools)}
    for rs in cell.get("ladder", []):
        o = opts.get(rs.get("option", ""))
        if o is None or o["status"] != "ok":
            continue
        t = tools[rs["tool"]]
        checks["{}_on_{}".format(t.id, o["option"])] = S.long_reach_check(
            cell["material"], t, spindles.stickout(t), o["extension"],
            float(S.scallop_stepover(float(t.diameter) / 2, SCALLOP)), ap, rs["feed"], rs["rpm"],
            baseline_stickout=spindles.stickout(t))
    return {"options": rows, "long_reach": checks, "note": "deflection: force and stiffness ratio from sourced data; "
            "the tip deflection in mm needs the tool modulus, which lithocam does not source (see 'missing')"}


def _ladder_scope(steps, tris, tools):
    """The rung steps worth their machining time (MIN_GAIN cm2/h, statue_ops.rung_value); every step when MIN_GAIN
    is 0. A dropped rung step leaves its region to the next rung (it is not in the chain of earlier tools)."""
    from lithocam.studio import statue_ops
    if MIN_GAIN <= 0:
        return steps
    out = []
    for s_ in steps:
        if s_["kind"] != "statue_rest":
            out.append(s_)
            continue
        p = {k: v for k, v in s_["params"].items() if k != "tool"}
        v = statue_ops.rung_value(tris, tools[s_["params"]["tool"]], "statue_rest", **p)
        v.update(label=s_["label"], region=p.get("region", ""), min_gain_cm2_per_h=MIN_GAIN,
                 kept=bool(v["cm2_per_h"] >= MIN_GAIN))
        RUNG_VALUES.append(v)
        print("  rung {} {}: {} cm2 in {:.2f} h = {} cm2/h -> {}".format(
            v["tool"], v["region"], v["gain_cm2"], v["hours"], v["cm2_per_h"], "kept" if v["kept"] else "dropped"))
        if v["kept"]:
            out.append(s_)
    # a Home after a dropped step stays; two Homes in a row cost nothing on the robot
    return out


def build_station(name, cell, part_path, Vd, Fd, tools, out, part_rel, scan=None, reference=None):
    """The station dict of one robot (programs WireBlank, Rough, Finish, Detail), the setup plan and the wire blank."""
    from lithocam import statue as S
    from lithocam.studio import spindles, statue_ops
    sp = spindles.preset(cell["spindle"])
    fac = facing_deg(cell["work"])
    zmax = float(Vd[:, 2].max())
    rmax = float(np.max(np.hypot(Vd[:, 0], Vd[:, 1])))
    table_r = rmax + 2 * cell["margin"]
    tab = S.table_mesh(table_r, 40.0)
    fin = S.cutter_from_tool(tools[cell["finish"]["tool"]], sp)
    t0 = time.perf_counter()
    plan = S.plan_setups(Vd, Fd, fin, facing_deg=fac, table_step_deg=30.0, tilts=TILTS, cell=cell["plan_cell"],
                         obstacles=[tab])
    rough_setups = [s for s in plan.setups if s.tilt_deg <= 90.0 + 1e-9]
    # the uncovered area per finishing band: line of sight (no candidate setup reaches it with this tool and spindle)
    # or the setup cap (a candidate reaches it, it was not chosen)
    fc = Vd[Fd].mean(1)
    nbands = max(int(cell["finish"].get("bands", 0) or 0), 1)
    bedges = np.linspace(-1.0, zmax + 1.0, nbands + 1)
    plan.band_split = {"z {:.0f}-{:.0f}".format(a, b): plan.uncovered_split((fc[:, 2] >= a) & (fc[:, 2] < b))
                       for a, b in zip(bedges[:-1], bedges[1:])}
    if scan is not None:                    # the same cover on the part as scanned, for comparison
        plan.scan_report = S.plan_setups(scan[0], scan[1], fin, facing_deg=fac, table_step_deg=30.0, tilts=TILTS,
                                         cell=cell["plan_cell"], obstacles=[tab]).report()
    print("  setups ({:.1f} s): {}; uncovered {:.1f} cm2 of {:.1f} cm2".format(
        time.perf_counter() - t0, len(plan.setups), plan.uncovered_area / 100, plan.total_area / 100))
    for s in plan.setups:
        print("    " + s.text())
    lo, hi = Vd.min(0), Vd.max(0)
    m = cell["margin"]
    stock = {"xmin": float(lo[0] - m), "xmax": float(hi[0] + m), "ymin": float(lo[1] - m), "ymax": float(hi[1] + m),
             "zmin": 0.0, "zmax": float(hi[2] + m)}
    wire = wire_blank(name, cell, Vd, Fd, stock, out)
    common = {"facing_deg": round(fac, 6), "spindle": cell["spindle"], "table_radius": round(table_r, 3),
              "table_height": 40.0, "facing_offset": FACING_OFFSET}
    model = dict(common, field_cell=cell["field_cell"], field_max=90.0)
    if reference:                           # finishing, rest and trace: verdicts and leftover against the scan
        model["reference"] = str(reference)
    tris = Vd[Fd]

    def sectors(kind, params):
        p = dict(params)
        tool = tools[p.pop("tool")]
        return statue_ops.sectors_used(tris, tool, kind, UR_SECTOR, **p)
    r = cell["rough"]
    rough = [{"kind": "comment", "params": {"text": "Feeds and spindle speeds are EXAMPLE values"}, "label": ""},
             {"kind": "movej", "params": {"joints": HOME[name], "speed": 50.0}, "label": "Home"},
             {"kind": "set_tool", "params": {"tool": r["tool"]}, "label": ""}]
    st_text = statue_ops.setups_text(rough_setups)
    for k, s in enumerate(rough_setups):
        rough.append({"kind": "setup", "params": {"stock_margin": 0.0, "yaw": round(s.table_deg + FACING_OFFSET, 6),
                                                  "tilt": 0.0},
                      "label": "Setup {}: table {:.0f} deg".format(k + 1, s.table_deg + FACING_OFFSET)})
        rough.append({"kind": "statue_rough", "params": dict(common, tool=r["tool"], setups=st_text, index=k,
                                                             stepdown=r["stepdown"], stepover=r["stepover"],
                                                             allowance=r["allowance"], feed=r["feed"], rpm=r["rpm"],
                                                             stock_cell=cell["stock_cell"], clearance=20.0, spins=8,
                                                             tolerance=0.05, blank=str(wire["blank_path"])),
                      "label": "Rough {} setup {} (table {:.0f}, tilt {:.0f}) (example feed)".format(
                          r["tool"], k + 1, s.table_deg, s.tilt_deg)})
        rough.append({"kind": "movej", "params": {"joints": HOME[name], "speed": 50.0}, "label": "Home"})
    rough.append({"kind": "movej", "params": {"joints": HOME[name], "speed": 50.0}, "label": "Home"})
    f = cell["finish"]
    fparams = dict(model, tool=f["tool"], stepover=f["stepover"], step=f["step"], allowance=f["allowance"],
                   feed=f["feed"], rpm=f["rpm"], tilt_max_deg=110.0, axis_rate=2.0, smooth=7, clearance=15.0,
                   spins=8, tolerance=0.1, e1_rate=1.0, scallop=SCALLOP)
    nb = int(f.get("bands", 0))
    edges = np.linspace(-1.0, zmax + 1.0, max(nb, 1) + 1)
    if nb > 1:
        fparams["bands"] = [(round(float(a), 3), round(float(b), 3)) for a, b in zip(edges[:-1], edges[1:])]
    if REGIONS:
        fparams["regions"] = list(REGIONS)
    finish = [{"kind": "comment", "params": {"text": "Feeds and spindle speeds are EXAMPLE values"}, "label": ""},
              {"kind": "movej", "params": {"joints": HOME[name], "speed": 50.0}, "label": "Home"},
              {"kind": "set_tool", "params": {"tool": f["tool"]}, "label": ""}]
    finish += _steps_finishing("statue_finish5", "Finish {} on the mesh (example feed)".format(f["tool"]), cell,
                               fparams, tris, tools[f["tool"]], sectors)
    if FINISHING_INDEX and cell["table"] == "e1":       # opt-in: one setup and step per used table position
        finish = statue_ops.indexed_program(finish, tris, tools, FINISHING_INDEX)
    finish.append({"kind": "movej", "params": {"joints": HOME[name], "speed": 50.0}, "label": "Home"})
    # the tool ladder over the whole statue (ruling S2): each tool's region is what the balls before it left (their
    # generated passes, statue.envelope_gap along the normal) above LEFTOVER, grown by two rings of faces
    chain = _chain_of(finish, tools)
    options = {o["option"]: o for o in S.tooling_options(TOOLING, tools)}
    extensions = {}
    detail = [{"kind": "comment", "params": {"text": "Feeds and spindle speeds are EXAMPLE values"}, "label": ""},
              {"kind": "movej", "params": {"joints": HOME[name], "speed": 50.0}, "label": "Home"}]
    for rs in cell["ladder"]:
        ext = ""
        if rs.get("option"):
            o = options[rs["option"]]
            if o["status"] != "ok":
                print("  tooling option {} skipped: {}".format(rs["option"], o["reason"]))
                continue
            ext = "; ".join("{:g},{:g}".format(d, ln) for d, ln in o["extension"])
            extensions[rs["tool"]] = round(o["projection_mm"], 3)
        rparams = dict(model, tool=rs["tool"], previous=json.dumps(chain), leftover_tol=LEFTOVER,
                       stepover=rs.get("stepover", 0.0), scallop=rs.get("scallop", 0.0), step=rs["step"],
                       feed=rs["feed"], rpm=rs["rpm"], mode="both", tilt_max_deg=110.0, clearance=10.0, spins=8,
                       tolerance=0.02, e1_rate=1.0, min_length=6.0, extension=ext)
        if nb > 1:
            rparams["bands"] = fparams.get("bands") or [(round(float(a), 3), round(float(b), 3)) for a, b in
                                                        zip(edges[:-1], edges[1:])]
        if REGIONS:
            rparams["regions"] = list(REGIONS)
        detail.append({"kind": "set_tool", "params": {"tool": rs["tool"]}, "label": ""})
        steps = _steps_finishing("statue_rest", "Rest and pencil {}{} (example feed)".format(
            rs["tool"], " on the extension holder" if ext else ""), cell, rparams, tris, tools[rs["tool"]], sectors)
        steps = _ladder_scope(steps, tris, tools)
        detail += steps
        chain = chain + _chain_of(steps, tools)
    t = cell["trace"]
    tparams = dict(model, tool=t["tool"], step=t["step"], min_curvature=t["min_curvature"],
                   min_length=t["min_length"], previous_radius=float(tools[f["tool"]].diameter) / 2,
                   previous=json.dumps(chain), leftover_tol=LEFTOVER, feed=t["feed"], rpm=t["rpm"],
                   tilt_max_deg=110.0, clearance=10.0, spins=8, tolerance=0.02, e1_rate=1.0)
    if REGIONS:
        tparams["regions"] = list(REGIONS)
    detail.append({"kind": "set_tool", "params": {"tool": t["tool"]}, "label": ""})
    detail += _steps_finishing("statue_trace", "Trace valleys {} (example feed)".format(t["tool"]), cell, tparams,
                               tris, tools[t["tool"]], sectors)
    detail.append({"kind": "movej", "params": {"joints": HOME[name], "speed": 50.0}, "label": "Home"})
    turntable = {"diameter": round(2 * table_r / 1000, 4), "height": 0.04, "driven": cell["table"]}
    if cell["table"] == "io":
        turntable["io"] = UR_TABLE_IO
    st = {"title": "Statue on a turntable, {} ({})".format(
              "ABB IRB 6700, table as E1" if name == "irb6700" else "UR10e, indexed table", cell["material"]),
          "robot": name, "work_xyz": list(cell["work"]), "work_rpy": [0.0, 0.0, 0.0], "part_path": part_rel,
          "stock": stock, "tool_library": "", "tool_length": 0.0, "spindle": cell["spindle"],
          "material": cell["material"], "robot_factor": 1.0, "turntable": turntable, "cell_io": "default",
          "ruled_path": wire["ruled_name"],
          # link planning (lithocam.linkplan): the reconfiguration links after a split pass start and end a few mm
          # from the stone; RRT-Connect gets 15 s per link instead of the default 5 before a link is refused
          # The statue's links also need the reuse and retreat links (on by default since 2026-11-22) and its cut
          # samples and link ends the repair ladder (lithocam.studio.statue_repair; off by default): a spin about the
          # tool axis, a tilt of at most 10 degrees about the ball centre, another arm configuration, a table change
          # of at most 15 degrees. The sizes are assumptions searched on this example (docs/STATUE_MILLING.md)
          "link_planning": {"budget_s": 15.0, "reuse_links": True, "retreat_links": True,
                            "repair_ladder": dict(REPAIR_LADDER)},
          "collision_part": dict(COLLISION_PART), "tool_extensions": extensions or None,
          # the cable allowance (studio.cell_limits): EXAMPLE data so the example can post, not a measurement of
          # any real cell (EXAMPLE_CABLE below). A real cell enters its own; with none, nothing posts
          "cable_allowance": EXAMPLE_CABLE.get(name),
          "programs": [{"name": "WireBlank", "steps": wire["steps"]}, {"name": "Rough", "steps": rough},
                       {"name": "Finish", "steps": finish}, {"name": "Detail", "steps": detail}]}
    return st, plan, rough_setups, wire


# ---------------------------------------------------------------- simulation, stock, posting
def count_collisions(backend, ex, station, every=1):
    """Samples of an expansion that collide (Tesseract), at the sample's table angle. The cell is set up for the
    station first (cellscene.prepare: table, floor, fixtures, clearances, as the planner's cell), so no sample is
    counted against a bare cell (the collisions-off pass runs before any expansion has prepared the backend)."""
    from lithocam import cellscene
    from lithocam.studio.planner import collides
    if backend is None:
        return None
    serr, swarn = cellscene.prepare(backend, station)
    for m in serr + swarn:
        print("    cellscene.prepare:", m)
    cellscene.refuse(serr)          # fail closed: a cell with set-up errors counts nothing (never 0 collisions)
    n = 0
    last_yaw = None
    for seg in ex.segments:
        if not len(seg.q):
            continue
        if not getattr(backend, "table_axis", False) and hasattr(backend, "place_part") and seg.yaw != last_yaw:
            backend.place_part(backend.work, seg.yaw)
            last_yaw = seg.yaw
        for k in range(0, len(seg.q), every):
            e = float(seg.e1[k]) if seg.e1 is not None and len(seg.e1) == len(seg.q) else None
            n += bool(collides(backend, seg.q[k], e))
    return n


def resample_stock(src, dst):
    """Trilinear resample of SdfStock `src` onto the grid of `dst` (in place); outside src's grid is air. The
    distances are clipped to dst's band."""
    idx = [(dst.origin[k] + dst.cell * np.arange(dst.shape[k]) - src.origin[k]) / src.cell for k in range(3)]
    lim = dst.band * dst.cell
    S_ = src.sdf
    for i in range(dst.shape[0]):                     # one x slice at a time keeps the memory small
        x = idx[0][i]
        X, Y, Z = np.meshgrid([x], idx[1], idx[2], indexing="ij")
        P = np.stack([X[0], Y[0], Z[0]], -1)
        i0 = np.floor(P).astype(np.int64)
        t = P - i0
        val = np.zeros(P.shape[:2])
        ok = np.all((i0 >= 0) & (i0 + 1 < np.array(S_.shape)), axis=-1)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (t[..., 0] if dx else 1 - t[..., 0]) * (t[..., 1] if dy else 1 - t[..., 1]) * \
                        (t[..., 2] if dz else 1 - t[..., 2])
                    j = np.where(ok[..., None], i0 + [dx, dy, dz], 0)
                    val += w * S_[j[..., 0], j[..., 1], j[..., 2]]
        dst.sdf[i] = np.clip(np.where(ok, val, lim), -lim, lim).astype(np.float32)
    return dst


def stock_stages(station, robot, expansions, tools, cell_mm, V, F, blank=None, machinable_part=None, initial=None):
    """Cut a voxel stock along every feed sample of the expansions in order (studio.process tool models); after each
    program: removed volume, leftover outside the part (volume, largest and mean thickness) and gouge into it.
    initial: an SdfStock to start from (the planned rough stock of the sub-region mode), resampled onto the grid."""
    from lithocam import statue as S
    from lithocam.studio import process
    st = process.stock_box(station, cell_mm)
    if initial is not None:
        resample_stock(initial, st)
    part = S.occupancy(V, F, st.origin, st.cell, st.shape)
    mpart = None if machinable_part is None else S.occupancy(machinable_part[0], machinable_part[1], st.origin,
                                                             st.cell, st.shape)
    pf = S.Field(part, st.origin, st.cell, 80.0)
    inner = S.Field(~part, st.origin, st.cell, 20.0)
    v_part = float(part.sum()) * st.cell ** 3
    models, out, W_inv = {}, [], {}
    offcuts = []
    from lithocam.gpu import stock as gstock
    for name, ex in expansions:
        t0 = time.perf_counter()
        removed, cuts = 0.0, 0
        last_wire = None
        n_gpu = 0
        for seg in ex.segments:
            if len(seg.q) and seg.feed.any():
                if seg.tool not in models:
                    try:
                        models[seg.tool] = process.tool_model(tools[seg.tool], station.robot, robot)
                    except (KeyError, ValueError):
                        models[seg.tool] = None
                m = models[seg.tool]
                if m is not None and m["kind"] in gstock.GPU_KINDS:
                    n_gpu += int(np.count_nonzero(seg.feed[1:]))
        use_gpu, why = gstock.choose(n_gpu)
        batch = process.batch_fk()
        cutter = gstock.StockCutter(st, gpu=True) if use_gpu else None
        sdf_before = st.sdf.copy() if use_gpu else None
        for seg in (ex.segments if use_gpu else []):           # the GPU path: whole segments in batches
            if not len(seg.q) or not seg.feed.any():
                continue
            if name == "WireBlank" and last_wire is not None and seg.label != last_wire:
                cutter.flush()
                offcuts.append(offcut_hook(cutter.host(), station, last_wire))
            if name == "WireBlank":
                last_wire = seg.label
            if seg.tool not in models:
                try:
                    models[seg.tool] = process.tool_model(tools[seg.tool], station.robot, robot)
                except (KeyError, ValueError):
                    models[seg.tool] = None
            m = models[seg.tool]
            if m is None:
                continue
            P = process.tool_poses_mm(station, robot, seg, W_inv)
            ks = np.nonzero(np.asarray(seg.feed[1:], bool))[0] + 1
            if m["kind"] in gstock.GPU_KINDS:
                cutter.add(m, P[ks - 1], P[ks])
            else:                                                # wire, chisel: on the host, in order
                removed += float(cutter.flush().sum())
                hs = cutter.host()
                removed += sum(process.cut_step(hs, m, P[k - 1], P[k]) for k in ks)
                cutter.changed()
            cuts += len(ks)
        if use_gpu:
            removed += float(cutter.flush().sum())
            cutter.host()
        for seg in ([] if use_gpu else ex.segments):
            if not len(seg.q) or not seg.feed.any():
                continue
            if name == "WireBlank" and last_wire is not None and seg.label != last_wire:
                offcuts.append(offcut_hook(st, station, last_wire))       # one wire face finished
            if name == "WireBlank":
                last_wire = seg.label
            if seg.tool not in models:
                try:
                    models[seg.tool] = process.tool_model(tools[seg.tool], station.robot, robot)
                except (KeyError, ValueError):
                    models[seg.tool] = None
            m = models[seg.tool]
            if m is None:
                continue
            if batch:                     # one batch forward kinematics per segment (process.batch_fk)
                P = process.tool_poses_mm(station, robot, seg)
                for k in np.nonzero(np.asarray(seg.feed[1:], bool))[0] + 1:
                    removed += process.cut_step(st, m, P[k - 1], P[k])
                    cuts += 1
                continue
            prev = None
            for k in range(len(seg.q)):
                e = float(seg.e1[k]) if seg.e1 is not None and len(seg.e1) == len(seg.q) else float(seg.yaw)
                ek = round(e, 12)
                if ek not in W_inv:
                    W_inv[ek] = np.linalg.inv(process._turned_work(station, e))
                P = process.tool_pose_mm(robot, seg, seg.q[k], W_inv[ek])
                if prev is not None and seg.feed[k]:
                    removed += process.cut_step(st, m, prev, P)
                    cuts += 1
                prev = P
        if name == "WireBlank" and last_wire is not None:
            offcuts.append(offcut_hook(st, station, last_wire))
        wire_note = None
        if name == "WireBlank" and blank is not None:
            # the operator takes the freed waste away (an operator stop after the wire stage): material outside the
            # blank the wire cut out of the block leaves the stock before milling
            v_before = float((st.sdf < 0).sum()) * st.cell ** 3
            inside = S.occupancy(blank[0], blank[1], st.origin, st.cell, st.shape)
            st.sdf[~inside] = np.maximum(st.sdf[~inside], np.float32(0.5 * st.cell))
            wire_note = round((v_before - float((st.sdf < 0).sum()) * st.cell ** 3) / 1e6, 3)
        if use_gpu:      # widened by the GPU bound: never reports less leftover or less gouge than the CPU field
            occ, gone_w = gstock.material_widened(st.sdf, sdf_before)
            left = occ & ~part
            gone = part & gone_w
        else:
            occ = st.sdf < 0
            left = occ & ~part
            gone = part & ~occ
        idx = np.argwhere(left)
        th = pf.d[idx[:, 0], idx[:, 1], idx[:, 2]] if len(idx) else np.zeros(0)
        gi = np.argwhere(gone)
        depth = inner.d[gi[:, 0], gi[:, 1], gi[:, 2]] if len(gi) else np.zeros(0)
        zl = st.origin[2] + idx[:, 2] * st.cell if len(idx) else np.zeros(0)
        zg = st.origin[2] + gi[:, 2] * st.cell if len(gi) else np.zeros(0)
        zt = float(np.max(V[:, 2]))
        thirds = [(-1.0, zt / 3), (zt / 3, 2 * zt / 3), (2 * zt / 3, zt + 1e9)]
        by_band = {"z {:.0f}-{:.0f}".format(a, min(b, zt)): {
            "leftover_dm3": round(float(((zl >= a) & (zl < b)).sum()) * st.cell ** 3 / 1e6, 3),
            "leftover_mean_mm": round(float(th[(zl >= a) & (zl < b)].mean()) if ((zl >= a) & (zl < b)).any() else 0.0, 1),
            "gouge_deep_voxels": int(((depth > 1.01 * st.cell) & (zg >= a) & (zg < b)).sum())} for a, b in thirds}
        out.append({"program": name, "cuts": cuts, "removed_dm3": round(removed / 1e6, 3),
                    "leftover_dm3": round(float(left.sum()) * st.cell ** 3 / 1e6, 3),
                    "leftover_max_mm": round(float(th.max()) if len(th) else 0.0, 1),
                    "leftover_mean_mm": round(float(th.mean()) if len(th) else 0.0, 2),
                    "gouge_dm3": round(float(gone.sum()) * st.cell ** 3 / 1e6, 4),
                    "gouge_voxels_deeper_than_1_cell": int((depth > 1.01 * st.cell).sum()),
                    "by_height_third": by_band,
                    "waste_taken_away_dm3": wire_note,
                    "leftover_vs_machinable_dm3": None if mpart is None else
                    round(float((occ & ~mpart).sum()) * st.cell ** 3 / 1e6, 3),
                    "seconds": round(time.perf_counter() - t0, 1)})
        out[-1]["stock_device"] = ("GPU float32, figures widened by {:g} mm (over-removal) and {:g} mm "
                                   "(under-removal); {}".format(gstock.OVER_MM, gstock.UNDER_MM, cutter.info)
                                   if use_gpu else "CPU float64 ({}); tool poses by {}".format(
                                       why, "batch forward kinematics" if batch else "forward kinematics per sample"))
        print("    stock after {}: {}".format(name, out[-1]))
    res = {"cell_mm": cell_mm, "stock_dm3": round(float(np.prod([station.stock[b] - station.stock[a] for a, b in
                                                                   (("xmin", "xmax"), ("ymin", "ymax"),
                                                                    ("zmin", "zmax"))])) / 1e6, 3),
           "part_dm3": round(v_part / 1e6, 3), "stages": out, "offcuts": offcuts}
    from lithocam import finestock
    fine_cell = finestock.requested()            # LITHOCAM_FINE_STOCK (off by default): one more, finer stock per region
    if fine_cell:
        regions = [(n, region_faces(V, F, [(n, r)])) for n, r in REGIONS] if REGIONS else [("part", None)]
        crops = [finestock.crop_of(n, V, F, m, fine_cell, extra=None if machinable_part is None else {
            "machinable": (machinable_part[0], machinable_part[1], None if m is None else region_faces(
                machinable_part[0], machinable_part[1], [(n, r)]))}) for (n, m), (_, r) in zip(
            regions, REGIONS or [("part", None)])]
        res["fine"], _ = finestock.run(station, robot, expansions, tools, (V, F), crops, fine_cell, initial=initial,
                                       blank=blank, log=print)
    return res, st


# a refused post's diagnostic files: not a program (no robot extension), and their first line says so
DIAG_SUFFIX = ".diag.txt"
DIAG_FIRST_LINE = ("NOT A PROGRAM - lithocam diagnostic of a refused post; do not load or run it on a robot "
                   "controller")


def post_checked(ex, station, robot, tools, out, stem):
    """_post_checked; any other exception (a crash of the gate, the writer or the removal of an older file) is
    program.PostRefused with the reason, never raw (audit 2026-12-06 round 5)."""
    from lithocam.studio import program
    try:
        return _post_checked(ex, station, robot, tools, out, stem)
    except program.PostRefused:
        raise
    except Exception as e:          # noqa: BLE001
        raise program.PostRefused("not posted: {}: {}".format(type(e).__name__, e)) from None


def _post_checked(ex, station, robot, tools, out, stem):
    """Post through the post gate (program.gate_records, then program.write_checked: post.write_files with the
    controller profile's split, joint, E1 and Cartesian read-back) and write every file (main program first, the
    parts beside it, named after their routines). Choices stated, not hidden: the example spindles state no mass
    (allow_unknown_payload: a PLACEHOLDER load line in the program); the plan's collision choice is the
    expansion's (a plan without collision checks posts only with allow_no_collisions, recorded in the header);
    unreachable samples are posted with allow_unreachable (recorded in the header). A plan the gate refuses (an
    error: a refused link, a failed step, CHORD_GOUGE) is not posted: its files are written as a diagnostic named
    <stem>_REFUSED_diag.diag.txt (no gate header, read back the same way, first line DIAG_FIRST_LINE, never a robot
    program extension) so the posted-move measurements can run, and the refusal is returned. Returns {"files": [paths], "lines", "readback", "warnings", "gate": "posted" | refusal}."""
    from lithocam import post
    from lithocam.studio import program
    dialect = program.ROBOTS[station.robot][2]
    ext = post.EXTENSIONS[dialect]
    gate = "posted"
    # an older run's program or diagnostic of this stem is never left beside this run's result (audit 2026-12-05)
    for old in [Path(out) / (stem + ext)] + list(Path(out).glob(stem + "_p*" + ext)) + \
            list(Path(out).glob(stem + "_*_diag*" + DIAG_SUFFIX)):
        if old.exists():
            old.unlink()
    # parts named after the routine (<program>_p<k>) are not this stem's: kept, and named in a refusal
    older = program.older_program_note(Path(out) / (stem + ext), next(
        (r.data.get("name", "") for r in (getattr(ex, "records", None) or []) if r.kind == "start"), ""))
    try:
        recs = program.gate_records(station, ex, allow_unreachable=True, allow_no_collisions=not ex.collisions,
                                    tools=tools)
    except program.PostRefused as e:
        gate, recs, stem = str(e), list(ex.records), stem + "_REFUSED_diag"
    unreach = int(ex.unreachable)
    try:
        posted = program.write_checked(station, robot, recs, dialect, unreachable_ok=unreach,
                                       allow_unknown_payload=True, allow_placeholder_cog=True, bundle_header=True)
    except program.PostRefused as e:
        # the writer refused (e.g. the RAPID main module's data alone over the controller profile's line limit):
        # not posted. For the measurements the same records are written as one file without the split, named
        # <stem>_UNSPLIT_diag, and read back the same way (a read-back failure still raises)
        gate = (gate + " | " if gate != "posted" else "") + str(e)
        stem = stem + ("" if stem.endswith("_diag") else "_UNSPLIT_diag")
        try:
            posted = program.write_checked(station, robot, recs, dialect, unreachable_ok=unreach,
                                           allow_unknown_payload=True, allow_placeholder_cog=True, max_lines=0,
                                           allow_unsplit=True)
        except program.PostRefused as e2:
            raise program.PostRefused(str(e2) + (" " + older if older else "")) from None
    if gate != "posted" and older:
        gate += " " + older
    entries = []
    diag = stem.endswith("_diag")
    if not diag and len(posted.files) > 1:
        # a paged program: one program folder <out>/<stem>/, all or none, read back whole (studio.pagebundle)
        from lithocam.studio import pagebundle
        b = pagebundle.post_bundle(station, robot, recs, posted, dialect, Path(out) / stem,
                                   getattr(ex, "key", "") or "", {}, unreach, stem)
        return {"files": [Path(b.folder) / b.wrapper] + [Path(b.folder) / p.file for p in b.pages],
                "lines": posted.text.count("\n"), "readback": list(posted.readback) + list(b.readback),
                "warnings": list(posted.warnings), "gate": gate}
    for k, text in enumerate(posted.files):
        base = stem if k == 0 else post.program_name(text, dialect) or "{}_p{}".format(stem, k)
        if diag:
            # a diagnostic is never a robot program file (owner rule C3, 2026-12-05): .diag.txt, every part named
            # after the diagnostic, and a first line that says it is not a program
            base = base if k == 0 else "{}_{}".format(stem, base)
            fn = out / (base + DIAG_SUFFIX)
            text = DIAG_FIRST_LINE + "\n" + text
        else:
            fn = out / (base + ext)
        entries.append((fn, text))
    # every file through the one program writer: all or none, read back before it is moved into place (round 4);
    # a failed save raises program.PostRefused with the reason
    from lithocam.studio import progwrite
    paths = [Path(p) for p in progwrite.write_files(entries, stem)]
    return {"files": paths, "lines": posted.text.count("\n"), "readback": list(posted.readback),
            "warnings": list(posted.warnings), "gate": gate}


def cycle_time(ex, station):
    """Seconds of the cutting steps (feeds and rapids, studio estimate, no acceleration), table indices, E1 travel."""
    secs = sum(o["seconds"] or 0.0 for o in ex.ops)
    tables = [r for r in ex.records if r.kind == "table"]
    e1 = [r.data["e1"] for r in ex.records if r.kind in ("movej", "movel") and r.data.get("e1") is not None]
    travel = float(np.abs(np.diff(e1)).sum()) if len(e1) > 1 else 0.0
    from lithocam.studio import program
    ts = program.table_settings(station.turntable)
    return {"cutting_and_links_s": round(secs, 1), "table_indices": len(tables), "e1_travel_deg": round(travel, 1),
            "e1_time_at_placeholder_speed_s": round(travel / ts["e1_speed_deg_s"], 1) if travel else 0.0}


class IKOnly:
    """A Tesseract backend used for its IK branches only, with no collision checks (the collisions-off runs). The
    wire step plans with the backend IK; without one it falls back to damped least squares from two seeds, which is
    slow where a candidate is out of reach."""
    checks_collision = False
    table_axis = False

    def __init__(self, be):
        self.be = be
        self.name = "Tesseract IK only (no collision checks)"

    def ik(self, T, seed=None):
        return self.be.ik(T, seed)

    def in_collision(self, q, e1=None):
        return False


def region_faces(V, F, regions) -> np.ndarray:
    """Faces of (V, F) inside any of the regions [(name, 'zmin,zmax' | 'xmin,ymin,zmin,xmax,ymax,zmax')], the rule
    of statue_ops._region_mask (a face reaching into the region counts)."""
    from types import SimpleNamespace
    from lithocam.studio import statue_ops
    m = np.zeros(len(F), bool)
    for _, reg in regions:
        m |= statue_ops._region_mask(SimpleNamespace(V=np.asarray(V), F=np.asarray(F)), reg)
    return m


REPAIR_LADDER = {"enabled": True}      # the defaults of lithocam.studio.statue_repair.DEFAULTS


def hand_finishing(s, tools, part, gap, mask, out, name):
    """The stone left over 1 mm after the posted programs, as patches: within reach of one of the example's ball
    tools (not cut), or left for hand finishing (no tool of the example reaches it: statue.hand_finish_patches,
    a geometric test on the part as checked; the arm is not tested). Writes statue_<name>_hand_finishing.csv and
    returns the summary with the hand-finishing patches."""
    from lithocam import statue as S
    from lithocam.studio import statue_ops
    cutters, model, pp, tid = [], None, {}, ""
    for prog in s.station.programs:
        for stp in prog.steps:
            if stp.kind == "set_tool":
                tid = str(stp.params.get("tool") or "")
            elif stp.kind in ("statue_finish5", "statue_rest"):
                p = statue_ops._with_defaults(stp.kind, dict(stp.params))
                t = str(p.get("tool") or tid)
                if t in tools and t not in [c[0] for c in cutters]:
                    cutters.append((t, statue_ops._cutter(tools[t], p)))
                if model is None:
                    statue_ops.note_part(s.part[0])
                    model, pp = statue_ops._check_model(s.part[0], p), p
    if model is None or not cutters:
        return {"status": "not measured: no ball finishing step"}
    res = S.hand_finish_patches(part[0], part[1], gap, cutters, model, face_mask=mask,
                                tilt_max_deg=float(pp.get("tilt_max_deg", 110.0) or 110.0),
                                margin=float(pp.get("margin", 1.0) or 1.0))
    rows = ["id,class,area_cm2,centroid_x,centroid_y,centroid_z,worst_stone_left_mm,no_ball_near_cm2,tools"]
    for p in res["patches"]:
        rows.append("{},{},{:.2f},{:.1f},{:.1f},{:.1f},{},{:.2f},\"{}\"".format(
            p["id"], p["class"], p["area_cm2"], *p["centroid"],
            "" if p["worst_mm"] is None else "{:.2f}".format(p["worst_mm"]), p["no_ball_near_cm2"],
            "; ".join("{}: {}".format(k, ", ".join("{} {}".format(n, w) for w, n in v.items()))
                      for k, v in p["tools"].items())))
    (out / "statue_{}_hand_finishing.csv".format(name)).write_text("\n".join(rows) + "\n", encoding="utf-8")
    hf = [{k: v for k, v in p.items() if k != "face_ids"} for p in res["patches"] if p["class"] == "hand finishing"]
    print("  left for hand finishing: {} patches, {:.1f} cm2; within reach and not cut: {} patches, {:.1f} cm2".format(
        res["summary"].get("hand_finishing", {}).get("patches", 0),
        res["summary"].get("hand_finishing", {}).get("area_cm2", 0.0),
        res["summary"].get("within_reach_not_cut", {}).get("patches", 0),
        res["summary"].get("within_reach_not_cut", {}).get("area_cm2", 0.0)))
    return dict(res["summary"], left_for_hand_finishing=hf, file="statue_{}_hand_finishing.csv".format(name))


def posted_coverage(station, tools, files, part, face_mask=None, keep_gap=False):
    """statue.coverage_from_program on the posted RAPID files {program: [paths], main first} and the planning part (V, F): the
    surface the posted ball reached at 1 mm (finished) and 6.5 mm (reached), base contact face left out; only the
    faces of face_mask when given (the sub-region mode). URScript and KRL are not read yet (the result says so)."""
    from lithocam import statue as S
    from lithocam.studio import program
    if program.ROBOTS[station.robot][2] != "rapid":
        return {"status": "not measured: coverage_from_program reads RAPID only"}
    rad = {k: S.tool_ball_radius(t) for k, t in tools.items()}
    t0 = time.perf_counter()
    def text(v):          # a split program: the main module and its parts, in order (data declared in the main)
        return "".join(Path(x).read_text(encoding="utf-8", errors="replace")
                       for x in (v if isinstance(v, (list, tuple)) else [v]))
    res = S.coverage_from_program([(k, text(v)) for k, v in files.items()], part[0], part[1], station.work_frame(), rad,
                                  face_mask=face_mask)
    if not keep_gap:
        res.pop("gap_mm", None)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    print("  coverage of the posted programs: finished (1 mm) {:.1%}, reached (6.5 mm) {:.1%} of {:.0f} cm2".format(
        res["finished_1mm"]["fraction"], res["reached_6.5mm"]["fraction"], res["surface_cm2"]))
    return res


def run_station(path, name, cell, V, F, out, summary, machinable_part=None, planning=None):
    from lithocam.studio import api, planner, program, statue_ops
    s = api.Session.open(path)
    tools = s._tool_map()
    rows, exps = {}, []
    be = planner.make_backend(s.station, program.CELLS)
    for prog in s.programs():
        row = {}
        for coll in (False, True):
            statue_ops.REPORTS.clear()
            t0 = time.perf_counter()
            backend = be if coll else (IKOnly(planner.make_backend(s.station, program.CELLS)) if be else None)
            ex = program.expand(s.station, s.robot, s._prog(prog), tools, s.part, backend=backend)
            dt = time.perf_counter() - t0
            qj = ex.joints()
            step = float(np.degrees(np.max(np.abs(np.diff(qj, axis=0))))) if len(qj) > 1 else 0.0
            r = argparse.Namespace(samples=len(qj), unreachable=ex.unreachable, errors=list(ex.errors))
            key = "collisions_on" if coll else "collisions_off"
            reps = [v for k_, v in statue_ops.REPORTS.items() if not k_.startswith("_") and isinstance(v, dict)]
            cut_jumps, link_jumps = 0, 0           # joint steps over 10 deg between two samples of one segment
            for sg in ex.segments:
                if len(sg.q) > 1:
                    d = np.degrees(np.max(np.abs(np.diff(sg.q, axis=0)), axis=1)) > 10.0
                    fd = np.asarray(sg.feed[1:], bool)
                    cut_jumps += int((d & fd).sum())
                    link_jumps += int((d & ~fd).sum())
            row[key] = {"seconds": round(dt, 1), "samples": r.samples, "unreachable_or_colliding": r.unreachable,
                        "errors": r.errors, "max_joint_step_deg": round(step, 2),
                        "cut_steps_over_10deg": cut_jumps, "link_steps_over_10deg": link_jumps,
                        "planner": "Tesseract, collision checks" if coll else "Tesseract IK, no collision checks",
                        # where the time goes: path planning (cached after the first expansion), the joint solve
                        # of the statue steps, the rest of the expansion (links, transitions, checks, records)
                        "plan_s": round(sum(float(v.get("plan_s", 0) or 0) for v in reps), 1),
                        "solve_s": round(sum(float(v.get("solve_s", 0) or 0) for v in reps), 1)}
            if coll:
                t1 = time.perf_counter()
                row[key]["colliding_samples_after_planning"] = count_collisions(be, ex, s.station, every=10)
                row[key]["collision_count_note"] = "every tenth sample checked"
                row["planner"] = {k: v for k, v in statue_ops.REPORTS.items() if not k.startswith("_")}
                fin = [v for k, v in row["planner"].items() if k.startswith("statue_finish5")]
                if fin:                             # every height band or table index together
                    so = float(cell["finish"]["stepover"])

                    def tot(key, fl=False):
                        v = sum(float(f.get(key, 0) or 0) for f in fin)
                        return round(v, 1) if fl else int(v)
                    row["finish_total"] = {
                        "steps": len(fin), "points": tot("points"), "dropped_points": tot("dropped_points"),
                        "dropped_area_cm2": tot("dropped_area_cm2", True),
                        # line of sight: no clear axis for the B16 body, holder and spindle (a limit of the cell)
                        "dropped_no_axis_cm2": tot("dropped_no_axis_cm2", True),
                        "dropped_narrow_cm2": tot("dropped_narrow_cm2", True),
                        # planner refusals: runs too short after the splits, cuts the arm could not follow
                        "dropped_short_cm2": tot("dropped_short_cm2", True),
                        "reach_dropped_points": tot("reach_dropped_points"),
                        "reach_dropped_cm2": round(tot("reach_dropped_mm", True) * so / 100, 1),
                        "reach_splits": tot("reach_splits"),
                        "gouge_mm": max(float(f.get("gouge_mm", 0.0)) for f in fin),
                        "links_blocked": tot("links_blocked")}
                row["time"] = cycle_time(ex, s.station)
                po = post_checked(ex, s.station, s.robot, tools, out, "statue_{}_{}".format(name, prog))
                row["posted"] = {"file": po["files"][0].name, "files": [f.name for f in po["files"]],
                                 "lines": po["lines"], "readback": po["readback"], "gate": po["gate"]}
                exps.append((prog, ex))
                row["collision_count_s"] = round(time.perf_counter() - t1, 1)
            else:
                row[key]["colliding_samples_unchecked_plan"] = count_collisions(be, ex, s.station, every=10)
            print("  {} {} collisions {}: {} samples, {} unreachable or colliding, {:.0f} s".format(
                name, prog, "on" if coll else "off", r.samples, r.unreachable, dt))
            for e in r.errors:
                print("    ERROR", e)
        rows[prog] = row
    posted = {prog: [out / f for f in rows[prog]["posted"]["files"]] for prog in ("Finish", "Detail")
              if rows.get(prog, {}).get("posted")}
    summary.setdefault(name, {})["coverage_posted"] = posted_coverage(s.station, tools, posted, machinable_part
                                                                      or planning or (V, F))
    if planning is not None:                # (V, F) is the scan itself: the same coverage measured on it
        summary[name]["coverage_posted_scan"] = posted_coverage(s.station, tools, posted, (V, F))
    if be is not None and getattr(be, "part_pieces", None):
        summary[name]["collision_part"] = be.part_pieces
    t0 = time.perf_counter()
    stock, st = stock_stages(s.station, s.robot, exps, tools, cell["sim_cell"], V, F, _blank_of(s.station),
                             machinable_part)
    stock["seconds"] = round(time.perf_counter() - t0, 1)
    st.write_stl(str(out / "statue_{}_stock.stl".format(name)))
    summary.setdefault(name, {}).update({"programs": rows, "stock": stock})


def rough_stock_of(station, tris, tools, out, name, path=None):
    """The planned rough stock of the sub-region mode: the roughing chain of the station's Rough steps
    (statue_ops._rough_chain: the wire blank cut by every setup's z-level passes, as statue_rough plans them; no robot
    solve, so reach losses are not in it). Loaded from `path` or OUT/statue_<robot>_rough_stock.npz when it exists,
    else planned and saved there. Returns (SdfStock, info)."""
    from lithocam.sdfstock import SdfStock
    from lithocam.studio import statue_ops
    fn = Path(path) if path else out / "statue_{}_rough_stock.npz".format(name)
    if fn.exists():
        with np.load(str(fn)) as z:
            st = SdfStock(z["sdf"], z["origin"], float(z["cell"]), float(z["band"]))
        return st, {"source": "loaded {}".format(fn), "volume_dm3": round(st.volume() / 1e6, 3)}
    steps = [s_ for p in station.programs if p.name == "Rough" for s_ in p.steps if s_.kind == "statue_rough"]
    if not steps:
        raise RuntimeError("the station has no statue_rough step")
    p = dict(steps[0].params)
    t0 = time.perf_counter()
    ch = statue_ops._rough_chain(tris, tools[p["tool"]], station.stock, statue_ops.parse_setups(p["setups"]),
                                 p.get("stepdown", 10.0), p.get("stepover", 8.0), p.get("allowance", 2.0),
                                 p.get("cell", 0.0), p.get("spindle", ""), p.get("table_radius", 0.0),
                                 p.get("table_height", 40.0), p.get("clearance", 20.0), p.get("stock_cell", 0.0),
                                 p.get("facing_deg", 180.0), p.get("blank", ""))
    st = ch["stock"]
    np.savez_compressed(str(fn), sdf=st.sdf, origin=st.origin, cell=st.cell, band=st.band)
    return st, {"source": "planned (statue_ops._rough_chain, {} setups from the wire blank), saved {}".format(
        len(steps), fn.name), "seconds": round(time.perf_counter() - t0, 1),
        "volume_dm3": round(st.volume() / 1e6, 3), "blank_dm3": round(ch["stock_before_mm3"] / 1e6, 3),
        "leftover_outside_part_dm3": round(ch["leftover_outside_part_mm3"] / 1e6, 3)}


def run_region(path, name, cell, V, F, out, summary, rough_stock=None, machinable_part=None, planning=None):
    """The sub-region mode run: Finish and Detail (only their region steps) expanded once with collision checks
    (Tesseract, the convex statue pieces), posted, saved as result files (studio.result) for replay without planning,
    coverage measured from the posted programs on the region's faces of the planning part (machinable_part, else
    (V, F), as run_station), and the stock simulated from the planned rough stock through both programs (leftover
    against the scanned part V, F). WireBlank and Rough stay in the station; they are not solved here."""
    from lithocam.studio import api, planner, program, result, statue_ops
    s = api.Session.open(path)
    tools = s._tool_map()
    rec = summary.setdefault(name, {})
    rows, exps = {}, []
    t_be = time.perf_counter()
    be = planner.make_backend(s.station, program.CELLS)
    rec["backend_seconds"] = round(time.perf_counter() - t_be, 1)
    if be is not None and getattr(be, "part_pieces", None):
        rec["collision_part"] = be.part_pieces
    for prog in ("Finish", "Detail"):
        statue_ops.REPORTS.clear()
        t0 = time.perf_counter()
        ex = program.expand(s.station, s.robot, s._prog(prog), tools, s.part, backend=be)
        dt = time.perf_counter() - t0
        qj = ex.joints()
        step = float(np.degrees(np.max(np.abs(np.diff(qj, axis=0))))) if len(qj) > 1 else 0.0
        reps = [v for k_, v in statue_ops.REPORTS.items() if not k_.startswith("_") and isinstance(v, dict)]
        cut_jumps, link_jumps, cut_max = 0, 0, 0.0
        for sg in ex.segments:
            if len(sg.q) > 1:
                dd = np.degrees(np.max(np.abs(np.diff(sg.q, axis=0)), axis=1))
                fd = np.asarray(sg.feed[1:], bool)
                cut_jumps += int(((dd > 10.0) & fd).sum())
                link_jumps += int(((dd > 10.0) & ~fd).sum())
                if fd.any():
                    cut_max = max(cut_max, float(dd[fd].max()))
        row = {"collisions_on": {"seconds": round(dt, 1), "samples": len(qj), "unreachable_or_colliding":
                                 ex.unreachable, "errors": list(ex.errors), "max_joint_step_deg": round(step, 2),
                                 "max_joint_step_in_cuts_deg": round(cut_max, 2),
                                 "cut_steps_over_10deg": cut_jumps, "link_steps_over_10deg": link_jumps,
                                 "plan_s": round(sum(float(v.get("plan_s", 0) or 0) for v in reps), 1),
                                 "solve_s": round(sum(float(v.get("solve_s", 0) or 0) for v in reps), 1)}}
        row["planner"] = {k: v for k, v in statue_ops.REPORTS.items() if not k.startswith("_")}
        pinfo = getattr(ex, "parallel_info", None)       # worker processes (SP3): counts and waits, no trace
        row["parallel"] = None if pinfo is None else {k: v for k, v in pinfo.items() if k != "trace"}
        # the plan is saved first: a later step (posting, checks) that fails does not lose hours of planning
        rf = result.save(result.default_path(path, prog), s.station, s._prog(prog), ex)
        row["result_file"] = Path(rf).name
        print("  {} {} collisions on: {} samples, {} unreachable or colliding, {:.0f} s; result {}".format(
            name, prog, len(qj), ex.unreachable, dt, Path(rf).name), flush=True)
        for e in ex.errors:
            print("    ERROR", e)
        (out / "statue_{}_{}_row_planned.json".format(name, prog)).write_text(json.dumps(row, indent=1,
                                                                                        default=str))
        t1 = time.perf_counter()
        row["collisions_on"]["colliding_samples_after_planning"] = count_collisions(be, ex, s.station, every=10)
        row["collisions_on"]["collision_count_note"] = "every tenth sample checked"
        row["collision_count_s"] = round(time.perf_counter() - t1, 1)
        row["time"] = cycle_time(ex, s.station)
        po = post_checked(ex, s.station, s.robot, tools, out, "statue_{}_{}".format(name, prog))
        row["posted"] = {"file": po["files"][0].name, "files": [f.name for f in po["files"]],
                         "lines": po["lines"], "readback": po["readback"], "gate": po["gate"]}
        if po["gate"] != "posted":
            print("    NOT POSTED (gate): " + " / ".join(po["gate"].splitlines()[:3]))
        rows[prog] = row
        exps.append((prog, ex))
        rec["programs"] = rows
        (out / "statue_summary.json").write_text(json.dumps({"robots": summary}, indent=1, default=str),
                                                 encoding="utf-8")
    plan_part = machinable_part or planning or (V, F)
    mask = region_faces(plan_part[0], plan_part[1], REGIONS)
    posted = {prog: [out / f for f in rows[prog]["posted"]["files"]] for prog in rows}
    cov = posted_coverage(s.station, tools, posted, plan_part, face_mask=mask, keep_gap=True)
    gap_faces = cov.pop("gap_mm")
    np.save(str(out / "posted_gap_mm.npy"), gap_faces)
    np.save(str(out / "region_faces.npy"), mask)
    rec["coverage_posted_region"] = cov
    rec["hand_finishing"] = hand_finishing(s, tools, plan_part, np.asarray(gap_faces, float), mask, out, name)
    if planning is not None:                # (V, F) is the scan itself: the same coverage measured on its faces
        rec["coverage_posted_region_scan"] = posted_coverage(s.station, tools, posted, (V, F),
                                                             face_mask=region_faces(V, F, REGIONS))
    t0 = time.perf_counter()
    rough, info = rough_stock_of(s.station, s.part[0], tools, out, name, rough_stock)
    rec["rough_stock"] = info
    from types import SimpleNamespace
    from lithocam.studio import process
    st0 = resample_stock(rough, process.stock_box(s.station, cell["sim_cell"]))      # the "before" of the images
    np.savez_compressed(str(out / "statue_{}_stock_start.npz".format(name)), sdf=st0.sdf, origin=st0.origin,
                        cell=st0.cell, band=st0.band)
    stock, st = stock_stages(s.station, s.robot, [("start (planned rough stock)", SimpleNamespace(segments=[]))] +
                             exps, tools, cell["sim_cell"], V, F, None, machinable_part, initial=rough)
    stock["seconds"] = round(time.perf_counter() - t0, 1)
    stock["start"] = "the planned rough stock (rough_stock), resampled onto the {:g} mm grid".format(cell["sim_cell"])
    st.write_stl(str(out / "statue_{}_stock.stl".format(name)))
    np.savez_compressed(str(out / "statue_{}_stock_final.npz".format(name)), sdf=st.sdf, origin=st.origin,
                        cell=st.cell, band=st.band)
    rec["stock"] = stock


def main():
    global REGIONS, WRITE_CACHE, MIN_GAIN, PROFILE, CHECK_ON, FINISHING_INDEX, PLAN_MESH
    ap = argparse.ArgumentParser(description="Statue on a turntable: setups, roughing, 5-axis finishing, rest and "
                                             "tracing on an ABB IRB 6700 (table as E1) and a UR10e (indexed table).")
    ap.add_argument("out")
    ap.add_argument("--fetch", action="store_true", help="download the statue into the user cache (once)")
    ap.add_argument("--glb", default="", help="seed the cache from a local copy of the same GLB (SHA-256 checked)")
    ap.add_argument("--robots", default="irb6700,ur10e")
    ap.add_argument("--no-run", action="store_true", help="only build the stations")
    ap.add_argument("--studio-examples", action="store_true",
                    help="also write examples/studio/statue_<robot>.lcs.json (part in the user cache)")
    ap.add_argument("--coarse", action="store_true",
                    help="a quick demo pass: wider stepovers and fewer finishing bands (COARSE); the default is the reference")
    ap.add_argument("--machinable", nargs="?", type=float, const=-1.0, default=None, metavar="R",
                    help="plan on the part with tunnels and folds narrower than 2 R closed (morphological closing; "
                         "R mm, default the rest tool radius); the leftover is reported against both parts")
    ap.add_argument("--offcuts-only", action="store_true",
                    help="only rerun the wire stage of the stations in OUT and the offcut check after each wire cut")
    ap.add_argument("--region-z", type=float, default=None, metavar="Z",
                    help="sub-region mode: Finish, rest and detail only above Z mm (head and shoulders); IRB 6700")
    ap.add_argument("--region-box", default="", metavar="X0,Y0,Z0,X1,Y1,Z1",
                    help="sub-region mode: also (or only) inside this box, mm in the part frame (a drapery fold)")
    ap.add_argument("--rough-stock", default="", metavar="NPZ",
                    help="sub-region mode: the planned rough stock to start from (default OUT/statue_<robot>_"
                         "rough_stock.npz, planned and saved when missing)")
    ap.add_argument("--min-gain", type=float, default=0.0, metavar="CM2_PER_H",
                    help="ladder scope: keep a rest rung step only where its expected finished area per machining hour "
                         "(statue_ops.rung_value) reaches this; 0 (default) keeps every rung")
    ap.add_argument("--tolerance-profile", default="", metavar="NAME|JSON",
                    help="opt-in: derive the statue steps' chord and simplification tolerances from a stated machining "
                         "tolerance (lithocam.studio.tolerance): 'suggested', 'uniform:T' (mm) or a profile JSON file; "
                         "default: none, the steps keep their own values")
    ap.add_argument("--check-on", choices=("scan", "planning"), default="scan",
                    help="the mesh the cutter guard, the chord check and the leftover areas refer to: the scan "
                         "(default; the steps get it as their reference) or the decimated planning mesh (as before "
                         "2026-11-21)")
    ap.add_argument("--plan-mesh", choices=("one-sided", "decimated"), default="one-sided",
                    help="one-sided (default): the planning mesh is the scan, not decimated (with --machinable: "
                         "closed, loose fill pieces left out), so no path planned on it cuts into the scan; "
                         "decimated: the mesh as decimated at decimate_mm (it lies on both sides of the scan)")
    ap.add_argument("--finishing-index", type=int, default=0, metavar="N",
                    help="finishing from N table positions instead of the table as E1 (0 = off, the default)")
    a = ap.parse_args()
    out = Path(a.out)
    MIN_GAIN = float(a.min_gain)
    CHECK_ON = a.check_on
    PLAN_MESH = a.plan_mesh
    FINISHING_INDEX = max(int(a.finishing_index), 0)
    PROFILE = None
    if a.tolerance_profile:
        from lithocam.studio import tolerance as TP
        v = a.tolerance_profile.strip()
        if v == "suggested":
            PROFILE = TP.ToleranceProfile.suggested()
        elif v == "current":
            PROFILE = TP.ToleranceProfile.current()
        elif v.startswith("uniform:"):
            PROFILE = TP.ToleranceProfile.uniform(float(v.split(":", 1)[1]))
        else:
            PROFILE = TP.ToleranceProfile.from_dict(json.loads(Path(v).read_text(encoding="utf-8")))
    if a.region_z is not None or a.region_box:
        REGIONS = []
        if a.region_z is not None:
            REGIONS.append(("z>={:g}".format(a.region_z), "{:.3f},{:.3f}".format(a.region_z, 1e5)))
        if a.region_box:
            v = [float(x) for x in a.region_box.split(",")]
            if len(v) != 6 or not all(v[k] < v[k + 3] for k in range(3)):
                ap.error("--region-box needs xmin,ymin,zmin,xmax,ymax,zmax with min < max")
            REGIONS.append(("box", ",".join("{:g}".format(x) for x in v)))
        if a.robots != "irb6700" or a.coarse or a.studio_examples:
            ap.error("the sub-region mode runs --robots irb6700 alone, at the reference settings")
        WRITE_CACHE = False                    # the user cache keeps the reference pass's files
    if a.coarse:
        WRITE_CACHE = False
        if a.studio_examples:
            ap.error("--studio-examples belongs to the reference pass, not --coarse")
        for rname, over in COARSE.items():
            for stage, vals in over.items():
                if stage == "ladder":
                    if len(vals) != len(CELLS[rname][stage]):        # zip would drop the rungs without an entry
                        raise RuntimeError("COARSE[{}] ladder needs one entry per rung".format(rname))
                    CELLS[rname][stage] = [dict(a, **b) for a, b in zip(CELLS[rname][stage], vals)]
                else:
                    CELLS[rname][stage] = dict(CELLS[rname][stage], **vals)
    if a.offcuts_only:
        from lithocam import statue as S
        from lithocam.studio import cam
        fn = out / "statue_summary.json"
        summary = json.loads(fn.read_text(encoding="utf-8")) if fn.exists() else {"robots": {}}
        for name in [r.strip() for r in a.robots.split(",") if r.strip()]:
            path = out / "statue_{}.lcs.json".format(name)
            V, F = S.weld(cam.load_stl(out / "statue_{}.stl".format(name)))
            res = wire_offcuts(path, name, CELLS[name], V, F)
            summary["robots"].setdefault(name, {})["wire_offcuts"] = res
            for o in res["offcuts"]:
                print("  {} after {}: {}".format(name, o["after"], {k: v for k, v in o.items() if k != "rows"}))
        fn.write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
        return
    if not (a.fetch or a.glb):
        ap.error("give --fetch (download into the user cache) or --glb LOCAL.glb")
    out.mkdir(parents=True, exist_ok=True)
    print(CREDIT)
    glb = fetch_statue(a.glb or None)
    from lithocam import statue as S
    from lithocam.studio.core import lc
    tools = {t.id: t for t in lc.read_tool_library(str(TOOLS)).tools}
    summary = {"credit": CREDIT, "source": URL, "sha256": SHA256, "robots": {}, "pass": "coarse" if a.coarse else "reference"}
    t_all = time.perf_counter()
    for name in [r.strip() for r in a.robots.split(",") if r.strip()]:
        cell = dict(CELLS[name])
        t_robot = time.perf_counter()
        why = ""
        if name == "ur10e":
            (h, w, fr, fb), rows = choose_ur_cell(glb, tools)
            cell["height"], cell["work"] = h, w
            why = ("tallest of {} mm for which the UR10e reached {:.0%} of 50 surface samples with the {} and {} of "
                   "60 points through the block with the {} (tilts 30-90 deg) on the {} spindle, from table "
                   "placements {}".format(", ".join("{:.0f}".format(x) for x in UR_HEIGHTS), fr,
                                          cell["finish"]["tool"], "-" if fb is None else "{:.0%}".format(fb),
                                          cell["rough"]["tool"], cell["spindle"], UR_WORKS))
            summary["robots"].setdefault(name, {})["reach_check"] = [
                {"height_mm": hh, "work_m": ww, "surface": round(ff, 3), "block": None if bb is None else round(bb, 3)}
                for hh, ww, ff, bb in rows]
        else:
            why = "1.0 m as asked; the IRB 6700-200/2.60 reaches 2.6 m"
        print("{}: statue {:.0f} mm tall ({}), table at {} m".format(name, cell["height"], why, cell["work"]))
        V, F = load_statue(glb, cell["height"])
        if PLAN_MESH == "one-sided":            # no decimation: a decimated mesh lies on both sides of the scan
            Vd, Fd = V, F
            print("  planning mesh: the scan itself, {} triangles (not decimated: --plan-mesh one-sided)".format(len(F)))
        else:
            Vd, Fd = S.decimate(V, F, cell["decimate_mm"])
            print("  decimated {} -> {} triangles (Manifold.simplify, tolerance {} mm)".format(len(F), len(Fd),
                                                                                            cell["decimate_mm"]))
        Vo, Fo = Vd, Fd                         # the decimated scan: the machinable part is made from it
        ref_path = None
        if CHECK_ON == "scan":                  # the part as scanned, full resolution: what the verdicts are for
            ref_path = (out / "statue_{}_reference.stl".format(name)).resolve()
            write_stl(ref_path, V, F)
        mach = None
        if a.machinable is not None:
            R = a.machinable if a.machinable > 0 else float(tools[cell["ladder"][-1]["tool"]].diameter) / 2
            mc = min(cell["plan_cell"] / 2, R)
            t0 = time.perf_counter()
            Vd, Fd, mach = S.machinable(Vo, Fo, R, mc)
            mach["seconds"] = round(time.perf_counter() - t0, 1)
            write_stl(out / "statue_{}_scan.stl".format(name), Vo, Fo)
            print("  machinable part: closing radius {:g} mm on a {:g} mm grid adds {:.3f} dm3 ({})".format(
                R, mc, mach["added_dm3"], mach.get("note", mach.get("union", ""))))
        cover = None
        if PLAN_MESH == "one-sided" and mach is not None:
            # the closing leaves fill pieces that do not reach the part as loose bodies: the planning mesh is the
            # part's own body
            Vd, Fd, cover = S.main_body(Vd, Fd)
            print("  planning mesh: the largest of {} bodies ({} triangles); left out {} loose fill pieces, "
                  "{:.1f} mm3 together".format(cover["bodies"], cover["triangles"], cover["other_bodies"],
                                               cover["other_bodies_volume_mm3"]))
        stl = "statue_{}.stl".format(name)
        write_stl(out / stl, Vd, Fd)
        if WRITE_CACHE:
            write_stl(data_dir() / stl, Vd, Fd)
            if ref_path is not None:
                write_stl(data_dir() / ref_path.name, V, F)
        st, plan, rough_setups, wire = build_station(name, cell, out / stl, Vd, Fd, tools, out, stl,
                                                     scan=(Vo, Fo) if mach else None, reference=ref_path)
        # the sub-region mode skips the roughing time estimate (it plans the roughing from the whole block too)
        times = None if REGIONS else rough_times(st, Vd[Fd], tools, wire)
        print("  roughing (CL estimate): {}".format(times))
        tol_report = None
        if PROFILE is not None:             # opt-in: the profile's derived quality tolerances in the statue steps
            from lithocam.studio import tolerance as TP
            st, tol_changes = TP.apply_to_station(st, PROFILE)
            tol_report = {"profile": PROFILE.to_dict(), "changes": tol_changes,
                          "checks": [{k: r[k] for k in ("program", "step", "kind", "stage", "T_mm", "checks")}
                                     for r in TP.report(st, PROFILE, decimate_mm=cell["decimate_mm"])]}
            print("  tolerance profile {}: {} step parameters changed".format(PROFILE.name, len(tol_changes)))
        st_out = dict(st, tool_library=str(TOOLS.resolve()))
        path = out / "statue_{}.lcs.json".format(name)
        path.write_text(json.dumps(st_out, indent=1), encoding="utf-8")
        if a.studio_examples:
            ex_st = json.loads(json.dumps(st))
            ex_st.update(part_path="${LITHOCAM_DATA}/si_washington/" + stl, tool_library="../data/statue_tools.csv",
                         ruled_path="${LITHOCAM_DATA}/si_washington/" + wire["ruled_name"])
            for prog in ex_st["programs"]:
                for s in prog["steps"]:
                    if s["kind"] == "statue_rough":
                        s["params"]["blank"] = "${LITHOCAM_DATA}/si_washington/" + wire["blank_name"]
                    if s["params"].get("reference"):          # the scan, in the user cache like the part
                        s["params"]["reference"] = "${LITHOCAM_DATA}/si_washington/" + ref_path.name
            (ROOT / "examples" / "studio" / "statue_{}.lcs.json".format(name)).write_text(
                json.dumps(ex_st, indent=1), encoding="utf-8")
        rec = summary["robots"].setdefault(name, {})
        rec.update({"height_mm": cell["height"], "height_reason": why, "work_m": cell["work"],
                    "material": cell["material"], "table": cell["table"], "triangles_full": int(len(F)),
                    "triangles_planning": int(len(Fd)), "decimate_tolerance_mm": cell["decimate_mm"],
                    "checks_on": CHECK_ON, "reference": None if ref_path is None else ref_path.name,
                    "plan_mesh": PLAN_MESH, "plan_mesh_bodies": cover,
                    "finishing_index": FINISHING_INDEX,
                    "setup_plan_label": "3+2 accessibility cover before any toolpath (statue.plan_setups): a "
                                        "planning estimate, not the cut; the cut is coverage_posted",
                    "setup_plan": plan.report(), "setup_plan_bands": getattr(plan, "band_split", None),
                    "tooling": tooling_report(cell, tools), "scallop_mm": SCALLOP, "leftover_mm": LEFTOVER,
                    "rough_setups": len(rough_setups),
                    "machinable": mach, "setup_plan_scan": getattr(plan, "scan_report", None),
                    "wire": {k: v for k, v in wire.items() if k not in ("steps", "blank_path")},
                    "roughing_cl_estimate": times,
                    "stepovers_mm": {"rough": [cell["rough"]["stepdown"], cell["rough"]["stepover"]],
                                     "finish": "from the {:g} mm cusp: {:.2f} mm on a flat face".format(
                                         SCALLOP, float(S.scallop_stepover(
                                             float(tools[cell["finish"]["tool"]].diameter) / 2, SCALLOP))),
                                     "ladder": [{k: v for k, v in rs.items() if k in ("tool", "stepover", "scallop",
                                                                                        "step", "option")}
                                                for rs in cell["ladder"]],
                                     "trace_step": cell["trace"]["step"]},
                    "station": path.name, "tolerance_profile": tol_report, "ladder_scope": {"min_gain_cm2_per_h": MIN_GAIN,
                                                           "rungs": list(RUNG_VALUES)}})
        if REGIONS:
            mreg = region_faces(Vd, Fd, REGIONS)                # on the planning part, as the coverage
            _, _, A_ = S.face_geometry(Vd, Fd)
            rec["regions"] = {"regions": [list(r) for r in REGIONS], "faces": int(mreg.sum()),
                              "area_cm2": round(float(A_[mreg].sum()) / 100, 1),
                              "share_of_surface": round(float(A_[mreg].sum() / A_.sum()), 4)}
            summary["pass"] = "reference, sub-region"
        print("  wrote", path)
        # the mesh the stock simulation's leftover and gouge are measured against: the scan, or (--check-on planning)
        # the decimated scan as before; the posted coverage stays on the planning part and is added for the scan
        Vm, Fm = (V, F) if CHECK_ON == "scan" else (Vo, Fo)
        plan_mesh = (Vd, Fd) if CHECK_ON == "scan" else None
        if not a.no_run and REGIONS:
            run_region(path, name, cell, Vm, Fm, out, summary["robots"], a.rough_stock or None,
                       machinable_part=(Vd, Fd) if mach else None, planning=plan_mesh)
        elif not a.no_run:
            run_station(path, name, cell, Vm, Fm, out, summary["robots"],
                        machinable_part=(Vd, Fd) if mach else None, planning=plan_mesh)
            progs = summary["robots"][name]["programs"]
            later = sum(progs[p]["time"]["cutting_and_links_s"] for p in ("Finish", "Detail") if p in progs)
            wire_s = progs.get("WireBlank", {}).get("time", {}).get("cutting_and_links_s", 0.0)
            rec["milling_time"] = {
                "with_wire_stage_s": round(times["from_wire_blank"]["seconds"] + later, 1),
                "without_wire_stage_s": round(times["from_block"]["seconds"] + later, 1),
                "wire_stage_s": wire_s,
                "note": "roughing as a CL estimate from the planner (feeds, plunges at half feed, rapids at 100 mm/s); "
                        "finish and detail from the expanded programs; no acceleration"}
        rec["total_seconds"] = round(time.perf_counter() - t_robot, 1)
        (out / "statue_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    summary["total_seconds"] = round(time.perf_counter() - t_all, 1)
    (out / "statue_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print("wrote", out / "statue_summary.json")


if __name__ == "__main__":
    main()
