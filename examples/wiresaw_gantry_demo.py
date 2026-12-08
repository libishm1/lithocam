# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A planar profile sweep on a box block for the EXAMPLE 5-axis gantry wire saw (layout xyuvc, indexed table), and
the twisted column that the same machine refuses. Simulation only.

Usage: python examples/wiresaw_gantry_demo.py OUTDIR

The machine file examples/wiresaw_machines/example_gantry_xyuvc.json is a PLACEHOLDER: it matches no real machine.
Every job value below is an EXAMPLE too: the block, the profile, the placement, the fixture, the feed and every
tolerance. None is a process value. Writes OUTDIR/gantry_profile_<n>.nc (the program, read back through the chain),
OUTDIR/gantry_profile.json (the plan with every check's numbers) and OUTDIR/gantry_profile.svg (a picture to check by
eye: plan view and side view of the block, the fixture, the table, every wire position and the checked rapids).
Needs numpy and manifold3d.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "python" / "src"))
from lithocam import offcut                                      # noqa: E402
from lithocam import wiresaw_gantry as wg                        # noqa: E402
from lithocam.machine.refusal import MachineRefused              # noqa: E402
from lithocam.wirepath import load_ruled_json                    # noqa: E402
from lithocam.wireplan._common import apply, box_sdf, mesh_sdf   # noqa: E402
from lithocam.wireplan.groups import Group, GroupRuling          # noqa: E402
from lithocam.wireplan.leads import LeadRules, leads             # noqa: E402
from lithocam.wireplan.order import OrderRules, plan_order       # noqa: E402
from lithocam.wireplan.pipeline import ChordRules                # noqa: E402
from lithocam.wireplan.sweep import SweepRules                   # noqa: E402

MACHINE = HERE / "wiresaw_machines" / "example_gantry_xyuvc.json"
TWISTED = HERE.parent / "python" / "tests" / "data" / "ruled_json" / "twisted_column.json"

# EXAMPLE job, all assumed (no public source): a block 600 x 1200 x 500 mm, standing turned by 30 degrees on the
# table and 47 mm off its axis; a profile on a 2000 mm arc with rulings that rise 5 degrees along the block.
STOCK = {"xmin": -300.0, "xmax": 300.0, "ymin": -600.0, "ymax": 600.0, "zmin": 0.0, "zmax": 500.0}
PLACE_DEG, PLACE_XYZ = 30.0, (40.0, -25.0, 0.0)
FEED = 60.0                                   # EXAMPLE: assumed, no public source gives a feed for any stone
FIXTURE = ((-60.0, 760.0, 0.0), (60.0, 860.0, 120.0))            # EXAMPLE stop block on the table (table frame)


def rules() -> wg.GantryRules:
    """EXAMPLE tolerances of the checks. Every one is the caller's to set; none comes from a machine."""
    return wg.GantryRules(table_candidates_deg=(0.0, 90.0), x_tol=0.05, end_margins=None, park=None,
                          sweep=SweepRules(max_step=60.0, clearance=20.0, grid_step=60.0, min_grid_step=5.0),
                          chord=ChordRules(sag_tol=3.5, step=4.0))


def placement() -> np.ndarray:
    c, s = math.cos(math.radians(PLACE_DEG)), math.sin(math.radians(PLACE_DEG))
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = PLACE_XYZ
    return T


def profile(n=13, zc=300.0, rad=2000.0, tilt_deg=5.0) -> Group:
    """One wire group: parallel rulings along the block's y on a circular arc in (x, z), the part below."""
    s = 0.5 * (STOCK["ymax"] - STOCK["ymin"]) * math.tan(math.radians(tilt_deg))
    rs = []
    for x in np.linspace(STOCK["xmin"], STOCK["xmax"], n):
        root = math.sqrt(rad * rad - x * x)
        z = zc + root - rad
        nrm = np.array([x / root, -math.tan(math.radians(tilt_deg)), 1.0])
        rs.append(GroupRuling(np.array([x, STOCK["ymin"], z - s]), np.array([x, STOCK["ymax"], z + s]),
                              nrm / np.linalg.norm(nrm), 0, "face"))
    return Group(0, [0], False, rs)


def part_mesh(g: Group):
    """The closed mesh of the part under the profile: its two end polygons joined along the rulings."""
    R = g.R
    n = len(R) + 2
    V = np.vstack([np.vstack([[R[0, e, 0], R[0, e, 1], 0.0], [R[-1, e, 0], R[-1, e, 1], 0.0], R[::-1, e, :]])
                   for e in (0, 1)])
    F = []
    for i in range(1, n - 1):
        F += [[0, i, i + 1], [n, n + i + 1, n + i]]
    for i in range(n):
        j = (i + 1) % n
        F += [[i, n + i, n + j], [i, n + j, j]]
    return V, np.array(F)


def corners() -> np.ndarray:
    return np.array([[x, y, z] for x in (STOCK["xmin"], STOCK["xmax"]) for y in (STOCK["ymin"], STOCK["ymax"])
                     for z in (STOCK["zmin"], STOCK["zmax"])])


def svg(gp: wg.GantryPlan, path: Path) -> None:
    """Plan view and side view in the frame of the table axis at the sweep's table angle (mm): x along the rail, y
    along the wire, z up from the table top. The stone and the fixture are drawn where the table holds them."""
    s = gp.sweeps[0]
    geo = wg._geo(gp.chain)
    T = gp.chain.fk(s.joints[0])
    to_m = np.eye(4)                                  # work frame to the table-axis frame at this table angle
    Tw = gp.chain._named(T, "work")
    to_m[:3, :3] = np.array([geo.ex, geo.ey, geo.ez]) @ Tw[:3, :3]
    M = to_m @ gp.part_on_table
    box = apply(M, corners())
    ends = np.array([[apply(M, e[0]), apply(M, e[1])] for e in s.ends])
    lo, hi = FIXTURE
    fix = apply(to_m, np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]))
    disc = next(b for b in gp.chain.bodies if b.link == "table")
    out, w, h, pad, x0 = [], 4300.0, 4400.0, 80.0, 3200.0

    def hull2(P):
        from lithocam.wireplan._common import hull2 as h2
        return h2(P)

    def poly(P, style):
        return '<polygon points="{}" {}/>'.format(" ".join("{:.1f},{:.1f}".format(a, -b) for a, b in P), style)

    def line(a, b, style):
        return '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" {}/>'.format(a[0], -a[1], b[0], -b[1], style)
    stone, wire, fx = 'fill="#d9d2c5" stroke="#555" stroke-width="4"', 'stroke="#c0392b" stroke-width="3"', \
        'fill="#7f8c8d" stroke="#333" stroke-width="3"'
    # plan view (x right, y up)
    out.append('<g transform="translate({:.0f},{:.0f})">'.format(x0 + pad, h / 2 + pad))
    out.append('<circle cx="0" cy="0" r="{:.1f}" fill="none" stroke="#999" stroke-width="4"/>'.format(disc.size[0]))
    out.append(poly(hull2(box[:, :2]), stone))
    out.append(poly(hull2(fix[:, :2]), fx))
    for k, e in enumerate(ends):
        dash = "" if s.kinds[k] == "cut" else ' stroke-dasharray="20 12"'
        out.append(line(e[0, :2], e[1, :2], wire + dash))
    for e in (ends[0], ends[-1]):
        for p in e:
            out.append('<circle cx="{:.1f}" cy="{:.1f}" r="30" fill="#2c3e50"/>'.format(p[0], -p[1]))
    out.append('<text x="{:.0f}" y="{:.0f}" font-size="60">plan view: rail x right, wire y up; table {:g} deg'
               '</text></g>'.format(-x0, -h / 2 + 10, s.table_deg))
    # side view along the wire (x right, z up): the two wire ends trace the profile at the two carriages
    out.append('<g transform="translate({:.0f},{:.0f})">'.format(x0 + pad, h + 2 * pad + 2100))
    out.append(line((-x0, 0), (w - x0, 0), 'stroke="#999" stroke-width="6"'))
    out.append(poly(hull2(box[:, [0, 2]]), stone))
    out.append(poly(hull2(fix[:, [0, 2]]), fx))
    for c, col in ((0, "#c0392b"), (1, "#2980b9")):
        out.append('<polyline fill="none" stroke="{}" stroke-width="5" points="{}"/>'.format(
            col, " ".join("{:.1f},{:.1f}".format(e[c, 0], -e[c, 2]) for e in ends)))
    # the checked rapids, wire stopped: the words are the wire ends in this frame (x from the table axis, height)
    start = np.array(gp.park_words)
    for t in gp.transits:
        way = np.vstack([start, t.waypoints])
        for c, col in ((0, "#c0392b"), (1, "#2980b9")):
            out.append('<polyline fill="none" stroke="{}" stroke-width="4" stroke-dasharray="24 16" '
                       'points="{}"/>'.format(col, " ".join("{:.1f},{:.1f}".format(r[2 * c], -r[2 * c + 1])
                                                            for r in way)))
        start = s.rows[-1, :4]
    out.append('<text x="{:.0f}" y="{:.0f}" font-size="60">side view: wire end at column 0 red, at column 1 blue; '
               'the checked rapids dashed, from and to the park position</text></g>'.format(-x0, -2000))
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {:.0f} {:.0f}" font-family="sans-serif">'
                    '<rect width="100%" height="100%" fill="white"/><text x="{:.0f}" y="50" font-size="46">EXAMPLE '
                    'PLACEHOLDER machine, EXAMPLE job: no real machine is matched</text>{}</svg>\n'.format(
                        w + 2 * pad, h + 3 * pad + 2250, pad, "".join(out)), encoding="utf-8")


def write_program(gp, outdir: Path, stem: str):
    """Write OUTDIR/<stem>_<n>.nc only when the plan has no refusal and its program read back equal to the plan
    (wiresaw_gantry.write_checked). An older run's <stem>_*.nc is removed first, so a refused or failed post leaves
    no program file (owner rule C3, audit 2026-12-05). Returns (paths written, the read-back line) or ([], why)."""
    try:
        for old in Path(outdir).glob(stem + "_*.nc"):
            old.unlink()
    except OSError as e:            # a read-only or locked older program: refused with the reason (audit round 5)
        return [], "not posted: an older program could not be removed ({}: {})".format(type(e).__name__, e)
    if not gp.ok:
        return [], "not posted: the plan is refused"
    try:
        texts, rb = wg.write_checked(gp)
    except Exception as e:          # a refusal, a failed read-back or any error: nothing is written
        return [], "not posted: {}".format(e)
    if not rb.ok:
        return [], "not posted: " + "; ".join(rb.lines)
    # the one program writer: every .nc file or none, read back before it is moved into place (round 4)
    from lithocam.studio import program, progwrite
    try:
        paths = progwrite.write_files([(Path(outdir) / "{}_{}.nc".format(stem, k), text)
                                       for k, text in enumerate(texts, start=1)], stem)
    except program.PostRefused as e:
        return [], str(e)
    except Exception as e:          # noqa: BLE001 - no raw exception from the example's writer (audit round 5)
        return [], "not posted: {}: {}".format(type(e).__name__, e)
    return [Path(p) for p in paths], rb.lines[-1]


def main(outdir: Path) -> int:
    outdir.mkdir(parents=True, exist_ok=True)
    machine, chain = wg.load(MACHINE)
    print("machine {}: PLACEHOLDER, no real machine is matched; the job values are EXAMPLE values too\n".format(
        machine.name))

    # 1. the planar profile sweep: groups, order and leads of lithocam.wireplan, then the gantry plan
    g = profile()
    V, F = part_mesh(g)
    part = mesh_sdf(V, F)
    order = plan_order([g], STOCK, offcut.Support(table_z=0.0), OrderRules(
        cell=20.0, wire_radius=machine.wire_radius, remove_freed=True, require_stable=True, max_trials=10,
        parallel_tol_deg=1.0), keep_stock=True)
    ld = leads(g.R, g.N, corners(), None, machine.wire_radius, LeadRules(clearance=120.0, step=5.0, tol=2.0), False,
               part, None)
    fixture = box_sdf(*FIXTURE)
    fixture.box = (np.array(FIXTURE[0]), np.array(FIXTURE[1]))
    gp = wg.plan([g], order, {0: ld}, machine, chain, placement(), rules(), STOCK, (V, F), fixture, FEED,
                 name="gantry_profile")
    print(gp.summary())
    for e in gp.evaluated.get(0, []):
        print("  table candidate {:6.1f} deg: {}".format(e["table_deg"], "feasible" if e["feasible"] else
                                                          "refused: " + ", ".join(r["code"] for r in e["refusals"])))
    (outdir / "gantry_profile.json").write_text(json.dumps(gp.to_dict(), indent=1) + "\n", encoding="utf-8")
    paths, line = write_program(gp, outdir, "gantry_profile")
    print("  " + line)
    if paths:
        svg(gp, outdir / "gantry_profile.svg")
        s = gp.sweeps[0]
        print("  sag between rulings: the wire keeps {:.3f} mm from the part (needed {:.3f}); reported, not "
              "compensated".format(s.report["chord"]["least_distance_mm"], s.report["chord"]["needed_mm"]))

    # 2. the twisted column: its side faces need about 28 degrees of wire tilt; the EXAMPLE limit is 20
    face = load_ruled_json(str(TWISTED)).faces[0]
    tw = Group(0, [0], False, [GroupRuling(np.array(r.p0, float), np.array(r.p1, float), np.array(r.normal, float), 0,
                                           "face") for r in face.rulings])
    stand = np.eye(4)                       # the column lying along the rail: part z on x, part y on y, part x down
    stand[:3, :3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    stand[:3, 3] = (-450.0, 0.0, 900.0)
    try:
        wg.choose_table(tw, None, machine, chain, rules(), None, None, part_on_table=stand)
        print("\ntwisted column: a table angle was found (not expected with the EXAMPLE limits)")
        return 1
    except MachineRefused as e:
        print("\ntwisted column face 0: refused, {}".format(e.refusal.code))
        for c in e.refusal.detail["candidates"]:
            print("  table {:6.1f} deg: max tilt {} deg: {}".format(
                c["table_deg"], "{:.2f}".format(c["max_tilt_deg"]) if c["max_tilt_deg"] is not None else "-",
                "; ".join(r["reason"] for r in c["refusals"][:1])))
    print("\nwritten to {}".format(outdir))
    return 0 if gp.ok and paths else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
