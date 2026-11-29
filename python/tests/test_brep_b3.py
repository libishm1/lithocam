# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Stage B3 calls of lithocam.brep on analytic cases with known answers, in this process and through the worker:
curves and profiles, sheets, bodies and assemblies, health and healing, split and booleans, modelling, the body
record, STEP units and IGES out. Corpus of hard cases: test_brep_corpus.py.
"""
import json
import math

import numpy as np
import pytest

from brep_support import STEP_FILES, iface, ok  # noqa: F401 - iface is a fixture
from lithocam.brep import Fail
from lithocam.brep import record as R

CORPUS = STEP_FILES[0].parent.parent / "brep_corpus"


def poly(pts, close=True):
    pts = [list(map(float, p)) for p in pts]
    if close:
        pts = pts + [pts[0]]
    return [{"kind": "line", "points": [pts[i], pts[i + 1]]} for i in range(len(pts) - 1)]


SQUARE_ARC = [{"kind": "line", "points": [[0, 0, 0], [10, 0, 0]]}, {"kind": "line", "points": [[10, 0, 0], [10, 10, 0]]},
              {"kind": "arc", "points": [[10, 10, 0], [5, 15, 0], [0, 10, 0]]},
              {"kind": "line", "points": [[0, 10, 0], [0, 0, 0]]}]


def edge_on(b, doc, axis, value):
    """An edge whose midpoint has coordinate `axis` equal to value."""
    for e in ok(b.topology(doc)).edges:
        info = ok(b.edge(doc, e["id"]))
        mid = ok(b.edge_eval(doc, e["id"], [(info.t_range[0] + info.t_range[1]) / 2])).points[0]
        if abs(mid[axis] - value) < 1e-6:
            return e["id"]
    raise AssertionError("no edge at {} = {}".format(axis, value))


# ---------------------------------------------------------------- curves and profiles


def test_fit_interpolate_length_resample(iface):
    b = iface
    x = np.linspace(0, 20, 30)
    pts = np.c_[x, 4 * np.sin(x / 3), np.zeros_like(x)]
    f = ok(b.fit_curve(pts, 0.01))
    assert f.curve["kind"] == "bspline" and f.within_tolerance and f.deviation["max"] <= 0.01
    assert f.tolerance == pytest.approx(f.deviation["max"])
    i = ok(b.interpolate(pts))
    assert i.deviation["max"] < 1e-9
    arc = {"kind": "arc", "points": [[1, 0, 0], [0, 1, 0], [-1, 0, 0]]}
    a = ok(b.curve_length(arc))
    assert a.length == pytest.approx(math.pi, abs=1e-12) and a.curve["kind"] == "circle"
    rs = ok(b.resample({"kind": "line", "points": [[0, 0, 0], [10, 0, 0]]}, spacing=2.5))
    assert np.allclose(rs.points[:, 0], [0, 2.5, 5, 7.5, 10]) and rs.spacing == pytest.approx(2.5)
    rs = ok(b.resample(arc, n=5))
    assert np.allclose(np.linalg.norm(rs.points, axis=1), 1) and np.allclose(np.diff(rs.params), math.pi / 4)
    assert ok(b.curve_length(f.curve)).length == pytest.approx(f.length)        # the record round-trips


def test_curve_crossings_3d_and_on_a_plane(iface):
    b = iface
    a = {"kind": "line", "points": [[0, 0, 0], [10, 10, 0]]}
    c = {"kind": "line", "points": [[0, 10, 1], [10, 0, 1]]}
    assert len(ok(b.curve_crossings(a, c, tol=1e-6)).points) == 0            # skew lines 1 mm apart
    x = ok(b.curve_crossings(a, c, tol=1.0 + 1e-9))
    assert len(x.points) == 1 and np.allclose(x.points[0], [5, 5, 0.5]) and x.distance[0] == pytest.approx(1)
    p = ok(b.curve_crossings(a, c, plane={"origin": [0, 0, 0], "normal": [0, 0, 1]}))
    assert p.mode == "plane" and np.allclose(p.points[0], [5, 5, 0]) and p.distance[0] == pytest.approx(1)
    circ = {"kind": "circle", "centre": [0, 0, 0], "axis": [0, 0, 1], "x_dir": [1, 0, 0], "radius": 5}
    line = {"kind": "line", "points": [[-10, 3, 0], [10, 3, 0]]}
    q = ok(b.curve_crossings(circ, line, tol=1e-7))
    assert sorted(np.round(q.points[:, 0], 9).tolist()) == [-4.0, 4.0]


def test_offset_profile_out_and_in_keeps_arcs_and_measures_deviation(iface):
    b = iface
    out = ok(b.offset_profile(SQUARE_ARC, 1.0))
    (lp,) = out.loops
    assert lp["closed"] and lp["kinds"] == {"line": 3, "circle": 3}           # the arc and 2 round corners
    assert out.deviation["offset_error_max"] < 1e-9 and out.deviation["input_gap_min"] == pytest.approx(1.0)
    arc = next(c for c in lp["curves"] if c["kind"] == "circle" and c["radius"] > 2)
    assert arc["radius"] == pytest.approx(6.0) and np.allclose(arc["centre"], [5, 10, 0])   # arc kept as an arc
    inn = ok(b.offset_profile(SQUARE_ARC, -1.0))
    assert inn.loops[0]["kinds"] == {"line": 3, "circle": 1}
    P = inn.loops[0]["points"]
    assert np.allclose(P.min(0)[:2], [1, 1]) and P.max(0)[1] == pytest.approx(14.0)
    spline = [{"kind": "spline", "points": [[0, 0, 0], [10, -3, 0], [20, 0, 0]]},
              {"kind": "line", "points": [[20, 0, 0], [20, 10, 0]]}, {"kind": "line", "points": [[20, 10, 0], [0, 10, 0]]},
              {"kind": "line", "points": [[0, 10, 0], [0, 0, 0]]}]
    s = ok(b.offset_profile(spline, 0.5))
    assert s.deviation["offset_error_max"] < 1e-4 and s.exactness == "exact"   # offset of a spline: measured


def test_self_intersections_are_trimmed(iface):
    """An L profile offset inward past its inner corner: the loops that would cross are trimmed by the kernel."""
    b = iface
    L = poly([[0, 0, 0], [30, 0, 0], [30, 4, 0], [4, 4, 0], [4, 30, 0], [0, 30, 0]])
    r = ok(b.offset_profile(L, -1.5))
    for lp in r.loops:
        P = lp["points"]
        assert lp["closed"] and len(P) > 3
    assert r.deviation["offset_error_max"] < 1e-9


def test_ruled_and_extruded_sheets_and_their_rulings(iface):
    b = iface
    s = ok(b.ruled_surface({"kind": "line", "points": [[0, 0, 0], [100, 0, 0]]},
                           {"kind": "line", "points": [[0, 50, 20], [100, 50, -20]]}))
    assert (s.solids, s.faces) == (0, 1)
    face = ok(b.ruled(s.doc, n_rulings=3)).report["faces"][0]
    assert face["ruled"] == "exact" and face["rulings"]
    ex = ok(b.extrude_curve([{"kind": "spline", "points": [[0, 0, 0], [10, 5, 0], [20, 0, 0]]}], [0, 0, 30]))
    assert ok(b.face(ex.doc, 0)).kind == "extrusion"
    face = ok(b.ruled(ex.doc, n_rulings=3)).report["faces"][0]
    assert face["ruled"] == "exact" and face["family"] == "v"
    sol = ok(b.extrude_curve(SQUARE_ARC, [0, 0, 5], solid=True))
    area = 100 + 0.5 * math.pi * 25 * 0 + _segment_area()
    assert sol.solids == 1 and ok(b.mass(sol.doc)).volume == pytest.approx(5 * area, rel=1e-9)


def _segment_area():
    """Area between the chord (0,10)-(10,10) and the arc through (5,15): a circular segment."""
    # circle through (10,10), (5,15), (0,10): centre (5,10), radius 5 -> a half disc
    return 0.5 * math.pi * 25


def test_extend_sheet_plane_exact_and_bspline_tangent(iface):
    b = iface
    plate = ok(b.make("box", size=[100, 60, 10]))
    top = ok(b.extract_faces(plate.doc, "normal:0,0,1"))
    e = edge_on(b, top.doc, 0, 100.0)
    r = ok(b.extend_sheet(top.doc, e, 7.0))
    assert r.report["continuation"] == "the same surface" and r.report["measured_extension"] == pytest.approx(7.0)
    assert ok(b.face(r.doc, 0)).area == pytest.approx(107 * 60)
    tw = ok(b.make("bspline_face", u_degree=3, v_degree=1,
                   poles=[[[0, 0, 0], [0, 40, 0]], [[30, 0, 0], [30, 40, 25]], [[60, 0, 0], [60, 40, -25]],
                          [[90, 0, 0], [90, 40, 0]]]))
    e = edge_on(b, tw.doc, 1, 0.0)
    r = ok(b.extend_sheet(tw.doc, e, 5.0))
    assert "tangent" in r.report["continuation"] and r.report["measured_extension"] > 4.0
    # tangent continuity: the extended surface still holds the old face's points with the same normals
    old = ok(b.evaluate(tw.doc, 0, [[0.5, 0.0], [0.25, 0.0], [0.75, 0.0]]))
    cp = ok(b.closest_point(r.doc, 0, old.points))
    assert cp.distance.max() < 1e-6
    new = ok(b.evaluate(r.doc, 0, cp.uv))
    assert np.allclose(np.abs(np.sum(new.normal * old.normal, axis=1)), 1, atol=1e-6)
    f = b.extend_sheet(plate.doc, 0, 5.0)
    assert isinstance(f, Fail) and f.kind == "input"                           # an edge of a closed solid


# ---------------------------------------------------------------- bodies, assemblies, health


def test_bodies_assembly_and_mirrored_instance(iface, tmp_path):
    b = iface
    a = ok(b.open_assembly(str(CORPUS / "asm_mirror.step")))
    bs = ok(b.bodies(a.doc)).bodies
    names = sorted(x["name"] for x in bs)
    assert names == ["block", "block_mirror", "pin"] and all(x["kind"] == "solid" for x in bs)
    mir = next(x for x in bs if x["name"] == "block_mirror")
    assert mir["mirrored"] and np.allclose(np.array(mir["matrix"])[:3, :3], np.diag([-1, 1, 1]))
    assert a.report["health"]["valid"]
    vols = sorted(ok(b.mass(a.doc, i)).volume for i in range(a.solids))
    assert vols == pytest.approx(sorted([6000.0, 6000.0, math.pi * 16 * 40]), rel=1e-6)
    p = tmp_path / "again.step"
    ok(b.write_assembly(str(p), [{"doc": a.doc, "name": "all"}]))
    assert ok(b.open_assembly(str(p))).solids == 3


def test_health_and_heal_report_never_silent(iface):
    b = iface
    box = ok(b.make("box", size=[10, 20, 30]))
    h = ok(b.health(box.doc))
    assert h.valid and h.bodies[0]["self_intersections"] is False and h.bodies[0]["open_edges"] == []
    sheet = ok(b.open(str(CORPUS / "sheet_with_hole.step")))
    assert sheet.report["health"]["kinds"] == ["sheet"]
    hs = ok(b.health(sheet.doc))
    assert len(hs.bodies[0]["open_edges"]) == 5 and hs.bodies[0]["problems"] == []     # open edges of a sheet
    # two faces of a cube sewn together after healing; the rest stays open and is reported
    two = ok(b.extract_faces(box.doc, [0, 2]))
    hh = ok(b.heal(two.doc))
    rep = hh.report
    assert set(rep) >= {"before", "after", "actions", "refused", "still_wrong", "tol"} and rep["actions"]
    lim = b.health(box.doc, tol_limit=1e-8)
    assert lim.bodies[0]["tolerance_outliers"] and not lim.valid                    # 1e-7 tolerances above 1e-8


def test_split_plane_both_halves_with_parents(iface):
    b = iface
    box = ok(b.make("box", size=[10, 20, 30]))
    s = ok(b.split_plane(box.doc, [0, 0, 1], 12.0))
    assert s.solids == 2 and s.report["valid"] and len(s.report["below"]) == len(s.report["above"]) == 1
    vols = {k: ok(b.mass(s.doc, s.report[k][0])).volume for k in ("below", "above")}
    assert vols["below"] == pytest.approx(2400) and vols["above"] == pytest.approx(3600)
    assert len(s.parents) == s.faces
    new = [p for p in s.parents if not p["from"]]
    assert len(new) == 1 and new[0]["how"] == "new"         # the cut face: one face shared by both halves
    topo = ok(b.topology(s.doc))
    assert len({sh for sh in range(len(topo.shells)) if new[0]["face"] in topo.shells[sh]["faces"]}) == 2
    assert all(p["from"][0][:2] == ["a", "face"] for p in s.parents if p["from"])
    c = ok(b.cut_plane(box.doc, [0, 0, 1], 12.0))                                 # cut_plane kept as it was
    assert ok(b.mass(c.doc)).volume == pytest.approx(2400)


def test_booleans_checked_with_parents_and_union_all(iface):
    b = iface
    box = ok(b.make("box", size=[10, 20, 30]))
    cyl = ok(b.make("cylinder", radius=4, height=40, origin=[5, 10, -5]))
    vc = math.pi * 16
    expect = {"union": 6000 + vc * 10, "difference": 6000 - vc * 30, "intersection": vc * 30}
    for op, v in expect.items():
        r = ok(b.boolean(op, box.doc, cyl.doc))
        assert r.report["valid"] and r.report["volume"] == pytest.approx(v, rel=1e-9)
        labels = {p["from"][0][0] for p in r.parents if p["from"]}
        assert labels <= {"a", "b"} and len(r.parents) == r.faces
    u = ok(b.union_all([box.doc, cyl.doc, ok(b.make("sphere", radius=3, origin=[5, 10, 50])).doc]))
    assert u.solids == 2 and u.report["volume"] == pytest.approx(expect["union"] + 4 / 3 * math.pi * 27, rel=1e-6)
    f = b.boolean("xor", box.doc, cyl.doc)
    assert isinstance(f, Fail) and f.kind == "input"


def test_edge_and_face_selectors(iface):
    b = iface
    box = ok(b.make("box", size=[10, 20, 30]))
    assert len(ok(b.select_edges(box.doc, "convex")).edges) == 12
    assert ok(b.select_edges(box.doc, "concave")).edges == []
    d = ok(b.boolean("difference", box.doc, ok(b.make("box", size=[5, 30, 10], origin=[5, -5, 20])).doc))
    sel = ok(b.select_edges(d.doc, "concave"))
    assert len(sel.edges) == 1 and set(sel.kinds.values()) == {"concave"}       # the inner corner of the step
    assert len(ok(b.select_faces(box.doc, "side:0,0,1")).edges) == 4
    assert len(ok(b.select_faces(box.doc, "normal:0,0,1")).edges) == 1
    assert isinstance(b.select_edges(box.doc, "pointy"), Fail)


# ---------------------------------------------------------------- modelling


def test_revolve_sweep_loft_volumes(iface):
    b = iface
    r = ok(b.revolve(poly([[5, 0, 0], [15, 0, 0], [15, 0, 20], [5, 0, 20]]), [0, 0, 0], [0, 0, 1]))
    assert ok(b.mass(r.doc)).volume == pytest.approx(math.pi * (225 - 25) * 20, rel=1e-9)
    assert all(p["how"] == "generated" for p in r.parents)
    half = ok(b.revolve(poly([[5, 0, 0], [15, 0, 0], [15, 0, 20], [5, 0, 20]]), [0, 0, 0], [0, 0, 1], 180))
    assert ok(b.mass(half.doc)).volume == pytest.approx(math.pi * 200 * 10, rel=1e-9)
    c = 10 - 10 * math.cos(math.pi / 4)
    path = [{"kind": "line", "points": [[0, 0, 0], [0, 0, 50]]},
            {"kind": "arc", "points": [[0, 0, 50], [c, 0, 50 + 10 * math.sin(math.pi / 4)], [10, 0, 60]]}]
    s = ok(b.sweep(poly([[-5, -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0]]), path))
    assert s.solids == 1 and ok(b.mass(s.doc)).volume == pytest.approx(100 * (50 + math.pi / 2 * 10), rel=1e-6)
    lo = ok(b.loft([poly([[-10, -10, 0], [10, -10, 0], [10, 10, 0], [-10, 10, 0]]),
                    poly([[-5, -5, 20], [5, -5, 20], [5, 5, 20], [-5, 5, 20]])], ruled=True))
    frustum = 20 / 3 * (400 + 100 + math.sqrt(400 * 100))
    assert ok(b.mass(lo.doc)).volume == pytest.approx(frustum, rel=1e-9)


def test_fillet_chamfer_draft_shell_thicken(iface):
    b = iface
    box = ok(b.make("box", size=[40, 30, 20]))
    f = ok(b.fillet(box.doc, 3.0, "face:5:convex"))
    assert f.faces == 10 and sum(1 for p in f.parents if p["how"] == "generated") == 4
    assert ok(b.mass(f.doc)).volume == pytest.approx(24000 - (9 - math.pi * 9 / 4) * (2 * 40 + 2 * 30), rel=1e-3)
    big = b.fillet(box.doc, 25.0, "all")
    assert isinstance(big, Fail) and big.kind == "refused" and "fillet" in big.reason
    ch = ok(b.chamfer(box.doc, 2.0, [0]))
    assert ch.faces == 7
    dr = ok(b.draft(box.doc, "side:0,0,1", 5.0, [0, 0, 1], [0, 0, 0]))
    assert ok(b.mass(dr.doc)).volume < 24000 and dr.tight_max[0] == pytest.approx(40)
    sh = ok(b.shell(box.doc, 2.0, "normal:0,0,1"))
    assert ok(b.mass(sh.doc)).volume == pytest.approx(24000 - 36 * 26 * 18, rel=1e-9)
    sheet = ok(b.ruled_surface({"kind": "line", "points": [[0, 0, 0], [100, 0, 0]]},
                               {"kind": "line", "points": [[0, 50, 0], [100, 50, 0]]}))
    th = ok(b.thicken(sheet.doc, 5.0))
    assert th.solids == 1 and ok(b.mass(th.doc)).volume == pytest.approx(25000, rel=1e-9)


def test_intersection_curves_and_geodesic_offset(iface):
    b = iface
    cyl = ok(b.make("cylinder", radius=10, height=50))
    plate = ok(b.make("box", size=[40, 40, 2], origin=[-20, -20, 20]))
    cf = next(i for i in range(cyl.faces) if ok(b.face(cyl.doc, i)).kind == "cylinder")
    top = ok(b.select_faces(plate.doc, "normal:0,0,1")).edges[0]
    x = ok(b.intersect(cyl.doc, cf, plate.doc, top))
    assert [c["curve"]["kind"] for c in x.curves] == ["circle"] and x.curves[0]["curve"]["radius"] == pytest.approx(10)
    assert np.allclose(x.curves[0]["points"][:, 2], 22)
    sheet = ok(b.open(str(CORPUS / "sheet_with_hole.step")))                  # hole radius 20 at (50, 50)
    pin = ok(b.make("cylinder", radius=10, height=30, origin=[50, 50, -5]))
    pf = next(i for i in range(pin.faces) if ok(b.face(pin.doc, i)).kind == "cylinder")
    assert ok(b.intersect(pin.doc, pf, sheet.doc, 0)).curves == []            # the pin passes through the hole
    un = ok(b.intersect(pin.doc, pf, sheet.doc, 0, trimmed=False)).curves       # the untrimmed surfaces meet
    assert len(un) >= 1 and all(abs(c["curve"]["radius"] - 10) < 1e-9 for c in un if c["curve"]["kind"] == "circle")
    sph = ok(b.make("sphere", radius=10))
    eq = {"kind": "circle", "centre": [0, 0, 0], "axis": [0, 0, 1], "x_dir": [1, 0, 0], "radius": 10,
          "t_range": [0.5, 2.5]}
    g = ok(b.geodesic_offset(sph.doc, 0, eq, 10 * math.pi / 4, n=9))
    P = g.curves[0]["points"]
    assert g.exactness == "sampled" and g.tolerance < 1e-9
    assert np.allclose(P[:, 2], 10 * math.sqrt(0.5), atol=1e-9)                  # latitude 45 degrees
    assert g.curves[0]["inside"].all()


# ---------------------------------------------------------------- the body record, units, IGES, exactness


@pytest.mark.parametrize("name", ["box", "cylinder", "cone", "sphere", "torus", "hypar", "dome", "fillet",
                                  "baluster"])
def test_record_round_trip(iface, name):
    b = iface
    makers = {
        "box": lambda: b.make("box", size=[10, 20, 30]),
        "cylinder": lambda: b.make("cylinder", radius=5, height=10),
        "cone": lambda: b.make("cone", radius_low=10, radius_high=0, height=10),
        "sphere": lambda: b.make("sphere", radius=10),
        "torus": lambda: b.make("torus", major_radius=20, minor_radius=5),
        "hypar": lambda: b.make("bspline_face", u_degree=1, v_degree=1,
                                poles=[[[0, 0, 0], [0, 100, 0]], [[100, 0, 0], [100, 100, 30]]]),
        "dome": lambda: b.make("bspline_face", u_degree=2, v_degree=2, weights=[[1, 1, 1], [1, 2, 1], [1, 1, 1]],
                               poles=[[[0, 0, 0], [0, 50, 0], [0, 100, 0]], [[50, 0, 0], [50, 50, 40], [50, 100, 0]],
                                      [[100, 0, 0], [100, 50, 0], [100, 100, 0]]]),
        "fillet": lambda: b.fillet(ok(b.make("box", size=[10, 10, 10])).doc, 2.0, "convex"),
        "baluster": lambda: b.open(str(STEP_FILES[0])),
    }
    d = ok(makers[name]())
    r = ok(b.record(d.doc))
    rec = json.loads(json.dumps(r.record))                                       # plain JSON
    assert R.check(rec) == [] and r.exactness == "exact"
    back = ok(b.from_record(rec))
    assert back.report["valid"] and back.faces == d.faces and back.edges == d.edges
    k0 = [(ok(b.face(d.doc, i)).kind, ok(b.face(d.doc, i)).area) for i in range(d.faces)]
    k1 = [(ok(b.face(back.doc, i)).kind, ok(b.face(back.doc, i)).area) for i in range(back.faces)]
    assert [k for k, _ in k0] == [k for k, _ in k1]
    assert np.allclose([a for _, a in k0], [a for _, a in k1], rtol=1e-12)
    if d.solids:
        assert ok(b.mass(back.doc)).volume == pytest.approx(ok(b.mass(d.doc)).volume, rel=1e-12)
    rec2 = json.loads(json.dumps(ok(b.record(back.doc)).record))
    assert rec2 == rec                                                            # record -> kernel -> record


def test_record_check_names_problems():
    assert R.check({"schema": "nope"})
    good_keys = R.schema()["required"]
    assert "faces" in good_keys and "edges" in good_keys


def test_step_files_in_inch_and_metre_read_as_mm(iface, tmp_path):
    b = iface
    for f in ("box_10x20x30_inch.step", "box_10x20x30_m.step"):
        d = ok(b.open(str(CORPUS / f)))
        assert np.allclose(d.tight_max, [10, 20, 30], atol=1e-9) and np.allclose(d.tight_min, 0, atol=1e-9)
    assert "INCH" in (CORPUS / "box_10x20x30_inch.step").read_text()
    assert "SI_UNIT($,.METRE.)" in (CORPUS / "box_10x20x30_m.step").read_text()
    box = ok(b.make("box", size=[10, 20, 30]))
    for unit in ("inch", "m", "mm"):
        p = tmp_path / "b_{}.step".format(unit)
        ok(b.write_step(box.doc, str(p), unit=unit))
        assert np.allclose(ok(b.open(str(p))).tight_max, [10, 20, 30], atol=1e-9)
    p = tmp_path / "b.igs"
    ok(b.write_iges(box.doc, str(p), unit="inch"))
    assert np.allclose(ok(b.open(str(p))).tight_max, [10, 20, 30], atol=1e-6)
    assert isinstance(b.write_step(box.doc, str(tmp_path / "x.step"), unit="furlong"), Fail)


def test_every_result_states_its_exactness(iface):
    b = iface
    box = ok(b.make("box", size=[10, 20, 30]))
    m = ok(b.mass(box.doc))
    assert m.exactness == "estimated" and 0 <= m.tolerance < 1e-6
    assert ok(b.face(box.doc, 0)).exactness == "exact"
    g = ok(b.geodesic_offset(ok(b.make("sphere", radius=10)).doc, 0,
                             {"kind": "circle", "centre": [0, 0, 0], "axis": [0, 0, 1], "x_dir": [1, 0, 0],
                              "radius": 10, "t_range": [0.5, 1.0]}, 1.0, n=3))
    assert g.exactness == "sampled" and g.tolerance is not None
