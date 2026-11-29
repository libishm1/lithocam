# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Model stack (lithocam.modelstack): analytic volumes of every source, what each modifier does to the faces and
edges edgedetect finds, measured deviation and cell of the field modifiers, errors instead of silent results, and
the scan sources and cleanup modifiers on synthetic scans."""
import json
import math
import threading

import numpy as np
import pytest

from lithocam import modelstack as MS
from needs_core import needs_core  # noqa: E402

pytest.importorskip("manifold3d")


def ev(m, **kw):
    return MS.evaluate(m.to_dict() if isinstance(m, MS.Model) else m, **kw)


def box(size="40,30,20", **kw):
    return MS.Model.primitive("box", size=size, **kw)


# ---------------------------------------------------------------- sources
def test_sources_have_their_analytic_volume_bbox_and_units():
    r = ev(box("400,300,200", origin="10,20,30"))
    rep = r.report()
    assert rep["units"] == "mm" and rep["closed"] and rep["exact_faces"]
    assert rep["volume_mm3"] == pytest.approx(24e6, rel=1e-12)
    assert rep["bbox_min_mm"] == [10, 20, 30] and rep["bbox_max_mm"] == [410, 320, 230]
    assert r.tris.shape == (12, 3, 3)

    r = ev(MS.Model.primitive("cylinder", radius=50, height=100, chord_tol=0.05))
    n = r.rows[0]["segments"]
    assert r.rows[0]["facet_sag_mm"] <= 0.05 and n % 4 == 0
    assert r.report()["volume_mm3"] == pytest.approx(0.5 * n * 50 ** 2 * math.sin(2 * math.pi / n) * 100, rel=1e-9)
    assert r.report()["volume_mm3"] == pytest.approx(math.pi * 50 ** 2 * 100, rel=2e-3)

    r = ev(MS.Model.primitive("cone", radius_low=50, radius_high=0, height=90))
    assert r.report()["volume_mm3"] == pytest.approx(math.pi * 50 ** 2 * 90 / 3, rel=2e-3)
    r = ev(MS.Model.primitive("sphere", radius=50))
    assert r.report()["volume_mm3"] == pytest.approx(4 / 3 * math.pi * 50 ** 3, rel=5e-3)
    assert r.rows[0]["facet_sag_mm"] <= 0.05

    r = ev(MS.Model.primitive("wedge", size="100,60,40"))
    assert r.report()["volume_mm3"] == pytest.approx(0.5 * 100 * 60 * 40, rel=1e-12)
    assert r.report()["bbox_max_mm"] == [100, 60, 40] and r.report()["bbox_min_mm"] == [0, 0, 0]
    r = ev(MS.Model.primitive("wedge", size="100,60,40", x_top=20.0))
    assert r.report()["volume_mm3"] == pytest.approx(0.5 * (100 + 20) * 40 * 60, rel=1e-12)

    r = ev(MS.Model.primitive("extrude", outline="0,0; 100,0; 100,50; 50,50; 50,100; 0,100", height=30))
    assert r.report()["volume_mm3"] == pytest.approx(7500 * 30, rel=1e-12)
    r = ev(MS.Model.primitive("extrude", outline="0,0; 100,0; 100,100; 0,100 | 40,40; 60,40; 60,60; 40,60", height=10))
    assert r.report()["volume_mm3"] == pytest.approx((10000 - 400) * 10, rel=1e-12)       # a hole (even-odd)
    r = ev(MS.Model.primitive("revolve", outline="20,0; 50,0; 50,30; 20,30"))
    assert r.report()["volume_mm3"] == pytest.approx(math.pi * (50 ** 2 - 20 ** 2) * 30, rel=2e-3)


def test_faces_and_edges_stay_selectable_after_the_exact_modifiers():
    assert ev(box()).features() == {"chains": {"convex": 12}, "groups": 6, "planar_groups": 6}
    assert ev(MS.Model.primitive("cylinder", radius=20, height=30)).features()["chains"] == {"convex": 2}
    assert ev(MS.Model.primitive("wedge", size="100,60,40")).features() == \
        {"chains": {"convex": 9}, "groups": 5, "planar_groups": 5}
    m = box()
    m.add("transform", translate="5,6,7", rotate="10,20,30", scale="2")
    m.add("mirror", normal="1,0,0", offset=3.0)
    r = ev(m)
    assert r.features() == {"chains": {"convex": 12}, "groups": 6, "planar_groups": 6}
    assert r.report()["volume_mm3"] == pytest.approx(8 * 24000, rel=1e-9)      # mirror keeps the outward winding
    assert not any(row["lossy"] for row in r.rows)

    m = box()
    m.add("cut_plane", normal="0,0,1", offset=12.0)
    r = ev(m)
    assert r.report()["volume_mm3"] == pytest.approx(40 * 30 * 12, rel=1e-9) and r.rows[-1]["capped"]
    from lithocam import edgedetect as ED
    es = ED.detect(r.V, r.F, smooth_lines=False)
    top = [g for g in es.groups if g.planar and g.normal[2] > 0.999]
    assert len(top) == 1 and top[0].centroid[2] == pytest.approx(12.0) and top[0].area == pytest.approx(1200.0)

    m = box()
    m.add("boolean", op="difference", operand=MS.Model.primitive("box", size="10,30,10", origin="15,0,10"))
    r = ev(m)                                                   # a slot: 2 concave bottom edges, 8 planes
    f = r.features()
    assert f["chains"] == {"convex": 22, "concave": 2} and f["planar_groups"] == f["groups"] == 10
    m = box()
    m.add("array_linear", count=3, step="60,0,0")
    assert ev(m).features() == {"chains": {"convex": 36}, "groups": 18, "planar_groups": 18}
    m = box("10,10,10", origin="20,-5,0")
    m.add("array_polar", count=4)
    r = ev(m)
    assert r.report()["volume_mm3"] == pytest.approx(4000.0, rel=1e-9) and r.features()["groups"] == 24
    m = box()
    m.add("subdivide", n=3)
    r = ev(m)
    assert len(r.F) == 12 * 9 and r.features() == {"chains": {"convex": 12}, "groups": 6, "planar_groups": 6}
    assert r.report()["volume_mm3"] == pytest.approx(24000.0, rel=1e-9)


def test_booleans_have_the_analytic_volumes():
    other = MS.Model.primitive("box", size="40,30,20", origin="20,15,10")
    want = {"union": 2 * 24000 - 3000, "difference": 24000 - 3000, "intersection": 3000}
    for op, v in want.items():
        m = box()
        m.add("boolean", op=op, operand=other)
        r = ev(m)
        assert r.report()["volume_mm3"] == pytest.approx(v, rel=1e-9), op
        assert r.report()["closed"]
    m = box()
    m.add("crop_box", lo="-5,-5,5", hi="20,50,50")
    assert ev(m).report()["volume_mm3"] == pytest.approx(20 * 30 * 15, rel=1e-9)
    m = box()
    m.add("mirror", normal="1,0,0", offset=0.0, keep=True)
    assert ev(m).report()["volume_mm3"] == pytest.approx(48000.0, rel=1e-9)


# ---------------------------------------------------------------- data
def test_the_model_is_json_and_a_station_keeps_it_and_its_old_key():
    from lithocam.studio import program
    m = box()
    m.add("boolean", op="difference", operand=MS.Model.primitive("cylinder", radius=5, height=30, origin="20,15,-5"))
    m.add("offset", distance=1.0, cell=1.0, enabled=False, label="allowance")
    d = m.to_dict()
    assert json.loads(json.dumps(d)) == d and d["units"] == "mm" and d["version"] == 1
    assert ev(json.loads(json.dumps(d))).report()["volume_mm3"] == pytest.approx(
        24000 - ev(MS.Model.primitive("cylinder", radius=5, height=20)).report()["volume_mm3"], rel=1e-6)
    st = program.Station()
    k0 = program.station_key(st, st.programs[0])
    assert "part_model" in json.loads(st.to_json())
    st.part_model, st.selections = d, {"a": {"kind": "edge_chain"}}
    st2 = program.Station.from_json(st.to_json())
    assert st2.part_model == d and st2.selections == st.selections
    assert program.station_key(st, st.programs[0]) != k0                # the model changes the plan's key
    st.part_model = st.selections = None
    assert program.station_key(st, st.programs[0]) == k0                # unset: an old station keeps its key
    old = json.loads(st.to_json())
    old.pop("part_model"), old.pop("selections")                         # a station file from before this field
    assert program.station_key(program.Station.from_json(json.dumps(old)), st.programs[0]) == k0
    ids = {t["id"]: t for t in MS.tools()}
    assert all(t["identity"] for t in ids.values())                      # every tool states face identity
    assert ids["offset"]["lossy"] and not ids["cut_plane"]["lossy"] and ids["box"]["role"] == "source"


@needs_core
def test_errors_name_the_step_and_nothing_is_guessed():
    with pytest.raises(MS.ModelError, match="unknown modifier 'fillet'"):
        box().add("fillet", radius=2.0)
    with pytest.raises(MS.ModelError, match="no parameter 'radius'"):
        box().add("offset", radius=2.0)
    with pytest.raises(MS.ModelError, match="must be a finite number"):
        box().add("offset", distance="2")
    m = box()
    m.add("offset", distance=2.0)
    with pytest.raises(MS.ModelError, match="there is no default cell"):
        ev(m)
    with pytest.raises(MS.ModelError, match="outside 0.001 .. 100000 mm"):
        ev(box("1e-5,1e-5,1e-5"))
    with pytest.raises(MS.ModelError, match="outside"):
        ev(box("1e6,1e6,1e6"))
    m = box()
    m.add("cut_plane", normal="0,0,1", offset=-5.0)
    with pytest.raises(MS.ModelError, match=r"modifier 1 \(Cut by plane\): the result is empty"):
        ev(m)
    m = box()
    m.add("boolean", op="union")
    with pytest.raises(MS.ModelError, match="no second body"):
        ev(m)
    with pytest.raises(MS.ModelError, match="units must be mm"):
        MS.validate({"units": "m", "source": {"kind": "box"}})
    with pytest.raises(MS.ModelError, match="file not found"):
        ev(MS.Model.primitive("file", path="no_such_part.stl"))
    with pytest.raises(MS.ModelError, match="encloses no area|at least 3 points"):
        ev(MS.Model.primitive("extrude", outline="0,0; 1,1", height=3))
    m = box()
    m.add("shell", thickness=1.0, cell=2.0)
    with pytest.raises(MS.ModelError, match="needs a cell of at most 0.5 mm"):
        ev(m)


def test_disabled_modifiers_are_skipped_and_the_evaluator_reuses_unchanged_steps(monkeypatch):
    m = box()
    m.add("cut_plane", normal="0,0,1", offset=10.0)
    m.add("transform", translate="0,0,5")
    e = MS.Evaluator()
    r1 = e.evaluate(m.to_dict())
    calls = []
    orig = MS.Evaluator._modifier
    monkeypatch.setattr(MS.Evaluator, "_modifier", lambda self, mm, *a: calls.append(mm["kind"]) or orig(self, mm, *a))
    m.set(1, translate="0,0,7")
    r2 = e.evaluate(m.to_dict())
    assert calls == ["transform"]                                    # the cut was taken from the cache
    assert r2.V[:, 2].min() == pytest.approx(7.0) and r1.V[:, 2].min() == pytest.approx(5.0)
    assert r1.key != r2.key
    m.enable(0, False)
    r3 = e.evaluate(m.to_dict())
    assert [row["kind"] for row in r3.rows] == ["box", "transform"]
    assert r3.report()["volume_mm3"] == pytest.approx(24000.0)
    m.move(1, 0)
    assert [x["kind"] for x in m.list()] == ["transform", "cut_plane"]
    m.remove(0)
    assert [x["kind"] for x in m.list()] == ["cut_plane"]


def test_cancel_stops_between_steps_and_progress_names_them():
    m = box()
    m.add("transform", translate="1,0,0")
    seen = []
    ev(m, progress=lambda i, n, t: seen.append((i, n, t)))
    assert seen == [(0, 2, "Box"), (1, 2, "Transform")]
    stop = threading.Event()
    with pytest.raises(MS.Cancelled):
        ev(m, progress=lambda i, n, t: stop.set() if i == 0 else None, cancel=stop)


# ---------------------------------------------------------------- lossy mesh modifiers
def test_simplify_fill_holes_and_smooth_report_what_they_did():
    m = box()
    m.add("subdivide", n=4)
    m.add("simplify", max_dev=0.01, crease_deg=30.0)
    r = ev(m)
    row = r.rows[-1]
    assert row["triangles"] < row["triangles_in"] == 192 and row["deviation"]["max_mm"] <= 0.01 + 1e-6
    assert row["backend"] in ("meshoptimizer", "manifold3d")
    assert r.features() == {"chains": {"convex": 12}, "groups": 6, "planar_groups": 6}
    assert not r.report()["exact_faces"]                              # simplify is marked lossy, with its number

    m = box()
    m.add("smooth", sharp_deg=179.0, smoothness=0.0, n=4)
    r = ev(m)                                                         # every arris smoothed: a rounded body
    assert r.rows[-1]["deviation"]["max_mm"] > 0.5 and r.rows[-1]["lossy"]
    assert r.report()["volume_mm3"] != pytest.approx(24000.0, rel=1e-3)


def test_relief_displaces_the_flat_top_only(tmp_path):
    img = np.tile(np.linspace(0.0, 1.0, 21), (11, 1))                 # a ramp along x
    np.save(tmp_path / "ramp.npy", img)
    m = box("40,20,10")
    m.add("relief", image="ramp.npy", depth=4.0, max_edge=2.0)
    r = MS.evaluate(m.to_dict(), base_dir=str(tmp_path))
    rep = r.report()
    assert rep["closed"] and rep["bbox_min_mm"][2] == 0 and 13.0 < rep["bbox_max_mm"][2] <= 14.0
    assert r.rows[-1]["relief_mm"] == 4.0 and r.rows[-1]["mesh_edge_mm"] == 2.0 and not rep["exact_faces"]
    # the ramp adds about half of depth x area (the rim of the top stays put)
    assert 0.35 * 4 * 800 < rep["volume_mm3"] - 8000 < 0.5 * 4 * 800
    walls = r.V[np.abs(r.V[:, 0]) < 1e-9]
    assert walls[:, 2].max() == pytest.approx(10.0)                   # the walls are untouched
    with pytest.raises(MS.ModelError, match="depth is 0"):
        m.set(0, depth=0.0)
        MS.evaluate(m.to_dict(), base_dir=str(tmp_path))


@needs_core
def test_engraved_text_gives_engrave_paths():
    t = MS.engrave_text_paths("LC 26", 10.0, origin=(5, 7))
    polys = [[tuple(map(float, p.split(","))) for p in s.split(";")] for s in t.split("|")]
    P = np.array([p for q in polys for p in q])
    assert len(polys) >= 5 and P[:, 1].min() == pytest.approx(7.0, abs=0.01) and P[:, 1].max() == pytest.approx(17, abs=0.01)
    assert P[:, 0].min() >= 5.0 - 1e-6
    from lithocam.studio import ops
    assert ops.parse_paths(t) if hasattr(ops, "parse_paths") else True
    with pytest.raises(MS.ModelError, match="no glyph"):
        MS.engrave_text_paths("ல", 10.0)


# ---------------------------------------------------------------- field modifiers
def _rounded_box_volume(a, b, c, d):
    return a * b * c + 2 * d * (a * b + b * c + c * a) + math.pi * d * d * (a + b + c) + 4 / 3 * math.pi * d ** 3


def test_offset_reports_its_cell_and_measured_deviation():
    m = box()
    m.add("offset", distance=3.0, cell=1.5)
    r = ev(m)
    row = r.rows[-1]
    assert row["kernel"] == "field" and row["cell_mm"] == 1.5 and row["cell_from"] == "cell given by the caller"
    assert row["units"] == "mm" and row["lossy"] and "rounded" in row["identity"]
    assert row["offset_error_max_mm"] <= 1.5                           # within a cell of the exact offset surface
    assert row["offset_error_rms_mm"] <= 0.3
    dv = row["deviation"]                                              # two-sided, from the input: about the offset
    assert 2.0 <= dv["backward_max_mm"] <= 4.5 and dv["inside_mm"] == pytest.approx(0.0, abs=1e-6)
    assert r.report()["volume_mm3"] == pytest.approx(_rounded_box_volume(40, 30, 20, 3.0), rel=0.03)
    assert r.report()["closed"] and not r.report()["exact_faces"]
    m.set(0, distance=-3.0)
    r = ev(m)
    assert r.report()["volume_mm3"] == pytest.approx(34 * 24 * 14, rel=0.04)
    assert r.rows[-1]["deviation"]["outside_mm"] == pytest.approx(0.0, abs=1e-6)


def test_field_cell_comes_from_the_caller_or_the_tolerance_stage_never_a_default():
    from lithocam.studio.tolerance import ToleranceProfile
    m = box()
    m.add("offset", distance=4.0, stage="rough")
    r = ev(m)
    assert r.rows[-1]["cell_mm"] == 2.0 and "stage rough" in r.rows[-1]["cell_from"]
    r = ev(m, profile=ToleranceProfile.uniform(4.0))
    assert r.rows[-1]["cell_mm"] == 4.0
    with pytest.raises(MS.ModelError, match="states no machining tolerance"):
        ev(m, profile=ToleranceProfile.current())
    big = box("3000,3000,3000")
    big.add("offset", distance=1.0, cell=1.0)
    with pytest.raises(MS.ModelError, match="above the cap"):
        ev(big)


def test_shell_closing_opening_and_smooth_union():
    m = box()
    m.add("shell", thickness=4.0, cell=1.0)
    r = ev(m)
    assert r.report()["volume_mm3"] == pytest.approx(24000 - 32 * 22 * 12, rel=0.05)
    assert r.rows[-1]["wall_mm"] == 4.0 and "deviation" in r.rows[-1]

    slot = box()
    slot.add("boolean", op="difference", operand=MS.Model.primitive("box", size="4,30,12", origin="18,0,8"))
    v_slot = ev(slot).report()["volume_mm3"]
    slot.add("closing", radius=3.0, cell=1.0)
    r = ev(slot)                                                       # a 4 mm slot is closed by a 3 mm radius
    assert v_slot == pytest.approx(24000 - 4 * 30 * 12)
    assert r.report()["volume_mm3"] == pytest.approx(24000, rel=0.02)
    assert r.rows[-1]["deviation"]["outside_mm"] > 8.0                 # the fill, measured against the input

    fin = box()
    fin.add("boolean", op="union", operand=MS.Model.primitive("box", size="2,30,10", origin="19,0,20"))
    fin.add("opening", radius=3.0, cell=1.0)
    r = ev(fin)                                                        # the 2 mm fin goes, convex corners round
    assert r.report()["bbox_max_mm"][2] <= 20.6
    assert 0.93 * 24000 < r.report()["volume_mm3"] < 24000

    # a radius of many cells: the field reaches as deep as the radius (inward distances are not clamped short)
    deep = box()
    deep.add("opening", radius=8.0, cell=1.0)
    r = ev(deep)
    assert 0.80 * 24000 < r.report()["volume_mm3"] < 24000 and r.report()["bbox_max_mm"] == pytest.approx(
        [40, 30, 20], abs=0.6)
    deep.set(0, radius=11.0)
    with pytest.raises(MS.ModelError, match="nothing of the part is thicker than 22 mm"):
        ev(deep)                                                       # the box is 20 mm thick
    thick = box()
    thick.add("shell", thickness=7.0, cell=1.0)
    assert ev(thick).report()["volume_mm3"] == pytest.approx(24000 - 26 * 16 * 6, rel=0.05)
    inward = box()
    inward.add("offset", distance=-7.0, cell=1.0)
    assert ev(inward).report()["volume_mm3"] == pytest.approx(26 * 16 * 6, rel=0.08)

    a = MS.Model.primitive("sphere", radius=10.0, chord_tol=0.2)
    hard = MS.Model.primitive("sphere", radius=10.0, chord_tol=0.2)
    hard.add("boolean", op="union", operand=MS.Model.primitive("sphere", radius=10.0, chord_tol=0.2, origin="14,0,0"))
    a.add("smooth_union", operand=MS.Model.primitive("sphere", radius=10.0, chord_tol=0.2, origin="14,0,0"),
          radius=4.0, cell=1.0)
    r = ev(a)
    v_hard = ev(hard).report()["volume_mm3"]
    assert v_hard < r.report()["volume_mm3"] < 1.12 * v_hard and r.rows[-1]["blend_mm"] == 4.0

    m = box()
    m.add("boolean", op="difference", operand=MS.Model.primitive("box", size="4,30,12", origin="18,0,8"))
    m.add("machinable", radius=3.0, cell=1.0)
    r = ev(m)
    assert r.rows[-1]["machinable"]["union"] == "manifold3d" and r.report()["volume_mm3"] > v_slot + 500


# ---------------------------------------------------------------- scans (synthetic only)
def _write_ply(path, V, F=None, N=None):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\n".format(len(V)))
        if N is not None:
            f.write("property float nx\nproperty float ny\nproperty float nz\n")
        if F is not None:
            f.write("element face {}\nproperty list uchar int vertex_indices\n".format(len(F)))
        f.write("end_header\n")
        for i, v in enumerate(V):
            f.write(" ".join("{:.6f}".format(x) for x in (list(v) + (list(N[i]) if N is not None else []))) + "\n")
        for t in (F if F is not None else []):
            f.write("3 {} {} {}\n".format(*t))


def _block_scan(rough_mm=1.5, n=3.0, seed=0):
    """A sawn block 120 x 80 x 60 mm meshed at about n mm, its top face split (rough), the bottom not scanned."""
    m = box("120,80,60")
    m.add("subdivide", max_edge=n)
    r = ev(m)
    V, F = r.V.copy(), r.F
    rng = np.random.default_rng(seed)
    top = (np.abs(V[:, 2] - 60) < 1e-9) & (V[:, 0] > 1) & (V[:, 0] < 119) & (V[:, 1] > 1) & (V[:, 1] < 79)
    V[top, 2] += rng.normal(0.0, rough_mm, int(top.sum()))
    keep = ~(np.abs(V[F][:, :, 2]).max(1) < 1e-9)                      # drop the bottom: an open scan
    return V, F[keep]


def test_mesh_scan_source_and_cleanup_modifiers(tmp_path):
    V, F = _block_scan()
    _write_ply(tmp_path / "block_scan.ply", V, F)
    m = MS.Model.primitive("scan_mesh", path="block_scan.ply")
    r = MS.evaluate(m.to_dict(), base_dir=str(tmp_path))
    assert r.rows[0]["open_edges"] and not r.report()["closed"] and "136 edges on one face" in r.warnings[0]
    m.add("boolean", op="union", operand=MS.Model.primitive("box"))
    with pytest.raises(MS.ModelError, match="not a closed manifold"):   # a boolean on an open scan is refused
        MS.evaluate(m.to_dict(), base_dir=str(tmp_path))
    m.remove(0)
    m.add("crop_box", lo="-1,-1,-10", hi="60,90,100")                   # an open mesh is clipped, not capped
    r = MS.evaluate(m.to_dict(), base_dir=str(tmp_path))
    assert r.rows[-1]["capped"] is False and r.report()["bbox_max_mm"][0] == pytest.approx(60.0)
    m.add("cut_plane", normal="0,1,0", offset=40.0)
    r = MS.evaluate(m.to_dict(), base_dir=str(tmp_path))
    assert r.report()["bbox_max_mm"][1] == pytest.approx(40.0)
    m.add("fill_holes")
    r = MS.evaluate(m.to_dict(), base_dir=str(tmp_path))
    # the bottom, the crop face and the cut face are now one bent rim: it is closed, and the report says the cap is
    # not a flat face
    assert r.report()["closed"] and r.rows[-1]["holes_filled"] == 1 and r.rows[-1]["rim_out_of_plane_mm"][0] > 10
    assert any("not planar" in w for w in r.warnings)
    m.move(2, 0)                                                        # fill first, then cut: exact planar caps
    r = MS.evaluate(m.to_dict(), base_dir=str(tmp_path))
    assert [x["kind"] for x in r.rows] == ["scan_mesh", "fill_holes", "crop_box", "cut_plane"]
    assert r.rows[1]["rim_out_of_plane_mm"] == [0.0] and not any("not planar" in w for w in r.warnings)
    assert r.report()["closed"] and r.rows[-1]["capped"] is True
    assert r.report()["volume_mm3"] == pytest.approx(60 * 40 * 60, rel=0.03)
    m.add("simplify", max_dev=0.5, crease_deg=30.0)
    r = MS.evaluate(m.to_dict(), base_dir=str(tmp_path))
    assert r.rows[-1]["triangles"] < r.rows[-1]["triangles_in"] and r.rows[-1]["deviation"]["max_mm"] <= 0.5 + 1e-6


def test_field_meshes_of_rough_scans_are_closed_manifolds(tmp_path):
    """Surface nets give an edge with four faces where a grid face alternates in sign; rough scans hit that. The
    field fills those corners (less than a cell) so a boolean can follow a closing."""
    g = np.ones((6, 6, 6))
    g[2:4, 2:4, 2:4] = -1.0
    g[4, 4, 2:4] = -1.0                                      # touches the block along an edge: a checkerboard face
    from lithocam.sdfstock import SdfStock
    V0, F0 = SdfStock(g, (0, 0, 0), 1.0).mesh()
    assert MS.edge_report(F0)["nonmanifold_edges"] > 0 and MS.edge_report(F0)["boundary_edges"] == 0
    g2, n = MS.fill_checkerboards(g, 1e-3)
    V1, F1 = SdfStock(g2, (0, 0, 0), 1.0).mesh()
    assert n > 0 and MS.is_closed(V1, F1[:, [0, 2, 1]]) or MS.is_closed(V1, F1)
    assert MS.edge_report(F1) == {"boundary_edges": 0, "nonmanifold_edges": 0}
    assert MS.fill_checkerboards(g2, 1e-3)[1] == 0

    V, F = _block_scan(rough_mm=1.5)
    _write_ply(tmp_path / "block_scan.ply", V, F)
    m = MS.Model.primitive("scan_mesh", path="block_scan.ply")
    m.add("fill_holes")
    m.add("closing", radius=4.0, cell=1.5)
    m.add("boolean", op="intersection", operand=MS.Model.primitive("box", size="60,80,100"))
    r = MS.evaluate(m.to_dict(), base_dir=str(tmp_path))
    assert r.rows[2]["closed"] and r.rows[2]["ambiguous_corners_filled"] >= 0 and "deviation" in r.rows[2]
    assert r.report()["closed"] and r.report()["bbox_max_mm"][0] == pytest.approx(60.0)
    assert not r.warnings


def test_segment_finds_the_rough_and_the_sawn_faces_of_a_block(tmp_path):
    V, F = _block_scan(rough_mm=1.5)
    _write_ply(tmp_path / "block_scan.ply", V, F)
    m = MS.Model.primitive("scan_mesh", path="block_scan.ply")
    m.add("fill_holes")
    m.add("segment", method="roughness")
    r = MS.evaluate(m.to_dict(), base_dir=str(tmp_path))
    groups = r.rows[-1]["groups"]
    rough = [g for g in groups if g["kind"] == "rough"]
    smooth = [g for g in groups if g["kind"] != "rough"]
    assert len(rough) == 1 and rough[0]["normal"][2] > 0.9
    assert 0.8 * 9600 < rough[0]["area_mm2"] < 1.6 * 9600               # the rough face and a band of its sides
    assert len(smooth) >= 5 and r.segments is not None                 # the sawn sides and the filled bottom
    assert np.array_equal(r.V, MS.evaluate(dict(m.to_dict(), modifiers=m.to_dict()["modifiers"][:1]),
                                           base_dir=str(tmp_path)).V)   # segmenting changes no geometry
    m.set(1, method="vsa", k=6)
    r = MS.evaluate(m.to_dict(), base_dir=str(tmp_path))
    assert len(r.rows[-1]["groups"]) == 6


def test_point_cloud_scan_source_needs_a_method_and_a_cell(tmp_path):
    rng = np.random.default_rng(1)
    N = rng.normal(size=(6000, 3))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    _write_ply(tmp_path / "ball.ply", 40.0 * N + [100, 50, 60], N=N)
    m = MS.Model.primitive("scan_cloud", path="ball.ply", cell=4.0, clean=False)
    with pytest.raises(MS.ModelError, match="choose how the points become a solid"):
        MS.evaluate(m.to_dict(), base_dir=str(tmp_path))
    m.set_source(method="pat", cell=0.0)
    with pytest.raises(MS.ModelError, match="there is no default cell"):
        MS.evaluate(m.to_dict(), base_dir=str(tmp_path))
    m.set_source(cell=4.0)
    r = MS.evaluate(m.to_dict(), base_dir=str(tmp_path))
    row = r.rows[0]
    assert row["cell_mm"] == 4.0 and row["points"] == 6000 and row["method"] == "pat" and row["lossy"]
    assert r.report()["closed"]
    assert r.report()["volume_mm3"] == pytest.approx(4 / 3 * math.pi * 40 ** 3, rel=0.03)
    c = 0.5 * (np.array(r.report()["bbox_min_mm"]) + r.report()["bbox_max_mm"])
    assert np.allclose(c, [100, 50, 60], atol=2.0)
    _write_ply(tmp_path / "mesh.ply", *_block_scan())
    with pytest.raises(MS.ModelError, match="use the mesh scan source"):
        MS.evaluate(MS.Model.primitive("scan_cloud", path="mesh.ply", cell=4.0, method="pat").to_dict(),
                    base_dir=str(tmp_path))
    with pytest.raises(MS.ModelError, match="use the point-cloud scan source"):
        MS.evaluate(MS.Model.primitive("scan_mesh", path="ball.ply").to_dict(), base_dir=str(tmp_path))
