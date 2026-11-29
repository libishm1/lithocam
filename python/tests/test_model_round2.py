# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Headless API, studio round 2 (studio.model_api): scan contours as a detector (Session.detect("contours"),
Session.scan_contours), the explicit repair of a selection that no longer resolves (Session.repair_selection:
never applied without the caller's chosen candidate), and the ruled-face path that a model stack clears when it
changes the part (Station.ruled_cleared; the wire and disc ruled steps become errors)."""
import json
import math

import numpy as np
import pytest

from lithocam import edgeselect as SEL
from lithocam import modelstack as MS
from lithocam.studio import api, program
from needs_core import needs_core  # noqa: E402

pytest.importorskip("manifold3d")


def fib(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    t = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([r * np.cos(t), r * np.sin(t), z], 1)


def write_ply(path, P, N):
    head = ("ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\n"
            "property float nx\nproperty float ny\nproperty float nz\nend_header\n").format(len(P))
    path.write_text(head + "\n".join(" ".join("{:.6f}".format(v) for v in (*p, *n)) for p, n in zip(P, N)) + "\n",
                    encoding="ascii")


def holed_box(x=200.0):
    s = api.Session("ur10e")
    m = s.model("box", size="400,300,200")
    m.add("boolean", op="difference", operand=api.model("cylinder", radius=60, height=220,
                                                         origin="{:g},150,-10".format(x)))
    m.evaluate()
    return s, m


# ---------------------------------------------------------------- 1. scan contours through the session
@needs_core
def test_contours_of_the_part_mesh_are_a_detector_and_drive_a_step():
    s, m = holed_box()
    with pytest.raises(api.ApiError, match="plane normal"):
        s.detect("contours", origin=(0, 0, 0))
    with pytest.raises(api.ApiError, match="contours take"):
        s.detect("contours", normal=(0, 0, 1), origin=(0, 0, 0), radius=3)
    es = s.detect("contours", normal=(0, 0, 1), origin=(0, 0, 0), spacing=50.0)
    assert es.source == "scan mesh" and sorted({c.extra["offset_mm"] for c in es.chains}) == [50.0, 100.0, 150.0]
    assert len(es.chains) == 6 and all(c.kind == "section" and c.closed for c in es.chains)   # outline and hole
    assert es.params["contour"]["scan"] == "part" and es.params["contour"]["cell"] is None
    rep = s.scan_contours(normal=(0, 0, 1), origin=(0, 0, 0), spacing=50.0)
    assert rep["route"] == "mesh" and rep["masked_length_mm"] == 0.0 and len(rep["contours"]) == 6
    assert rep["contours"][0]["zero_dev_max_mm"] == 0.0 and rep["params"]["spacing"] == 50.0
    json.dumps(rep)
    outer = max((c for c in es.chains if c.extra["offset_mm"] == 100.0), key=lambda c: c.length)
    assert outer.length == pytest.approx(1400.0)
    info = s.select("mid", ids=[outer.id], kind="closed_loop", op="disc_cut", method="contours",
                    normal=(0, 0, 1), origin=(0, 0, 0), spacing=50.0)
    assert info["count"] == 1 and s.resolve_selection("mid")["ok"]
    by_where = s.select("mid2", where={"kind": "section", "offset_mm": 100.0}, method="contours",
                        normal=(0, 0, 1), origin=(0, 0, 0), spacing=50.0)
    assert by_where["count"] == 2
    p = s.program("Main")
    p.add("disc_cut", selection="mid")
    filled = s.apply_selections("Main")
    pts = np.array([[float(t) for t in q.split(",")] for q in filled[0]["filled"]["outline"].split(";")])
    assert sorted(map(tuple, pts.tolist())) == [(0.0, 0.0), (0.0, 300.0), (400.0, 0.0), (400.0, 300.0)]
    # the stack changes the part: the section moved, the selection stops resolving and names its candidates
    m.set_source(size="420,300,200")
    m.evaluate()
    res = s.resolve_selection("mid")
    assert not res["ok"] and res["nearest"][outer.id][0][2] == pytest.approx(20.0, abs=1e-6)   # its mid point moved
    with pytest.raises(api.ApiError, match="does not resolve"):
        s.apply_selections("Main")


def test_contours_of_a_cloud_file_need_cell_and_coverage_and_report_deviation(tmp_path):
    N = fib(5000)
    N = N[N[:, 2] > -0.2]                                           # an open shell: the bottom was not scanned
    write_ply(tmp_path / "shell.ply", 50.0 * N + [100.0, 100.0, 60.0], N)
    s = api.Session("ur10e")
    s.path = str(tmp_path / "station.lcs.json")
    kw = dict(normal=(0, 0, 1), origin=(0, 0, 60), spacing=20.0, scan="shell.ply")
    with pytest.raises(api.ApiError, match="give cell"):
        s.detect("contours", coverage=5.0, **kw)
    with pytest.raises(api.ApiError, match="give coverage"):
        s.detect("contours", cell=2.0, **kw)
    with pytest.raises(api.ApiError, match="scan file not found"):
        s.detect("contours", normal=(0, 0, 1), origin=(0, 0, 0), cell=2.0, coverage=5.0, scan="nope.ply")
    rep = s.scan_contours(cell=2.0, coverage="support", **kw)
    assert rep["route"] == "cloud" and rep["cell_mm"] == 2.0 and rep["cell_from"] == "cell given by the caller"
    assert rep["coverage_from"].startswith("measured") and rep["points"] == len(N)
    offs = [c["offset_mm"] for c in rep["contours"]]
    assert offs == [0.0, 20.0, 40.0] and all(c["closed"] for c in rep["contours"])
    assert max(c["zero_dev_max_mm"] for c in rep["contours"]) < 1e-6
    es = s.detect("contours", cell=2.0, coverage="support", **kw)
    for c in es.chains:
        r = math.sqrt(2500.0 - c.extra["offset_mm"] ** 2)
        d = np.hypot(c.points[:, 0] - 100.0, c.points[:, 1] - 100.0)
        assert np.abs(d - r).max() < 0.02                           # float32 file coordinates; measured below 0.002
    # a stage gives the cell: its T, stated
    st = s.scan_contours(stage="rough", coverage=6.0, **kw)
    assert st["cell_mm"] > 0 and "stage rough" in st["cell_from"]
    # a vertical section of the open shell is an open contour; it is saved and resolves again from the file
    v = s.detect("contours", normal=(0, 1, 0), origin=(100, 100, 60), cell=2.0, coverage=5.0, scan="shell.ply")
    (c,) = v.chains
    assert not c.closed and c.points[:, 2].min() >= 60.0 - 10.0 - 5.0 - 1e-6 and v.stats["masked_length_mm"] > 0
    s.select("profile", ids=[c.id], method="contours", normal=(0, 1, 0), origin=(100, 100, 60), cell=2.0,
             coverage=5.0, scan="shell.ply")
    assert s.resolve_selection("profile")["ok"]
    s2 = api.Session(station=program.Station.from_json(s.station.to_json()))
    s2.path = s.path
    assert s2.resolve_selection("profile")["ok"]                    # detected again from the stored parameters
    with pytest.raises(api.ApiError, match="scan='source' needs a model stack"):
        s.detect("contours", normal=(0, 0, 1), origin=(0, 0, 0), cell=2.0, coverage=5.0, scan="source")


# ---------------------------------------------------------------- 2. repair of a selection, only by explicit choice
@needs_core
def test_repair_selection_needs_the_callers_explicit_candidate():
    s, m = holed_box()
    es = s.detect()
    rim = next(c for c in es.chains if c.closed and c.extra.get("top_edge") and c.length < 500)
    s.select("rim", ids=[rim.id], kind="closed_loop", op="chamfer")
    p = s.program("Main")
    p.add("chamfer", tool="W19", width=2.0, selection="rim")
    with pytest.raises(api.ApiError, match="nothing to repair"):
        s.repair_selection("rim", candidate=rim.id)
    before = json.dumps(s.station.selections, sort_keys=True)
    m.set(0, operand=api.model("cylinder", radius=60, height=220, origin="203,150,-10"))     # the hole moved 3 mm
    m.evaluate()
    res = s.resolve_selection("rim")
    assert not res["ok"] and res["missing"] == [rim.id] and not res["ambiguous"]
    near = res["nearest"][rim.id]
    assert near[0][2] == pytest.approx(3.0, abs=1e-6) and near[0][1] < near[1][1]     # one candidate is very close
    # no repair without the call: resolving, applying and simulating change nothing and stay refused
    with pytest.raises(api.ApiError, match="repair_selection"):
        s.apply_selections("Main")
    with pytest.raises(api.ApiError, match="does not resolve"):
        s.simulate("Main")
    assert json.dumps(s.station.selections, sort_keys=True) == before
    # the call without a candidate applies nothing either, however close the nearest one is
    with pytest.raises(api.ApiError, match="nothing was applied. Choose a candidate yourself"):
        s.repair_selection("rim")
    assert json.dumps(s.station.selections, sort_keys=True) == before
    with pytest.raises(api.ApiError, match="not a detected chain"):
        s.repair_selection("rim", candidate="CO-0000000000")
    with pytest.raises(api.ApiError, match="not lost ids"):
        s.repair_selection("rim", candidate={"CO-123": near[0][0]})
    assert json.dumps(s.station.selections, sort_keys=True) == before
    # the explicit choice repairs it and records what moved
    out = s.repair_selection("rim", candidate=near[0][0])
    assert out["old_ids"] == [rim.id] and out["new_ids"] == [near[0][0]] and out["name"] == "rim"
    assert out["replaced"][0]["moved_mm"] == pytest.approx(3.0, abs=1e-6) and out["replaced"][0]["mismatch"] > 0
    rec = s.station.selections["rim"]
    assert rec["ids"] == [near[0][0]] and rec["repairs"][0]["old_ids"] == [rim.id] and rec["op"] == "chamfer"
    assert rec["repairs"][0]["part_before"] != rec["repairs"][0]["part_after"]
    assert s.resolve_selection("rim")["ok"]
    filled = s.apply_selections("Main")
    pts = np.array([[float(t) for t in q.split(",")] for q in filled[0]["filled"]["paths"].split(";")])
    assert np.abs(np.hypot(pts[:, 0] - 203.0, pts[:, 1] - 150.0) - 60.0).max() < 0.01     # the rim of the moved hole
    # the record round-trips through a station file, repairs included
    st = program.Station.from_json(s.station.to_json())
    assert st.selections["rim"]["repairs"][0]["new_ids"] == [near[0][0]]
    assert "repairs" not in json.loads(SEL.make_selection(s.detect(), [near[0][0]]).to_json())


@needs_core
def test_two_equally_near_candidates_require_a_choice():
    s, m = holed_box()
    rim = next(c for c in s.detect().chains if c.closed and c.extra.get("top_edge") and c.length < 500)
    s.select("rim", ids=[rim.id], kind="closed_loop", op="drill")
    # the one hole becomes two, 100 mm either side of where it was
    m.set(0, operand=api.model("cylinder", radius=60, height=220, origin="100,150,-10"))
    m.add("boolean", op="difference", operand=api.model("cylinder", radius=60, height=220, origin="300,150,-10"))
    m.evaluate()
    res = s.resolve_selection("rim")
    near = res["nearest"][rim.id]
    assert not res["ok"] and res["ambiguous"] == [rim.id] and "a choice is needed" in res["message"]
    assert abs(near[0][1] - near[1][1]) <= SEL.TIE and near[0][2] == pytest.approx(100.0, abs=1e-6)
    assert near[1][2] == pytest.approx(100.0, abs=1e-6)
    before = json.dumps(s.station.selections, sort_keys=True)
    with pytest.raises(api.ApiError, match="Equally near, a choice is needed"):
        s.repair_selection("rim")
    assert json.dumps(s.station.selections, sort_keys=True) == before
    es = s.detect()
    right = next(i for i, _, _ in near if es.get(i).points[:, 0].mean() > 200)
    out = s.repair_selection("rim", candidate={rim.id: right})
    assert out["new_ids"] == [right] and out["ambiguous"] == [rim.id]
    assert s.resolve_selection("rim")["ok"]


@needs_core
def test_repair_keeps_what_the_selection_was():
    s, m = holed_box()
    es = s.detect()
    tops = [c.id for c in es.chains if c.kind == "convex" and c.extra.get("top_edge") and not c.closed]
    loop = SEL.grow_loop(es, tops[0])
    s.select("outline", ids=loop, kind="closed_loop", op="disc_cut")
    m.set_source(size="410,300,200")
    m.evaluate()
    res = s.resolve_selection("outline")
    assert len(res["missing"]) >= 2
    with pytest.raises(api.ApiError, match="ids are lost"):
        s.repair_selection("outline", candidate=res["nearest"][res["missing"][0]][0][0])
    one = res["missing"][0]
    with pytest.raises(api.ApiError, match="no candidate chosen for"):
        s.repair_selection("outline", candidate={one: res["nearest"][one][0][0]})
    # every lost edge mapped onto the same new edge: refused, the selection is unchanged
    same = res["nearest"][one][0][0]
    with pytest.raises(api.ApiError, match="twice|closed loops"):
        s.repair_selection("outline", candidate={k: same for k in res["missing"]})
    assert s.station.selections["outline"]["ids"] == loop
    out = s.repair_selection("outline", candidate={k: res["nearest"][k][0][0] for k in res["missing"]})
    assert len(out["replaced"]) == len(res["missing"]) and s.resolve_selection("outline")["ok"]


# ---------------------------------------------------------------- 3. the ruled-face path and the modelled part
def ruled_file(tmp_path):
    p = tmp_path / "part_ruled.json"
    p.write_text(json.dumps({"faces": [], "rules": {}, "scale": 1.0}), encoding="utf-8")
    return p


def test_geometry_hash_is_order_independent_and_sees_a_move():
    V, F = MS.Evaluator().evaluate(MS.Model.primitive("box", size="40,30,20").to_dict()).V, None
    r = MS.Evaluator().evaluate(MS.Model.primitive("box", size="40,30,20").to_dict())
    h = MS.geometry_hash(r.V, r.F)
    perm = np.random.default_rng(0).permutation(len(r.V))
    inv = np.argsort(perm)
    assert MS.geometry_hash(r.V[perm], inv[r.F][::-1][:, [1, 2, 0]]) == h           # same triangles, other order
    assert MS.geometry_hash(r.V + [0.0, 0.0, 1.0], r.F) != h                        # moved
    assert MS.geometry_hash(r.V, r.F[:, [0, 2, 1]]) != h                            # turned inside out
    assert MS.geometry_hash(r.V * 1.001, r.F) != h and len(h) == 40
    del V, F


@needs_core
def test_a_stack_that_changes_the_part_clears_the_ruled_path_and_the_ruled_steps_are_errors(tmp_path):
    rj = ruled_file(tmp_path)
    s = api.Session("ur10e")
    m = s.model("box", size="400,300,200")
    s.station.ruled_path = str(rj)                       # a file that came with the station: made for the source
    rep = m.evaluate()
    assert rep["ruled_path_cleared"] is None and s.station.ruled_path == str(rj)     # no modifier: kept
    m.add("transform", translate="0,0,0")                # a modifier that changes no triangle: kept
    m.add("segment", method="crease")                    # no geometry change by definition: kept
    rep = m.evaluate()
    assert rep["ruled_path_cleared"] is None and s.station.ruled_path == str(rj) and s.station.ruled_cleared is None
    k = m.add("cut_plane", normal="0,0,1", offset=150.0)
    rep = m.evaluate()
    c = rep["ruled_path_cleared"]
    assert s.station.ruled_path == "" and c["path"] == str(rj) and s.station.ruled_cleared == c
    assert "made for another geometry" in c["reason"] and c["basis"].startswith("the stack's source")
    assert c["part_hash"] != c["reference_hash"] and any("ruled" in w for w in rep["warnings"])
    # the ruled steps are errors now, with the reason; nothing is cut from the old faces
    s.program("Main")
    prog = s.station.programs[0]
    prog.steps.append(program.Step("wire_ruled", {"faces": "all"}))
    prog.steps.append(program.Step("disc_ruled", {"tool": "S15", "faces": "all"}))
    r = s.simulate("Main")
    assert not r.ok
    msgs = [e for e in r.errors if "ruled faces must be recomputed for the modelled part" in e]
    assert len(msgs) == 2 and msgs[0].startswith("step 1") and msgs[1].startswith("step 2")
    # it survives a save and a load, and old station files keep their key
    st = program.Station.from_json(s.station.to_json())
    assert st.ruled_cleared["path"] == str(rj) and st.ruled_path == ""
    with pytest.raises(api.ApiError, match="ruled faces must be recomputed for the modelled part"):
        s.restore_ruled_path()
    assert s.station.ruled_path == ""
    # switching the modifier off gives the geometry the file was made for: it comes back as it was
    m.enable(k, False)
    out = s.restore_ruled_path()
    assert s.station.ruled_path == str(rj) and s.station.ruled_cleared is None and "again the geometry" in out["restored"]
    assert m.evaluate()["ruled_path_cleared"] is None
    # on again: cleared again. There is no override: the old keyword is gone, a mismatched restore is an error
    m.enable(k, True)
    assert m.evaluate()["ruled_path_cleared"] is not None and s.station.ruled_path == ""
    import inspect
    assert list(inspect.signature(api.Session.restore_ruled_path).parameters) == ["self"]
    with pytest.raises(TypeError):
        s.restore_ruled_path(accept_for_current_part=True)
    with pytest.raises(api.ApiError, match="still differs from the geometry part_ruled.json was made for"):
        s.restore_ruled_path()
    assert s.station.ruled_path == "" and s.station.ruled_cleared["path"] == str(rj) and s.station.ruled_for is None
    # faces made again for the modelled part are bound to it with set_ruled_path; another change clears them again
    s.set_ruled_path(rj)
    assert s.station.ruled_for == MS.geometry_hash(s.model_result.V, s.model_result.F)
    assert m.evaluate()["ruled_path_cleared"] is None                       # bound to the modelled part: kept
    m.set(k, offset=120.0)
    assert m.evaluate()["ruled_path_cleared"]["basis"].startswith("the part the file was bound to")
    with pytest.raises(api.ApiError, match="still differs"):                # bound hash, other part: no restore
        s.restore_ruled_path()
    with pytest.raises(api.ApiError, match="no ruled-face file was cleared"):
        api.Session("ur10e").restore_ruled_path()


@needs_core
def test_set_ruled_path_binds_the_file_to_the_modelled_part(tmp_path):
    rj = ruled_file(tmp_path)
    s = api.Session("ur10e")
    m = s.model("box", size="400,300,200")
    m.add("cut_plane", normal="0,0,1", offset=150.0)
    m.evaluate()
    out = s.set_ruled_path(rj)                           # made for the modelled part: kept although modifiers exist
    assert out["ruled_for"] == MS.geometry_hash(s.model_result.V, s.model_result.F) and out["faces"] == 0
    assert m.evaluate()["ruled_path_cleared"] is None and s.station.ruled_path == str(rj)
    m.add("cut_plane", normal="1,0,0", offset=300.0)
    assert m.evaluate()["ruled_path_cleared"]["path"] == str(rj)
    with pytest.raises(api.ApiError, match="ruled-face JSON"):
        s.set_ruled_path(tmp_path / "missing.json")
    k0 = program.station_key(program.Station(), program.Program())
    st = program.Station()
    assert st.ruled_for is None and st.ruled_cleared is None and program.station_key(st, program.Program()) == k0
    # a station without a model stack is not touched
    s3 = api.Session("ur10e")
    s3.station.ruled_path = str(rj)
    assert s3.station.ruled_cleared is None and s3.station.ruled_path == str(rj)
