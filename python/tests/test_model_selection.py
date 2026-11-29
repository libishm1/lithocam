# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Model stack and named selections through the headless API (studio.model_api): Session.model(), detect, select,
steps that refer to a selection by name, re-resolution after the stack is re-evaluated, and the error when a
selection no longer resolves (never a silent skip)."""
import json

import numpy as np
import pytest

from lithocam.studio import api
from needs_core import needs_core  # noqa: E402

pytestmark = needs_core

pytest.importorskip("manifold3d")


def session():
    s = api.Session("ur10e")
    m = s.model("box", size="400,300,200")
    m.add("boolean", op="difference", operand=api.model("cylinder", radius=60, height=220, origin="200,150,-10"))
    return s, m


def test_session_model_sets_the_part_the_stock_and_the_report():
    s, m = session()
    with pytest.raises(api.ApiError, match="unknown modifier 'fillet'"):
        m.add("fillet", radius=3.0)
    rep = m.evaluate(stock_margin=5.0)
    assert rep["units"] == "mm" and rep["closed"] and rep["exact_faces"] and len(rep["steps"]) == 2
    assert s.part is not None and s.part[0].shape == (rep["triangles"], 3, 3)
    assert s.station.stock == {"xmin": -5.0, "xmax": 405.0, "ymin": -5.0, "ymax": 305.0, "zmin": 0.0, "zmax": 205.0}
    assert s.station.part_model["source"]["kind"] == "box" and m.report()["key"] == rep["key"]
    assert [x["kind"] for x in m.list()] == ["boolean"]
    assert "offset" in [t["id"] for t in api.model_tools("modifier")]
    assert api.Session("ur10e").station.part_model is None
    with pytest.raises(api.ApiError, match="no model stack"):
        api.Session("ur10e").model()
    sc = api.station_schema()["properties"]
    assert "part_model" in sc and "selections" in sc


def test_a_named_selection_fills_several_operations_and_follows_the_model():
    s, m = session()
    m.evaluate()
    es = s.detect()
    assert es.counts() == {"convex": 14} and len(es.groups) == 7
    top = s.select("top_rim", where={"kind": "convex", "top_edge": True, "closed": False}, grow="loop")
    assert top["kind"] == "closed_loop" and top["count"] == 4
    s.select("top_face", where={"planar": True, "normal": [0, 0, 1]}, kind="face_group")
    assert set(s.selections()) == {"top_rim", "top_face"}

    p = s.program("Main")
    with pytest.raises(api.ApiError, match="no selection 'nope'"):
        p.add("chamfer", tool="W19", width=2.0, selection="nope")
    p.add("chamfer", tool="W19", width=2.0, selection="top_rim")       # one selection, three operations
    p.add("disc_cut", tool="S15", selection="top_rim")
    p.add("raster", tool="S1", stepover=20.0, selection="top_face")
    done = s.apply_selections("Main")
    assert [d["kind"] for d in done] == ["chamfer", "disc_cut", "raster"]
    paths, outline, boundary = (d["filled"][k] for d, k in zip(done, ("paths", "outline", "boundary")))

    def xy(text):
        return np.array([[float(v) for v in q.split(",")] for q in text.replace("|", ";").split(";")])
    assert xy(outline).min(0).tolist() == [0, 0] and xy(outline).max(0).tolist() == [400, 300]
    assert len(xy(outline)) == 4 and xy(boundary).max(0).tolist() == [400, 300]
    assert p.list()[1]["params"]["outline"] == outline

    # the stack is edited and re-evaluated: the part moves; the ids are geometric, so the selections resolve again
    # and the steps are refilled at the new place
    m.add("transform", translate="50,0,0")
    r = s.simulate("Main")                                              # evaluates the stack, resolves, expands
    assert s.resolve_selection("top_rim")["ok"] and s.resolve_selection("top_rim")["part_changed"]
    assert xy(p.list()[1]["params"]["outline"]).min(0).tolist() == [50, 0]
    assert xy(p.list()[2]["params"]["boundary"]).max(0).tolist() == [450, 300]
    assert not [e for e in r.errors if "selection" in e]
    with pytest.raises(api.ApiError, match="is used by Main step 1"):
        s.remove_selection("top_rim")


def test_a_selection_that_no_longer_resolves_is_an_error_never_a_skip():
    s, m = session()
    m.evaluate()
    s.select("rim", where={"kind": "convex", "top_edge": True, "closed": True})     # the top rim of the hole
    p = s.program("Main")
    p.add("chamfer", tool="W19", width=2.0, selection="rim")
    before = s.apply_selections()[0]["filled"]["paths"]
    m.remove(0)                                                          # the hole is gone
    with pytest.raises(api.ApiError) as e:
        s.simulate("Main")
    msg = str(e.value)
    assert "step 1 (chamfer): selection 'rim' does not resolve on the current part" in msg
    assert "the part changed" in msg and "Pick it again" in msg
    assert p.list()[0]["params"]["paths"] == before                      # nothing was rewritten from a guess
    res = s.resolve_selection("rim")
    assert not res["ok"] and res["missing"] and res["part_changed"]
    # a selection the operation does not take is an error too
    s2, m2 = session()
    m2.evaluate()
    s2.select("side", where={"planar": True, "normal": [1, 0, 0]}, kind="face_group")
    p2 = s2.program("Main")
    p2.add("disc_cut", tool="S15", selection="side")
    with pytest.raises(api.ApiError, match="does not fit this operation.*no area in plan"):
        s2.simulate("Main")
    s2.station.selections.pop("side")
    with pytest.raises(api.ApiError, match="no selection 'side'"):
        s2.simulate("Main")


def test_station_file_keeps_the_model_and_the_selections(tmp_path):
    s, m = session()
    m.evaluate()
    s.select("top_face", where={"planar": True, "normal": [0, 0, 1]}, kind="face_group")
    p = s.program("Main")
    p.add("raster", tool="S1", stepover=25.0, selection="top_face")
    f = s.save(tmp_path / "st.lcs.json")
    d = json.loads(open(f).read())
    assert d["part_model"]["units"] == "mm" and "top_face" in d["selections"] and d["part_path"] == ""
    s2 = api.Session.open(f)
    assert s2.part is None                                               # evaluated when first needed
    r = s2.simulate("Main")
    assert s2.part is not None and s2.model_result.report()["volume_mm3"] == pytest.approx(
        m.report()["volume_mm3"])
    assert "boundary" not in p.list()[0]["params"]                       # saved before any resolution
    b = s2.program("Main").list()[0]["params"]["boundary"]               # filled when the opened station simulated
    P = np.array([[float(v) for v in q.split(",")] for q in b.split(";")])
    assert P.min(0).tolist() == [0, 0] and P.max(0).tolist() == [400, 300]
    assert r.samples > 0
    # a file part replaces the stack
    from pathlib import Path
    stl = Path(__file__).resolve().parents[2] / "examples" / "data"
    cands = sorted(stl.glob("*.stl"))
    if cands:
        s2.load_part(cands[0])
        assert s2.station.part_model is None


def test_face_groups_from_segmentation_are_selectable_and_resolve():
    s = api.Session("ur10e")
    m = s.model("box", size="120,80,60")
    m.add("subdivide", max_edge=6.0)
    m.evaluate()
    es = s.detect("vsa", k=6)
    assert len(es.groups) == 6
    s.select("top", where={"normal": [0, 0, 1]}, kind="face_group", method="vsa", k=6)
    assert s.station.selections["top"]["params"]["segment"] == "vsa"
    assert s.resolve_selection("top")["ok"]
    p = s.program("Main")
    p.add("raster", tool="S1", stepover=20.0, selection="top")
    b = s.apply_selections()[0]["filled"]["boundary"]
    P = np.array([[float(v) for v in q.split(",")] for q in b.split(";")])
    assert P.min(0).tolist() == [0, 0] and P.max(0).tolist() == [120, 80]
    with pytest.raises(api.ApiError, match="detect method must be one of"):
        s.detect("magic")


def test_engrave_text_and_chamfer_auto_edges():
    s = api.Session("ur10e")
    s.model("box", size="200,100,40").evaluate()
    p = s.program("Main")
    p.add("engrave", tool="S12", depth=1.0, paths=s.engrave_text("LITHO", 12.0, origin=(20, 40)))
    p.add("chamfer", tool="W19", width=2.0, paths="auto")              # every detected top edge (edgedetect)
    r = s.simulate("Main")
    assert not [e for e in r.errors if "failed" in e], r.errors
    assert r.samples > 100
