# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A STEP file as the base of a model stack: face ids per triangle, B-rep modifiers, the stack rule, ruled JSON and
STEP out from the Studio model API (lithocam.modelstack kernel "brep", studio/model_api.py).

The stack's B-rep steps run in the shared worker (lithocam.brep.stack.shared), one process for this module.
"""
import json

import numpy as np
import pytest

from brep_support import STEP_FILES, need_worker

pytest.importorskip("manifold3d")

from lithocam import modelstack as MS  # noqa: E402
from lithocam.brep import stack as BS  # noqa: E402
from lithocam.studio import api  # noqa: E402

BALUSTER = next(p for p in STEP_FILES if p.stem == "baluster")
FAST = {"n_rulings": 3, "plane_angles": 2, "n_samples": 16, "trim_step": 10.0, "curvature_samples": 4}


@pytest.fixture(scope="module", autouse=True)
def shared_worker():
    need_worker()
    from lithocam.brep.client import WorkerBRep
    w = BS.shared(WorkerBRep(timeout=280.0))
    yield w
    w.shutdown()


def step_model(*mods):
    m = MS.Model.primitive("step", path=str(BALUSTER))
    for kind, params in mods:
        m.add(kind, **params)
    return m.to_dict()


def test_tool_table_lists_the_brep_kernel():
    kinds = {t["id"]: t for t in MS.tools()}
    assert kinds["step"]["kernel"] == "brep" and kinds["step"]["role"] == "source"
    assert kinds["brep_transform"]["kernel"] == kinds["brep_cut_plane"]["kernel"] == "brep"


def test_step_source_keeps_a_face_id_per_triangle():
    res = MS.evaluate(step_model())
    rep = res.report()
    assert rep["closed"] and rep["brep_exact"] and rep["face_ids"]
    assert res.face_id.shape == (len(res.F),) and sorted(set(res.face_id.tolist())) == list(range(9))
    assert rep["steps"][0]["kernel"] == "brep" and rep["steps"][0]["brep_faces"] == 9
    # the exact volume is 2,235,766.8 mm3 (mass properties); the tessellation at 0.05 mm chord is a little smaller
    assert rep["volume_mm3"] == pytest.approx(2235766.77, rel=5e-3) and rep["volume_mm3"] < 2235766.77
    # a triangle's face id names the B-rep face it lies on: cylinder faces are at their radius from the z axis
    b = BS.shared()
    st = res.brep
    doc = BS.doc_of(st)
    for fid in sorted(set(res.face_id.tolist())):
        f = b.face(doc, fid)
        if f.kind == "cylinder":
            c = res.V[res.F[res.face_id == fid]].reshape(-1, 3)
            assert np.allclose(np.linalg.norm(c[:, :2], axis=1), f.params["radius"], atol=1e-6)


def test_brep_modifiers_are_exact_and_cut_renumbers_faces():
    res = MS.evaluate(step_model(("brep_transform", {"rotate": "90,0,0", "translate": "0,0,0", "to_table": True}),
                                 ("brep_cut_plane", {"normal": "0,0,1", "offset": 50.0})))
    rep = res.report()
    assert [s["kernel"] for s in rep["steps"]] == ["brep"] * 3 and rep["brep_exact"]
    # the part now lies on a round face: the exact lowest point is on the table, the mesh within one chord of it
    d = BS.shared().document(BS.doc_of(res.brep))
    assert d.tight_min[2] == pytest.approx(0, abs=1e-6) and d.tight_max[2] == pytest.approx(50, abs=1e-6)
    assert 0 <= rep["bbox_min_mm"][2] <= MS.CHORD_TOL_MM and rep["bbox_max_mm"][2] == pytest.approx(50, abs=1e-6)
    assert len(res.face_id) == len(res.F) and res.face_id.max() + 1 == rep["steps"][-1]["brep_faces"]


def test_stack_rule_brep_first_then_mesh():
    res = MS.evaluate(step_model(("subdivide", {"n": 2})))
    assert res.brep is None and res.face_id is None and not res.report()["brep_exact"]
    with pytest.raises(MS.ModelError, match="B-rep modifiers come first"):
        MS.evaluate(step_model(("transform", {"translate": "1,0,0"}), ("brep_cut_plane", {"offset": 10.0})))
    with pytest.raises(MS.ModelError, match="B-rep modifiers come first"):
        MS.evaluate({"source": {"kind": "box", "params": {"size": "10,10,10"}},
                     "modifiers": [{"kind": "brep_transform", "params": {}}]})
    with pytest.raises(MS.ModelError, match="uniform"):
        MS.evaluate(step_model(("brep_transform", {"scale": "1,2,1"})))


def test_studio_api_ruled_json_step_out_and_clearing(tmp_path):
    s = api.Session("ur10e")
    m = s.model("step", path=str(BALUSTER))
    m.add("brep_transform", rotate="0,0,90", to_table=True)
    rep = m.evaluate()
    assert rep["brep_exact"] and m.face_ids() is not None
    r = m.ruled(str(tmp_path / "bal_ruled.json"), **FAST)
    assert r["faces"] == 9 and s.station.ruled_path == r["ruled_path"] and r["ruled_for"]
    doc = json.loads((tmp_path / "bal_ruled.json").read_text())
    assert set(doc) == {"faces", "rules", "scale"} and len(doc["faces"]) == 9
    w = m.write_step(str(tmp_path / "out.step"))
    assert w["faces"] == 9 and (tmp_path / "out.step").stat().st_size == w["bytes"]
    back = MS.evaluate(MS.Model.primitive("step", path=str(tmp_path / "out.step")).to_dict())
    assert back.report()["bbox_min_mm"][2] == pytest.approx(0, abs=1e-6)            # the moved part came back
    # a mesh step: the B-rep ruled file is cleared, STEP out and ruled() are refused
    m.add("subdivide", n=2)
    rep = m.evaluate()
    assert s.station.ruled_path == "" and rep["ruled_path_cleared"]["path"] == r["ruled_path"]
    assert m.face_ids() is None
    with pytest.raises(api.ApiError, match="exact B-rep"):
        m.write_step(str(tmp_path / "x.step"))
    with pytest.raises(api.ApiError, match="exact B-rep"):
        m.ruled(str(tmp_path / "y.json"))
    # switched off again: the geometry is the one the file was made for, so it may be restored
    m.enable(1, False)
    m.evaluate()
    assert s.restore_ruled_path()["ruled_path"] == r["ruled_path"]


def test_brep_made_file_is_cleared_by_the_stack_rule_alone(tmp_path, monkeypatch):
    """The stack rule clears a ruled file made from the B-rep once a mesh step is enabled, without help from the
    geometry hash rule (switched off here)."""
    from lithocam.studio import model_api
    monkeypatch.setattr(model_api, "check_ruled", lambda *a, **k: None)
    s = api.Session("ur10e")
    m = s.model("step", path=str(BALUSTER))
    m.evaluate()
    r = m.ruled(str(tmp_path / "r.json"), **FAST)
    m.add("transform", translate="0,0,0")
    rep = m.evaluate()
    c = rep["ruled_path_cleared"]
    assert s.station.ruled_path == "" and c["path"] == r["ruled_path"]
    assert "made from the exact B-rep" in c["reason"] and "mesh or field step" in c["reason"]


def test_worker_restart_rebuilds_the_stack_document():
    res = MS.evaluate(step_model(("brep_transform", {"translate": "5,0,0"})))
    w = BS.shared()
    old = res.brep["doc"]
    w.shutdown()                                   # the handle in res.brep is now stale
    doc = BS.doc_of(res.brep)                      # replays the recipe on a new worker
    assert doc != old
    d = w.document(doc)
    assert d.faces == 9 and d.bbox_min[0] == pytest.approx(-55, abs=1e-3)
