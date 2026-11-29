# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Stage B3 B-rep tools in the model stack and the Studio model API: sources built from profiles, modifiers with
parent maps, the stack rule, reversibility (switching a step off gives the earlier body back), the ruled JSON
recomputed when the B-rep changes, and the body record from the model API.
"""
import json
import math

import numpy as np
import pytest

from brep_support import need_worker

pytest.importorskip("manifold3d")

from lithocam import modelstack as MS  # noqa: E402
from lithocam.brep import record as R  # noqa: E402
from lithocam.brep import stack as BS  # noqa: E402
from lithocam.studio import api  # noqa: E402

TUBE = "15,0; 25,0; 25,40; 15,40"                       # xz outline: a tube of radii 15 and 25, 40 high
FAST = {"n_rulings": 3, "plane_angles": 2, "n_samples": 16, "trim_step": 10.0, "curvature_samples": 4}


@pytest.fixture(scope="module", autouse=True)
def shared_worker():
    need_worker()
    from lithocam.brep.client import WorkerBRep
    w = BS.shared(WorkerBRep(timeout=280.0))
    yield w
    w.shutdown()


def vol(res):
    b = BS.shared()
    return b.mass(BS.doc_of(res.brep)).volume


def test_tool_table_lists_the_b3_tools():
    t = {x["id"]: x for x in MS.tools()}
    for k in ("brep_revolve", "brep_extrude", "brep_sweep", "brep_loft"):
        assert t[k]["role"] == "source" and t[k]["kernel"] == "brep"
    for k in ("brep_fillet", "brep_chamfer", "brep_draft", "brep_shell", "brep_thicken", "brep_boolean"):
        assert t[k]["role"] == "modifier" and t[k]["kernel"] == "brep"


def test_sources_from_profiles_are_exact():
    res = MS.evaluate(MS.Model.primitive("brep_revolve", profile=TUBE).to_dict())
    assert res.brep is not None and vol(res) == pytest.approx(math.pi * (625 - 225) * 40, rel=1e-9)
    assert res.report()["steps"][0]["face_parents"] == {"generated": 4}
    ex = MS.evaluate(MS.Model.primitive("brep_extrude", profile="0,0; 30,0; 30,20; 0,20", plane="xz",
                                        depth=10.0).to_dict())
    b = BS.shared()
    d = b.document(BS.doc_of(ex.brep))
    assert np.allclose(d.tight_min, [0, -10, 0]) and np.allclose(d.tight_max, [30, 0, 20])   # xz extrudes to -y
    lo = MS.evaluate(MS.Model.primitive("brep_loft", ruled=True, sections=[
        {"z": 0, "profile": "-10,-10; 10,-10; 10,10; -10,10"}, {"z": 20, "profile": "-5,-5; 5,-5; 5,5; -5,5"}]
    ).to_dict())
    assert vol(lo) == pytest.approx(20 / 3 * (400 + 100 + 200), rel=1e-9)
    sw = MS.evaluate(MS.Model.primitive("brep_sweep", profile="-5,-5; 5,-5; 5,5; -5,5",
                                        path="0,0,0; 0,0,50").to_dict())
    assert vol(sw) == pytest.approx(100 * 50, rel=1e-9)


def test_modifiers_parents_rule_and_reversibility():
    m = MS.Model.primitive("brep_revolve", profile=TUBE)
    base = MS.evaluate(m.to_dict())
    m.add("brep_chamfer", distance=1.0, edges="convex")
    m.add("brep_fillet", radius=0.5, edges="convex")
    res = MS.evaluate(m.to_dict())
    rows = res.report()["steps"]
    assert [r["kernel"] for r in rows] == ["brep"] * 3 and res.brep is not None
    assert rows[1]["face_parents"].get("generated", 0) >= 4 and rows[1]["brep_valid"] is True
    assert rows[2]["face_parents"].get("generated", 0) >= 8
    assert len(res.brep["parents"]) == rows[2]["brep_faces"]
    m.enable(0, False)
    m.enable(1, False)
    back = MS.evaluate(m.to_dict())                     # both off: the revolved tube again, exactly
    assert vol(back) == pytest.approx(vol(base), rel=1e-12) and len(back.F) == len(base.F)
    m.enable(0, True)
    m.enable(1, True)
    m.set(1, radius=30.0)
    with pytest.raises(MS.ModelError, match="fillet"):
        MS.evaluate(m.to_dict())                        # the kernel refuses: the step names the reason


def test_draft_shell_thicken_and_boolean_in_the_stack():
    m = MS.Model.primitive("brep_extrude", profile="0,0; 40,0; 40,30; 0,30", depth=20.0)
    m.add("brep_draft", faces="side:0,0,1", angle=3.0, pull="0,0,1", neutral="0,0,0")
    d = MS.evaluate(m.to_dict())
    assert vol(d) < 40 * 30 * 20
    m2 = MS.Model.primitive("brep_extrude", profile="0,0; 40,0; 40,30; 0,30", depth=20.0)
    m2.add("brep_shell", thickness=2.0, open_faces="normal:0,0,1")
    assert vol(MS.evaluate(m2.to_dict())) == pytest.approx(24000 - 36 * 26 * 18, rel=1e-9)
    m3 = MS.Model.primitive("brep_extrude", profile="0,0; 40,0; 40,30; 0,30", depth=20.0)
    m3.add("brep_boolean", op="difference",
           operand=MS.Model.primitive("brep_extrude", profile="10,10; 30,10; 30,20; 10,20", depth=40.0).to_dict())
    assert vol(MS.evaluate(m3.to_dict())) == pytest.approx(24000 - 200 * 20, rel=1e-9)
    m4 = MS.Model.primitive("brep_extrude", profile="0,0; 40,0; 40,30; 0,30", depth=20.0)
    m4.add("brep_boolean", op="union", operand=MS.Model.primitive("box", size="5,5,5").to_dict())
    with pytest.raises(MS.ModelError, match="B-rep only"):
        MS.evaluate(m4.to_dict())
    m5 = MS.Model.primitive("brep_extrude", profile="0,0; 40,0; 40,30; 0,30", depth=20.0)
    m5.add("subdivide", n=2)
    m5.add("brep_fillet", radius=1.0)
    with pytest.raises(MS.ModelError, match="B-rep modifiers come first"):
        MS.evaluate(m5.to_dict())


def test_studio_ruled_recomputed_record_and_cleared_after_mesh(tmp_path):
    s = api.Session("ur10e")
    m = s.model("brep_revolve", profile=TUBE)
    m.add("brep_fillet", radius=2.0, edges="convex")
    m.evaluate()
    p = tmp_path / "tube_ruled.json"
    r = m.ruled(str(p), **FAST)
    first = json.loads(p.read_text())
    m.set(0, radius=4.0)                              # the B-rep changes: the JSON follows, never stale
    rep = m.evaluate()
    assert rep["ruled_recomputed"]["recomputed"] is True and s.station.ruled_path == r["ruled_path"]
    second = json.loads(p.read_text())
    assert second != first and second["rules"]["n_rulings"] == 3
    w = m.write_record(str(tmp_path / "tube.brep.json"))
    assert R.check(R.read(w["path"])) == [] and w["faces"] == rep["steps"][-1]["brep_faces"]
    bd = m.brep_doc()
    assert bd["brep"].face(bd["doc"], 0).kind and len(bd["parents"]) == w["faces"]
    m.add("subdivide", n=2)
    rep = m.evaluate()
    assert s.station.ruled_path == "" and rep["ruled_path_cleared"]["path"] == r["ruled_path"]
