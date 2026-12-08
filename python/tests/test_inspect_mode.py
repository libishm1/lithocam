# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""INSPECT mode (owner plan 2026-12-02, O83): the same plan and checks, every failing sample, move and step kept and
marked with its typed cause, never posted (POST_REFUSED_INSPECT_MODE); PROVE stays the default; the INSPECT roughing
record never feeds a PROVE plan; prove_diff lists what PROVE removes."""
import numpy as np
import pytest

from cable_example import example_cable  # noqa: F401

try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam.diagnostics import records as R  # noqa: E402
from lithocam.studio import api, inspect_mode as IM, program, result, stock_guard as SG  # noqa: E402

from test_post_gate import _dome_session  # noqa: E402

FAR = [1.25, 0.15, 0.05]          # the dome partly out of the UR10e's reach (some raster samples not reached)


@pytest.fixture()
def far(tmp_path, monkeypatch):
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")
    s = _dome_session(tmp_path)
    s.set_work_frame(FAR)
    return s


def test_inspect_keeps_refused_samples_with_their_cause_and_the_post_gate_refuses(far, tmp_path):
    r = far.plan_program("Main", mode="inspect", collisions=False)
    ex = r.expansion
    assert ex.mode == "inspect" and ex.key.endswith(IM.KEY_SUFFIX) and ex.unreachable > 0
    kept = [m for m in ex.inspect if m["kind"] == "sample"]
    assert len(kept) == ex.unreachable
    m = kept[0]
    assert m["code"] == "SAMPLE_NOT_OK" and m["in_path"] and m["frame"] == "base" and m["step"] == 3
    seg = ex.segments[m["segment"]]
    assert not seg.ok[m["sample"]]                                     # the marked sample is in the path
    assert np.allclose(np.asarray(m["xyz_mm"]), seg.tcp[m["sample"]] * 1000.0, atol=1e-2)
    assert any(i.code == "POST_REFUSED_INSPECT_MODE" and i.severity == "info" for i in ex.typed_issues)
    with pytest.raises(program.PostRefused, match="POST_REFUSED_INSPECT_MODE"):
        program.gate_records(far.station, ex, allow_unreachable=True, allow_no_collisions=True)
    with pytest.raises(api.ApiError, match="POST_REFUSED_INSPECT_MODE"):
        far.post("Main", "urscript", result=r, allow_unreachable=True, allow_no_collisions=True)
    with pytest.raises(api.ApiError, match="POST_REFUSED_INSPECT_MODE"):     # the cached INSPECT plan
        far.post("Main", "urscript", allow_unreachable=True, allow_no_collisions=True)
    recs = R.from_expansion(ex)
    nok = [x for x in recs if x["code"] == "SAMPLE_NOT_OK"]
    assert nok and sum(x["count"] for x in nok) == ex.unreachable and nok[0]["source"] == "inspect"
    assert any(x["code"] == "POST_REFUSED_INSPECT_MODE" for x in recs)
    # a saved INSPECT result keeps its mode and is refused when posted
    from lithocam.studio import livestock
    p = result.save(str(tmp_path / "i.lcr.npz"), far.station, far._prog("Main"), ex, None,
                    livestock.signature(far.station, far._prog("Main")))
    back = result.load(p).expansion
    assert back.mode == "inspect" and len(back.inspect) == len(ex.inspect)
    with pytest.raises(program.PostRefused, match="POST_REFUSED_INSPECT_MODE"):
        program.gate_records(far.station, back, allow_unreachable=True, allow_no_collisions=True)


def test_prove_is_the_default_and_unchanged(far):
    r = far.simulate("Main")
    assert r.expansion.mode == "prove" and r.expansion.inspect is None
    assert r.expansion.key == program.station_key(far.station, far._prog("Main"), False)
    with pytest.raises(api.ApiError, match="mode must be one of"):
        far.plan_program("Main", mode="warn", collisions=False)


def test_prove_diff_lists_the_samples_prove_removes(far):
    far.plan_program("Main", mode="inspect", collisions=False)
    d = far.prove_diff("Main")
    assert d["by_code"].get("SAMPLE_NOT_OK", 0) == len(d["removed"]) > 0
    assert d["prove_posts"] is False                                  # PROVE refuses those samples
    assert all(m["kind"] == "sample" and m["in_path"] for m in d["removed"])
    assert far._last.mode == "prove"                                  # switching to PROVE planned again
    with pytest.raises(api.ApiError, match="needs an INSPECT plan"):
        far.prove_diff("Main")


def _rough_ex(rec):
    ex = program.Expansion([], [], [], key="k")
    ex.rough_record = rec
    ex.stats["link_refusals"] = [{"failure": "goal invalid", "reason": "goal in collision",
                                  "what": "step 4: setup 2: link 3", "contact": {"a": "holder", "b": "stock",
                                                                                 "depth_mm": 1.5,
                                                                                 "clearance_mm": 2.0}}]
    return ex


REC = {"program": "Rough", "chain": {"tool": "R8"}, "unreachable": 1, "errors": 1, "left_out": 2,
       "left_out_unknown": False,
       "cuts": {"0": {"posted": [[0.0, 0.0, 10.0, 5.0, 0.0, 10.0]], "left": [[1.0, 2.0, 3.0, "joint_limit"],
                                                                            [4.0, 5.0, 6.0, "arm_stone"]],
                      "drop": []}},
       "unreachable_causes": {"setups": {"0": {"rows": [[7.0, 8.0, 9.0, "tool_body_stone_holder", "holder", 0.5,
                                                         2.0]]}}}}


def test_left_out_cuts_links_and_causes_are_marked_and_the_stone_model_never_feeds_prove(monkeypatch):
    monkeypatch.setattr(SG, "ROUGH_STATE", {"Rough": {"program": "Rough", "prove": True}})
    monkeypatch.setattr(IM, "INSPECT_ROUGH_STATE", {})
    ex = _rough_ex(dict(REC))
    with IM.rough_state_for_inspect():
        IM.finish(ex, "abc")
    assert SG.ROUGH_STATE == {"Rough": {"program": "Rough", "prove": True}}
    with IM.rough_state_for_inspect():
        assert SG.ROUGH_STATE["Rough"]["mode"] == "inspect"         # later INSPECT plans read the INSPECT record
    assert SG.ROUGH_STATE == {"Rough": {"program": "Rough", "prove": True}}     # restored: PROVE never reads it
    assert ex.key == "abc" + IM.KEY_SUFFIX and ex.mode == "inspect"
    left = [m for m in ex.inspect if m["kind"] == "left_out"]
    assert [m["code"] for m in left] == ["CAUSE_JOINT_LIMIT", "CAUSE_ARM_STONE"]
    assert left[0]["xyz_mm"] == [1.0, 2.0, 3.0] and left[0]["setup"] == 1 and not left[0]["in_path"]
    o71 = next(m for m in ex.inspect if m["kind"] == "unreachable_cause")
    assert o71["body"] == "holder" and o71["obstacle"] == "stone" and o71["depth_mm"] == 1.5
    link = next(m for m in ex.inspect if m["kind"] == "link")
    assert link["code"] == "LINK_INVALID_GOAL" and (link["body"], link["obstacle"]) == ("holder", "stock")
    assert link["step"] == 4 and link["setup"] == 2 and link["depth_mm"] == 1.5 and link["clearance_mm"] == 2.0
    # the stone model credits the kept cuts as planned in INSPECT only
    rec = ex.rough_record
    assert rec["mode"] == "inspect" and rec["kept_as_planned"] == {"0": 2}
    assert len(rec["cuts"]["0"]["posted"]) == 3 and rec["cuts_sha"]
    assert REC["cuts"]["0"]["posted"] == [[0.0, 0.0, 10.0, 5.0, 0.0, 10.0]]      # the PROVE record is untouched
    assert IM.INSPECT_ROUGH_STATE["Rough"] is rec
    # a result file's INSPECT record never lands in ROUGH_STATE
    SG.register_rough(rec)
    assert SG.ROUGH_STATE == {"Rough": {"program": "Rough", "prove": True}}
    # the state is restored after an exception too
    with pytest.raises(RuntimeError):
        with IM.rough_state_for_inspect():
            raise RuntimeError("x")
    assert SG.ROUGH_STATE == {"Rough": {"program": "Rough", "prove": True}}
    # PROVE diff: the left-out samples and the refused link are removed by PROVE
    ex_p = program.Expansion([], [], [], key="k")
    d = IM.prove_diff(ex, ex_p)
    assert d["by_code"] == {"CAUSE_ARM_STONE": 1, "CAUSE_JOINT_LIMIT": 1, "LINK_INVALID_GOAL": 1}
