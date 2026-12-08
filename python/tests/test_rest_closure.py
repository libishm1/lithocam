# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The closure loop over the rest steps (2026-12-03, per-tool floors P2): the rest cuts the plan does not post raise the
rest setups' own floors (rest_setups), under their causes; the roughing chain's setups and floors are not touched by a
rest round; the record is clean when the rest has nothing unreachable or left out."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")

from lithocam import statue as S  # noqa: E402
from lithocam.studio import api, cam, program, rough_closure as RC, statue_ops as SO  # noqa: E402
from lithocam.studio.core import lc  # noqa: E402

from cable_example import example_cable  # noqa: E402
from test_rough_close import HOME, ROUGH, SETUPS, cell, rc  # noqa: E402,F401  (fixtures)

CUT = ("feed", "plunge")
REST_STEPDOWN = 5.0                    # EXAMPLE: the long tool's depth per pass (job data in a real station)
REST = {"rough_tool": "R8", "setups": SETUPS, "rest_stepdown": REST_STEPDOWN, "stepdown": 10.0, "stepover": 6.0,
        "allowance": 1.0, "stock_cell": 3.0, "facing_deg": 180.0, "table_radius": 60.0, "table_height": 20.0,
        "tool": "R8", "feed": 1000.0, "rpm": 6000.0}
NEED = {"shank": 2.0, "holder": 2.0, "spindle": 2.0, "arm": 10.0}
LONG = [("shank", "shank", 3.0, 25.0, 200.0)]            # the long tool's neck (EXAMPLE shape, no product)


def _rest_station(st, text=None):
    steps = [program.Step("movej", dict(HOME)), program.Step("set_tool", {"tool": "R8"})]
    for k, su in enumerate(SO.parse_setups(SETUPS)):
        steps += [program.Step("setup", {"yaw": su[0]}),
                  program.Step("statue_rest_rough", dict(REST, index=k, **({} if text is None else
                                                                           {"rest_setups": text}))),
                  program.Step("movej", dict(HOME))]
    st.programs = [program.Program("Rough", steps)]
    return st


def _fake_rest_plan(box_hi_x):
    """A planner stand-in for the loop: the rest setups generated as the program generates them (statue_ops.rest_rough,
    the long tool's bodies as plain data), every kept cut reached except those whose tip has x under `box_hi_x`; the
    record as studio.program writes it ("rest_cuts", "rest_rough") and the generator's results (REST_LAST)."""
    def plan(station_path, program_name):
        s = api.Session.open(str(station_path))
        c, rsu, _ = RC.rest_chain_of(s, program_name)
        tris = np.asarray(s.part[0] if isinstance(s.part, (tuple, list)) else s.part, float).reshape(-1, 3, 3)
        tools = {t.id: t for t in lc.read_tool_library(s.station.tool_library).tools}
        cutter = S.cutter_from_tool(tools["R8"], None)
        plain = lambda stk, fl: [[list(x) for x in stk], dict(NEED), float(cutter.radius), float(fl)]  # noqa: E731
        SO.REST_LAST.clear()
        cuts, left_n = {}, 0
        for k in c["indexes"]:
            gp = dict({kk: c[kk] for kk in ("setups", "rest_setups", "rest_order", "stepdown", "stepover", "allowance",
                                           "stock_cell", "facing_deg", "table_radius", "table_height", "blank")},
                      index=k, rest_stepdown=c["rest_stepdown"], spindle="",
                      **{SO.REST_KEY: {"rough_tool": SO.tool_spec(tools["R8"]),
                                       "rough": plain([("shank", "shank", 30.0, 25.0, 60.0)], 25.0),
                                       "long": plain(LONG, 25.0)}})
            gp["rest_setups"] = SO.setups_text(rsu) if any(len(x) > 2 for x in rsu) else ""
            r = SO.rest_rough(tris, tools["R8"], s.station.stock, gp)
            SO.REST_LAST[k] = {"result": r["result"], "intended": r["intended"], "stepdown": float(c["rest_stepdown"])}
            mv = r["moves"]
            bad = [j for j, m in enumerate(mv) if m[0] in CUT and float(np.asarray(m[1], float)[0]) < box_hi_x]
            oks = [j not in bad for j in range(len(mv))]
            cuts[str(k)] = {"posted": SO.rough_posted(mv, [np.zeros(6)] * len(mv), oks),
                            "left": [[round(float(v), 6) for v in mv[j][1][:3]] + ["cell_contact"] for j in bad],
                            "drop": []}
            left_n += len(bad)
        rec = {"program": program_name, "chain": {}, "unreachable": 0, "errors": 0, "left_out": 0,
               "left_out_unknown": False, "cuts": {}, "rest_cuts": cuts,
               "rest_cuts_sha": str(hash(json.dumps(cuts, sort_keys=True))),
               "rest_rough": {"steps": len(cuts), "unreachable": 0, "left_out": left_n}}
        return {"record": rec, "errors": [], "seconds": 0.0, "not_ok": 0, "cut_posted": 0, "rest": dict(SO.REST_LAST)}
    return plan


def test_a_rest_round_raises_the_rest_floors_with_their_causes_and_leaves_the_roughing_floors(cell, rc, tmp_path,
                                                                                            monkeypatch):
    tmp, st = cell
    monkeypatch.setattr(SO, "_CACHE", {})
    monkeypatch.setattr(SO, "_REACH", {})
    monkeypatch.setattr(SO, "_REST", {})
    st = _rest_station(st)
    s = example_cable(api.Session(station=st))
    f0 = tmp / "st.lcs.json"
    s.save(str(f0))
    monkeypatch.setattr(rc, "plan_full", _fake_rest_plan(0.0))
    start = json.loads(f0.read_text())
    out = rc.close(f0, tmp / "close", rounds=6, log=lambda *_: None, steps=rc.REST)
    rounds = out["rounds"]
    assert out["steps"] == RC.REST and len(rounds) >= 2
    first, last = rounds[0], rounds[-1]
    assert first["left_out"] > 0 and first["taken_out_pixels"] > 0 and not first["clean"]
    by = {}
    for v in first["setups"].values():
        for c_, n in v["taken_out_by_cause"].items():
            by[c_] = by.get(c_, 0) + n
    assert by.get("cell_contact", 0) > 0 and sum(by.values()) == first["taken_out_pixels"] and RC.NO_CAUSE not in by
    # the loop ends on a clean rest record and the last round asks for nothing under the zone
    assert out["end"] == "clean" and last["left_out"] == 0 and last["clean"] and last["taken_out_pixels"] == 0
    d = json.loads(Path(out["final_station"]).read_text())
    steps = [x for p in d["programs"] for x in p["steps"] if x["kind"] == RC.REST]
    texts = {x["params"]["rest_setups"] for x in steps}
    assert len(texts) == 1 and "floor=" in texts.pop()
    # the roughing chain's text is the one it was: no floor written, no setup taken out
    assert {x["params"]["setups"] for x in steps} == {SETUPS}
    assert [x["kind"] for p in d["programs"] for x in p["steps"]] == [x.kind for x in st.programs[0].steps]
    # the rest floors are the rest tool's own; every floor file carries its causes
    fin = api.Session.open(out["final_station"])
    c, rsu, _ = RC.rest_chain_of(fin, "Rough")
    got = [dict(su[2])["floor"] for su in rsu if len(su) > 2 and "floor" in dict(su[2])]
    assert got
    for spec in got:
        z = np.load(SO._floor_parts(spec)[0])
        names = {str(z["cause_names"][i]) for i in np.unique(z["cause"]) if i >= 0}
        assert "cell_contact" in names
    # the floors rise by the rest step-down, not the roughing chain's
    fl = SO.load_floor(got[0])
    base = np.unique(fl.z[np.isfinite(fl.z)])
    assert len(base) > 0 and np.allclose((base - base[0]) % REST_STEPDOWN, 0.0) or len(base) == 1
    assert start["programs"][0]["steps"][3]["params"].get("rest_setups", "") == ""


def test_a_station_the_closure_cannot_read_rests_on_a_plan_without_rest_results(cell, rc, tmp_path, monkeypatch):
    tmp, st = cell
    st = _rest_station(st)
    s = example_cable(api.Session(station=st))
    f0 = tmp / "st.lcs.json"
    s.save(str(f0))
    plan = _fake_rest_plan(0.0)

    def no_rest(*a):
        got = plan(*a)
        got.pop("rest")
        return got
    monkeypatch.setattr(rc, "plan_full", no_rest)
    with pytest.raises(SystemExit, match="no rest results"):
        rc.close(f0, tmp / "close", rounds=2, log=lambda *_: None, steps=rc.REST)
    monkeypatch.setattr(rc, "plan_full", lambda *_: {"record": {"unreachable": 0, "errors": 0, "left_out": 0,
                                                              "cuts": {}}, "errors": [], "seconds": 0.0,
                                                    "not_ok": 0, "cut_posted": 0})
    with pytest.raises(SystemExit, match="no list of posted rest cuts"):
        rc.close(f0, tmp / "close2", rounds=2, log=lambda *_: None, steps=rc.REST)


def test_clean_counts_the_rest():
    rec = {"unreachable": 0, "errors": 0, "left_out": 0, "left_out_unknown": False,
           "rest_rough": {"unreachable": 0, "left_out": 3}}
    assert RC.clean(rec, RC.ROUGH) and not RC.clean(rec, RC.REST) and not RC.clean(rec)
    rec["rest_rough"]["left_out"] = 0
    assert RC.clean(rec) and RC.clean(rec, RC.REST)
    rec["rest_rough"]["unreachable"] = 1
    assert not RC.clean(rec) and not RC.clean(rec, RC.REST) and RC.clean(rec, RC.ROUGH)
    rec["rest_rough"]["unreachable"] = 0
    rec["errors"] = 1
    assert not RC.clean(rec, RC.REST) and not RC.clean(rec, RC.ROUGH)
    # a record without a rest report: clean for the roughing as before, nothing to be clean about in the rest
    plain = {"unreachable": 0, "errors": 0, "left_out": 0, "left_out_unknown": False}
    assert RC.clean(plain) and RC.clean(plain, RC.ROUGH) and not RC.clean(plain, RC.REST)
    assert not RC.clean(None) and not RC.clean({}, RC.REST)


def test_only_the_cuts_the_step_meant_are_asked_about(cell):
    """not_posted with `intended`: a generated pixel no intended piece passes is not taken out, whatever the plan
    posted; without it every generated pixel that is not posted is (the roughing closure, unchanged)."""
    tmp, st = cell
    tools = {t.id: t for t in lc.read_tool_library(st.tool_library).tools}
    tris = cam.load_stl(st.part_path)
    ch = SO._rough_chain(tris, tools["R8"], st.stock, SO.parse_setups(SETUPS), 10.0, 6.0, 1.0, 0.0, "", 60.0, 20.0,
                         20.0, 3.0, 180.0)
    r = ch["results"][0]
    mv = r.moves
    n = len(mv)
    cutk = [i for i, m in enumerate(mv) if m[0] in CUT]
    meant = SO.rough_posted(mv, [np.zeros(6)] * n, [i in set(cutk[:len(cutk) // 2]) for i in range(n)])
    nothing = {"posted": [], "left": [], "drop": []}
    every = sum(int(t.sum()) for _, t, _c in RC.not_posted(r, nothing))
    some = sum(int(t.sum()) for _, t, _c in RC.not_posted(r, nothing, intended=meant))
    assert every > some > 0
    assert sum(int(t.sum()) for _, t, _c in RC.not_posted(r, nothing, intended=[])) == 0
