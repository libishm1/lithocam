# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The roughing record's list of posted cuts and tools/rough_close.py (planner round 10, stage 2 row 2).

A planned roughing program records, per setup, the cuts it posts by position; the stone model credits those and no
others. The closure loop takes the generated cuts that are not posted out of the next plan by raising the setup's
floor, until the record is clean. The stone of a cut that is taken out stays in the chain's stock."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from cable_example import example_cable  # noqa: E402

pytest.importorskip("lithocam.studio.core")

from lithocam import statue as S  # noqa: E402
from lithocam.studio import api, cam, program, statue_ops as SO, stock_guard as SG  # noqa: E402
from lithocam.studio.core import lc  # noqa: E402

from test_statue import mushroom  # noqa: E402
from test_statue_studio import TOOLS_CSV, _write_stl  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1] / "tools"
SETUPS = "0,0; 0,90"
ROUGH = {"tool": "R8", "setups": SETUPS, "stepdown": 10.0, "stepover": 6.0, "allowance": 1.0, "stock_cell": 3.0,
         "facing_deg": 180.0, "feed": 1000.0, "rpm": 6000.0, "spins": 4, "tolerance": 0.05, "table_radius": 60.0,
         "table_height": 20.0}
HOME = {"joints": [0, 0, 0, 0, 30, 0]}


@pytest.fixture(scope="module")
def rc():
    spec = importlib.util.spec_from_file_location("rough_close", str(TOOLS / "rough_close.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _steps():
    steps = [program.Step("movej", dict(HOME)), program.Step("set_tool", {"tool": "R8"})]
    for k, su in enumerate(SO.parse_setups(SETUPS)):
        steps += [program.Step("setup", {"yaw": su[0]}), program.Step("statue_rough", dict(ROUGH, index=k)),
                  program.Step("movej", dict(HOME))]
    return steps


@pytest.fixture()
def cell(tmp_path):
    V, F = mushroom()
    _write_stl(tmp_path / "part.stl", V, F)
    (tmp_path / "tools.csv").write_text(TOOLS_CSV)
    st = example_cable(program.Station(
        robot="irb6700", work_xyz=[2.0, 0.0, 0.9], part_path=str(tmp_path / "part.stl"),
        stock={"xmin": -56, "xmax": 56, "ymin": -56, "ymax": 56, "zmin": 0, "zmax": 70},
        tool_library=str(tmp_path / "tools.csv"), turntable={"diameter": 0.12, "height": 0.02, "driven": "e1"},
        material="marble"))
    st.programs = [program.Program("Rough", _steps()),
                   program.Program("Finish", [program.Step("statue_finish5", {"tool": "B6"})])]
    return tmp_path, st


def _pixels(r):
    return int(sum(int(np.asarray(m).sum()) for _, m in r.row_cuts[2]))


@pytest.mark.xfail(strict=True, reason="KNOWN GAP (plans/KNOWN_GAPS_0.1.0a3.md, owner 2026-12-07): the IRB 6700 tilt-90 "
                   "setup (tool level) is reachable only in the other wrist configuration (code 7) than setup 1 and "
                   "HOME (code 6); code 6 needs axis 4 at 180 deg, which neither a free move (tool above horizontal) "
                   "nor the controlled unwind at the EXAMPLE unwind pose reaches. A program runs in one arm "
                   "configuration: the job must be split into two programs, one per configuration (the expansion "
                   "error says so). The unwind rules are unchanged.")
def test_a_planned_roughing_program_records_its_posted_cuts_by_position(cell, monkeypatch):
    """The expansion of a roughing program writes, per setup, the pieces of its cuts that are posted. Laid on the
    chain's generated cut rows they pass every generated cut pixel when the record says nothing is left out, and
    the stone model's boxes for the finishing step after it come from them: free on a posted row, nothing for a
    record that lists no posted cut."""
    tmp, st = cell
    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    tools = {t.id: t for t in lc.read_tool_library(st.tool_library).tools}
    tris = cam.load_stl(st.part_path)
    ex = program.expand(st, program.load_robot("irb6700"), st.programs[0], tools, (tris, cam.trimesh(tris)))
    assert not ex.errors, ex.errors
    rec = ex.rough_record
    assert set(rec["cuts"]) == {"0", "1"} and rec["cuts_sha"]
    json.dumps(rec)                                                    # plain data: it goes into the result file
    ref = SG.step_ref(st, st.programs[1], 0, "statue_finish5")
    assert ref["rough_state"]["Rough"]["cuts"] == rec["cuts"]
    ch = SO._rough_chain(tris, tools["R8"], st.stock, SO.parse_setups(SETUPS), 10.0, 6.0, 1.0, 0.0, "", 60.0, 20.0,
                         20.0, 3.0, 180.0)
    for k, r in enumerate(ch["results"]):
        c = rec["cuts"][str(k)]
        assert len(c["posted"]) > 5
        plain = SO.rough_cover(r.row_cuts, r.setup.frame, c["posted"], travel=False)
        n_cov = int(sum(int(m.sum()) for m in plain))
        assert 0 < n_cov <= _pixels(r)
        if not (rec["unreachable"] or rec["left_out"] or rec["errors"]):
            assert n_cov == _pixels(r) and not c["left"] and not c["drop"]
    sw = SG.swept_of(ref, ch["results"])
    assert len(sw) == 2
    r0 = ch["results"][0]
    g, rows, levels = r0.row_cuts[:3]
    z, m = levels[0]
    i, j = np.argwhere(m)[len(np.argwhere(m)) // 2]
    p = np.array([g.lo[0] + i * g.cell, g.lo[1] + j * rows * g.cell, z + 0.5 * (r0.row_cuts[4] + r0.row_cuts[5])])
    assert sw[0][1].depth(p[None], 10.0)[0] > 0.0
    SG.record_rough(st.programs[0], st, 0, 0, cuts={"0": {"posted": []}, "1": {"posted": []}})
    assert SG.swept_of(SG.step_ref(st, st.programs[1], 0, "statue_finish5"), ch["results"]) == []


def _fake_plan(rc, box):
    """A planner stand-in for the loop: every generated move is reached except the cut moves whose tip lies in
    `box` (part frame); a record as studio.program writes it."""
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)

    def plan(station_path, program_name):
        s = api.Session.open(str(station_path))
        c, setups, ch = rc.chain_of(s, program_name)
        cuts, left_n = {}, 0
        for k, r in enumerate(ch["results"]):
            mv = r.moves
            bad = [j for j, m in enumerate(mv) if m[0] in ("feed", "plunge") and
                   bool(np.all(np.asarray(m[1]) >= lo) and np.all(np.asarray(m[1]) <= hi))]
            oks = [j not in bad for j in range(len(mv))]
            cuts[str(k)] = {"posted": SO.rough_posted(mv, [np.zeros(6)] * len(mv), oks),
                            "left": [[float(v) for v in mv[j][1]] + ["cell_contact"] for j in bad], "drop": []}
            left_n += len(bad)
        rec = {"program": program_name, "chain": dict(c), "unreachable": 0, "errors": 0, "left_out": left_n,
               "left_out_unknown": False, "cuts": cuts}
        return {"record": rec, "errors": [], "seconds": 0.0, "not_ok": 0, "cut_posted": 0}
    return plan


def test_the_loop_takes_the_cuts_that_are_not_posted_out_and_ends_clean(cell, rc, tmp_path, monkeypatch):
    """A zone of the part frame where no cut is reached (a stand-in for the planner). The loop raises the floors of
    the setups whose cuts lie there, names each floor in the setups text by file and sha256, and ends on a clean
    record; the last chain asks for no cut in the zone, keeps more stone than the first, and reports the area it
    skips under the cause the left-out samples carried."""
    tmp, st = cell
    monkeypatch.setattr(SO, "_CACHE", {})
    s = example_cable(api.Session(station=st))
    f0 = tmp / "st.lcs.json"
    s.save(str(f0))
    zone = ([-60.0, -60.0, 45.0], [0.0, 60.0, 80.0])          # the top of the stock on the -x side
    monkeypatch.setattr(rc, "plan_full", _fake_plan(rc, zone))
    base = rc.chain_of(api.Session.open(str(f0)), "Rough")[2]
    out = rc.close(f0, tmp / "close", rounds=8, log=lambda *_: None)
    assert out["end"] == "clean" and 2 <= len(out["rounds"]) <= 8
    first, last = out["rounds"][0], out["rounds"][-1]
    assert first["left_out"] > 0 and first["taken_out_pixels"] > 0 and not first["clean"]
    assert last["left_out"] == 0 and last["taken_out_pixels"] == 0 and last["clean"]
    by = {}
    for v in first["setups"].values():
        for c, n in v["taken_out_by_cause"].items():
            by[c] = by.get(c, 0) + n
    assert by.get("cell_contact", 0) > 0 and sum(by.values()) == first["taken_out_pixels"]
    # the cut set only shrinks in the setups that are floored
    taken = [r["taken_out_pixels"] for r in out["rounds"]]
    assert taken[-1] == 0 and all(t > 0 for t in taken[:-1])
    d = json.loads(Path(out["final_station"]).read_text())
    texts = {st_["params"]["setups"] for p in d["programs"] if p["name"] == "Rough" for st_ in p["steps"]
             if st_["kind"] == "statue_rough"}
    assert len(texts) == 1 and "floor=" in texts.pop()
    fin = api.Session.open(out["final_station"])
    c, setups, ch = rc.chain_of(fin, "Rough")
    assert any(len(su) > 2 and "floor" in dict(su[2]) for su in setups)
    lo, hi = np.asarray(zone[0]), np.asarray(zone[1])
    for r in ch["results"]:
        for m in r.moves:
            if m[0] in ("feed", "plunge"):
                assert not (np.all(np.asarray(m[1]) >= lo) and np.all(np.asarray(m[1]) <= hi))
    assert ch["stock_after_mm3"] > base["stock_after_mm3"]            # the stone of the cuts taken out stays
    skipped = [v for v in last["setups"].values() if v["floor_skipped_cm2"]]
    assert skipped and all(sum(v["skipped_cm2_by_cause"].values()) > 0 for v in skipped)
    assert any("cell_contact" in v["skipped_cm2_by_cause"] for v in skipped)
    # a record that does not say what was posted takes nothing out
    monkeypatch.setattr(rc, "plan_full", lambda *_: {"record": {"unreachable": 3, "errors": 0, "left_out": 2},
                                                     "errors": [], "seconds": 0.0, "not_ok": 3, "cut_posted": 0})
    with pytest.raises(SystemExit, match="no list of posted cuts"):
        rc.close(f0, tmp / "close2", rounds=2, log=lambda *_: None)


def test_a_setup_left_with_no_cut_leaves_the_chain(rc):
    """rewrite: the setups text is replaced in every roughing step; a removed setup goes with its setup step, its
    roughing step and the joint move after it, and the steps after it get their new index."""
    d = {"programs": [{"name": "Rough", "steps": [{"kind": s.kind, "params": dict(s.params), "label": s.label}
                                                   for s in _steps()]}]}
    new = rc.rewrite(d, "Rough", [(0.0, 0.0, (("stepdown", 5.0),)), (0.0, 90.0)], set())
    rs = [s for s in new["programs"][0]["steps"] if s["kind"] == "statue_rough"]
    assert [s["params"]["index"] for s in rs] == [0, 1]
    assert {s["params"]["setups"] for s in rs} == {"0,0,stepdown=5.0; 0,90"}
    assert len(new["programs"][0]["steps"]) == len(d["programs"][0]["steps"])
    cut = rc.rewrite(d, "Rough", SO.parse_setups(SETUPS), {0})
    kinds = [s["kind"] for s in cut["programs"][0]["steps"]]
    assert kinds == ["movej", "set_tool", "setup", "statue_rough", "movej"]
    only = cut["programs"][0]["steps"][3]["params"]
    assert only["index"] == 0 and only["setups"] == "0,90"
    assert cut["programs"][0]["steps"][2]["params"]["yaw"] == 0.0


def test_the_loop_writes_the_stated_plane_in_every_setup(cell, rc, tmp_path, monkeypatch):
    """--plane D (O67(a)): every setup of the chain gets plane=D before the first round, a stated retract= or
    leadin= is taken out (reported), and each round reports both ends per setup with the record's trimmed rows of
    that setup. Without --plane nothing is written; --lift without --plane is refused."""
    tmp, st = cell
    monkeypatch.setattr(SO, "_CACHE", {})
    s = example_cable(api.Session(station=st))
    f0 = tmp / "st.lcs.json"
    s.save(str(f0))
    d = json.loads(f0.read_text())
    for p in d["programs"]:
        for st_ in p["steps"]:
            if st_["kind"] == "statue_rough":
                st_["params"]["setups"] = "0,0,retract=5; 0,90"
    f0.write_text(json.dumps(d))
    plan = _fake_plan(rc, ([1e3] * 3, [2e3] * 3))                # nothing left out

    def plan_trim(station_path, program_name):
        got = plan(station_path, program_name)
        got["record"]["trimmed_moves"] = {"samples": 3, "counted_in_left_out": True, "rows": [
            {"where": "after the last cut", "samples": 3, "not_reached": 1, "along_tool_axis_mm": [4.0, 9.0],
             "step": 7, "setup": 2}]}
        return got
    monkeypatch.setattr(rc, "plan_full", plan_trim)
    out = rc.close(f0, tmp / "close", rounds=2, log=lambda *_: None, plane=20.0, lift=50.0)
    assert out["plane_mm"] == 20.0 and out["lift_mm"] == 50.0
    assert out["options_taken_out"] == [{"setup": 1, "retract": 5.0}]
    c, setups, ch = rc.chain_of(api.Session.open(str(tmp / "close" / "round_00.lcs.json")), "Rough")
    assert [dict(su[2]) for su in setups] == [{"plane": 20.0, "lift": 50.0}] * 2
    assert all(r.plane_mm == 20.0 for r in ch["results"])
    ends = out["rounds"][0]["setups"]
    assert ends["1"]["ends"]["plane_mm"] == 20.0 and ends["1"]["ends"]["trimmed"] == []
    assert ends["2"]["ends"]["trimmed"] == [{"where": "after the last cut", "samples": 3, "not_reached": 1,
                                             "along_tool_axis_mm": [4.0, 9.0]}]
    for k, r in enumerate(ch["results"]):
        assert ends[str(k + 1)]["ends"]["retract_mm"] == round(r.retract_mm, 3)
        assert r.retract_mm >= r.retract_clear_mm and r.leadin_mm >= r.leadin_min_mm
    # without --plane the station's text is kept as it is
    out2 = rc.close(f0, tmp / "close2", rounds=1, log=lambda *_: None)
    assert "plane_mm" not in out2
    c2, setups2, _ = rc.chain_of(api.Session.open(str(tmp / "close2" / "round_00.lcs.json")), "Rough")
    assert setups2 == SO.parse_setups("0,0,retract=5; 0,90")
    with pytest.raises(SystemExit, match="needs --plane"):
        rc.close(f0, tmp / "close3", rounds=1, log=lambda *_: None, lift=50.0)


def test_a_run_of_cuts_that_hangs_on_a_move_that_is_not_posted_is_named():
    """rough_cut_report: per refused link, and per non-cutting sample that is not reached and that no planned link
    replaces, the shorter of the two runs of cuts the move joins is listed under "drop" (it stays in "posted": it is
    posted in this plan); a bad move into the step names the first run, a bad move out of it the last; the inside
    of a planned link is not a bad move; the left-out samples keep their positions and causes."""
    from types import SimpleNamespace

    def P(x, z=0.0):
        return np.array([float(x), 0.0, float(z)])
    kinds = ["rapid", "plunge", "feed", "rapid", "rapid", "plunge", "feed", "feed", "rapid", "rapid", "plunge",
             "feed", "rapid"]
    xs = [0, 0, 10, 10, 20, 20, 30, 40, 40, 50, 50, 90, 90]
    zs = [9, 0, 0, 9, 9, 0, 0, 0, 9, 9, 0, 0, 9]
    moves = [(k, P(x, z)) for k, x, z in zip(kinds, xs, zs)]
    n = len(moves)

    def plan(oks=None, spans=(), bad=(), left=()):
        return SimpleNamespace(rmoves=moves, qs=[np.zeros(6)] * n, oks=list(oks or [True] * n), spans=list(spans),
                               bad_spans=list(bad), left_at=list(left), done=False)
    run1, run2, run3 = [[0.0, 0.0, 0.0, 10.0, 0.0, 0.0]], [[20.0, 0.0, 0.0, 40.0, 0.0, 0.0]], \
        [[50.0, 0.0, 0.0, 90.0, 0.0, 0.0]]
    rep = SO.rough_cut_report(plan(left=[[1.0, 2.0, 3.0, "cell_contact"]]))
    assert rep["posted"] == run1 + run2 + run3 and rep["drop"] == []
    assert rep["left"] == [[1.0, 2.0, 3.0, "cell_contact"]]
    # the link between run 1 (2 cuts) and run 2 (3 cuts) is refused: the shorter run goes
    assert SO.rough_cut_report(plan(bad=[(3, 4)]))["drop"] == run1
    # a sample of the link between run 2 and run 3 (2 cuts) is not reached: run 3 goes; inside a planned link: none
    oks = [True] * n
    oks[9] = False
    assert SO.rough_cut_report(plan(oks))["drop"] == run3
    assert SO.rough_cut_report(plan(oks, spans=[(8, 10, None)]))["drop"] == []
    # the moves before the first cut and after the last, and the moves into and out of the step
    oks = [False] + [True] * (n - 1)
    assert SO.rough_cut_report(plan(oks))["drop"] == run1
    oks = [True] * (n - 1) + [False]
    assert SO.rough_cut_report(plan(oks))["drop"] == run3
    assert SO.rough_cut_report(plan(), entry_bad=True)["drop"] == run1
    assert SO.rough_cut_report(plan(), exit_bad=True)["drop"] == run3
    # a step that posts nothing lists nothing as posted
    done = SimpleNamespace(rmoves=[], qs=[], oks=[], spans=[], bad_spans=[], left_at=[[0.0, 0.0, 0.0, "link"]],
                           done=True)
    assert SO.rough_cut_report(done) == {"posted": [], "left": [[0.0, 0.0, 0.0, "link"]], "drop": []}


def test_the_record_says_cuts_and_trimmed_moves_apart_and_the_rule_reads_what_it_read(monkeypatch):
    """The non-cutting moves trimmed at a step's ends are listed in the roughing record with where they are
    (program._trim_rows), and the record gives the cut samples left out as their own number. Both are a report:
    the roughing-record rule reads left_out, which holds both, and refuses a finishing step for trimmed moves
    alone, as it did."""
    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    ax = np.array([0.0, 0.0, 1.0])

    def mv(kind, x, z):
        return (kind, np.array([float(x), 0.0, float(z)]), ax, {"e1": 0.0})
    moves = [mv("rapid", 0, 40), mv("rapid", 0, 2), mv("plunge", 0, 0), mv("feed", 30, 0), mv("rapid", 30, 5),
             mv("rapid", 30, 10), mv("rapid", 30, 15)]
    oks = [False, True, True, True, True, False, True]
    kinds = [m[0] for m in moves]
    lo, hi = program._dead_ends(kinds, oks, program.FEED_KINDS)
    assert (lo, hi) == (1, 5)
    rows = program._trim_rows(moves, oks, lo, hi, program.FEED_KINDS)
    assert rows[0] == {"where": "before the first cut", "samples": 1, "kinds": ["rapid"], "not_reached": 1,
                       "first_tip": [0.0, 0.0, 40.0], "last_tip": [0.0, 0.0, 40.0]}
    assert rows[1] == {"where": "after the last cut", "samples": 2, "kinds": ["rapid"], "not_reached": 1,
                       "first_tip": [30.0, 0.0, 10.0], "last_tip": [30.0, 0.0, 15.0], "kept_after_the_last_cut": 1,
                       "along_tool_axis_mm": [10.0, 15.0], "off_tool_axis_mm": 0.0}
    assert program._trim_rows(moves, [True] * 7, 0, 7, program.FEED_KINDS) == []
    P1 = program.Program("Rough", [program.Step("statue_rough", dict(ROUGH, index=0)),
                                   program.Step("statue_rough", dict(ROUGH, index=1))])
    P2 = program.Program("Finish", [program.Step("statue_finish5", {"tool": "B6"})])
    stn = program.Station(programs=[P1, P2])
    rec = SG.record_rough(P1, stn, unreachable=0, errors=0, left_out=3, cuts={"0": {"posted": []}},
                          trimmed=[dict(r, step=4, setup=1) for r in rows])
    assert rec["left_out"] == 3 and rec["left_out_cuts"] == 0
    assert rec["trimmed_moves"]["samples"] == 3 and rec["trimmed_moves"]["counted_in_left_out"] is True
    assert [r["setup"] for r in rec["trimmed_moves"]["rows"]] == [1, 1]
    json.dumps(rec)
    flag, info = SG.rough_refusal(SG.step_ref(stn, P2, 0, "statue_finish5"))
    assert flag == "rough_left_out" and info["samples"] == 3          # trimmed moves alone still refuse
    rec = SG.record_rough(P1, stn, unreachable=0, errors=0, left_out=5, trimmed=rows)
    assert rec["left_out_cuts"] == 2
    rec = SG.record_rough(P1, stn, unreachable=0, errors=0, left_out=0, trimmed=[])
    assert rec["left_out_cuts"] == 0 and SG.rough_refusal(SG.step_ref(stn, P2, 0, "statue_finish5")) is None
    assert "left_out_cuts" not in SG.record_rough(P1, stn, unreachable=0, errors=0, left_out=4)   # not told: not said


def test_a_record_read_back_without_the_hash_of_its_posted_list_gets_one(monkeypatch):
    """The stone model is kept per chain and per posted list. A record registered without `cuts_sha` (one added up
    from several plans) gets the hash record_rough gives the same list, so two lists never share a model."""
    monkeypatch.setattr(SG, "ROUGH_STATE", {})
    P1 = program.Program("Rough", [program.Step("statue_rough", dict(ROUGH, index=0)),
                                   program.Step("statue_rough", dict(ROUGH, index=1))])
    stn = program.Station(programs=[P1])
    cuts = {"0": {"posted": [[0.0, 0.0, 0.0, 10.0, 0.0, 0.0]], "left": [], "drop": []}}
    rec = SG.record_rough(P1, stn, 0, 0, cuts=cuts)
    bare = {k: v for k, v in rec.items() if k != "cuts_sha"}
    SG.ROUGH_STATE.clear()
    SG.register_rough(bare)
    assert SG.ROUGH_STATE["Rough"]["cuts_sha"] == rec["cuts_sha"] and "cuts_sha" not in bare
    other = dict(bare, cuts={"0": {"posted": [[0.0, 0.0, 0.0, 20.0, 0.0, 0.0]], "left": [], "drop": []}})
    SG.register_rough(other)
    assert SG.ROUGH_STATE["Rough"]["cuts_sha"] != rec["cuts_sha"]
    SG.register_rough({k: v for k, v in bare.items() if k != "cuts"})
    assert "cuts_sha" not in SG.ROUGH_STATE["Rough"]
