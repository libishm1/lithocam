# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam-plan M2 over an in-memory MCP client: jobs (plan_start, closure_start, stock_start, job_status, job_cancel),
plan_prove_diff, diagnostics_bundle, load_check, cable_report, and the path check by schema."""
import asyncio
import json
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp.server.fastmcp")
np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam.mcp.core import Workspace, PathRefused  # noqa: E402
from lithocam.mcp.plan import build_app, pathscan  # noqa: E402
from lithocam.studio import api, rough_closure as RC, statue_ops as SO  # noqa: E402

from test_mcp_plan import _station, call, drive, ws  # noqa: E402,F401
from test_rough_close import _fake_plan, cell  # noqa: E402,F401
from test_plan_closed import ZONE  # noqa: E402


async def until(c, job_id, pred, timeout=60.0):
    end = time.time() + timeout
    while time.time() < end:
        err, env, _ = await call(c, "job_status", job_id=job_id)
        if pred(env):
            return err, env
        await asyncio.sleep(0.05)
    raise AssertionError("job {} did not reach the state in {} s: {}".format(job_id, timeout, env))


def _finished(env):
    return env["data"]["state"] in ("succeeded", "failed", "cancelled")


def _closure_station(cell, monkeypatch, close_rounds=None):
    tmp, st = cell
    monkeypatch.setattr(SO, "_CACHE", {})
    from cable_example import example_cable
    s = example_cable(api.Session(station=st))
    s.station.close_rounds = close_rounds
    s.save(str(tmp / "st.lcs.json"))
    return tmp, _fake_plan(RC, ZONE)


def test_cancel_mid_closure_keeps_the_last_good_round_and_reads_cancelled(cell, monkeypatch):
    tmp, fp = _closure_station(cell, monkeypatch)
    app = build_app(tmp)
    reached, gate, calls = threading.Event(), threading.Event(), []

    def plan(cur, pn, idxs, rdir):
        calls.append(1)
        if len(calls) == 2:                          # round 1 is planning: round 0 is finished and reported
            reached.set()
            gate.wait(20)
        return fp(cur, pn)
    app.state.closure_plan = plan

    async def go(c):
        err, env, _ = await call(c, "session_open", path="st.lcs.json")
        assert not err and env["data"]["turntable"]["driven"] == "e1"
        err, env, _ = await call(c, "closure_start", program="Rough", rounds=8)
        assert not err and env["data"]["state"] in ("queued", "running")
        jid = env["data"]["job_id"]
        for _ in range(400):
            if reached.is_set():
                break
            await asyncio.sleep(0.05)
        assert reached.is_set()
        err, st = await until(c, jid, lambda e: e["data"]["rounds_reported"] >= 1)
        assert not err and st["data"]["state"] == "running" and st["data"]["progress"][0]["round"] == 0
        assert "round_00" in st["data"]["last_good"]["station"]
        # one heavy job at a time: a synchronous planning tool is refused while the job runs
        err, busy, _ = await call(c, "plan_run", program="Rough", mode="prove", collisions=False)
        assert err and busy["code"] == "BUSY" and jid in busy["error"]["message"]
        err, cn, _ = await call(c, "job_cancel", job_id=jid)
        assert not err and cn["data"]["cancel_requested"] and "not an emergency stop" in cn["data"]["note"]
        gate.set()
        err, fin = await until(c, jid, _finished)
        assert err is True and fin["ok"] is False                       # a cancelled job never reads success
        d = fin["data"]
        assert d["state"] == "cancelled" and d["ok"] is False and fin["code"] == "CLOSURE_CANCELLED"
        # round 1 was being planned when Stop came: it finished (the cancel is checked between rounds), so it is the
        # last good round and round 0 is the one before it
        assert d["last_good"]["round"] == 1 and d["result"]["last_good"]["round"] == 1
        assert d["result"]["last_good"]["station"].endswith("round_01.lcs.json")
        assert (tmp / "mcp_out" / jid / "round_00.lcs.json").is_file()
        assert (tmp / d["result"]["last_good"]["station"]).is_file()    # the last good round is on disk
        assert d["result"]["end_code"] == "CLOSURE_CANCELLED" and d["result"]["rounds"] == 2

    drive(app, go)


def test_closure_succeeds_only_when_the_record_is_clean(cell, monkeypatch):
    tmp, fp = _closure_station(cell, monkeypatch)
    app = build_app(tmp)
    app.state.closure_plan = lambda cur, pn, idxs, rdir: fp(cur, pn)

    async def go(c):
        await call(c, "session_open", path="st.lcs.json")
        err, env, _ = await call(c, "closure_start", program="Rough", rounds=8)
        err, fin = await until(c, env["data"]["job_id"], _finished)
        assert not err and fin["ok"] and fin["code"] == "OK" and fin["data"]["state"] == "succeeded"
        assert fin["data"]["result"]["end_code"] == "CLOSURE_CLEAN" and fin["data"]["result"]["last_good"]["clean"]
        # a budget of zero rounds ends at the budget with the record not clean: failed, with its code
        tmp2, fp2 = _closure_station(cell, monkeypatch, close_rounds=0)
        err, env, _ = await call(c, "session_open", path="st.lcs.json")
        app.state.closure_plan = lambda cur, pn, idxs, rdir: fp2(cur, pn)
        err, env, _ = await call(c, "closure_start", program="Rough")
        err, fin = await until(c, env["data"]["job_id"], _finished)
        assert err is True and fin["ok"] is False and fin["code"] == "CLOSURE_BUDGET"
        assert fin["data"]["state"] == "failed" and fin["data"]["ok"] is False

    drive(app, go)


def test_concurrent_jobs_queue_and_keep_their_own_results(ws):
    app = build_app(ws)

    async def go(c):
        await call(c, "session_open", path="good.lcs.json")
        specs = [("prove", False), ("inspect", False), ("prove", False), ("inspect", False)]
        ids = []
        for mode, col in specs:
            err, env, _ = await call(c, "plan_start", program="Main", mode=mode, collisions=col)
            assert not err
            ids.append(env["data"]["job_id"])
        assert len(set(ids)) == 4
        err, lst, _ = await call(c, "job_status")
        assert [j["job_id"] for j in lst["data"]["jobs"]] == ids
        pos = [j["queue_position"] for j in lst["data"]["jobs"]]
        assert any(p is not None for p in pos) or lst["data"]["running"]      # the queue is visible
        outs = []
        for jid in ids:
            err, fin = await until(c, jid, _finished)
            outs.append((err, fin))
        for (mode, _), (err, fin) in zip(specs, outs):
            assert not err and fin["ok"] and fin["data"]["state"] == "succeeded"
            r = fin["data"]["result"]
            assert r["mode"] == mode and r["ok"] is True and r["samples"] > 0
        assert outs[0][1]["data"]["result"]["plan_key"] != outs[1][1]["data"]["result"]["plan_key"]
        err, ex, _ = await call(c, "diagnostics_explain", source=ids[2])      # a job's own plan can be explained
        assert not err and ex["data"]["records"] >= 1

    drive(app, go)


def test_failed_jobs_never_read_success(ws):
    app = build_app(ws)

    async def go(c):
        await call(c, "session_open", path="far.lcs.json")
        err, env, _ = await call(c, "plan_start", program="Main", mode="prove", collisions=False)
        err, fin = await until(c, env["data"]["job_id"], _finished)
        assert err is True and fin["ok"] is False and fin["code"] != "OK"
        assert fin["data"]["state"] == "failed" and fin["data"]["ok"] is False
        assert fin["data"]["result"]["ok"] is False and fin["data"]["result"]["unreachable"] > 0
        err, env, _ = await call(c, "stock_start", program="Main", cell_mm=4.0, collisions=False)
        err, fin = await until(c, env["data"]["job_id"], _finished)
        assert err is True and fin["ok"] is False and fin["data"]["state"] == "failed"
        assert "no stock run was made" in fin["error"]["message"]
        err, env, _ = await call(c, "stock_start", program="Main", cell_mm=0, collisions=False)
        assert err and env["code"] == "BAD_CELL"
        err, env, _ = await call(c, "closure_start", program="Main", rounds=-1)
        assert err and env["code"] == "BAD_ROUNDS"

    drive(app, go)


def test_stock_job_runs_after_a_good_plan_and_reports_volume(ws):
    app = build_app(ws)

    async def go(c):
        await call(c, "session_open", path="good.lcs.json")
        err, env, _ = await call(c, "stock_start", program="Main", cell_mm=4.0, collisions=False)
        assert not err
        err, fin = await until(c, env["data"]["job_id"], _finished, timeout=180)
        assert not err and fin["ok"], fin
        r = fin["data"]["result"]
        assert r["initial_volume_mm3"] > 0 and 0 < r["removed_mm3"] < r["initial_volume_mm3"] and r["cell_mm"] == 4.0

    drive(app, go)


def test_unknown_job_id_is_a_clear_error(ws):
    app = build_app(ws)

    async def go(c):
        for name in ("job_status", "job_cancel"):
            err, env, text = await call(c, name, job_id="j-nope")
            assert err is True and env["code"] == "UNKNOWN_JOB" and "j-nope" in text and "Known jobs" in text
        err, env, _ = await call(c, "job_status")                       # no id: the list, empty here
        assert not err and env["data"]["jobs"] == [] and env["data"]["running"] is None

    drive(app, go)


def test_prove_diff_and_cable_report_and_bundle(ws):
    app = build_app(ws)

    async def go(c):
        err, env, _ = await call(c, "session_open", path="far.lcs.json")
        err, env, _ = await call(c, "plan_prove_diff", program="Main", collisions=False)
        assert err and env["code"] == "NO_PLAN"                         # needs an INSPECT plan first
        err, env, _ = await call(c, "cable_report", program="Main")
        assert err and env["code"] == "NO_PLAN"
        err, env, _ = await call(c, "plan_run", program="Main", mode="inspect", collisions=False)
        assert err and env["data"]["ok"] is False
        err, env, _ = await call(c, "plan_prove_diff", program="Main", collisions=False)
        assert not err and env["ok"] and env["data"]["prove_posts"] is False
        assert env["data"]["removed_total"] == len(env["data"]["removed"]) and env["data"]["inspect_samples"] > 0
        # the PROVE plan is now the last plan
        last = json.loads((await c.read_resource("lithocam://plan/last")).contents[0].text)
        assert last["mode"] == "prove" and last["ok"] is False
        err, mk, _ = await call(c, "plan_marks", program="Main", collisions=False, limit=3)
        assert not err and mk["data"]["total"] > 0 and mk["data"]["summary_by_code"]
        await call(c, "session_open", path="good.lcs.json")
        await call(c, "plan_run", program="Main", mode="prove", collisions=False)
        err, env, _ = await call(c, "cable_report", program="Main")
        assert not err and env["ok"], env
        d = env["data"]
        assert d["allowance_state"]["entered"] and d["allowance_state"]["valid"] and "axis4" in d["axes"]
        assert d["axes"]["axis4"]["range_deg"] >= 0 and d["allowance_deg"]["table"] is not None
        # the test cable data is labelled a TEST fixture (tests/cable_example.py since testfix-wave1), not EXAMPLE
        assert d["lines"] and "TEST fixture" in d["allowance_state"]["text"]
        # bundle: a result file in the workspace -> a new zip, never overwritten, paths contained
        s = api.Session.open(str(ws / "good.lcs.json"))
        from cable_example import example_cable
        example_cable(s)
        s.save_result("Main", path=ws / "good.Main.lcr.npz")
        err, env, _ = await call(c, "diagnostics_bundle", source="good.Main.lcr.npz", out="mcp_out/b1.zip")
        assert not err and env["data"]["out"] == "mcp_out/b1.zip" and env["data"]["bytes"] > 0
        assert (ws / "mcp_out" / "b1.zip").is_file()
        err, env, _ = await call(c, "diagnostics_bundle", source="good.Main.lcr.npz", out="mcp_out/b1.zip")
        assert err and env["code"] == "OUT_EXISTS"
        for src, out in (("../x.npz", "b2.zip"), ("good.Main.lcr.npz", "../b3.zip"), ("good.Main.lcr.npz", "b4.txt")):
            err, env, _ = await call(c, "diagnostics_bundle", source=src, out=out)
            assert err and env["code"] in ("PATH_REFUSED", "BAD_OUT")

    drive(app, go)


def test_load_check_without_the_load_diagrams_is_not_checked_never_a_pass(ws):
    """Against the tree as it is, no module faked. lithocam.studio.load_check arrived with dev/positioner (the test
    failed on purpose then): the tool runs the real module. A station no load diagram applies to (UR10e, no positioner,
    no end effector with a diagram) reads LOAD_NOT_CHECKED with the reason, never a pass; every verdict word other
    than "pass" and "refuse" is not checked (test_load_state_is_pass_only_when_every_check_passed)."""
    import importlib.util
    from lithocam.mcp.plan import jobtools
    assert importlib.util.find_spec(jobtools.LOAD_MODULE) is not None, "the load diagrams are in this build"
    app = build_app(ws)

    async def go(c):
        await call(c, "session_open", path="good.lcs.json")
        err, env, _ = await call(c, "load_check")
        assert err is True and env["ok"] is False and env["code"] == "LOAD_NOT_CHECKED", env
        assert env["data"]["checked"] is False and env["data"]["status"] == "not_checked"
        assert env["data"]["module"] == jobtools.LOAD_MODULE
        assert all(v is None or v["state"] != "pass" for v in env["data"]["checks"].values()), env["data"]
        assert env["data"]["reason"] and "not a pass" in env["error"]["message"]

    drive(app, go)


def test_load_state_is_pass_only_when_every_check_passed():
    """The verdict words of loaddiagram.LoadResult.status: only "pass" is a pass."""
    from lithocam.mcp.plan.jobtools import load_state
    assert load_state("pass") == "pass" and load_state("refuse") == "refuse"
    for word in ("pass, not all checked", "not filled", "Pass", "pass ", "passed", "", None, "not_checked", "maybe"):
        assert load_state(word) == "not_checked", word


# ---------------------------------------------------------------- the path check by schema
def _scan(d, tmp_path, allow=()):
    root = tmp_path / "ws"
    root.mkdir(exist_ok=True)
    (root / "dome.stl").write_text("x")
    return pathscan.scan_station(d, root, Workspace(root, read_allow=allow))


def test_pathscan_schema_fields_and_hidden_paths(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    secret = str(out / "secret.ply")
    ok = {"part_path": "dome.stl", "title": "uses dome.stl and 1.5 m/s, a/b", "robot": "ur10e"}
    assert set(_scan(ok, tmp_path)) == {"dome.stl"}
    stack = lambda kind, key: {"version": 1, "units": "mm", "source": {"kind": kind, "params": {key: secret}},  # noqa: E731
                               "modifiers": []}
    bad = {
        "part_path": {"part_path": secret}, "fixtures[].mesh": {"fixtures": [{"name": "f", "mesh": secret}]},
        "part_model source (scan_mesh path)": {"part_model": stack("scan_mesh", "path")},
        "part_model source (relief image)": {"part_model": stack("relief", "image")},
        "part_model modifier": {"part_model": {"source": {"kind": "box", "params": {}}, "modifiers": [
            {"kind": "scan_cloud", "params": {"path": secret}}]}},
        "unusual field, relative ..": {"turntable": {"io": {"note": "..\\..\\x.stl"}}},
        "unusual field, absolute": {"selections": {"s": {"comment": "from " + secret + " today"}}},
        "step option floor=": {"programs": [{"name": "P", "steps": [{"kind": "statue_rough",
                                                                    "params": {"setups": "0,0 floor=" + secret}}]}]},
        "posix absolute": {"cell_note": "/etc/lithocam/secret/data.bin"},
        "UNC": {"label": "\\\\server\\share\\a.stl"}, "variable": {"part_path": "${LITHOCAM_DATA}/x.stl"},
    }
    for what, d in bad.items():
        with pytest.raises(PathRefused):
            _scan(d, tmp_path)
        assert what
    # the read-only allowlist admits the same file wherever it is named
    assert secret in "".join(_scan(bad["part_model modifier"], tmp_path, allow=[out]))
    assert secret in _scan({"label": secret}, tmp_path, allow=[out])       # alone, a path may hold spaces
    with pytest.raises(PathRefused):                                       # inside prose it is cut at a space: fail closed
        _scan({"label": "from " + str(tmp_path / "a b" / "x.stl")}, tmp_path)


def test_pathscan_names_the_field_and_covers_every_model_file_parameter(tmp_path):
    from lithocam.mcp.plan.pathscan import model_file_params
    files = model_file_params()
    assert {("file", "path"), ("scan_mesh", "path"), ("scan_cloud", "path"), ("step", "path"),
            ("relief", "image")} <= files
    assert ("brep_sweep", "path") not in files                     # a curve, not a file
    with pytest.raises(PathRefused, match=r"part_model\.modifiers\[1\]\.params\.path"):
        _scan({"part_model": {"source": {"kind": "box", "params": {}}, "modifiers": [
            {"kind": "box", "params": {}}, {"kind": "scan_mesh", "params": {"path": str(tmp_path / "o.stl")}}]}},
              tmp_path)


def test_session_open_refuses_a_path_hidden_in_an_unusual_field(ws, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    d = json.loads((ws / "good.lcs.json").read_text(encoding="utf-8"))
    d["programs"][0]["steps"][1]["label"] = "approach, see " + str(outside / "notes.txt")
    (ws / "hidden.lcs.json").write_text(json.dumps(d), encoding="utf-8")
    d2 = json.loads((ws / "good.lcs.json").read_text(encoding="utf-8"))
    d2["title"] = "uses dome.stl from this folder"                    # a path inside is fine
    (ws / "inside_note.lcs.json").write_text(json.dumps(d2), encoding="utf-8")
    app = build_app(ws)

    async def go(c):
        err, env, _ = await call(c, "session_open", path="hidden.lcs.json")
        assert err and env["code"] == "PATH_REFUSED" and "programs[0].steps[1].label" in env["error"]["message"]
        err, env, _ = await call(c, "session_open", path="inside_note.lcs.json")
        assert not err and env["ok"]

    drive(app, go)


def test_pathscan_refuses_foreign_forms_in_any_field_on_every_host(tmp_path):
    for s in ("C:\\Users\\x\\a.stl", "C:/data/a.stl", "\\\\server\\share\\a.stl", "//server/share/a.stl", "..\\..\\a.stl",
              "../a.stl", "C:a.stl", "/etc/lithocam/secret/a.stl"):
        for d in ({"part_path": s}, {"fixtures": [{"mesh": s}]}, {"note": s},
                  {"part_model": {"source": {"kind": "scan_mesh", "params": {"path": s}}, "modifiers": []}},
                  {"programs": [{"name": "P", "steps": [{"kind": "k", "label": s, "params": {}}]}]}):
            with pytest.raises(PathRefused):
                _scan(d, tmp_path)
