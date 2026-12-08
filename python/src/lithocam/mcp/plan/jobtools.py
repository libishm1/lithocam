# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam-plan, M2: jobs (plan_start, closure_start, stock_start, job_status, job_cancel), plan_prove_diff,
diagnostics_bundle, load_check and cable_report. A job plans on a copy of the open session, so the session stays
free for reads while it runs; one heavy job runs at a time (core.jobs). A job is a success only when its typed
record says so."""
from __future__ import annotations

import importlib
import importlib.util
import math
from pathlib import Path
from typing import Any, Dict, Optional

from ..core import Ctx, Job, Outcome, Reply, ToolError, untrusted
from ..core.jobs import CANCELLED, FINISHED, SUCCEEDED
from .tools import (PlanState, _api, _cable_state, _code_from, _heavy, _need_session, _plain, _plan_reply, _program,
                    _refuse, _versions)

JOB_RESULTS_KEEP = 20
LOAD_MODULE = "lithocam.studio.load_check"      # the load-diagram checks of the studio (positioner_load, robot_payload)


# ---------------------------------------------------------------- helpers
def _copy_session(st: PlanState):
    """A second Session on a copy of the open station: a job plans on it while the open session answers reads."""
    from lithocam.studio import program
    s = _need_session(st)
    c = _api().Session(station=program.Station.from_json(s.station.to_json()))
    c.path = s.path
    if getattr(s, "calibration", None) is not None:
        c.calibration = s.calibration
    return c


def _keep_result(st: PlanState, job: Job, res) -> None:
    st.job_results[job.id] = res
    while len(st.job_results) > JOB_RESULTS_KEEP:
        st.job_results.pop(next(iter(st.job_results)))


def _check_mode(mode: str) -> None:
    if mode not in ("prove", "inspect"):
        raise ToolError("BAD_MODE", "mode must be 'prove' or 'inspect' (got {!r})".format(str(mode)[:40]))


def _started(job: Job, jobs, what: str) -> dict:
    return {"job_id": job.id, "kind": job.kind, "state": job.state, "queue_position": jobs.queue_position(job),
            "note": "{} Poll job_status; {}".format(what, "job_cancel stops planning, it is not an emergency stop.")}


def _rel(ctx: Ctx, p: Any) -> str:
    return ctx.workspace.rel(p) if p else ""


# ---------------------------------------------------------------- jobs
def plan_start(ctx: Ctx, program: str, mode: str, collisions: bool) -> dict:
    """Start planning a program as a job (for plans that take long) and return its job id. Same arguments as plan_run. Poll
    job_status; the job's typed plan record decides success. One heavy job runs at a time; others wait in a queue."""
    st: PlanState = ctx.state
    name = _program(st, program)
    _check_mode(mode)
    c = _copy_session(st)

    def run(job: Job) -> Outcome:
        job.report({"stage": "planning"})
        res = c.plan_program(name, mode=mode, collisions=bool(collisions), cancel=job.cancel)
        _keep_result(st, job, res)
        rep = _plan_reply(res, name, mode, collisions)
        job.report({"stage": "planned", "ok": rep.ok, "samples": res.samples, "unreachable": res.unreachable})
        return Outcome(rep.ok, rep.code, rep.data, rep.message)

    job = ctx.jobs.start("plan", run, name)
    return _started(job, ctx.jobs, "Planning runs on a copy of the station.")


def closure_start(ctx: Ctx, program: str, rounds: int = 0) -> dict:
    """Start the one-button roughing closure as a job: plan, take the cuts that are not posted out of the next round,
    plan again, until the record is clean, nothing changes or the round budget ends. rounds 0 = the station's own budget
    (close_rounds) or the one derived from the chain. Progress per round in job_status; a cancel keeps the last good round."""
    st: PlanState = ctx.state
    name = _program(st, program)
    n = int(rounds)
    if n < 0:
        raise ToolError("BAD_ROUNDS", "rounds must be 0 (the station's budget) or a positive number")
    c = _copy_session(st)
    ws = ctx.workspace
    plan = getattr(st, "closure_plan", None)               # a planner stand-in for tests; None = the real planner

    def run(job: Job) -> Outcome:
        out_dir = ws.root / "mcp_out" / job.id

        def progress(p: dict):
            job.report(p)
            job.keep_good({"round": p.get("round"), "clean": p.get("clean"),
                           "station": ws.rel(out_dir / "round_{:02d}.lcs.json".format(int(p.get("round") or 0)))})

        s = c.plan_closed(name, out_dir=out_dir, rounds=n or None, cancel=job.cancel, progress=progress, plan=plan)
        lg = s.get("last_good")
        code = str(s.get("end_code") or "CLOSURE_UNKNOWN")
        data = _plain({"program": untrusted.wrap(name, "name", 200), "end_code": code, "end": s.get("end"),
                       "budget": s.get("budget"), "rounds": len(s.get("rounds") or []),
                       "last_good": None if lg is None else {"round": lg.get("round"), "clean": lg.get("clean"),
                                                             "station": _rel(ctx, lg.get("station")),
                                                             "record_file": _rel(ctx, lg.get("record_file"))},
                       "causes": untrusted.wrap(s.get("causes") or "", "causes", 6000),
                       "cause_counts": s.get("cause_counts"), "final_station": _rel(ctx, s.get("final_station")),
                       "out_dir": _rel(ctx, out_dir)})
        ok = code == "CLOSURE_CLEAN"                      # only a clean roughing record is a success
        return Outcome(ok, "OK" if ok else code, data, "closure ended: {}".format(s.get("end")))

    job = ctx.jobs.start("closure", run, name)
    return _started(job, ctx.jobs, "The closure runs on a copy of the station; its files go to mcp_out/{job id}.")


def stock_start(ctx: Ctx, program: str, cell_mm: float, collisions: bool) -> dict:
    """Start a stock simulation as a job: plan the program in PROVE, then cut the station's stock along it on a grid of
    cell_mm (required: no default grid). It fails when the plan is not ok. Returns removed volume, not images."""
    st: PlanState = ctx.state
    s = _need_session(st)
    name = _program(st, program)
    cell = float(cell_mm)
    if not (math.isfinite(cell) and cell > 0.0):
        raise ToolError("BAD_CELL", "cell_mm must be a positive number (mm)")
    if s.station.stock is None:
        raise ToolError("NO_STOCK", "the station has no stock box: nothing to simulate")
    c = _copy_session(st)

    def run(job: Job) -> Outcome:
        from lithocam.studio import process
        job.report({"stage": "planning"})
        res = c.plan_program(name, mode="prove", collisions=bool(collisions), cancel=job.cancel)
        if not res.ok:
            rep = _plan_reply(res, name, "prove", collisions)
            return Outcome(False, rep.code, rep.data, "the plan is not ok, so no stock run was made: " + rep.message)
        job.report({"stage": "planned", "samples": res.samples})

        def prog(i, n, msg=""):
            if n and (i == n or i % max(1, n // 40) == 0):
                job.report({"stage": "stock", "done": int(i), "of": int(n)})

        run_ = process.simulate_stock(c.station, c.robot, res.expansion, c._tool_map(), cell_mm=cell, progress=prog,
                                      cancel=job.cancel)
        data = _plain({"program": untrusted.wrap(name, "name", 200), "cell_mm": cell,
                       "initial_volume_mm3": run_.initial_volume, "removed_mm3": run_.total_removed,
                       "seconds": run_.seconds, "device": run_.device,
                       "messages": [untrusted.wrap(m, "message", 300) for m in run_.messages[:20]]})
        return Outcome(True, "OK", data)

    job = ctx.jobs.start("stock", run, name)
    return _started(job, ctx.jobs, "The stock run follows a PROVE plan.")


def job_status(ctx: Ctx, job_id: str = "", include_result: bool = True) -> Reply:
    """State of a job: queued (with its place in the queue), running (progress per round, last good result), or finished.
    A finished job that did not succeed reads as an error with its code. Without job_id: all jobs and the queue."""
    jobs = ctx.jobs
    if not str(job_id).strip():
        cur = jobs.current
        return Reply(True, "OK", {"running": cur.id if cur else None, "jobs": jobs.listing()})
    d = jobs.status(job_id, bool(include_result))
    d["last_good"] = untrusted.wrap_tree(d.get("last_good"), "path", 300)
    msg = d.pop("message", "")
    code = d.pop("code", "OK")
    if d["state"] in FINISHED and d["state"] != SUCCEEDED:
        return Reply(False, str(code), d, untrusted.wrap(msg, "message", 600) if msg else d["state"])
    return Reply(True, "OK", d)


def job_cancel(ctx: Ctx, job_id: str) -> dict:
    """Cancel a job: a queued job never starts; a running job stops planning at its next check and keeps its last good round.
    This is not an emergency stop and does not touch any robot."""
    return ctx.jobs.cancel(job_id)


# ---------------------------------------------------------------- sync PLAN and READ tools
def _fresh_plan(st: PlanState, name: str, mode: Optional[str] = None, collisions: Optional[bool] = None) -> dict:
    last = st.last
    if not last or last["program"] != name or last["station_hash"] != st.station_key() or \
            (mode is not None and last["mode"] != mode) or (collisions is not None and last["collisions"] != bool(collisions)):
        raise ToolError("NO_PLAN", "no current{} plan of this program for the station as it is: run plan_run first".format(
            " " + mode if mode else ""))
    return last


def plan_prove_diff(ctx: Ctx, program: str, collisions: bool) -> Reply:
    """List the samples PROVE removes from the last INSPECT plan of this program (run plan_run mode inspect first, with the same
    collisions). Plans in PROVE, which becomes the last plan. Not cancellable once started; the server's plan timeout bounds it."""
    from lithocam.studio import inspect_mode
    api = _api()
    st: PlanState = ctx.state
    s = _need_session(st)
    name = _program(st, program)
    last = _fresh_plan(st, name, "inspect", collisions)
    try:
        with _heavy(ctx):
            d = s.prove_diff(name, inspect_result=last["result"], collisions=bool(collisions))
    except api.ApiError as e:
        raise _refuse(e)
    if ctx.cancel.is_set():
        s._last = None
        raise ToolError("CANCELLED", "cancelled")
    st.last = {"program": name, "mode": "prove", "collisions": bool(collisions), "result": api._result(s._last),
               "station_hash": st.station_key()}
    removed = []
    for m in d["removed"][:50]:
        m = dict(m)
        for k in ("message", "text", "label", "name", "tool"):
            if isinstance(m.get(k), str):
                m[k] = untrusted.wrap(m[k], "mark", 400)
        removed.append(m)
    return Reply(True, "OK", _plain({"program": untrusted.wrap(name, "name", 200), "by_code": d["by_code"],
                                     "removed_total": len(d["removed"]), "removed": removed,
                                     "inspect_samples": d["inspect_samples"], "prove_ok_samples": d["prove_ok_samples"],
                                     "prove_posts": d["prove_posts"],
                                     "note": "prove_posts says whether the PROVE plan has no error and no failing sample."}))


def diagnostics_bundle(ctx: Ctx, source: str, out: str) -> Reply:
    """Write one zip that reproduces and explains one failure: `source` is a run folder (a closure's mcp_out/{job id}), a result
    file (.lcr.npz) or a record (.json) in the workspace; `out` is a new .zip path in the workspace (never overwritten)."""
    from lithocam.diagnostics import bundle
    ws = ctx.workspace
    src = ws.resolve(source)
    dst = ws.resolve(out)
    if dst.suffix.lower() != ".zip":
        raise ToolError("BAD_OUT", "out must end in .zip")
    if dst.exists():
        raise ToolError("OUT_EXISTS", "{} exists; bundles are never overwritten: choose a new name".format(ws.rel(dst)))
    if not src.exists():
        raise ToolError("NOT_FOUND", "no source at {}".format(ws.rel(src)))
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        m = bundle.build(src, dst)
    except (OSError, ValueError, KeyError) as e:
        raise ToolError("BUNDLE_FAILED", "cannot build the bundle: {}".format(e))
    return Reply(True, "OK", _plain({"out": ws.rel(dst), "bytes": dst.stat().st_size,
                                     "manifest_keys": sorted(m) if isinstance(m, dict) else [],
                                     "files": len(m.get("files", [])) if isinstance(m, dict) else None,
                                     "note": "Local paths and user names are redacted by lithocam.diagnostics.redact."}))


def load_state(status: Any) -> str:
    """The verdict of one load-diagram result (loaddiagram.LoadResult.status): "pass" only when every check passed,
    "refuse" when one is over its diagram; anything else ("pass, not all checked", "not filled", an unknown word) is
    "not_checked". Not checked is never a pass."""
    s = str(status)
    if s == "pass":
        return "pass"
    if s == "refuse":
        return "refuse"
    return "not_checked"


def _load_result(r) -> dict:
    lines = r.lines() if callable(getattr(r, "lines", None)) else []
    return {"status": untrusted.wrap(str(getattr(r, "status", "")), "loadcheck", 100),
            "state": load_state(getattr(r, "status", "")),
            "lines": [untrusted.wrap(str(x), "loadcheck", 600) for x in lines],
            "missing": [untrusted.wrap(str(x), "loadcheck", 200) for x in (getattr(r, "missing", None) or [])]}


def load_check(ctx: Ctx, program: str = "") -> Reply:
    """Robot payload and positioner load check from the load diagrams (lithocam.studio.load_check: positioner_load and
    robot_payload), with the numbers: pass, refuse or not checked. Not checked is never a pass: a result that passed
    with checks left out, a missing input, and a build without the load diagrams all read LOAD_NOT_CHECKED with the
    reason."""
    st: PlanState = ctx.state
    s = _need_session(st)
    try:
        spec = importlib.util.find_spec(LOAD_MODULE)
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        why = "{} is not in this build: the load diagrams were not checked".format(LOAD_MODULE)
        return Reply(False, "LOAD_NOT_CHECKED", {"checked": False, "status": "not_checked", "module": LOAD_MODULE,
                                                 "reason": why}, "the load was not checked; this is not a pass: " + why)
    mod = importlib.import_module(LOAD_MODULE)
    checks: Dict[str, Any] = {}
    for key, fn_name in (("positioner", "positioner_load"), ("robot_payload", "robot_payload")):
        fn = getattr(mod, fn_name, None)
        if fn is None:
            checks[key] = {"state": "not_checked", "reason": "{}.{} is not in this build".format(LOAD_MODULE, fn_name)}
            continue
        r = fn(s.station)
        checks[key] = None if r is None else _load_result(r)     # None: no positioner, or no diagram for this robot
    states = [c["state"] for c in checks.values() if c is not None]
    data = {"module": LOAD_MODULE, "checks": checks}
    if "refuse" in states:
        status = "refuse"
    elif states and all(x == "pass" for x in states):
        status = "pass"
    else:
        status = "not_checked"
        data["reason"] = ("no load diagram applies to this station (no positioner, no end effector with a diagram)"
                          if not states else "a check was not made or passed with checks left out")
    data["status"], data["checked"] = status, status != "not_checked"
    if status == "pass":
        return Reply(True, "OK", data)
    if status == "refuse":
        return Reply(False, "LOAD_REFUSED", data, "a load is over its diagram")
    return Reply(False, "LOAD_NOT_CHECKED", data, "the load was not checked; this is not a pass: " + data["reason"])


def cable_report(ctx: Ctx, program: str) -> Reply:
    """Per-axis cable allowance of the last plan of this program: peak and range of axis 4, 5, 6, 4+6 and the table against the
    allowance in use, the named moves, and the allowance state (entered, valid, postable). No entry means not known."""
    from lithocam.studio import cell_limits
    st: PlanState = ctx.state
    s = _need_session(st)
    name = _program(st, program)
    last = _fresh_plan(st, name)
    state = _cable_state(s)
    cab = getattr(last["result"].expansion, "cable", None)
    if not cab:
        return Reply(False, "CABLE_NOT_COMPUTED", {"allowance_state": state}, "this plan has no cable report (the robot "
                     "is not a 6-axis arm)")
    lines = cell_limits.cable_report_lines(cab)
    return Reply(True, "OK", _plain({
        "program": untrusted.wrap(name, "name", 200), "plan_mode": last["mode"], "allowance_state": state,
        "allowance_deg": cab.get("allowance"), "allowance_source": untrusted.wrap_tree(cab.get("allowance_source"), "cable", 300),
        "postable": bool(cab.get("postable")), "flags": cab.get("flags"), "axes": cab.get("axes"),
        "named_moves": untrusted.wrap_tree((cab.get("named_moves") or [])[:50], "cable", 300),
        "wrist": untrusted.wrap_tree(cab.get("wrist"), "cable", 300),
        "lines": [untrusted.wrap(x, "cable", 500) for x in lines],
        "note": "An allowance that is not entered is not known: the plan used a simulation placeholder and nothing posts."}))
