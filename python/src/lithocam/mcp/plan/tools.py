# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam-plan: READ and PLAN tools over the Session API (lithocam.studio.api). Tool functions run on the session
worker thread; they change no planning code. Text that comes from a station is wrapped as untrusted data."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core import Ctx, Reply, ResourceDef, ServerSpec, Tier, ToolDef, ToolError, untrusted
from ..core.paths import PathRefused  # noqa: F401
from . import pathscan

MARKS_LIMIT = 200
PREVIEW_CAP = 250_000


# ---------------------------------------------------------------- state (owned by the worker thread)
class PlanState:
    def __init__(self, plan_timeout_s: float = 300.0):
        self.session = None
        self.workspace = None
        self.session_file = ""
        self.plan_timeout_s = plan_timeout_s
        self.last = None             # {"program", "mode", "collisions", "result", "station_hash", "summary"}
        self.job_results: Dict[str, Any] = {}     # job id -> plan Result of a finished plan_start / closure job
        self.previews: Dict[str, dict] = {}       # sha256 of a previewed program text -> what it was made from
        self.closure_plan = None     # a planner stand-in for the closure (tests); None = the real planner

    def station_key(self) -> str:
        if self.session is None:
            return ""
        return hashlib.sha256(self.session.station.to_json().encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------- helpers
def _versions() -> dict:
    """Version record for diagnostics (reads the .git files; no subprocess: diagnostics.records.git_commit)."""
    from lithocam.diagnostics import records
    return records.versions()



@contextlib.contextmanager
def _heavy(ctx: Ctx):
    """One heavy computation at a time per server: a synchronous tool takes the lock a running job holds."""
    jobs = ctx.jobs
    if jobs is not None and not jobs.try_heavy():
        cur = jobs.current
        raise ToolError("BUSY", "job {} ({}) is running; one heavy job runs at a time. Wait for it (job_status) or "
                        "cancel it (job_cancel).".format(cur.id if cur else "?", cur.kind if cur else "?"))
    try:
        yield
    finally:
        if jobs is not None:
            jobs.release_heavy()


def _api():
    try:
        from lithocam.studio import api
        return api
    except ImportError as e:
        raise ToolError("LITHOCAM_UNAVAILABLE", "lithocam's planning core could not be imported: {}".format(e))


_CODES: Optional[Dict[str, str]] = None


def _known_codes() -> Dict[str, str]:
    global _CODES
    if _CODES is None:
        try:
            from lithocam.diagnostics import codes
            _CODES = codes.all_codes()
        except Exception:
            _CODES = {}
    return _CODES


def _code_from(msg: str, default: str = "API_REFUSED") -> str:
    known = _known_codes()
    for tok in re.findall(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b", msg):
        if tok in known:
            return tok
    return default


def _plain(o: Any) -> Any:
    """JSON-safe: numpy values to Python, NaN/inf to None."""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_plain(v) for v in o]
    if hasattr(o, "tolist"):
        return _plain(o.tolist())
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    return str(o)


def _need_session(st: PlanState):
    if st.session is None:
        raise ToolError("NO_SESSION", "no station is open: call session_open or session_new first")
    return st.session


def _refuse(e: Exception, default: str = "API_REFUSED") -> ToolError:
    return ToolError(_code_from(str(e), default), str(e))


def _program(st: PlanState, arg: Any):
    """The program named by `arg`: its name (also as received, wrapped) or its index."""
    s = _need_session(st)
    names = s.programs()
    text = untrusted.unwrap(str(arg))
    if text in names:
        return text
    for n in names:                                  # the name as received (control characters were stripped from it)
        if untrusted.same(n, str(arg), 200):
            return n
    if re.fullmatch(r"-?\d+", text.strip()) and -len(names) <= int(text) < len(names):
        return names[int(text)]
    raise ToolError("NO_PROGRAM", "no program {!r}. Programs by index: {}".format(
        str(arg)[:80], "; ".join("{}: {}".format(i, untrusted.wrap(n, "name", 200)) for i, n in enumerate(names))
        or "(none)"))


def _issue(i) -> dict:
    g = (lambda k: getattr(i, k, None)) if not isinstance(i, dict) else i.get
    return {"code": g("code"), "severity": g("severity"), "step": g("step"),
            "message": untrusted.wrap(g("message") or "", "issue"), "value": g("value"), "limit": g("limit")}


def _cable_state(s) -> dict:
    from lithocam.studio import cell_limits
    st = s.station
    if st.cable_allowance in (None, {}):
        return {"entered": False, "postable": False,
                "note": "no cable allowance entered: the plan uses a simulation placeholder and nothing posts"}
    try:
        cab = cell_limits.cable_settings(st.cable_allowance, has_table=bool(st.turntable))
    except ValueError as e:
        return {"entered": True, "valid": False, "error": untrusted.wrap(str(e), "cable")}
    return {"entered": True, "valid": True, "postable": cab["postable"], "flags": list(cab["flags"]),
            "text": untrusted.wrap(cell_limits.cable_text(cab), "cable"),
            "warnings": [untrusted.wrap(w, "cable") for w in cell_limits.cable_warnings(cab)]}


def _turntable_state(s) -> Optional[dict]:
    from lithocam.studio import program
    st = s.station
    if st.turntable is None:
        return None
    ts = program.table_settings(st.turntable)
    mode, errs, warns = program.check_table(st)
    return _plain({"diameter_m": st.turntable.get("diameter"), "height_m": st.turntable.get("height"),
                   "driven": ts["driven"], "mode_used": mode, "e1_limits_deg": ts["e1_limits_deg"],
                   "e1_speed_deg_s": ts["e1_speed_deg_s"], "e1_max_step_deg": ts["e1_max_step_deg"],
                   "placeholders": ts["placeholders"], "errors": [untrusted.wrap(e, "table") for e in errs],
                   "warnings": [untrusted.wrap(w, "table") for w in warns]})


def _shown(st: PlanState, p: str) -> str:
    """A path as shown to the client: workspace-relative when inside it (no local user or folder names leak)."""
    ws = st.workspace
    return ws.rel(p) if ws is not None else Path(p).name


def summary_data(st: PlanState) -> dict:
    api = _api()
    s = _need_session(st)
    z = s.station
    tt = _turntable_state(s)
    return _plain({
        "robot": z.robot, "robot_name": api.robots().get(z.robot, ""), "material": untrusted.wrap(z.material, "material", 200),
        "station_file": untrusted.wrap(st.session_file or "(in memory)", "path", 300),
        "work_frame": {"xyz_m": z.work_xyz, "rpy_deg": z.work_rpy},
        "part": {"file": untrusted.wrap(_shown(st, z.part_path), "path", 300) if z.part_path else "",
                 "loaded": s.part is not None},
        "stock_mm": z.stock,
        "targets": [{"name": untrusted.wrap(t.get("name", ""), "name", 200)} for t in z.targets],
        "programs": [{"index": i, "name": untrusted.wrap(p.name, "name", 200), "steps": len(p.steps)}
                     for i, p in enumerate(z.programs)],
        # the station has a turntable and no other positioner fields: both keys carry the same state
        "turntable": tt, "positioner": tt,
        "cable_allowance": _cable_state(s),
        "body_clearance_entered": bool(z.body_clearance),
        "machine_until": untrusted.wrap(z.machine_until, "name", 200) if z.machine_until else None,
        "collision_part": z.collision_part,
        "notes": ["Values not entered stay unset: no physical default is assumed by this server."]})



# ---------------------------------------------------------------- tools
def session_open(ctx: Ctx, path: str) -> dict:
    """Open a station file (.lcs.json) from the workspace. Every file the station names must also lie inside the
    workspace or the read-only allowlist."""
    api = _api()
    st: PlanState = ctx.state
    f = ctx.workspace.resolve(path)
    if not f.is_file():
        raise ToolError("NOT_FOUND", "no station file at {}".format(ctx.workspace.rel(f)))
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ToolError("BAD_STATION_FILE", "cannot read {}: {}".format(ctx.workspace.rel(f), e))
    if not isinstance(d, dict):
        raise ToolError("BAD_STATION_FILE", "{} is not a station file (no JSON object)".format(ctx.workspace.rel(f)))
    pathscan.scan_station(d, f.parent, ctx.workspace)
    try:
        s = api.Session.open(f)
    except (api.ApiError, KeyError, TypeError, ValueError, OSError) as e:
        raise ToolError("BAD_STATION_FILE", "cannot open {}: {}".format(ctx.workspace.rel(f), e))
    st.session, st.session_file, st.last = s, ctx.workspace.rel(f), None
    return summary_data(st)


def session_new(ctx: Ctx, robot: str, material: str) -> dict:
    """Start an empty station in memory (nothing is written). Robot and material are required: no default is chosen."""
    api = _api()
    st: PlanState = ctx.state
    try:
        s = api.Session(robot, material=material)
    except api.ApiError as e:
        raise _refuse(e)
    st.session, st.session_file, st.last = s, "", None
    return summary_data(st)


def station_summary(ctx: Ctx) -> dict:
    """The open station: robot, material, work frame, part, targets, programs, turntable (positioner) and cable allowance
    state, and what is not entered."""
    return summary_data(ctx.state)


def program_list(ctx: Ctx, include_steps: bool = False) -> dict:
    """The programs of the open station (index, name, step count; with include_steps the steps)."""
    s = _need_session(ctx.state)
    out = []
    for i, p in enumerate(s.station.programs):
        d: Dict[str, Any] = {"index": i, "name": untrusted.wrap(p.name, "name", 200), "steps": len(p.steps)}
        if include_steps:
            d["step_list"] = [{"index": k, "kind": x.kind, "title": untrusted.wrap(x.title(), "step", 300),
                               "label": untrusted.wrap(x.label, "label", 300)} for k, x in enumerate(p.steps)]
        out.append(d)
    return {"programs": out}


def _run_plan(ctx: Ctx, program_name: str, mode: str, collisions: bool):
    api = _api()
    st: PlanState = ctx.state
    s = st.session
    try:
        with _heavy(ctx):
            res = s.plan_program(program_name, mode=mode, collisions=bool(collisions), cancel=ctx.cancel)
    except api.ApiError as e:
        raise _refuse(e)
    if ctx.cancel.is_set():                             # a late result of a call that was already answered
        s._last = None
        raise ToolError("CANCELLED", "planning was cancelled")
    st.last = {"program": program_name, "mode": mode, "collisions": bool(collisions), "result": res,
               "station_hash": st.station_key()}
    return res


def _plan_reply(res, name: str, mode: str, collisions: bool) -> Reply:
    """The reply for a finished plan; the plan's typed record decides ok. Shared by plan_run and the plan_start job."""
    from lithocam.diagnostics import records as R
    ex = res.expansion
    counts: Dict[str, int] = {}
    try:
        for r in R.from_expansion(ex, _versions()):
            counts[r["code"]] = counts.get(r["code"], 0) + int(r.get("count") or 1)
    except Exception:                                    # the plan result stands; say the records were not read
        counts = {"DIAGNOSTICS_UNAVAILABLE": 1}
    errors = [i for i in res.issues if getattr(i, "severity", "") == "error"]
    data = _plain({"program": untrusted.wrap(name, "name", 200), "mode": mode, "collisions": bool(collisions),
                   "collision_path": res.collision, "ok": bool(res.ok), "samples": res.samples,
                   "unreachable": res.unreachable, "max_joint_step_deg": res.max_joint_step_deg,
                   "error_count": len(res.errors), "plan_key": str(getattr(ex, "key", "")),
                   "issues": [_issue(i) for i in res.issues[:50]], "issues_total": len(res.issues),
                   "diagnostic_counts": dict(sorted(counts.items())), "summary": res.summary(),
                   "postable": bool(res.ok) and mode == "prove",
                   "posting_note": "Posting also needs the cable allowance and the post gates; use post_preview."})
    if res.ok:
        return Reply(True, "OK", data)
    code = (errors[0].code if errors else None) or ("UNREACHABLE_SAMPLES" if res.unreachable else "PLAN_NOT_OK")
    return Reply(False, str(code), data, "plan is not ok: " + res.summary())


def plan_run(ctx: Ctx, program: str, mode: str, collisions: bool) -> Reply:
    """Plan a program, synchronously and bounded by the server's plan timeout. mode 'prove' (the only mode that can post) or
    'inspect' (keeps and marks failing samples; never postable). collisions true plans with Tesseract. The plan's typed
    record decides: ok is true only when the plan has no error and no unreachable or colliding sample."""
    st: PlanState = ctx.state
    name = _program(st, program)
    if mode not in ("prove", "inspect"):
        raise ToolError("BAD_MODE", "mode must be 'prove' or 'inspect' (got {!r})".format(str(mode)[:40]))
    res = _run_plan(ctx, name, mode, collisions)
    return _plan_reply(res, name, mode, collisions)


def plan_marks(ctx: Ctx, program: str, collisions: bool, limit: int = 50, offset: int = 0) -> Reply:
    """The marks of an INSPECT plan: every failing sample, move and step with its typed cause. Uses the last INSPECT plan of this
    program when the station is unchanged, else plans in inspect mode first."""
    from lithocam.studio import inspect_mode
    st: PlanState = ctx.state
    name = _program(st, program)
    lim = max(1, min(int(limit), MARKS_LIMIT))
    off = max(0, int(offset))
    last = st.last
    if not (last and last["mode"] == "inspect" and last["program"] == name and last["collisions"] == bool(collisions)
            and last["station_hash"] == st.station_key()):
        _run_plan(ctx, name, "inspect", collisions)
        last = st.last
    ex = last["result"].expansion
    marks = list(ex.inspect or [])
    out = []
    for m in marks[off:off + lim]:
        d = dict(m)
        for k in ("message", "text", "label", "name", "tool"):
            if isinstance(d.get(k), str):
                d[k] = untrusted.wrap(d[k], "mark", 400)
        out.append(d)
    return Reply(True, "OK", _plain({"program": untrusted.wrap(name, "name", 200), "collisions": bool(collisions),
                                     "total": len(marks), "offset": off, "returned": len(out),
                                     "summary_by_code": inspect_mode.summary(marks), "marks": out,
                                     "plan_ok": bool(last["result"].ok),
                                     "note": "An INSPECT plan is never postable (POST_REFUSED_INSPECT_MODE)."}))


def diagnostics_explain(ctx: Ctx, source: str = "last", worst: int = 3) -> dict:
    """A plain-text summary of diagnostic records by code: the last plan ('last'), or a result file, record or bundle in
    the workspace (.lcr.npz, .json, .jsonl, .zip)."""
    from lithocam.diagnostics import explain, records as R
    st: PlanState = ctx.state
    w = max(1, min(int(worst), 10))
    if source == "last":
        if not st.last:
            raise ToolError("NO_PLAN", "no plan has been run: call plan_run first, or give a file in the workspace")
        recs = R.from_expansion(st.last["result"].expansion, _versions())
    elif source in st.job_results:                       # a plan_start job id
        recs = R.from_expansion(st.job_results[source].expansion, _versions())
    else:
        f = ctx.workspace.resolve(source)
        if not f.is_file():
            raise ToolError("NOT_FOUND", "no file at {}".format(ctx.workspace.rel(f)))
        try:
            recs = explain.load(f)
        except Exception as e:
            raise ToolError("BAD_DIAGNOSTICS_FILE", "cannot read {}: {}".format(ctx.workspace.rel(f), e))
    counts: Dict[str, int] = {}
    for r in recs:
        counts[r["code"]] = counts.get(r["code"], 0) + int(r.get("count") or 1)
    return _plain({"records": len(recs), "codes": dict(sorted(counts.items())),
                   "text": untrusted.wrap(explain.summary(recs, w), "diagnostics", 20000)})


def _current_plan(ctx: Ctx, name: str, collisions: bool) -> dict:
    """The PROVE plan of this program for the station as it is (planned now when there is none): what a post uses."""
    st: PlanState = ctx.state
    last = st.last
    if last and last["program"] == name and last["mode"] == "prove" and last["collisions"] == bool(collisions) \
            and last["station_hash"] == st.station_key():
        return last
    _run_plan(ctx, name, "prove", collisions)
    return st.last


def _post_text(ctx: Ctx, name: str, dialect: str, last: dict, collisions: bool, allow_no_collisions: bool) -> str:
    """Program text through the post gate (Session.post: program.gate_records, write_checked) for exactly the plan
    `last`. No gate is bypassed; allow_no_collisions is the API's own recorded choice (written into the program header)."""
    api = _api()
    st: PlanState = ctx.state
    try:
        with _heavy(ctx):
            return st.session.post(name, dialect, result=last["result"], collisions=bool(collisions),
                                   allow_no_collisions=bool(allow_no_collisions))
    except api.ApiError as e:
        raise ToolError(_code_from(str(e), "POST_REFUSED"), str(e))


def post_preview(ctx: Ctx, program: str, collisions: bool, dialect: str = "", allow_no_collisions: bool = False) -> Reply:
    """Program text for the robot controller through the post gate: returned as text with its sha256 and the plan key, never
    written to a file. The gate can refuse (cable allowance, errors, unreachable samples, plan without collision checks): then
    the reply is an error with the gate's text. allow_no_collisions (default false) is an explicit choice that lets a plan made
    without collision checks through; the post writes it into the program header and the audit log records it."""
    st: PlanState = ctx.state
    _need_session(st)
    name = _program(st, program)
    if ctx.cancel.is_set():
        raise ToolError("CANCELLED", "cancelled")
    last = _current_plan(ctx, name, collisions)
    text = _post_text(ctx, name, dialect, last, collisions, allow_no_collisions)
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    key = str(getattr(last["result"].expansion, "key", ""))
    st.previews[sha] = {"program": name, "dialect": dialect, "collisions": bool(collisions), "plan_key": key,
                        "allow_no_collisions": bool(allow_no_collisions)}
    while len(st.previews) > 50:
        st.previews.pop(next(iter(st.previews)))
    shown = untrusted.clean(text, PREVIEW_CAP)
    return Reply(True, "OK", {"program": untrusted.wrap(name, "name", 200), "dialect": dialect or "(robot's own)",
                              "lines": text.count("\n") + 1, "sha256": sha, "plan_key": key, "written_to_disk": False,
                              "allow_no_collisions": bool(allow_no_collisions),
                              "text_changed_by_wrapper": shown != text,
                              "text": "{}\n{}\n{}".format(untrusted.OPEN + " program_text>>", shown, untrusted.CLOSE)})


# ---------------------------------------------------------------- resources
def _station_tree(ctx: Ctx) -> str:
    st: PlanState = ctx.state
    d = summary_data(st)
    d["program_steps"] = program_list(ctx, include_steps=True)["programs"]
    return json.dumps(d, default=str, indent=1)


def _programs(ctx: Ctx) -> str:
    return json.dumps(program_list(ctx), default=str, indent=1)


def _last_plan(ctx: Ctx) -> str:
    st: PlanState = ctx.state
    last = st.last
    if not last:
        return json.dumps({"last_plan": None, "note": "no plan has been run in this session"})
    res = last["result"]
    return json.dumps(_plain({"program": untrusted.wrap(last["program"], "name", 200), "mode": last["mode"],
                              "collisions": last["collisions"], "ok": bool(res.ok), "summary": res.summary(),
                              "unreachable": res.unreachable, "error_count": len(res.errors),
                              "station_unchanged_since": last["station_hash"] == st.station_key()}), indent=1)


def _guide(ctx: Ctx) -> str:
    return (Path(__file__).parent / "authoring_guide.md").read_text(encoding="utf-8")


def _errors_doc_path() -> Optional[Path]:
    here = Path(__file__).resolve()
    for up in range(3, 8):
        p = here.parents[up] / "docs" / "ERRORS.md"
        if p.is_file():
            return p
    return None


def _errors(ctx: Ctx) -> str:
    p = _errors_doc_path()
    return p.read_text(encoding="utf-8") if p else "docs/ERRORS.md not found"


# ---------------------------------------------------------------- the server spec
def make_spec(plan_timeout_s: float = 300.0) -> ServerSpec:
    t = plan_timeout_s
    tools = [
        ToolDef("session_open", Tier.READ, session_open.__doc__, session_open, 120.0),
        ToolDef("session_new", Tier.PLAN, session_new.__doc__, session_new, 30.0),
        ToolDef("station_summary", Tier.READ, station_summary.__doc__, station_summary, 30.0),
        ToolDef("program_list", Tier.READ, program_list.__doc__, program_list, 30.0),
        ToolDef("plan_run", Tier.PLAN, plan_run.__doc__, plan_run, t),
        ToolDef("plan_marks", Tier.PLAN, plan_marks.__doc__, plan_marks, t),
        ToolDef("diagnostics_explain", Tier.READ, diagnostics_explain.__doc__, diagnostics_explain, 60.0),
        ToolDef("post_preview", Tier.PLAN, post_preview.__doc__, post_preview, t),
    ]
    from . import jobtools as J
    tools += [
        ToolDef("plan_start", Tier.PLAN, J.plan_start.__doc__, J.plan_start, 60.0),
        ToolDef("closure_start", Tier.PLAN, J.closure_start.__doc__, J.closure_start, 60.0),
        ToolDef("stock_start", Tier.PLAN, J.stock_start.__doc__, J.stock_start, 60.0),
        ToolDef("job_status", Tier.READ, J.job_status.__doc__, J.job_status, 30.0),
        ToolDef("job_cancel", Tier.PLAN, J.job_cancel.__doc__, J.job_cancel, 30.0),
        ToolDef("plan_prove_diff", Tier.PLAN, J.plan_prove_diff.__doc__, J.plan_prove_diff, t),
        ToolDef("diagnostics_bundle", Tier.PLAN, J.diagnostics_bundle.__doc__, J.diagnostics_bundle, 120.0),
        ToolDef("load_check", Tier.READ, J.load_check.__doc__, J.load_check, 60.0),
        ToolDef("cable_report", Tier.READ, J.cable_report.__doc__, J.cable_report, 60.0),
    ]
    from . import writetools as W
    tools += [
        ToolDef("station_versions", Tier.READ, W.station_versions.__doc__, W.station_versions, 60.0),
        ToolDef("station_set", Tier.WRITE, W.station_set.__doc__, W.station_set, 120.0),
        ToolDef("station_reopen", Tier.WRITE, W.station_reopen.__doc__, W.station_reopen, 120.0),
        ToolDef("post_write", Tier.POST, W.post_write.__doc__, W.post_write, t),
    ]
    res = [ResourceDef("lithocam://station/tree", "station_tree", "The open station: summary and every program's steps.",
                       _station_tree, "application/json"),
           ResourceDef("lithocam://programs", "program_list", "The programs of the open station.", _programs,
                       "application/json"),
           ResourceDef("lithocam://plan/last", "last_plan", "Summary of the last plan run in this session.", _last_plan,
                       "application/json"),
           ResourceDef("lithocam://guide/authoring", "authoring_guide",
                       "How to plan, read marks and what the rules are.", _guide, "text/markdown")]
    if _errors_doc_path():
        res.append(ResourceDef("lithocam://docs/errors", "errors_catalogue", "docs/ERRORS.md: the diagnostic codes.",
                               _errors, "text/markdown"))
    instr = ("lithocam-plan: open a station, plan a program and read why a plan fails. Simulation and program text only; "
             "this server cannot move a robot. Read lithocam://guide/authoring first. " + untrusted.NOTICE)
    return ServerSpec("lithocam-plan", instr, tools, res)
