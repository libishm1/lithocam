# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""INSPECT mode: plan and simulate the whole path and mark what fails, never post it (owner plan 2026-12-02, O83).

Two modes, one planner, the same checks:

  prove     (default, the only mode that posts) today's behaviour: an unproven sample is refused and never posted.
  inspect   preview and debugging. The program is planned with the same checks. Every sample that fails a check
            is KEPT and marked with a typed cause (Expansion.inspect, one dict per mark): the samples not ok stay
            in the path (segment and sample index, TCP in the robot base frame); the cut samples the planner
            leaves out of the path, the refused links and the step errors are kept as marks with their position
            (part frame) and cause. The post gate refuses the plan (POST_REFUSED_INSPECT_MODE).

A mark: {"code", "kind", "step", "setup", "segment", "sample", "in_path", "frame", "xyz_mm", "feed", "body",
"obstacle", "depth_mm", "gap_mm", "clearance_mm", "count", "message"} (None when not known; step and setup 1-based).
kinds: "sample" (a sample not ok, in the path), "unreachable_cause" (the O71 cause of a roughing sample not ok, with
body, gap and clearance), "left_out" (a cut sample the planner left out of the path), "link" (a refused link, with
the body pair and depth), "left_out_count" (the left-out samples of a finishing statue step by cause, no positions)
and "error" (a step error).

The stone model in INSPECT. PROVE credits only the roughing cuts the plan posts (studio.stock_guard.swept_of). An
INSPECT plan of a roughing program records its roughing with the kept failing cuts counted as planned: the left-out
cut samples join the "posted" pieces of their setup, and the record carries "mode": "inspect". That record goes to
INSPECT_ROUGH_STATE only. While an INSPECT plan runs, the finishing steps read the INSPECT records over the PROVE
ones (stock_guard.ROUGH_STATE); afterwards ROUGH_STATE is restored as it was, so an INSPECT record never feeds a
PROVE plan. A result file with an INSPECT record registers it in INSPECT_ROUGH_STATE, never in ROUGH_STATE.

Switching to PROVE plans again (Session.plan_program(mode="prove")); prove_diff lists the samples PROVE removes."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
from typing import Dict, List, Optional

import numpy as np

PROVE = "prove"
INSPECT = "inspect"
MODES = (PROVE, INSPECT)
REFUSAL = "POST_REFUSED_INSPECT_MODE"
KEY_SUFFIX = ":inspect"            # an INSPECT plan's key never equals a station key (studio.program.station_key)

# the roughing records of INSPECT plans, by program name; never read by a PROVE plan
INSPECT_ROUGH_STATE: Dict[str, dict] = {}


def check_mode(mode: str) -> str:
    m = str(mode or PROVE).lower()
    if m not in MODES:
        raise ValueError("mode must be one of {} (got '{}')".format(", ".join(MODES), mode))
    return m


def refusal_text(what: str = "this plan") -> str:
    return ("not posted ({}): {} was planned in INSPECT mode, which keeps failing samples in the path and posts "
            "nothing. Plan it again with mode='prove' (Session.plan_program(..., mode='prove')), then post".format(
                REFUSAL, what))


def is_inspect(ex) -> bool:
    return getattr(ex, "mode", PROVE) == INSPECT


# ------------------------------------------------------------------------------------------------ the stone model
@contextlib.contextmanager
def rough_state_for_inspect():
    """While an INSPECT plan runs: the INSPECT roughing records over the PROVE ones in stock_guard.ROUGH_STATE.
    On exit ROUGH_STATE is restored to what it was, also after an exception."""
    from . import stock_guard as SG
    saved = dict(SG.ROUGH_STATE)
    SG.ROUGH_STATE.update(INSPECT_ROUGH_STATE)
    try:
        yield
    finally:
        SG.ROUGH_STATE.clear()
        SG.ROUGH_STATE.update(saved)


def inspect_record(rec: Optional[dict]) -> Optional[dict]:
    """The roughing record of an INSPECT plan: the kept failing cuts counted as planned. Per setup the left-out cut
    samples ("left", [x, y, z, cause]) join the "posted" pieces as one-point pieces (as statue_ops.rough_posted
    writes a lone sample), so the stone model credits their stone. The counts stay as planned (a report), the
    record says "mode": "inspect" and "kept_as_planned" (samples per setup)."""
    if not isinstance(rec, dict):
        return rec
    out = copy.deepcopy(rec)
    out["mode"] = INSPECT
    kept = {}
    for su, c in (out.get("cuts") or {}).items():
        # rows that studio.statue_ops.rough_cut_report adds as ledger only (LEDGER_ROW: beyond the reach, O71 drops,
        # joint jumps) are causes of samples this mode did not credit before; they stay uncredited
        left = [a for a in (c.get("left") or []) if len(a) >= 3 and not (len(a) > 4 and a[4] == "ledger")]
        c["posted"] = list(c.get("posted") or []) + [[round(float(v), 6) for v in a[:3]] * 2 for a in left]
        kept[str(su)] = len(left)
    out["kept_as_planned"] = kept
    if out.get("cuts") is not None:
        out["cuts_sha"] = hashlib.sha1(json.dumps(out["cuts"], sort_keys=True, default=str).encode()).hexdigest()
    return out


# ------------------------------------------------------------------------------------------------ the marks
def _mark(code, kind, message, **kw) -> dict:
    m = {"code": str(code), "kind": kind, "step": None, "setup": None, "segment": None, "sample": None,
         "in_path": False, "frame": None, "xyz_mm": None, "feed": None, "body": None, "obstacle": None,
         "depth_mm": None, "gap_mm": None, "clearance_mm": None, "count": 1, "message": str(message)}
    m.update({k: v for k, v in kw.items() if v is not None})
    return m


def _f(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def marks(ex) -> List[dict]:
    """Every failing sample, move and step of an expansion, typed (module text). Reads what the planner recorded;
    adds no check."""
    from ..diagnostics import codes as C
    import re
    out: List[dict] = []
    for si, s in enumerate(getattr(ex, "segments", None) or []):
        ok = np.asarray(s.ok, bool)
        feed = np.asarray(s.feed, bool) if len(getattr(s, "feed", ())) == len(ok) else np.zeros(len(ok), bool)
        tcp = np.asarray(s.tcp, float)
        for j in np.nonzero(~ok)[0]:
            out.append(_mark("SAMPLE_NOT_OK", "sample", "step {}: {} sample {} not reached or in collision".format(
                s.step + 1, s.label or "segment", int(j)), step=int(s.step) + 1, segment=si, sample=int(j),
                in_path=True, frame="base", feed=bool(feed[j]),
                xyz_mm=[round(float(v) * 1000.0, 3) for v in tcp[j][:3]] if len(tcp) > j else None))
    rr = getattr(ex, "rough_record", None) if isinstance(getattr(ex, "rough_record", None), dict) else {}
    for su, rep in sorted(((rr.get("unreachable_causes") or {}).get("setups") or {}).items()):
        for r in rep.get("rows") or []:
            gap, need = (_f(r[5]) if len(r) > 5 else None), (_f(r[6]) if len(r) > 6 else None)
            out.append(_mark(C.cause_code(str(r[3])), "unreachable_cause",
                             "setup {}: roughing sample not reached, cause {}".format(int(su) + 1, r[3]),
                             setup=int(su) + 1, in_path=True, frame="part", xyz_mm=[_f(v) for v in r[:3]],
                             feed=True, body=str(r[4]) if len(r) > 4 else None, obstacle="stone", gap_mm=gap,
                             clearance_mm=need,
                             depth_mm=None if gap is None or need is None else round(need - gap, 3)))
    for su, c in sorted((rr.get("cuts") or {}).items()):
        for k, a in enumerate(c.get("left") or []):
            if len(a) < 3 or (len(a) > 4 and a[4] == "ledger"):   # ledger rows: marked as unreachable/beyond reach
                continue
            cause = str(a[3]) if len(a) > 3 and a[3] else "not_recorded"
            out.append(_mark(C.cause_code(cause), "left_out", "setup {}: cut sample left out of the path, cause "
                             "{}".format(int(su) + 1, cause), setup=int(su) + 1, sample=k, frame="part", feed=True,
                             xyz_mm=[_f(v) for v in a[:3]]))
    stats = getattr(ex, "stats", None) or {}
    for r in stats.get("link_refusals") or rr.get("link_refusals") or []:
        what = str(r.get("what") or "")
        con = r.get("contact") or {}
        from ..diagnostics import records as R
        code = R._fail_map().get(str(r.get("failure") or ""), "LINK_OTHER")
        st = re.search(r"\bstep (\d+)", what)
        su = re.search(r"\bsetup (\d+)", what)
        out.append(_mark(code, "link", "{}: link refused: {}".format(what or "link", r.get("reason") or
                                                                    r.get("failure") or "other"),
                         step=int(st.group(1)) if st else None, setup=int(su.group(1)) if su else None,
                         body=None if con.get("a") is None else str(con.get("a")),
                         obstacle=None if con.get("b") is None else str(con.get("b")),
                         depth_mm=_f(con.get("depth_mm")), gap_mm=_f(con.get("gap_mm")),
                         clearance_mm=_f(con.get("clearance_mm"))))
    led = getattr(ex, "left_out_causes", None)
    if isinstance(led, dict) and not rr.get("cuts"):
        for cause, n in sorted((led.get("causes") or {}).items()):
            if int(n):
                out.append(_mark(C.cause_code(cause), "left_out_count", "{} cut samples left out, cause {}".format(
                    int(n), cause), count=int(n)))
    for i in getattr(ex, "issues", None) or []:
        if i.severity == "error":
            out.append(_mark(i.code, "error", i.message, step=None if i.step is None else int(i.step) + 1,
                             value=None))
    return out


def summary(mk: List[dict]) -> Dict[str, int]:
    """{code: samples} of the marks."""
    out: Dict[str, int] = {}
    for m in mk:
        if m["kind"] == "unreachable_cause":         # the cause of a sample already counted as SAMPLE_NOT_OK
            continue
        out[m["code"]] = out.get(m["code"], 0) + int(m.get("count") or 1)
    return dict(sorted(out.items()))


def finish(ex, station_key: str) -> None:
    """Make an expansion an INSPECT plan: mode, a key no station has, the marks, the INSPECT roughing record and an
    info issue that says it is not posted."""
    from . import program
    ex.mode = INSPECT
    ex.key = (station_key or ex.key or "") + KEY_SUFFIX
    rec = inspect_record(getattr(ex, "rough_record", None))
    if rec is not None:
        ex.rough_record = rec
        if rec.get("program"):
            INSPECT_ROUGH_STATE[str(rec["program"])] = rec
    ex.inspect = marks(ex)
    n = sum(1 for m in ex.inspect if m["kind"] != "unreachable_cause")
    text = "INSPECT plan: {} failing samples, moves or steps kept and marked ({}); not posted".format(
        n, ", ".join("{} {}".format(k, v) for k, v in summary(ex.inspect).items()) or "none")
    ex.typed_issues.append(program.Issue("POST_REFUSED_INSPECT_MODE", "info", None, text))


# ------------------------------------------------------------------------------------------------ PROVE diff
def _key(step, xyz) -> tuple:
    return (step, tuple(round(float(v), 2) for v in xyz))


def prove_diff(ex_inspect, ex_prove) -> Dict[str, object]:
    """The samples PROVE removes from an INSPECT plan of the same program: every INSPECT sample (in the path or a
    kept mark with a position) that PROVE does not post as a reached sample at the same place (step and TCP, robot
    base frame, 0.01 mm; a left-out mark in the part frame is never in PROVE's path). Returns {"removed": [marks],
    "by_code": {code: n}, "inspect_samples", "prove_ok_samples", "prove_posts" (PROVE has no error and no sample
    not ok)}."""
    if not is_inspect(ex_inspect):
        raise ValueError("prove_diff: the first plan is not an INSPECT plan")
    if is_inspect(ex_prove):
        raise ValueError("prove_diff: the second plan is an INSPECT plan, not a PROVE one")
    posted = set()
    for s in ex_prove.segments:
        ok = np.asarray(s.ok, bool)
        for j in np.nonzero(ok)[0]:
            posted.add(_key(int(s.step) + 1, np.asarray(s.tcp[j][:3], float) * 1000.0))
    removed: List[dict] = []
    n_ins = 0
    for si, s in enumerate(ex_inspect.segments):
        for j in range(len(s.ok)):
            n_ins += 1
            if _key(int(s.step) + 1, np.asarray(s.tcp[j][:3], float) * 1000.0) not in posted:
                m = next((x for x in ex_inspect.inspect if x["kind"] == "sample" and x["segment"] == si and
                          x["sample"] == j), None)
                removed.append(m or _mark("SAMPLE_NOT_IN_PROVE", "sample", "step {}: sample {} of {} not in the "
                                          "PROVE plan".format(int(s.step) + 1, j, s.label), step=int(s.step) + 1,
                                          segment=si, sample=j, in_path=True, frame="base",
                                          xyz_mm=[round(float(v) * 1000.0, 3) for v in s.tcp[j][:3]]))
    removed += [m for m in ex_inspect.inspect if m["kind"] in ("left_out", "left_out_count", "link")]
    by: Dict[str, int] = {}
    for m in removed:
        by[m["code"]] = by.get(m["code"], 0) + int(m.get("count") or 1)
    return {"removed": removed, "by_code": dict(sorted(by.items())), "inspect_samples": n_ins,
            "prove_ok_samples": len(posted), "prove_posts": not ex_prove.has_errors and not ex_prove.unreachable}
