# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The stable diagnostic codes, derived from the typed outcomes the planner already has (2026-12-02).

Every code is a fixed function of a name in the code; none is invented here:

  LINK_<LinkStatus name>      linkplan.LinkStatus (the FAIL_* strings), EXACT_SOLUTION excepted
  CAUSE_<cause>               studio.causes.CAUSES (the first cause of a left-out cut sample)
  CELL_<flag>                 studio.cell_limits.WARNINGS (cell data warnings, the roughing and cable post gates)
  <ISSUE CODE>                program.Issue codes (GEN_FAILED, CHORD_GOUGE, ...) and stockscan refusal codes
  ROUGH_<count>               a non-zero count of the roughing record (studio.stock_guard.record_rough)
  CHECK_<verdict kind>        planning.checkers.KIND_* (the typed verdict of a checker)

docs/ERRORS.md lists every one with its meaning, the check that produces it, its fields and the next step;
tests/test_diagnostics_catalogue.py fails when a name exists in the code and not in ERRORS.md. `discover()` reads
the names from the modules and the sources, so a new FAIL_*, cause, flag or issue code shows up without an edit
here."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

PKG = Path(__file__).resolve().parents[1]

# the roughing record counts that make a finishing step refuse (stock_guard.rough_refusal) and the reports beside them
ROUGH_COUNTS = {"unreachable": "ROUGH_UNREACHABLE", "errors": "ROUGH_ERRORS", "left_out": "ROUGH_LEFT_OUT",
                "left_out_unknown": "ROUGH_LEFT_OUT_UNKNOWN", "trimmed_moves": "ROUGH_TRIMMED_MOVES",
                "drop": "ROUGH_DROP", "rest_rough": "ROUGH_REST", "rest_beyond": "ROUGH_REST_BEYOND_REACH"}
# cell flags that refuse posting (cell_limits.post_refusal, stock_guard.rough_refusal); the others warn
CELL_ERRORS = ("cable_not_entered", "table_turn_not_checked", "torsion_not_entered", "rough_not_checked",
               "rough_left_out")
# issue codes whose severity is fixed by the code (the rest carry the severity of the issue row)
UNTYPED = ("ERROR", "WARNING")

NEXT = {
    "LINK": "read pair/depth_mm/clearance_mm and tried: an end in collision is a posture or clearance question "
            "(the other postures in tried); TIMEOUT/ITERS_LIMIT is a budget question (stats tier3 stops)",
    "CAUSE": "group by setup and cause; the cause names the first check that stops the sample (studio.causes); "
             "fix that check's input, never the order",
    "CELL": "enter the named cell data (docs/STATUE_MILLING.md, lc_check fix) or plan the roughing program first",
    "ISSUE": "open the step named by step; the message carries value and limit",
    "ROUGH": "the roughing left stone the model does not hold: replan the roughing until these counts are 0",
    "CHECK": "the verdict names the pair; read depth_mm against clearance_mm",
}


def family(code: str) -> str:
    for f in ("LINK", "CAUSE", "CELL", "ROUGH", "CHECK"):
        if code.startswith(f + "_"):
            return f
    return "ISSUE"


def link_code(status_name: str) -> str:
    return "LINK_" + status_name


def cause_code(cause: str) -> str:
    return "CAUSE_" + cause.upper()


def cell_code(flag: str) -> str:
    return "CELL_" + flag.upper()


def check_code(kind: str) -> str:
    return "CHECK_" + re.sub(r"\W+", "_", kind).upper()


def _src(rel: str) -> str:
    try:
        return (PKG / rel).read_text(encoding="utf-8")
    except OSError:
        return ""


def discover() -> Dict[str, List[str]]:
    """The raw names as the code has them today, per family: link statuses and FAIL_* values, causes, cell flags,
    issue codes, roughing record keys, checker verdict kinds, contact sources and tier-3 search stops."""
    from .. import linkplan
    from ..planning import checkers
    from ..studio import causes, cell_limits
    out: Dict[str, List[str]] = {}
    out["link_status"] = [s.name for s in linkplan.LinkStatus]
    out["fail"] = [str(getattr(linkplan, n)) for n in dir(linkplan) if n.startswith("FAIL_")]
    out["cause"] = list(causes.CAUSES)
    out["cell"] = list(cell_limits.WARNINGS)
    issue = set()
    for p in PKG.rglob("*.py"):
        if "diagnostics" in p.parts:
            continue
        t = p.read_text(encoding="utf-8", errors="replace")
        issue.update(re.findall(r"\bIssue\(\"([A-Z][A-Z0-9_]+)\"", t))
        issue.update(re.findall(r"\bfail\(\w+, \"([A-Z][A-Z0-9_]+)\"", t))
        issue.update(re.findall(r"\"code\": \"([A-Z][A-Z0-9_]+)\"", t))
    out["issue"] = sorted(issue)
    sg = _src("studio/stock_guard.py")
    m = re.search(r"def record_rough\(.*?\n    return rec\n", sg, re.S)
    body = m.group(0) if m else ""
    keys = set(re.findall(r"rec\[\"(\w+)\"\]", body))
    lit = re.search(r"rec = \{(.*?)\}\n", body, re.S)
    if lit:
        keys.update(re.findall(r"\"(\w+)\":", lit.group(1)))
    keys.update(re.findall(r"rough_rec\[\"(\w+)\"\]", _src("studio/program.py")))
    out["rough_record"] = sorted(keys)
    out["check_kind"] = [str(getattr(checkers, n)) for n in dir(checkers) if n.startswith("KIND_")]
    srcs = set()
    for p in PKG.rglob("*.py"):
        if "diagnostics" in p.parts:
            continue
        srcs.update(re.findall(r"^class (\w*Guard\w*)\b", p.read_text(encoding="utf-8", errors="replace"), re.M))
    out["contact_source"] = sorted(srcs) + ["cell"]
    out["tier3_stop"] = sorted(set(re.findall(r"stats\[\"stop\"\] = \"(\w+)\"", _src("linkplan.py"))))
    return out


def all_codes() -> Dict[str, str]:
    """{diagnostic code: family} of every code the writer can emit (from discover())."""
    d = discover()
    out = {}
    for s in d["link_status"]:
        if s != "EXACT_SOLUTION":
            out[link_code(s)] = "LINK"
    for c in d["cause"]:
        out[cause_code(c)] = "CAUSE"
    for f in d["cell"]:
        out[cell_code(f)] = "CELL"
    for c in d["issue"]:
        out[c] = "ISSUE"
    for c in ROUGH_COUNTS.values():
        out[c] = "ROUGH"
    for k in d["check_kind"]:
        out[check_code(k)] = "CHECK"
    return out


def severity_of(code: str, given: str = "") -> str:
    f = family(code)
    if f == "LINK":
        return "error"
    if f == "CAUSE":
        return "error" if code == "CAUSE_ROUGH_RECORD" else "warning"
    if f == "CELL":
        return "error" if code[5:].lower() in CELL_ERRORS else "warning"
    if f == "ROUGH":
        return "warning" if code == "ROUGH_TRIMMED_MOVES" else "error"
    if f == "CHECK":
        return "error"
    if code == "ERROR":
        return "error"
    if code == "WARNING":
        return "warning"
    return given or "error"
