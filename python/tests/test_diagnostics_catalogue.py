# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""docs/ERRORS.md stays in step with the code: every link status, FAIL string, cause, cell flag, issue code, roughing
record key, checker kind, contact source, tier-3 stop and diagnostic code that exists in the code is listed there."""
import json
import re
from pathlib import Path

import pytest

# the catalogue check imports the studio modules (linkplan, reuse), which need numpy: the no-core CI job has none
pytest.importorskip("numpy", reason="the catalogue check imports the studio modules, which need numpy")

from lithocam.diagnostics import codes as C
from lithocam.diagnostics import records as R

DOCS = Path(__file__).resolve().parents[2] / "docs"


def _ticked():
    return set(re.findall(r"`([^`]+)`", (DOCS / "ERRORS.md").read_text(encoding="utf-8")))


def test_every_name_in_code_is_in_errors_md():
    have = _ticked()
    d = C.discover()
    assert d["fail"] and d["cause"] and d["cell"] and d["issue"] and d["rough_record"] and d["check_kind"]
    missing = ["{}: {}".format(fam, n) for fam, names in d.items() for n in names if n not in have]
    assert not missing, "add to docs/ERRORS.md: " + "; ".join(missing)


def test_every_diagnostic_code_is_in_errors_md():
    have = _ticked()
    missing = sorted(c for c in C.all_codes() if c not in have)
    assert not missing, "add to docs/ERRORS.md: " + ", ".join(missing)


def test_every_link_status_and_fail_string_has_a_code():
    from lithocam import linkplan
    fm = R._fail_map()
    for s in linkplan.LinkStatus:
        if s.name != "EXACT_SOLUTION":
            assert fm[s.value] == "LINK_" + s.name
    for n in dir(linkplan):
        if n.startswith("FAIL_"):
            assert getattr(linkplan, n) in fm


def test_schema_names_every_field():
    s = json.loads((DOCS / "diagnostics.schema.json").read_text(encoding="utf-8"))
    assert set(s["required"]) == set(R.FIELDS) | {"schema"}
    assert set(s["properties"]) == set(R.FIELDS) | set(R.EXTRA)


def test_the_reuse_mismatch_code_is_in_errors_md():
    from lithocam.studio import reuse
    assert reuse.MISMATCH_CODE == "CLOSURE_REUSE_MISMATCH" and reuse.MISMATCH_CODE in _ticked()
# ---------------------------------------------------------------- the MCP servers' own codes (lithocam.mcp.core.codes)
def _ast_names(text):
    """Upper-case string constants of a Python source (not docstrings): the names a server could return as a code."""
    import ast
    tree = ast.parse(text)
    doc = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body and \
                isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant):
            doc.add(id(n.body[0].value))
    return {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and id(n) not in doc and re.fullmatch(r"[A-Z][A-Z0-9_]*", n.value)}      # any length: "OK", "ERR" count


def _mcp_files():
    """The mcp sources that use the codes: every .py under lithocam/mcp except the registry (core/codes.py) itself, which
    names every code and would make each one look used."""
    root = Path(C.PKG) / "mcp"
    reg = (root / "core" / "codes.py").resolve()
    return [p for p in root.rglob("*.py") if p.resolve() != reg]


def _mcp_names():
    out = set()
    for p in _mcp_files():
        out |= _ast_names(p.read_text(encoding="utf-8"))
    return out


def _planner_names():
    d = C.discover()
    from lithocam.studio import rough_closure
    return set(C.all_codes()) | set(d["issue"]) | set(rough_closure.END_TEXT)


def test_every_mcp_code_and_job_state_is_in_errors_md():
    from lithocam.mcp.core import codes as M
    assert len(M.all_codes()) > 30 and M.STATES
    assert M.undocumented(_ticked()) == [], "add to docs/ERRORS.md section 9: " + ", ".join(M.undocumented(_ticked()))


def test_mcp_sources_return_only_registered_codes():
    from lithocam.mcp.core import codes as M
    found = _mcp_names()
    assert {"OK", "BUSY", "TIMEOUT", "LOAD_REFUSED", "LOAD_NOT_CHECKED", "UNKNOWN_JOB"} <= found   # the scan sees real codes
    files = _mcp_files()
    assert len(files) > 5 and not [p for p in files if p.name == "codes.py"]       # the registry is not its own use
    assert M.unregistered(found, _planner_names()) == [], \
        "add to lithocam.mcp.core.codes and docs/ERRORS.md: " + ", ".join(M.unregistered(found, _planner_names()))
    # every registered code is returned somewhere (a code nothing returns is dead text)
    assert [c for c in M.all_codes() if c not in found] == []


def test_a_new_mcp_code_without_a_catalogue_entry_fails_the_checks(monkeypatch):
    """The negative case: the checks above would fail for a code added without its registry entry or docs row."""
    from lithocam.mcp.core import codes as M
    # a code in the source that is not registered
    src = 'from x import ToolError\nraise ToolError("BRAND_NEW_CODE", "text")\nx = "ok lower"\n'
    assert _ast_names(src) == {"BRAND_NEW_CODE"}
    assert M.unregistered(_mcp_names() | _ast_names(src), _planner_names()) == ["BRAND_NEW_CODE"]
    # a short code is seen as well
    short = 'from x import Reply\nERRCODE = "ERR"\nr = Reply(False, "E1")\n'
    assert _ast_names(short) == {"ERR", "E1"}
    assert M.unregistered(_mcp_names() | _ast_names(short), _planner_names()) == ["E1", "ERR"]
    # a registered code that the mcp code no longer uses is dead text, and the check sees it
    used = _mcp_names()
    assert "RESOURCE_FAILED" in used
    assert [c for c in M.all_codes() if c not in used - {"RESOURCE_FAILED"}] == ["RESOURCE_FAILED"]
    # a code registered but without its row in ERRORS.md
    monkeypatch.setitem(M.FAMILIES, "server", M.FAMILIES["server"] + ["BRAND_NEW_CODE"])
    assert M.undocumented(_ticked()) == ["BRAND_NEW_CODE"]
    # a documented code removed from the docs is found as well
    assert M.undocumented(_ticked() - {"BUSY", "running"}) == sorted(["BRAND_NEW_CODE", "BUSY", "running"])
