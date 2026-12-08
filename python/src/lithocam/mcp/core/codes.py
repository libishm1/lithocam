# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The one registry of the codes the lithocam MCP servers return themselves (not planner diagnostics: those are
lithocam.diagnostics.codes). Every code a server returns must be here, and every code here must be in docs/ERRORS.md
(section 9); python/tests/test_diagnostics_catalogue.py checks both, and scans the mcp sources for a code that is in
neither. Add the code here and its row to docs/ERRORS.md when you add a code."""
from __future__ import annotations

from typing import Dict, Iterable, List

# family -> [codes]; the text for each is in docs/ERRORS.md
FAMILIES: Dict[str, List[str]] = {
    "server": ["OK", "INTERNAL_ERROR", "TIMEOUT", "CANCELLED", "PATH_REFUSED", "RESULT_TOO_LARGE", "RESOURCE_FAILED",
               "BUSY"],
    "session": ["LITHOCAM_UNAVAILABLE", "NO_SESSION", "NO_PROGRAM", "NO_PLAN", "NO_STOCK", "NOT_FOUND",
                "BAD_STATION_FILE", "BAD_DIAGNOSTICS_FILE", "BAD_MODE", "BAD_ROUNDS", "BAD_CELL", "BAD_OUT",
                "OUT_EXISTS", "BUNDLE_FAILED"],
    "plan": ["API_REFUSED", "POST_REFUSED", "UNREACHABLE_SAMPLES", "PLAN_NOT_OK", "CLOSURE_UNKNOWN",
             "DIAGNOSTICS_UNAVAILABLE"],
    "job": ["UNKNOWN_JOB", "JOB_FAILED", "JOB_CANCELLED", "JOB_BAD_RESULT"],
    "check": ["LOAD_REFUSED", "LOAD_NOT_CHECKED", "CABLE_NOT_COMPUTED"],
    "write": ["STATION_KEY_MISMATCH", "BAD_CHANGES", "BAD_FIELD", "BAD_VALUE", "NO_VERSION", "VERSION_EXISTS"],
    "post": ["SHA_NOT_PREVIEWED", "SHA_MISMATCH", "STALE_PLAN_KEY", "POST_WRITE_FAILED"],
}
# job states (job_status `state`), in the order a job passes through them
STATES = ["queued", "running", "succeeded", "failed", "cancelled"]
# names in the mcp sources that are upper-case strings but not reply codes (tier names)
NOT_CODES = ["READ", "PLAN", "WRITE", "POST", "UI", "CELL_READ",
             "DIR",                               # the argparse metavar of --read-allow
             "LITHOCAM_MCP_POST_ENABLE"]          # the environment variable that enables post_write (ERRORS.md section 9)


def all_codes() -> Dict[str, str]:
    """{code: family} of every reply code of the MCP servers."""
    return {c: fam for fam, cs in FAMILIES.items() for c in cs}


def undocumented(have: Iterable[str]) -> List[str]:
    """Codes and job states that the set `have` (the names ticked in docs/ERRORS.md) does not list."""
    have = set(have)
    return sorted([c for c in all_codes() if c not in have] + [s for s in STATES if s not in have])


def unregistered(found: Iterable[str], planner: Iterable[str] = ()) -> List[str]:
    """Names in `found` (upper-case strings of the mcp sources) that are neither a registered code, a planner code
    (`planner`: lithocam.diagnostics.codes.all_codes and its issue names, passed through unchanged) nor a tier name."""
    ok = set(all_codes()) | set(NOT_CODES) | set(planner)
    return sorted(set(n for n in found if n not in ok))
