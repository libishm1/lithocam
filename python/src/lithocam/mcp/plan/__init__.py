# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam-plan, the first lithocam MCP server (M1): READ and PLAN tools over the Session API.

    python -m lithocam.mcp.plan --workspace DIR [--read-only] [--read-allow DIR ...] [--plan-timeout SECONDS]
                                [--allow-write] [--allow-post]

Transport: stdio only. No code-execution tool, no network socket. WRITE and POST tools exist only behind their flags;
post_write also needs LITHOCAM_MCP_POST_ENABLE=1 (see post_enabled)."""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

from ..core import App, PathRefused, Workspace, require_mcp, tiers_from_flags
from .tools import PlanState, make_spec


POST_ENV = "LITHOCAM_MCP_POST_ENABLE"


def post_enabled(allow_post: bool, env=None) -> bool:
    """post_write is listed only with --allow-post AND LITHOCAM_MCP_POST_ENABLE=1 in the server's environment. Set the
    variable only after the owner has reviewed the post safety tests (tests/test_mcp_write.py) on Windows and Linux."""
    env = os.environ if env is None else env
    return bool(allow_post) and str(env.get(POST_ENV, "")).strip() == "1"


def build_app(workspace, read_only: bool = False, read_allow=(), plan_timeout_s: float = 300.0,
              allow_write: bool = False, allow_post: bool = False, env=None) -> App:
    tiers = tiers_from_flags(read_only=read_only, allow_write=allow_write,
                             allow_post=post_enabled(allow_post, env) and not read_only)
    if allow_post and read_only:
        raise ValueError("--read-only cannot be combined with --allow-write, --allow-post or --allow-ui")
    ws = Workspace(workspace, read_allow)
    state = PlanState(plan_timeout_s)
    state.workspace = ws
    return App(make_spec(plan_timeout_s), tiers, ws, state)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lithocam.mcp.plan", description=__doc__.split("\n\n")[0])
    ap.add_argument("--workspace", required=True, help="folder the server reads and writes in")
    ap.add_argument("--read-only", action="store_true", help="READ tier only: no planning tool is listed")
    ap.add_argument("--read-allow", action="append", default=[], metavar="DIR",
                    help="extra folder for read-only inputs (meshes, tool libraries); repeatable")
    ap.add_argument("--plan-timeout", type=float, default=300.0, help="seconds a plan call may take (default 300)")
    ap.add_argument("--allow-write", action="store_true",
                    help="WRITE tier: station_set and station_reopen (numbered station files, never overwritten)")
    ap.add_argument("--allow-post", action="store_true",
                    help="POST tier: post_write into <workspace>/posted/; also needs {}=1 in the environment, to be set "
                    "only after the owner reviewed the post safety tests".format(POST_ENV))
    a = ap.parse_args(argv)
    try:
        require_mcp()
        app = build_app(a.workspace, a.read_only, a.read_allow, a.plan_timeout, a.allow_write, a.allow_post)
        if a.allow_post and not post_enabled(True):
            print("lithocam-plan: --allow-post given but {}=1 is not set: post_write is not listed".format(POST_ENV),
                  file=sys.stderr)
    except (RuntimeError, PathRefused, ValueError) as e:
        print("lithocam-plan: {}".format(e), file=sys.stderr)
        return 2
    warm_imports()
    app.run_stdio()
    return 0


def warm_imports() -> None:
    """Import the planning modules on the main thread before the session worker thread uses them: importing numpy's
    extension modules first from a worker thread hung under the stdio server on Windows. A failed import is not an
    error here; the tool that needs the module reports LITHOCAM_UNAVAILABLE."""
    try:
        from lithocam.diagnostics import codes, explain, records  # noqa: F401
        from lithocam.studio import api, cell_limits, inspect_mode, program  # noqa: F401
    except ImportError as e:
        print("lithocam-plan: planning core not importable: {}".format(e), file=sys.stderr)
