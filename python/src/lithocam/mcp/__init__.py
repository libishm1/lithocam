# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam MCP servers (Model Context Protocol), simulation and program text only: no server here moves a robot.

  core   shared by every server: tiers, untrusted-text wrapper, workspace path rules, session worker, audit log,
         the tool envelope and the stdio server builder
  plan   `python -m lithocam.mcp.plan --workspace DIR`: open a station, plan, read marks, explain, preview a post

The official MCP Python SDK is an optional extra: pip install "lithocam[mcp]". This package imports without it;
only building a server needs it. Plan: PLAN_LITHOCAM_MCP.md (lithocam_office/plans)."""
