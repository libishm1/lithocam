# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Planner diagnostics for agents and people (2026-12-02): stable codes, JSON-lines records, a debug bundle.

  codes       the stable codes (docs/ERRORS.md is their catalogue)
  records     diagnostic records from what the planner already returns (an Expansion, a result file header,
              Expansion.stats["link_refusals"], the cause ledger, the roughing record); JSON-lines in and out
  redact      the privacy pass (absolute local paths, user and host names)
  bundle      one zip that reproduces and explains one failure offline
  explain     a plain-text summary grouped by code

    python -m lithocam.diagnostics write   RESULT.lcr.npz|RECORD.json -o diag.jsonl
    python -m lithocam.diagnostics bundle  RUN_DIR|RESULT.lcr.npz|RECORD.json -o bundle.zip
    python -m lithocam.diagnostics explain bundle.zip|diag.jsonl|RESULT.lcr.npz
    python -m lithocam.diagnostics codes

The package reads; it adds no check and changes no plan. Schema: docs/diagnostics.schema.json."""
from .records import SCHEMA_VERSION, from_any, from_expansion, from_header, read_jsonl, versions, write_jsonl  # noqa: F401
