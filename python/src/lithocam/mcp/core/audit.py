# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Audit log: one JSONL file per server start in <workspace>/mcp_audit/. Per call: time, tool, arguments hash, result
code, duration, request id. Arguments are hashed, not stored."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path


def args_hash(args) -> str:
    blob = json.dumps(args, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, workspace_root, server: str, tiers=()):
        d = Path(workspace_root) / "mcp_audit"
        d.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        self.path = d / "audit_{}_{}_{}_{}.jsonl".format(server, stamp, os.getpid(), uuid.uuid4().hex[:6])
        self._lock = threading.Lock()
        self._write({"event": "start", "server": server, "tiers": sorted(str(getattr(t, "value", t)) for t in tiers),
                     "pid": os.getpid()})

    def _write(self, rec: dict):
        rec = dict(rec)
        rec["time"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    def call(self, request_id: str, tool: str, args, code: str, duration_s: float, extra=None):
        rec = {"event": "call", "request_id": request_id, "tool": tool, "args_sha256": args_hash(args),
               "code": code, "duration_ms": round(duration_s * 1000.0, 1)}
        if extra:
            rec["recorded"] = extra
        self._write(rec)
