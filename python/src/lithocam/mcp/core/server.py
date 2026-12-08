# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The tool envelope and the stdio server builder shared by every lithocam MCP server.

Every reply is one JSON text: request_id, station_key, ok, code and data (or error). A failure sets isError and
carries its code; it never reads as success. Tools run on the session worker thread; a tool outside the enabled
tiers is not registered. Building a server needs the optional `mcp` package; importing this module does not."""
from __future__ import annotations

import asyncio
import inspect
import itertools
import json
import threading
import time
import typing
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional

from . import untrusted
from .audit import AuditLog
from .jobs import JobRunner, UnknownJob
from .paths import PathRefused, Workspace
from .tiers import Tier
from .worker import SessionWorker

MAX_REPLY_CHARS = 400_000
# the server's own reply codes: registered in core/codes.py, documented in docs/ERRORS.md section 9 (both checked by
# tests/test_diagnostics_catalogue.py)
# argument and result fields the audit log records in clear besides the arguments hash: choices that change what a
# post is, and the hashes and file names that tie a write or a post to its content (never program text)
AUDIT_ARG_KEYS = ("allow_no_collisions", "sha256", "plan_key", "expected_station_key", "mode", "collisions")
AUDIT_RESULT_KEYS = ("sha256", "plan_key", "file", "files", "version", "station_key_after", "written_to_disk")
TOO_LARGE = "RESULT_TOO_LARGE"
RESOURCE_FAILED = "RESOURCE_FAILED"


class ToolError(Exception):
    """A typed refusal or failure: `code` is stable, `message` is plain text, `data` goes with it."""

    def __init__(self, code: str, message: str, data: Optional[dict] = None):
        super().__init__(message)
        self.code, self.message, self.data = code, message, data or {}


@dataclass
class Reply:
    ok: bool
    code: str = "OK"
    data: Any = None
    message: str = ""


@dataclass
class Ctx:
    """What a tool sees on the worker thread."""
    state: Any
    cancel: threading.Event
    workspace: Workspace
    request_id: str
    jobs: Optional[JobRunner] = None


@dataclass
class ToolDef:
    name: str
    tier: Tier
    description: str
    fn: Callable[..., Any]                 # fn(ctx, **arguments) -> dict | Reply
    timeout_s: Optional[float] = 60.0


@dataclass
class ResourceDef:
    uri: str
    name: str
    description: str
    fn: Callable[[Ctx], str]               # runs on the worker thread
    mime_type: str = "text/plain"


@dataclass
class ServerSpec:
    name: str
    instructions: str
    tools: List[ToolDef]
    resources: List[ResourceDef] = field(default_factory=list)


def require_mcp():
    try:
        import mcp  # noqa: F401
        from mcp.server.fastmcp import FastMCP  # noqa: F401
    except ImportError as e:
        raise RuntimeError("the MCP Python SDK is not installed: pip install \"lithocam[mcp]\" ({})".format(e)) from None


class App:
    def __init__(self, spec: ServerSpec, tiers: FrozenSet[Tier], workspace: Workspace, state: Any):
        self.spec, self.tiers, self.workspace, self.state = spec, frozenset(tiers), workspace, state
        self.worker = SessionWorker(state)
        self.jobs = JobRunner()
        self.audit = AuditLog(workspace.root, spec.name, tiers)
        self._start = uuid.uuid4().hex[:6]
        self._n = itertools.count(1)
        self._n_lock = threading.Lock()

    # ---- helpers
    def request_id(self) -> str:
        with self._n_lock:
            return "{}-{:06d}".format(self._start, next(self._n))

    def tool_names(self) -> List[str]:
        return [t.name for t in self.spec.tools if t.tier in self.tiers]

    def _envelope(self, rid: str, key: str, rep: Reply) -> str:
        env: Dict[str, Any] = {"request_id": rid, "station_key": key, "ok": rep.ok, "code": rep.code}
        if rep.ok:
            env["data"] = rep.data
        else:
            env["error"] = {"code": rep.code, "message": rep.message}
            if rep.data:
                env["data"] = rep.data
        env["notice"] = untrusted.NOTICE
        text = json.dumps(env, default=str)
        if len(text) > MAX_REPLY_CHARS:
            env = dict(request_id=rid, station_key=key, ok=False, code=TOO_LARGE,
                       error=dict(code=TOO_LARGE, message="the reply is {} characters (limit {}); ask for less".format(
                           len(text), MAX_REPLY_CHARS)))
            text = json.dumps(env)
        return text

    def _station_key(self, state) -> str:
        fn = getattr(state, "station_key", None)
        try:
            return str(fn()) if fn else ""
        except Exception:
            return ""

    def _to_reply(self, out: Any) -> Reply:
        return out if isinstance(out, Reply) else Reply(True, "OK", out)

    def _failure(self, e: BaseException) -> Reply:
        if isinstance(e, ToolError):
            return Reply(False, e.code, e.data, untrusted.wrap(e.message, "message"))
        if isinstance(e, UnknownJob):
            return Reply(False, "UNKNOWN_JOB", None, untrusted.wrap(e.args[0], "message"))
        if isinstance(e, PathRefused):
            return Reply(False, "PATH_REFUSED", None, untrusted.wrap(str(e), "message"))
        return Reply(False, getattr(e, "code", "INTERNAL_ERROR") or "INTERNAL_ERROR", None,
                     "{}: {}".format(type(e).__name__, untrusted.wrap(str(e), "message")))

    # ---- one call
    async def call(self, td: ToolDef, kwargs: Dict[str, Any]):
        from mcp.types import CallToolResult, TextContent
        rid = self.request_id()
        t0 = time.monotonic()

        def job_fn(state, cancel):
            ctx = Ctx(state, cancel, self.workspace, rid, self.jobs)
            try:
                rep = self._to_reply(td.fn(ctx, **kwargs))
            except BaseException as e:
                rep = self._failure(e)
            return rep, self._station_key(state)

        job = self.worker.submit(job_fn, td.name)
        try:
            rep, key = await asyncio.wait_for(asyncio.wrap_future(job.future), td.timeout_s)
        except asyncio.TimeoutError:
            job.cancel.set()                 # the worker stops at its next cancel check; its late result is dropped
            rep, key = Reply(False, "TIMEOUT", None, "{} did not finish in {:.0f} s and was asked to cancel. A "
                             "cancel stops planning; it is not an emergency stop.".format(td.name, td.timeout_s)), ""
        text = self._envelope(rid, key, rep)
        code = json.loads(text)["code"]
        extra = {k: kwargs[k] for k in AUDIT_ARG_KEYS if k in kwargs}
        if isinstance(rep.data, dict):
            extra.update({k: rep.data[k] for k in AUDIT_RESULT_KEYS if k in rep.data})
        self.audit.call(rid, td.name, kwargs, code, time.monotonic() - t0, extra)
        return CallToolResult(content=[TextContent(type="text", text=text)], isError=code != "OK")

    async def read_resource(self, rd: ResourceDef) -> str:
        rid = self.request_id()
        t0 = time.monotonic()

        def job_fn(state, cancel):
            return rd.fn(Ctx(state, cancel, self.workspace, rid, self.jobs))

        job = self.worker.submit(job_fn, rd.uri)
        try:
            out = await asyncio.wait_for(asyncio.wrap_future(job.future), 60.0)
            code = "OK"
        except Exception as e:
            out, code = json.dumps(dict(request_id=rid, ok=False, code=RESOURCE_FAILED,
                                        message=untrusted.wrap(str(e), "message"))), RESOURCE_FAILED
        self.audit.call(rid, "resource:" + rd.uri, {}, code, time.monotonic() - t0)
        return out

    # ---- the FastMCP server
    def build(self):
        require_mcp()
        from mcp.server.fastmcp import FastMCP
        mcp = FastMCP(self.spec.name, instructions=self.spec.instructions)
        for td in self.spec.tools:
            if td.tier in self.tiers:
                mcp.tool(name=td.name, description=td.description, structured_output=False)(self._handler(td))
        for rd in self.spec.resources:
            mcp.resource(rd.uri, name=rd.name, description=rd.description, mime_type=rd.mime_type)(
                self._resource_handler(rd))
        return mcp

    def _handler(self, td: ToolDef):
        hints = typing.get_type_hints(td.fn)
        params = [p.replace(annotation=hints.get(p.name, p.annotation))
                  for i, p in enumerate(inspect.signature(td.fn).parameters.values()) if i > 0]
        app = self

        async def handler(**kwargs):
            return await app.call(td, kwargs)

        handler.__signature__ = inspect.Signature(params)
        handler.__name__ = td.name
        handler.__doc__ = td.description
        return handler

    def _resource_handler(self, rd: ResourceDef):
        app = self

        async def handler() -> str:
            return await app.read_resource(rd)

        handler.__name__ = "resource_" + rd.name
        return handler

    def run_stdio(self):
        mcp = self.build()
        try:
            mcp.run("stdio")
        finally:
            self.close()

    def close(self):
        self.jobs.close()
        self.worker.close()
