# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam-plan, M3: the WRITE tier (station_set, station_versions, station_reopen) and the POST tier (post_write).

WRITE: typed fields only; every write saves a new numbered file station_v001.lcs.json, v002, ... in the workspace and is
never an overwrite; the call carries the station key it was made against and fails closed on a mismatch; undo is
station_reopen of an earlier version.

POST: post_write writes a program only into <workspace>/posted/, only for the exact text a post_preview returned (its
sha256) and the plan key of the plan it came from, through the same post gate as the studio (Session.post:
program.gate_records and write_checked: cable allowance, turntable range and cable gates, collisions, unreachable). It
passes no allow_* flag of its own. The server never uploads to a controller."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core import Ctx, Reply, ToolError, untrusted
from . import pathscan
from .jobtools import _copy_session
from .tools import (PlanState, _api, _need_session, _plain, _post_text, _program, _refuse, summary_data)

VERSION_RE = re.compile(r"station_v(\d{3,})\.lcs\.json")
SETTABLE = ("work_frame", "material", "stock_mm", "turntable", "cable_allowance", "body_clearance", "close_rounds",
            "machine_until")
POSTED_DIR = "posted"


# ---------------------------------------------------------------- helpers
def _versions(root: Path) -> Dict[int, Path]:
    out = {}
    for p in root.glob("station_v*.lcs.json"):
        m = VERSION_RE.fullmatch(p.name)
        if m:
            out[int(m.group(1))] = p
    return dict(sorted(out.items()))


def _file_key(path: Path) -> str:
    """The station key of a station file: what station_key() reads while that file is the open station."""
    from lithocam.studio import program
    return hashlib.sha256(program.Station.load(path).to_json().encode("utf-8")).hexdigest()[:16]


def _need_key(st: PlanState, given: Any) -> None:
    now = st.station_key()
    if not isinstance(given, str) or given != now:
        raise ToolError("STATION_KEY_MISMATCH", "the station is not the one this call was made against (its key is "
                        "{!r}, the call carried {!r}): read it again with station_summary and repeat".format(now, str(given)[:40]))


def _number(v: Any, what: str, lo: Optional[float] = None) -> float:
    import math
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ToolError("BAD_VALUE", "{} must be a finite number (got {!r})".format(what, v))
    if lo is not None and v <= lo:
        raise ToolError("BAD_VALUE", "{} must be greater than {}".format(what, lo))
    return float(v)


def _only(d: Any, keys, what: str) -> dict:
    if not isinstance(d, dict) or set(d) != set(keys):
        raise ToolError("BAD_VALUE", "{} must be an object with exactly the keys {}".format(what, ", ".join(keys)))
    return d


def _apply(c, name: str, v: Any) -> None:
    """One typed field onto the copy `c`; the Session API validates what it can (ApiError names the problem)."""
    api = _api()
    z = c.station
    if name == "work_frame":
        d = _only(v, ("xyz_m", "rpy_deg"), "work_frame")        # both: no part of the frame is filled in silently
        c.set_work_frame(d["xyz_m"], d["rpy_deg"])
    elif name == "material":
        if not isinstance(v, str):
            raise ToolError("BAD_VALUE", "material must be a name from the cutting data")
        c.set_material(v)
    elif name == "stock_mm":
        d = _only(v, ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"), "stock_mm")
        c.set_stock(*[_number(d[k], "stock_mm." + k) for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")])
    elif name == "turntable":
        if v is None:
            c.set_turntable(enabled=False)
        else:
            d = _only(v, ("diameter_m", "height_m"), "turntable")     # other table settings (driven, E1) are kept
            z.turntable = dict(z.turntable or {}, diameter=_number(d["diameter_m"], "diameter_m", 0.0),
                               height=_number(d["height_m"], "height_m", 0.0))
    elif name == "cable_allowance":
        if v is not None and not isinstance(v, dict):
            raise ToolError("BAD_VALUE", "cable_allowance must be an object or null")
        c.set_cable_allowance(v)
    elif name == "body_clearance":
        if v is not None and not isinstance(v, dict):
            raise ToolError("BAD_VALUE", "body_clearance must be an object or null")
        c.set_body_clearance(v)
    elif name == "close_rounds":
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0):
            raise ToolError("BAD_VALUE", "close_rounds must be null or a whole number >= 0")
        z.close_rounds = v
    elif name == "machine_until":
        if v is not None and (not isinstance(v, str) or v not in c.programs()):
            raise ToolError("BAD_VALUE", "machine_until must be null or the name of a program: {}".format(
                ", ".join(c.programs())))
        z.machine_until = v


def _new_version(ctx: Ctx, c) -> Path:
    """Save the copy as the next numbered file: created exclusively, so no existing file is ever written over."""
    root = ctx.workspace.root
    for _ in range(50):
        vs = _versions(root)
        n = (max(vs) if vs else 0) + 1
        path = root / "station_v{:03d}.lcs.json".format(n)
        try:
            with open(path, "x", encoding="utf-8"):
                pass
        except FileExistsError:
            continue
        try:
            c.save(path)
        except Exception:
            path.unlink()
            raise
        return path
    raise ToolError("VERSION_EXISTS", "no free station version number")


def _switch(ctx: Ctx, c, path: Path) -> None:
    st: PlanState = ctx.state
    c.path = str(path)
    st.session, st.session_file, st.last = c, ctx.workspace.rel(path), None
    st.previews.clear()


# ---------------------------------------------------------------- WRITE tier
def station_set(ctx: Ctx, expected_station_key: str, changes: dict) -> Reply:
    """Change the open station by typed fields and save it as a new numbered file (station_v001.lcs.json, ...; never
    overwritten). expected_station_key (from station_summary or the last reply) is required: a different key fails closed.
    changes: any of work_frame {xyz_m, rpy_deg}, material, stock_mm {xmin..zmax}, turntable {diameter_m, height_m} or null,
    cable_allowance or null, body_clearance or null, close_rounds (null or whole number), machine_until (program name or
    null). Every value is given explicitly; nothing is defaulted. The changed station becomes the open one."""
    api = _api()
    st: PlanState = ctx.state
    _need_session(st)
    _need_key(st, expected_station_key)
    if not isinstance(changes, dict) or not changes:
        raise ToolError("BAD_CHANGES", "changes must be a non-empty object with fields from: " + ", ".join(SETTABLE))
    bad = [k for k in changes if k not in SETTABLE]
    if bad:
        raise ToolError("BAD_FIELD", "fields not settable here: {}. Settable fields: {}".format(
            ", ".join(untrusted.wrap(str(b), "field", 60) for b in bad), ", ".join(SETTABLE)))
    before = st.station_key()
    c = _copy_session(st)
    try:
        for k in SETTABLE:
            if k in changes:
                _apply(c, k, changes[k])
    except api.ApiError as e:
        raise _refuse(e)
    pathscan.scan_station(json.loads(c.station.to_json()), ctx.workspace.root, ctx.workspace)   # the same path rule
    path = _new_version(ctx, c)
    _switch(ctx, c, path)
    n = int(VERSION_RE.fullmatch(path.name).group(1))
    return Reply(True, "OK", _plain({"version": n, "file": ctx.workspace.rel(path), "previous_station_key": before,
                                     "station_key_after": st.station_key(), "changed": [k for k in SETTABLE if k in changes],
                                     "station": summary_data(st)}))


def station_versions(ctx: Ctx) -> dict:
    """The numbered station files in the workspace (station_v001.lcs.json, ...) with the station key of each, and which one is
    open. Undo is station_reopen."""
    st: PlanState = ctx.state
    now = st.station_key() if st.session is not None else ""
    out: List[dict] = []
    for n, p in _versions(ctx.workspace.root).items():
        try:
            key = _file_key(p)
        except Exception as e:
            key = None
        out.append({"version": n, "file": ctx.workspace.rel(p), "bytes": p.stat().st_size, "station_key": key,
                    "open": bool(key and key == now and ctx.workspace.rel(p) == st.session_file)})
    return {"versions": out, "open_file": untrusted.wrap(st.session_file, "path", 300)}


def station_reopen(ctx: Ctx, version: int, expected_station_key: str) -> Reply:
    """Undo: open an earlier numbered station file as the open station. The files stay; the next write is numbered after the
    highest. expected_station_key is required, as for station_set."""
    api = _api()
    st: PlanState = ctx.state
    _need_session(st)
    _need_key(st, expected_station_key)
    if isinstance(version, bool) or not isinstance(version, int):
        raise ToolError("NO_VERSION", "version must be a whole number")
    vs = _versions(ctx.workspace.root)
    if version not in vs:
        raise ToolError("NO_VERSION", "no station version {}. Versions: {}".format(
            version, ", ".join(str(n) for n in vs) or "(none yet)"))
    f = vs[version]
    pathscan.scan_station(json.loads(f.read_text(encoding="utf-8")), f.parent, ctx.workspace)
    try:
        s = api.Session.open(f)
    except (api.ApiError, KeyError, TypeError, ValueError, OSError) as e:
        raise ToolError("BAD_STATION_FILE", "cannot open {}: {}".format(ctx.workspace.rel(f), e))
    before = st.station_key()
    _switch(ctx, s, f)
    return Reply(True, "OK", _plain({"version": version, "file": ctx.workspace.rel(f), "previous_station_key": before,
                                     "station_key_after": st.station_key(), "station": summary_data(st)}))


# ---------------------------------------------------------------- POST tier
def post_write(ctx: Ctx, program: str, collisions: bool, sha256: str, plan_key: str, dialect: str = "") -> Reply:
    """Write the program text of a post_preview to <workspace>/posted/. Needs the exact sha256 and plan_key that post_preview
    returned for this program, dialect and collisions. Refuses an INSPECT plan, a plan key that is not the current plan's, a
    text that is not the previewed one, and anything the post gate refuses. Never overwrites, writes nowhere else, never uploads
    to a controller. The no-collision-check choice is the one the preview recorded."""
    from lithocam.studio import program as P
    st: PlanState = ctx.state
    s = _need_session(st)
    name = _program(st, program)
    last = st.last
    if last and last["program"] == name and last["mode"] == "inspect":
        raise ToolError("POST_REFUSED_INSPECT_MODE", "the last plan of this program is an INSPECT plan; an INSPECT plan is "
                        "never posted. Plan in prove mode, preview, then post")
    ex = getattr(last["result"], "expansion", None) if last and last["program"] == name else None
    if ex is None or last["collisions"] != bool(collisions) or last["station_hash"] != st.station_key() \
            or str(getattr(ex, "key", "")) != str(plan_key):
        raise ToolError("STALE_PLAN_KEY", "plan_key is not the key of the current plan of this program for the station as "
                        "it is (the station or the plan changed): plan, preview and post again")
    rec = st.previews.get(str(sha256))
    if rec is None or rec["program"] != name or rec["plan_key"] != str(plan_key) or rec["dialect"] != dialect \
            or rec["collisions"] != bool(collisions):
        raise ToolError("SHA_NOT_PREVIEWED", "no post_preview of this program, dialect and plan returned that sha256: "
                        "preview first, then post exactly that text")
    text = _post_text(ctx, name, dialect, last, collisions, rec["allow_no_collisions"])   # the post gate, unchanged
    got = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if got != sha256:
        raise ToolError("SHA_MISMATCH", "the program text now differs from the previewed one (sha256 {}): preview again".format(got))
    files = list(getattr(s, "last_post", None).files) if getattr(s, "last_post", None) is not None else [text]
    if files[0] != text:
        raise ToolError("SHA_MISMATCH", "the posted text is not the previewed text")
    posted = ctx.workspace.root / POSTED_DIR
    native = P.ROBOTS[s.station.robot][2]
    from lithocam import post
    try:
        ext = post.EXTENSIONS[dialect or native]
    except Exception:
        ext = ".txt"
    stem = "{}_{}".format(re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:60] or "program", got[:10])
    # one new folder per post (a split program writes its other files beside the main one): nothing is overwritten
    folder = ctx.workspace.resolve(posted / stem)                    # inside the workspace, or refused
    if folder.parent != posted.resolve():
        raise ToolError("PATH_REFUSED", "posted files go only into {}/".format(POSTED_DIR))
    posted.mkdir(exist_ok=True)
    try:
        folder.mkdir()
    except FileExistsError:
        raise ToolError("OUT_EXISTS", "{} exists; posted programs are never overwritten".format(ctx.workspace.rel(folder)))
    target = folder / (stem + ext)
    from lithocam.studio import api as A
    try:
        written = A._write_files(target, files, dialect or native)
    except OSError as e:
        raise ToolError("POST_WRITE_FAILED", "cannot write the program: {}".format(e))
    return Reply(True, "OK", _plain({"program": untrusted.wrap(name, "name", 200), "sha256": got, "plan_key": str(plan_key),
                                     "files": [ctx.workspace.rel(p) for p in written], "file": ctx.workspace.rel(written[0]),
                                     "written_to_disk": True, "allow_no_collisions": rec["allow_no_collisions"],
                                     "note": "Written for the owner to review; this server never uploads to a controller."}))
