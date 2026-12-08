# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Every file a station file can make lithocam open, checked against the workspace before the station is loaded.

Two passes, both fail-closed:
1. By schema: the Station fields that hold a file (STATION_FILE_FIELDS, fixtures[].mesh) and the file-typed
   parameters of the model stack's tools (part_model.source and part_model.modifiers: the `path` and `image`
   parameters of the tools in lithocam.modelstack.TOOLS whose type is text, so a new tool with such a parameter is
   covered when it is added there). Selections and step parameters hold no file path of their own.
2. By shape: every string anywhere in the file, in any field, is searched for tokens that look like a file (a known
   file extension, a drive or UNC or absolute POSIX path). A token that does is checked like a schema field, so a
   path hidden in an unusual field (a note, a label, a step option such as floor=...) is refused or admitted by the
   same rule.
A path is relative to the station file's folder. It must lie in the workspace or in the read-only allowlist."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, List, Set, Tuple

from ..core.paths import PathRefused, Workspace, refuse_foreign

STATION_FILE_FIELDS = ("part_path", "ruled_path", "tool_library", "cell_io", "end_effector")
FILE_EXT = ("stl", "obj", "ply", "glb", "step", "stp", "iges", "igs", "svg", "png", "jpg", "jpeg", "npz", "npy",
            "csv", "json", "e57", "las", "laz", "xyz", "pts", "txt", "urdf", "dae", "3mf", "brep", "dxf")
_EXT_TOKEN = re.compile(r"[^\s;,|=\"'<>]+\.(?:%s)\b" % "|".join(FILE_EXT), re.I)
_ABS_TOKEN = re.compile(r"(?<![\w.:/\\])(?:[A-Za-z]:[\\/]|\\\\|//)[^\s;,|\"'<>]+|(?<![\w.:/\\])/[A-Za-z_][\w.\-]*"
                        r"(?:/[\w.\-]+)+")
_MODEL_FALLBACK = (("path", "text"), ("image", "text"))


def model_file_params() -> Set[Tuple[str, str]]:
    """{(tool kind, parameter key)} of the model-stack tools whose parameter is a file (text-typed `path` or `image`)."""
    out: Set[Tuple[str, str]] = set()
    try:
        from lithocam import modelstack as M
        for kind, spec in M.TOOLS.items():
            for p in spec.params:
                if p[0] in ("path", "image") and p[2] == "text":
                    out.add((kind, p[0]))
    except Exception:                                                   # the stack is not importable: the shape pass stays
        pass
    return out


def _check(ws: Workspace, base: Path, value: str, where: str, found: List[str]) -> None:
    v = str(value)
    if not v or v == "default":
        return
    if "${" in v:
        raise PathRefused("{}: variable paths ({}) are not opened by this server".format(where, v[:60]))
    p = Path(v)
    try:
        refuse_foreign(v)                  # the written form first: joining it to the station's folder would hide it
        ws.resolve(p if p.is_absolute() else base / p, read_only=True)
    except PathRefused as e:
        raise PathRefused("{}: {}".format(where, e)) from None
    found.append(v)


def _strings(o: Any, where: str = "") -> Iterable[Tuple[str, str]]:
    if isinstance(o, str):
        yield where, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from _strings(v, "{}.{}".format(where, k) if where else str(k))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from _strings(v, "{}[{}]".format(where, i))


def scan_station(d: dict, base: Path, ws: Workspace) -> List[str]:
    """Raises PathRefused naming the field when any file the station names is outside the workspace and the allowlist.
    Returns the paths found."""
    found: List[str] = []
    for k in STATION_FILE_FIELDS:
        if isinstance(d.get(k), str):
            _check(ws, base, d[k], k, found)
    for i, fx in enumerate(d.get("fixtures") or []):
        if isinstance(fx, dict) and isinstance(fx.get("mesh"), str):
            _check(ws, base, fx["mesh"], "fixtures[{}].mesh".format(i), found)
    files = model_file_params()
    pm = d.get("part_model")
    if isinstance(pm, dict):
        tools = [("part_model.source", pm.get("source"))] + [
            ("part_model.modifiers[{}]".format(i), m) for i, m in enumerate(pm.get("modifiers") or [])]
        for where, t in tools:
            if not isinstance(t, dict):
                continue
            for key in ("path", "image"):
                v = (t.get("params") or {}).get(key)
                if isinstance(v, str) and ((t.get("kind"), key) in files or not files):
                    _check(ws, base, v, "{}.params.{}".format(where, key), found)
    for where, s in _strings(d):                                        # the shape pass: any field
        whole = s.strip()
        if _ABS_TOKEN.match(whole) and "\n" not in whole and len(whole) < 400:
            _check(ws, base, whole, where, found)                       # an absolute path may contain spaces
        else:
            whole = ""
        for m in list(_EXT_TOKEN.finditer(s)) + list(_ABS_TOKEN.finditer(s)):
            if whole and whole.startswith(m.group(0)):                  # the part of that path up to a space
                continue
            _check(ws, base, m.group(0), where, found)
    return found
