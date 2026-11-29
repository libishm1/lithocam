# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The plain-data body record: its schema (record.schema.json beside this file) and a check without a schema
library. This module needs no kernel; the Studio and other modules read records with it.

    from lithocam.brep import record as R
    rec = b.record(doc).record          # from any backend
    problems = R.check(rec)              # [] when the record matches the schema
    R.write(rec, "part.brep.json"); rec2 = R.read("part.brep.json")
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

SCHEMA_PATH = Path(__file__).with_name("record.schema.json")
_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def schema() -> Dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _is(v, t: str) -> bool:
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return isinstance(v, _TYPES[t])


def _check(v, s: Dict[str, Any], where: str, out: List[str]):
    t = s.get("type")
    if t is not None:
        ts = t if isinstance(t, list) else [t]
        if not any(_is(v, x) for x in ts):
            out.append("{}: expected {} (got {})".format(where or "record", "/".join(ts), type(v).__name__))
            return
    if "enum" in s and v not in s["enum"]:
        out.append("{}: {!r} is not one of {}".format(where, v, s["enum"]))
    if isinstance(v, dict):
        for k in s.get("required", []):
            if k not in v:
                out.append("{}: missing '{}'".format(where or "record", k))
        for k, sub in s.get("properties", {}).items():
            if k in v:
                _check(v[k], sub, "{}.{}".format(where, k) if where else k, out)
    if isinstance(v, list) and "items" in s:
        for i, x in enumerate(v):
            _check(x, s["items"], "{}[{}]".format(where, i), out)


def check(rec) -> List[str]:
    """Problems of a record against the schema (type, required, properties, items, enum), and of its ids. Empty
    when it matches."""
    out: List[str] = []
    _check(rec, schema(), "", out)
    if out:
        return out
    for key in ("vertices", "edges", "faces", "shells", "solids"):
        for i, x in enumerate(rec[key]):
            if x["id"] != i:
                out.append("{}[{}]: id {} is not its position".format(key, i, x["id"]))
    nv, ne, nf, ns = (len(rec[k]) for k in ("vertices", "edges", "faces", "shells"))
    for e in rec["edges"]:
        if any(v is not None and not 0 <= v < nv for v in e["vertices"]):
            out.append("edge {}: vertex id out of range".format(e["id"]))
        if e["curve"] is None and not e["degenerated"]:
            out.append("edge {}: no curve and not degenerated".format(e["id"]))
    for f in rec["faces"]:
        for lp in f["loops"]:
            for u in lp["edges"]:
                if not 0 <= u["edge"] < ne:
                    out.append("face {}: edge id {} out of range".format(f["id"], u["edge"]))
    for sh in rec["shells"]:
        for u in sh["faces"]:
            if not 0 <= u["face"] < nf:
                out.append("shell {}: face id {} out of range".format(sh["id"], u["face"]))
    for so in rec["solids"]:
        for u in so["shells"]:
            if not 0 <= u["shell"] < ns:
                out.append("solid {}: shell id {} out of range".format(so["id"], u["shell"]))
    return out


def write(rec, path) -> str:
    Path(path).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return str(path)


def read(path) -> Dict[str, Any]:
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = check(rec)
    if problems:
        raise ValueError("{}: not a body record: {}".format(path, "; ".join(problems[:5])))
    return rec
