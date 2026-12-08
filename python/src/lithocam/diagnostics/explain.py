# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A plain-text summary of diagnostic records: per code (errors first, then by count) the count, the steps and
setups it falls in, the worst cases (deepest contact first, then the largest groups) and the next step.

    python -m lithocam.diagnostics explain bundle.zip|diag.jsonl|RESULT.lcr.npz|RECORD.json [--worst 3]"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Dict, List

from . import codes as C
from . import records as R

_SEV = {"error": 0, "warning": 1, "info": 2}


def load(path) -> List[dict]:
    p = Path(path)
    if p.suffix == ".zip":
        with zipfile.ZipFile(str(p)) as z:
            return [json.loads(line) for line in z.read("diagnostics.jsonl").decode("utf-8").splitlines()
                    if line.strip()]
    return R.from_any(p)


def _where(r: dict) -> str:
    parts = []
    for k in ("step", "setup", "sample"):
        if r.get(k) is not None:
            parts.append("{} {}".format(k, r[k]))
    if r.get("pair"):
        parts.append("pair {}|{}".format(*r["pair"]))
    for k in ("depth_mm", "gap_mm", "clearance_mm"):
        if r.get(k) is not None:
            parts.append("{} {:.3f}".format(k, r[k]))
    if r.get("count") and r["count"] > 1:
        parts.append("x{}".format(r["count"]))
    if r.get("tried"):
        parts.append("tried {} ({} ok)".format(len(r["tried"]), sum(1 for t in r["tried"] if t.get("ok"))))
    return ", ".join(parts)


def summary(recs: List[dict], worst: int = 3) -> str:
    if not recs:
        return "no diagnostic records: nothing was refused or flagged\n"
    by: Dict[str, List[dict]] = {}
    for r in recs:
        by.setdefault(r["code"], []).append(r)

    def n_of(rs):
        return sum(int(r.get("count") or 1) for r in rs)

    order = sorted(by, key=lambda c: (min(_SEV.get(r["severity"], 3) for r in by[c]), -n_of(by[c]), c))
    n_err = sum(n_of(by[c]) for c in by if any(r["severity"] == "error" for r in by[c]))
    v = recs[0].get("versions") or {}
    out = ["{} records, {} codes ({} findings at error codes); lithocam {} commit {}".format(
        len(recs), len(by), n_err, v.get("lithocam"), (v.get("commit") or "?")[:10])]
    for c in order:
        rs = by[c]
        steps = sorted({r["step"] for r in rs if r.get("step") is not None})
        setups = sorted({r["setup"] for r in rs if r.get("setup") is not None})
        out.append("")
        out.append("{} [{}] {} finding(s) in {} record(s){}{}".format(
            c, rs[0]["severity"], n_of(rs), len(rs), "; steps " + ",".join(map(str, steps)) if steps else "",
            "; setups " + ",".join(map(str, setups)) if setups else ""))
        ranked = sorted(rs, key=lambda r: (-(r.get("depth_mm") if r.get("depth_mm") is not None else -1e9),
                                           -int(r.get("count") or 1)))
        for r in ranked[:worst]:
            w = _where(r)
            out.append("  - {}{}".format(r["message"][:240], " ({})".format(w) if w else ""))
        out.append("  next: " + C.NEXT[C.family(c)])
    return "\n".join(out) + "\n"
