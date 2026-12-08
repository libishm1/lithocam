# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Diagnostic records from what the planner already returns, written as JSON lines (docs/diagnostics.schema.json).

One record per finding (a refused link, a typed issue, a cell flag, a roughing count) or per group of like findings
(the left-out cut samples of one cause in one setup carry `count`). Every record has a stable `code`
(diagnostics.codes, docs/ERRORS.md); a text the planner left untyped gets ERROR or WARNING, never no code.

Sources read, all optional: an Expansion (from_expansion) or a result file header (from_header): "issues",
"errors", "stats" ("link_refusals"), "rough_record" (its "link_refusals", "cuts" per setup), "left_out_causes" (the
cause ledger), "cell_warnings". `step` and `setup` are 1-based as the messages print them."""
from __future__ import annotations

import json
import math
import platform
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from . import codes as C

SCHEMA_VERSION = 1
FIELDS = ("code", "severity", "step", "setup", "sample", "pair", "depth_mm", "clearance_mm", "gap_mm", "tried",
          "message", "versions")
EXTRA = ("schema", "source", "count", "value", "limit", "what", "failure", "contact_source", "xyz_mm")
_VERSIONS: Optional[dict] = None


def git_commit(start) -> Optional[str]:
    """HEAD commit of the checkout that contains `start`, read from the .git files (a normal checkout, a worktree or a
    detached head; loose and packed refs). No subprocess: `git rev-parse` run from a worker thread under an MCP stdio
    server blocked on Windows (its pipes were inherited). None outside a checkout or when the files are unreadable."""
    try:
        d = Path(start).resolve()
        for _ in range(8):
            g = d / ".git"
            if g.exists():
                gd = g
                if g.is_file():
                    gd = (d / g.read_text(encoding="utf-8").split(":", 1)[1].strip()).resolve()
                head = (gd / "HEAD").read_text(encoding="utf-8").strip()
                if not head.startswith("ref:"):
                    return head or None
                ref = head.split(":", 1)[1].strip()
                common = gd
                if (gd / "commondir").is_file():
                    common = (gd / (gd / "commondir").read_text(encoding="utf-8").strip()).resolve()
                for base in (gd, common):
                    if (base / ref).is_file():
                        return (base / ref).read_text(encoding="utf-8").strip() or None
                    packed = base / "packed-refs"
                    if packed.is_file():
                        for line in packed.read_text(encoding="utf-8").splitlines():
                            if line.endswith(" " + ref) and not line.startswith("#"):
                                return line.split()[0]
                return None
            if d.parent == d:
                break
            d = d.parent
    except (OSError, IndexError, ValueError):
        pass
    return None


def versions(refresh: bool = False) -> dict:
    """lithocam version, the git commit of the source tree (None outside a checkout), python, numpy, platform."""
    global _VERSIONS
    if _VERSIONS is not None and not refresh:
        return dict(_VERSIONS)
    import numpy
    from .. import __version__
    _VERSIONS = {"lithocam": __version__, "commit": git_commit(C.PKG), "python": platform.python_version(),
                 "numpy": numpy.__version__, "platform": platform.system()}
    return dict(_VERSIONS)


def _num(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _int(pat: str, text: str) -> Optional[int]:
    m = re.search(pat, text or "")
    return int(m.group(1)) if m else None


def record(code: str, message: str, severity: str = "", **kw) -> dict:
    """One record: every field of FIELDS present (None when not known), extras only when given."""
    if not code or not message:
        raise ValueError("a diagnostic record needs a code and a message")
    out = {"code": str(code), "severity": C.severity_of(code, severity), "step": None, "setup": None,
           "sample": None, "pair": None, "depth_mm": None, "clearance_mm": None, "gap_mm": None, "tried": None,
           "message": str(message), "versions": kw.pop("versions", None) or versions()}
    for k in ("depth_mm", "clearance_mm", "gap_mm", "value", "limit"):
        if k in kw:
            kw[k] = _num(kw[k])
    for k, v in kw.items():
        if k not in FIELDS and k not in EXTRA:
            raise KeyError("not a diagnostic field: " + k)
        if v is not None:
            out[k] = v
    out["schema"] = SCHEMA_VERSION
    return out


# -------------------------------------------------------------------------------------------------- the sources
def _fail_map() -> Dict[str, str]:
    from .. import linkplan
    return {s.value: C.link_code(s.name) for s in linkplan.LinkStatus if s.name != "EXACT_SOLUTION"}


def _link_rows(rows: Iterable[dict], src: str, ver: dict) -> List[dict]:
    fm, out = _fail_map(), []
    for r in rows or []:
        f = str(r.get("failure") or "")
        code = fm.get(f, "LINK_OTHER")
        what = str(r.get("what") or "")
        c = r.get("contact") or {}
        tried = [{k: t.get(k) for k in ("end", "label", "ok", "why")} for t in (r.get("tried") or [])] or None
        pair = [str(c.get("a")), str(c.get("b"))] if c.get("a") is not None else None
        msg = "{}: link refused: {}".format(what or "link", r.get("reason") or f or "other")
        out.append(record(code, msg, step=_int(r"\bstep (\d+)", what), setup=_int(r"\bsetup (\d+)", what),
                          pair=pair, depth_mm=c.get("depth_mm"), gap_mm=c.get("gap_mm"),
                          clearance_mm=c.get("clearance_mm"), contact_source=c.get("source"), tried=tried,
                          what=what or None, failure=f or None, source=src, versions=ver))
    return out


def _cell_flag(text: str) -> Optional[str]:
    from ..studio import cell_limits
    for k, tpl in cell_limits.WARNINGS.items():
        pat = "^" + re.sub(r"\\\{\w+\\\}", ".*?", re.escape(tpl)) + "$"
        if re.match(pat, text.strip(), re.S):
            return k
    return None


def from_header(h: dict, ver: Optional[dict] = None) -> List[dict]:
    """Records of a result file header (studio.result) or any dict with the same keys."""
    ver = ver or versions()
    out: List[dict] = []
    issues = list(h.get("issues") or [])
    typed_msgs = set()
    for i in issues:
        st = i.get("step")
        code = str(i.get("code") or "ERROR")
        out.append(record(code, i.get("message") or code, i.get("severity") or "",
                          step=None if st is None else int(st) + 1, value=i.get("value"), limit=i.get("limit"),
                          source="issues", versions=ver))
        typed_msgs.add(str(i.get("message") or ""))
    rr = h.get("rough_record") if isinstance(h.get("rough_record"), dict) else None
    stats = h.get("stats") or {}
    # the typed rows first: the result header's own (2026-12-02), an Expansion's stats, the roughing record's; the
    # error texts are parsed only for refusals with no row (older result files)
    lr, src = h.get("link_refusals"), "link_refusals"
    if not lr:
        lr, src = stats.get("link_refusals"), "stats.link_refusals"
    if not lr and rr:
        lr, src = rr.get("link_refusals"), "rough_record.link_refusals"
    links = _link_rows(lr or [], src, ver)
    out += links
    seen_what = {r.get("what") for r in links}
    fm = _fail_map()
    for e in h.get("errors") or []:
        e = str(e)
        if e in typed_msgs:
            continue
        m = re.match(r"(.*?): link refused \(not posted\): (.*)$", e, re.S)
        if m:
            if m.group(1) in seen_what:
                continue
            f = next((v for v in fm if m.group(2).startswith(v)), "")
            out.append(record(fm.get(f, "LINK_OTHER"), e, step=_int(r"\bstep (\d+)", m.group(1)),
                              setup=_int(r"\bsetup (\d+)", m.group(1)), what=m.group(1), failure=f or None,
                              source="errors", versions=ver))
            continue
        flag = _cell_flag(e)
        out.append(record(C.cell_code(flag) if flag else "ERROR", e, step=_int(r"^\s*step (\d+)", e),
                          source="errors", versions=ver))
    for w in h.get("cell_warnings") or []:
        flag = _cell_flag(str(w))
        out.append(record(C.cell_code(flag) if flag else "WARNING", str(w), step=_int(r"\b[Ss]tep (\d+)", str(w)),
                          source="cell_warnings", versions=ver))
    per_cause: Dict[str, int] = {}
    if rr:
        uc = rr.get("unreachable_causes") if isinstance(rr.get("unreachable_causes"), dict) else None
        for key in ("unreachable", "errors", "left_out"):
            n = int(rr.get(key) or 0)
            if n:
                msg = "roughing program {}: {} {}".format(rr.get("program"), n, key.replace("_", " "))
                if key == "unreachable" and uc is not None:
                    msg += " (by cause: {}; not classified {})".format(", ".join(
                        "{} {}".format(c, v) for c, v in sorted((uc.get("causes") or {}).items(),
                                                                key=lambda kv: -int(kv[1]))) or "none",
                        int(uc.get("not_classified") or 0))
                out.append(record(C.ROUGH_COUNTS[key], msg, count=n, source="rough_record", versions=ver))
        out += _unreachable_rows(uc, ver)
        out += _beyond_reach_rows(rr.get("beyond_tool_reach"), ver)
        out += _rest_rows(rr.get("rest_rough"), ver)
        if rr.get("left_out_unknown"):
            out.append(record("ROUGH_LEFT_OUT_UNKNOWN", "roughing program {}: left-out cuts not known".format(
                rr.get("program")), source="rough_record", versions=ver))
        tm = rr.get("trimmed_moves") or {}
        if int(tm.get("samples") or 0):
            out.append(record("ROUGH_TRIMMED_MOVES", "roughing program {}: {} trimmed move samples".format(
                rr.get("program"), tm["samples"]), count=int(tm["samples"]), source="rough_record", versions=ver))
        for setup, rep in sorted((rr.get("cuts") or {}).items(), key=lambda kv: str(kv[0])):
            su = int(setup) + 1 if str(setup).lstrip("-").isdigit() else None
            groups: Dict[str, list] = {}
            for k, row in enumerate(rep.get("left") or []):
                if len(row) > 4 and row[4] == "ledger":   # closure ledger rows: reported by their own records already
                    continue
                cause = str(row[3]) if len(row) > 3 else "link"
                groups.setdefault(cause, []).append((k, row))
            for cause, rows in groups.items():
                k0, r0 = rows[0]
                per_cause[cause] = per_cause.get(cause, 0) + len(rows)
                out.append(record(C.cause_code(cause), "setup {}: {} left-out cut samples, first cause {}".format(
                    su, len(rows), cause), setup=su, sample=int(k0), count=len(rows),
                    xyz_mm=[_num(v) for v in r0[:3]], source="rough_record.cuts", versions=ver))
            if rep.get("drop"):
                out.append(record("ROUGH_DROP", "setup {}: {} posted runs of cuts hang on a move not posted".format(
                    su, len(rep["drop"])), setup=su, count=len(rep["drop"]), source="rough_record.cuts",
                    versions=ver))
    led = h.get("left_out_causes")
    if isinstance(led, dict):
        for cause, n in (led.get("causes") or {}).items():
            rest = int(n) - per_cause.get(cause, 0)          # the samples the roughing cuts above did not list
            if rest > 0:
                out.append(record(C.cause_code(cause), "{} left-out cut samples, first cause {}".format(rest, cause),
                                  count=rest, source="left_out_causes", versions=ver))
    out += _inspect_rows(h.get("inspect"), ver)
    return out


def _inspect_rows(marks, ver: dict) -> List[dict]:
    """SAMPLE_NOT_OK records of an INSPECT plan (studio.inspect_mode marks, kind "sample"): one per step with the
    count and the first sample's segment index, sample index and TCP (robot base, mm). The other marks (left-out
    samples, refused links, step errors, O71 causes) are the records above, read from the same plan."""
    out: List[dict] = []
    by: Dict[object, list] = {}
    for m in marks or []:
        if isinstance(m, dict) and m.get("kind") == "sample":
            by.setdefault(m.get("step"), []).append(m)
    for st, ms in sorted(by.items(), key=lambda kv: -1 if kv[0] is None else int(kv[0])):
        m0 = ms[0]
        out.append(record(str(m0.get("code") or "SAMPLE_NOT_OK"), "step {}: {} samples not reached or in collision, "
                          "kept in the INSPECT path (first: segment {}, sample {})".format(
                              st, len(ms), m0.get("segment"), m0.get("sample")), step=st, sample=m0.get("sample"),
                          count=len(ms), xyz_mm=m0.get("xyz_mm"), source="inspect", versions=ver))
    return out


def _beyond_reach_rows(btr, ver: dict) -> List[dict]:
    """CAUSE_BEYOND_TOOL_REACH records (rough_record.beyond_tool_reach, 2026-12-02 and later): one per setup with
    its cut samples not planned (beyond the tool's reach), the limiting bodies, the depth reached and wanted and
    the stone left (warning: held by the stone model for rest machining, not a refusal)."""
    out: List[dict] = []
    if not isinstance(btr, dict):
        return out
    for setup, rep in sorted((btr.get("setups") or {}).items(), key=lambda kv: str(kv[0]).zfill(6)):
        su = int(setup) + 1 if str(setup).lstrip("-").isdigit() else None
        n = int(rep.get("samples") or 0)
        if not n:
            continue
        rows = rep.get("rows") or []
        msg = ("setup {}: {} cut samples beyond the tool's reach, not planned; bodies {}; depth reached {} of {} mm; "
               "stone left {:.0f} mm3 (held by the stone model)").format(
                   su, n, ", ".join("{} {}".format(b, v) for b, v in sorted((rep.get("bodies") or {}).items())) or
                   "-", rep.get("depth_reached_mm"), rep.get("depth_wanted_mm"), float(rep.get("stone_left_mm3") or 0))
        if rep.get("margin_mm") is not None:
            msg += "; least body margin {:.2f} mm".format(float(rep["margin_mm"]))
        out.append(record(C.cause_code("beyond_tool_reach"), msg, setup=su, sample=0 if rows else None, count=n,
                          xyz_mm=[_num(v) for v in rows[0][:3]] if rows else None,
                          source="rough_record.beyond_tool_reach", versions=ver))
    return out


def _rest_rows(rest, ver: dict) -> List[dict]:
    """ROUGH_REST and ROUGH_REST_BEYOND_REACH records (rough_record.rest_rough, 2026-12-02 and later): per rest
    roughing setup its cuts, the stone they remove and the samples the planner left out (a report), and the stone
    still beyond the long tool's reach (a warning: held by the stone model, not a refusal)."""
    out: List[dict] = []
    if not isinstance(rest, dict):
        return out
    for setup, rep in sorted((rest.get("setups") or {}).items(), key=lambda kv: str(kv[0]).zfill(6)):
        su = int(setup) + 1 if str(setup).lstrip("-").isdigit() else None
        msg = ("setup {}: rest roughing with {} ({:g} mm per pass): {} cut samples of {} generated ({} outside the "
               "recorded regions), stone removed {:.0f} mm3; not reached {}, left out {}").format(
                   su, rep.get("tool") or "?", float(rep.get("stepdown_mm") or 0), int(rep.get("cut_samples") or 0),
                   int(rep.get("generated_cut_samples") or 0), int(rep.get("outside_region") or 0),
                   float(rep.get("stone_removed_mm3") or 0), int(rep.get("unreachable") or 0),
                   int(rep.get("left_out") or 0))
        out.append(record(C.ROUGH_COUNTS["rest_rough"], msg, step=rep.get("step"), setup=su,
                          count=int(rep.get("cut_samples") or 0), source="rough_record.rest_rough", versions=ver))
        nb = int(rep.get("beyond_long_tool_reach") or 0)
        if nb:
            rows = rep.get("rows") or []
            out.append(record(C.ROUGH_COUNTS["rest_beyond"], "setup {}: {} rest cut samples beyond the long tool's "
                              "reach, not planned; stone still beyond reach {:.0f} mm3 (held by the stone "
                              "model)".format(su, nb, float(rep.get("stone_still_beyond_reach_mm3") or 0)),
                              step=rep.get("step"), setup=su, count=nb, sample=0 if rows else None,
                              xyz_mm=[_num(v) for v in rows[0][:3]] if rows else None,
                              source="rough_record.rest_rough", versions=ver))
    return out


def _unreachable_rows(uc: Optional[dict], ver: dict) -> List[dict]:
    """CAUSE_* records of the roughing record's unreachable samples (rough_record.unreachable_causes, written
    2026-12-02 and later; an older record has none): one per setup and cause, with the count, the least gap and
    the clearance, and the gap spread in the message."""
    out: List[dict] = []
    for setup, rep in sorted(((uc or {}).get("setups") or {}).items(), key=lambda kv: str(kv[0]).zfill(6)):
        su = int(setup) + 1 if str(setup).lstrip("-").isdigit() else None
        rows = rep.get("rows") or []
        for cause, n in sorted((rep.get("causes") or {}).items()):
            g = (rep.get("gap_mm") or {}).get(cause)
            c = (rep.get("clearance_mm") or {}).get(cause)
            bodies = (rep.get("bodies") or {}).get(cause) or {}
            k0 = next((k for k, r in enumerate(rows) if len(r) > 3 and str(r[3]) == cause), None)
            msg = "setup {}: {} unreachable cut samples (O71, stone after the setup), first cause {}".format(
                su, n, cause)
            if bodies:
                msg += "; bodies " + ", ".join("{} {}".format(b, v) for b, v in sorted(bodies.items()))
            if g:
                msg += "; gap min/median/max {:.2f}/{:.2f}/{:.2f} mm".format(*g)
            if c is not None:
                msg += " against clearance {:.2f} mm".format(c)
            out.append(record(C.cause_code(cause), msg, setup=su, sample=k0, count=int(n),
                              gap_mm=g[0] if g else None, clearance_mm=c,
                              xyz_mm=[_num(v) for v in rows[k0][:3]] if k0 is not None else None,
                              source="rough_record.unreachable_causes", versions=ver))
    return out


def from_expansion(ex, ver: Optional[dict] = None) -> List[dict]:
    """Records of a studio.program.Expansion (or anything with its attributes)."""
    h = {"issues": [i.to_dict() if hasattr(i, "to_dict") else dict(i) for i in (getattr(ex, "typed_issues", None)
                                                                                    or [])],
         "errors": list(getattr(ex, "errors", None) or []), "stats": dict(getattr(ex, "stats", None) or {}),
         "rough_record": getattr(ex, "rough_record", None), "left_out_causes": getattr(ex, "left_out_causes", None),
         "cell_warnings": list(getattr(ex, "cell_warnings", None) or []), "inspect": getattr(ex, "inspect", None)}
    return from_header(h, ver)


def load_header(path) -> Optional[dict]:
    """The header dict of a result file (.npz) or a JSON record; None for a .jsonl of records."""
    p = Path(path)
    if p.suffix == ".npz":
        import numpy as np
        with np.load(str(p), allow_pickle=False) as a:
            return json.loads(bytes(np.asarray(a["header"], dtype=np.uint8)).decode("utf-8"))
    if p.suffix == ".jsonl":
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(d, list):
        return {"stats": {"link_refusals": d}}
    if isinstance(d, dict) and "chain" in d and "program" in d and "issues" not in d:
        return {"rough_record": d}                       # a bare roughing record
    return d


def from_any(path) -> List[dict]:
    """Records of a .jsonl (read as is), a result file (.npz) or a JSON record."""
    h = load_header(path)
    return read_jsonl(path) if h is None else from_header(h)


def write_jsonl(path, recs: Iterable[dict]) -> int:
    n = 0
    with open(str(path), "w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")
            n += 1
    return n


def read_jsonl(path) -> List[dict]:
    with open(str(path), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
