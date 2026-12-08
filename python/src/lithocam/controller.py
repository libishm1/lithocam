# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Controller profile: the program size limits of a robot controller, as data a shop can edit (H1, 2026-11-16).

The real limits of a controller are not known to lithocam. A profile holds what the post needs to split a long KRL or
RAPID program into a main program and parts: max_lines per module, an optional max_bytes, the module naming, a free
text note and the source of the numbers. Each robot has a suggested profile in controller_profiles.json: the line
limits stated by the vendored open posts, labelled as such. Nothing here is a controller specification.

State of a profile (stored in the profile, in Station.controller and in an exported file):
  suggested        untouched default.
  edited           a limit, the naming, the note or the source was changed. The history keeps what changed (old and
                   new value, date, optional note).
  dry-run passed   a dry run package (studio.dryrun) built for the current limits was loaded on a controller or its
                   simulator and the outcome was recorded as a pass. Any later change returns the state to edited.

Changing limits needs an explicit act: allow_change_limits=True in the API, the Edit controller limits button in the
studio. A KUKA (KRL) profile also holds the controller
generation (KR C2, KR C4, ...): the user chooses it (set_generation), a robot row or a cell I/O file may state a default,
and a KRL post is refused without one. Each generation has its own suggestion and source (H5, 2026-11-16).
The profile is a plain dict so a station file and a profile file hold it as JSON.
"""
from __future__ import annotations

import copy
import datetime
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCHEMA = "lithocam.controller_profile/1"
STATES = ("suggested", "edited", "dry-run passed")
LIMIT_FIELDS = ("max_lines", "max_bytes", "module_naming")
EDITABLE = LIMIT_FIELDS + ("note", "source")
DEFAULT_NAMING = "{name}_p{k}"
NO_SUGGESTION = "no suggestion: set for your controller"
MIN_LINES, MIN_BYTES = 20, 400          # post.max_lines / post.max_bytes refuse less


class ControllerError(ValueError):
    pass


_TABLE: Optional[Dict[str, object]] = None


def table() -> Dict[str, object]:
    """controller_profiles.json (the suggestions), read once."""
    global _TABLE
    if _TABLE is None:
        _TABLE = json.loads((Path(__file__).with_name("controller_profiles.json")).read_text(encoding="utf-8"))
    return _TABLE


def suggestion(robot: str, generation: Optional[str] = None) -> Optional[Dict[str, object]]:
    """The suggestion row of a robot, or None (the robot is not in the table). A row with "generations" (the KUKA
    robots) is merged with the row of the chosen generation (kuka_generations); without a generation it holds no
    limits."""
    row = (table().get("robots") or {}).get(robot)
    if row is None or not row.get("generations"):
        return row
    out = {k: v for k, v in row.items() if k not in ("generations", "default_generation")}
    g = (table().get(str(row["generations"])) or {}).get(generation or "")
    if g:
        out.update({k: v for k, v in g.items() if k != "note"})
        out["note"] = g.get("note", "")
    else:
        out.update({"max_lines": None, "max_bytes": None, "source": "", "post": ""})
    return out


# ---------------------------------------------------------------- controller generation (KUKA KR C2, KR C4, ...)
def generation_table(robot: str, dialect: str) -> Optional[Dict[str, Dict[str, object]]]:
    """The generations a robot's controller family has, {name: row}, or None when the family has none (UR, ABB). A
    KRL robot that is not in the table has the KUKA generations too."""
    row = (table().get("robots") or {}).get(robot) or {}
    key = row.get("generations") or ("kuka_generations" if dialect == "krl" else None)
    return table().get(str(key)) if key else None


def needs_generation(dialect: str) -> bool:
    """Whether a program of this dialect depends on the controller generation (KRL: KR C2 and KR C4 differ)."""
    return dialect == "krl"


def normalise_generation(g, robot: str = "", dialect: str = "krl") -> str:
    """'KR C2' from 'KR C2', 'kr c2', 'KRC2' or 'krc2'; ControllerError when the family has no such generation."""
    import re
    t = re.sub(r"[\s_-]+", "", str(g or "")).upper()
    m = re.fullmatch(r"KRC(\d)", t)
    name = "KR C{}".format(m.group(1)) if m else str(g)
    gens = generation_table(robot, dialect) or {}
    if name not in gens:
        raise ControllerError("unknown controller generation {!r}; known: {}".format(g, ", ".join(gens) or "none"))
    return name


def generations(robot: str, dialect: str) -> List[str]:
    return list(generation_table(robot, dialect) or {})


def robot_default_generation(robot: str) -> Optional[str]:
    """The generation the robot's row states (default_generation), or None."""
    g = ((table().get("robots") or {}).get(robot) or {}).get("default_generation")
    return str(g) if g else None


def _cell_generation(station) -> Tuple[Optional[str], str]:
    """(generation, where) a cell I/O file of the station states with controller_generation, else (None, "")."""
    ref = str(getattr(station, "cell_io", "") or "")
    if not ref:
        return None, ""
    try:
        from .studio import program
        path = program.CELLS / "{}_io.json".format(station.robot) if ref == "default" else Path(ref)
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, ImportError):
        return None, ""
    g = d.get("controller_generation")
    return (str(g), "cell I/O file {}".format(path.name)) if g else (None, "")


def today() -> str:
    return datetime.date.today().isoformat()


def default_profile(robot: str, dialect: str, generation: Optional[str] = None, generation_source: str = ""
                    ) -> Dict[str, object]:
    """The suggested profile of a robot: values and source from the table, or no suggestion. A KUKA robot (KRL) has
    the field `generation`: the one given, else the robot row's default_generation, else None (the user must choose
    before a KRL post); `generation_source` says where it comes from."""
    gens = generation_table(robot, dialect)
    if gens is not None:
        if generation is None and robot_default_generation(robot):
            generation = robot_default_generation(robot)
            generation_source = generation_source or "stated by the robot {} (controller_profiles.json)".format(robot)
        if generation is not None:
            generation = normalise_generation(generation, robot, dialect)
    row = suggestion(robot, generation)
    if row is None and gens is not None and generation:      # a KUKA robot not in the table: the generation's row
        row = {k: v for k, v in gens[generation].items()}
    row = row or {}
    has = bool(row.get("source")) and row.get("max_lines") is not None
    out = {"schema": SCHEMA, "robot": robot, "dialect": dialect or str(row.get("dialect", "")),
            "family": str(row.get("family", "")),
            "max_lines": row.get("max_lines") if has else None, "max_bytes": row.get("max_bytes") if has else None,
            "module_naming": str(row.get("module_naming") or DEFAULT_NAMING),
            "note": str(row.get("note", "")), "source": str(row.get("source", "")) if has else "",
            "suggestion_source": str(row.get("source", "")) if has else "",
            "state": "suggested", "history": [], "dry_run": None, "package": None}
    if gens is not None:
        out["generation"] = generation
        out["generation_source"] = generation_source if generation else ""
    return out


def generation_missing(p: Dict[str, object]) -> bool:
    """A KRL profile whose controller generation is not chosen (nor stated by the robot or the cell)."""
    if not needs_generation(str(p.get("dialect"))) or generation_table(str(p["robot"]), str(p["dialect"])) is None:
        return False
    return not p.get("generation")


def generation_message(p: Dict[str, object]) -> str:
    """Why a KRL post needs a generation first, and how to give one."""
    return ("the KUKA controller generation is not stated for robot {r}. KR C2 and KR C4 take different KRL (the open "
            "posts for each differ in the program header, the axis target syntax and the routine declarations) and "
            "have different program size limits ({lim}), so lithocam does not assume one. Choose {gens} (Station, "
            "Controller, Controller generation; Session.set_generation), or state it for the robot "
            "(controller_profiles.json default_generation) or in the cell I/O file (controller_generation)").format(
                r=p["robot"], lim=", ".join("{} {}".format(g, (row or {}).get("max_lines") or "no suggestion")
                                            for g, row in (generation_table(str(p["robot"]), str(p["dialect"]))
                                                           or {}).items()),
                gens=" or ".join(generations(str(p["robot"]), str(p["dialect"]))[:2]))


def confidence(p: Dict[str, object]) -> str:
    """The label that goes with the numbers."""
    if generation_missing(p):
        return "controller generation not chosen"
    if p["state"] == "dry-run passed":
        return "dry run passed on {} at {}".format(p["dry_run"]["date"], p["dry_run"]["where"])
    if p["state"] == "edited":
        return "set by the user, dry run not recorded"
    if p.get("suggestion_source"):
        return str(table().get("confidence_label"))
    return NO_SUGGESTION


def uses_limits(dialect: str) -> bool:
    """Whether lithocam splits this dialect's programs by a profile (KRL and RAPID)."""
    from . import post
    return dialect in post.FILE_WRITERS


def _check_value(field: str, v):
    if field in ("max_lines", "max_bytes"):
        if v is None:
            return None
        if isinstance(v, bool) or int(v) != v or int(v) < 0:
            raise ControllerError("{} must be a whole number or empty (got {!r})".format(field, v))
        v = int(v)
        if v == 0:
            return 0
        lo = MIN_LINES if field == "max_lines" else MIN_BYTES
        if v < lo:
            raise ControllerError("{} must be 0 (no limit) or at least {} (got {})".format(field, lo, v))
        return v
    if field == "module_naming":
        from . import post
        try:
            post.part_names({"part_name": v}, "name", 2)
        except ValueError as e:
            raise ControllerError("module_naming: {}".format(e)) from None
        return str(v)
    if field == "source":      # round 8: a page limit source the user enters is a citation (pagebundle.citation)
        v = v if isinstance(v, dict) else str(v or "").strip()      # round 9: a mapping citation stays a mapping
        if v:
            from .studio import pagebundle
            try:
                v = pagebundle.citation(v)
            except ValueError as e:
                raise ControllerError("source: " + str(e).replace("not posted: limit_source", "the source", 1)) \
                    from None
        return v
    return str(v or "")


def signature(p: Dict[str, object]) -> str:
    """What a dry run tests: the limits, the naming and (KRL) the controller generation, as text."""
    s = "max_lines={};max_bytes={};naming={}".format(p.get("max_lines"), p.get("max_bytes"), p.get("module_naming"))
    return s + ";generation={}".format(p["generation"]) if p.get("generation") else s


def shipped_limits(p: Dict[str, object]) -> Tuple[Optional[int], Optional[int]]:
    """(max_lines, max_bytes) of the shipped suggestion the profile's suggestion_source names."""
    d = default_profile(str(p["robot"]), str(p["dialect"]), p.get("generation"), "x")
    return d.get("max_lines"), d.get("max_bytes")


def _above_shipped(p: Dict[str, object], lim: Dict[str, object]) -> bool:
    sml, smb = shipped_limits(p)
    ml, mb = lim.get("max_lines"), lim.get("max_bytes")
    return (not ml) or sml is None or int(ml) > int(sml) or (bool(mb) and (smb is None or int(mb) > int(smb)))


def change(p: Dict[str, object], changes: Dict[str, object], *, allow_change_limits: bool, note: str = "",
           date: Optional[str] = None) -> Dict[str, object]:
    """The profile with `changes` (fields of EDITABLE) applied: a new dict. Refused unless allow_change_limits. An
    unchanged value is not an edit. The state becomes edited, a passed dry run is cleared (kept in the history)."""
    if not allow_change_limits:
        raise ControllerError("changing the controller limits needs allow_change_limits=True: a wrong limit makes the "
                              "controller refuse a module or cut a program mid-path. Run the dry run afterwards.")
    bad = [k for k in changes if k not in EDITABLE]
    if bad:
        raise ControllerError("unknown profile field {}; editable: {}".format(", ".join(bad), ", ".join(EDITABLE)))
    q = copy.deepcopy(p)
    date = date or today()
    diffs = []
    changes = dict(changes)
    if "source" not in changes and str(q.get("source") or "") == str(q.get("suggestion_source") or "") and \
            q.get("source") and _above_shipped(q, {k: _check_value(k, changes.get(k, q.get(k)))
                                                   for k in ("max_lines", "max_bytes")}):
        # round 9 (audit paged_round8_audit.md: max_lines 5000 kept the shipped "MAX_LINES_X_PROG = 1400" source): a
        # limit above the shipped one, without a new citation, has no source; paging refuses until one is entered.
        # A smaller limit stays within the shipped source (pagebundle.limit_source says so)
        changes = dict({"source": ""}, **changes)
    for k, v in changes.items():
        v = _check_value(k, v)
        if v != q.get(k):
            diffs.append({"date": date, "kind": "edit", "field": k, "old": q.get(k), "new": v, "note": note})
            q[k] = v
    if not diffs:
        return q
    if q["state"] == "dry-run passed":
        q["history"].append({"date": date, "kind": "dry-run cleared", "field": "dry_run", "old": q["dry_run"],
                             "new": None, "note": "a limit changed after the dry run"})
        q["dry_run"] = None
    q["history"] += diffs
    q["state"] = "edited"
    return q


def restore(p: Dict[str, object], date: Optional[str] = None) -> Dict[str, object]:
    """Back to the suggested default of the robot. The history stays and gets a line."""
    q = default_profile(str(p["robot"]), str(p["dialect"]), p.get("generation"), str(p.get("generation_source") or ""))
    q["history"] = list(p.get("history", [])) + [{"date": date or today(), "kind": "restore", "field": "",
                                                   "old": signature(p), "new": signature(q), "note": "suggested "
                                                   "default restored"}]
    if p.get("package"):
        q["package"] = None
    return q


def set_generation(p: Dict[str, object], generation: str, *, date: Optional[str] = None, note: str = ""
                   ) -> Dict[str, object]:
    """The profile for another controller generation (KUKA: KR C2, KR C4, ...): a new dict holding the suggestion of
    that generation, state suggested. The switch is recorded in the history with the limits it replaced; a dry run
    that had passed for the other generation is cleared (kept in the history), so the new generation needs its own.
    The same generation again changes nothing. A robot whose controller family has no generations is refused."""
    robot, dialect = str(p["robot"]), str(p["dialect"])
    if generation_table(robot, dialect) is None:
        raise ControllerError("the {} controller has no generations to choose from".format(dialect))
    g = normalise_generation(generation, robot, dialect)
    if p.get("generation") == g:
        return copy.deepcopy(p)
    date = date or today()
    q = default_profile(robot, dialect, g, "chosen by the user on {}".format(date))
    hist = list(p.get("history", []))
    if p["state"] == "dry-run passed":
        hist.append({"date": date, "kind": "dry-run cleared", "field": "dry_run", "old": p["dry_run"], "new": None,
                     "note": "the dry run was for {}; {} needs its own".format(p.get("generation") or "no generation", g)})
    hist.append({"date": date, "kind": "generation", "field": "generation", "old": p.get("generation"), "new": g,
                 "note": (note + "; " if note else "") + "limits before the switch: {}; state {}".format(
                     signature(p), p["state"])})
    q["history"] = hist
    return q


def record_package(p: Dict[str, object], info: Dict[str, object]) -> Dict[str, object]:
    q = copy.deepcopy(p)
    q["package"] = dict(info, signature=signature(p))
    return q


def record_dry_run(p: Dict[str, object], outcome: str, where: str, *, module: Optional[int] = None, note: str = "",
                   date: Optional[str] = None) -> Dict[str, object]:
    """Record what happened when the dry run package was loaded on a controller or its simulator. `outcome`:
    "loaded and ran" (a pass) or "refused" (module = the module number the controller refused). Only a pass sets
    the state dry-run passed. The package must have been built for the current limits."""
    pk = p.get("package")
    if not pk:
        raise ControllerError("no dry run package was built for this profile: build it first (Dry run)")
    if pk.get("signature") != signature(p):
        raise ControllerError("the limits changed after the dry run package was built: build it again")
    if outcome not in ("loaded and ran", "refused"):
        raise ControllerError("outcome is 'loaded and ran' or 'refused' (with module), got {!r}".format(outcome))
    if not str(where).strip():
        raise ControllerError("say where the dry run was loaded: the controller simulator name or the controller")
    date = date or today()
    q = copy.deepcopy(p)
    rec = {"date": date, "where": str(where).strip(), "program": pk.get("program", ""),
           "outcome": outcome if outcome == "loaded and ran" else "refused at module {}".format(module or "?"),
           "note": note, "robot": q["robot"], "dialect": q["dialect"], "signature": signature(q),
           "generation": q.get("generation")}
    q["history"].append(dict(rec, kind="dry-run", field="", old=None, new=rec["outcome"]))
    if outcome == "loaded and ran":
        q["dry_run"] = rec
        q["state"] = "dry-run passed"
    return q


def options(p: Dict[str, object], dialect: str) -> Dict[str, object]:
    """post.write options of a profile for KRL and RAPID: {} for other dialects. A profile without a line limit gives
    max_lines 0 (one file) and unset=True."""
    if not uses_limits(dialect):
        return {}
    o: Dict[str, object] = {"part_name": p.get("module_naming") or DEFAULT_NAMING,
                            "limit_note": "controller profile: " + confidence(p)}
    src = str(p.get("source") or "").strip()
    if src and src != str(p.get("suggestion_source") or "").strip():      # round 9: every paged text says so,
        o["limit_note"] += "; USER-CITED PAGE LIMIT: {}, verify on the controller".format(src)  # with or without a path
    if dialect == "krl" and p.get("generation"):
        o["krl_generation"] = p["generation"]
    ml = p.get("max_lines")
    o["max_lines"] = 0 if ml is None else int(ml)
    if p.get("max_bytes"):
        o["max_bytes"] = int(p["max_bytes"])
    return o


def header_lines(p: Dict[str, object], dialect: str) -> List[str]:
    """The program header lines for the profile state (empty for dialects the profile does not split)."""
    if not uses_limits(dialect):
        return []
    lim = "max_lines {}{}".format(p["max_lines"] if p.get("max_lines") is not None else "not set",
                                  ", max_bytes {}".format(p["max_bytes"]) if p.get("max_bytes") else "")
    st = p["state"]
    gen = []
    if p.get("generation"):
        gen = ["controller generation {}: {}".format(p["generation"], p.get("generation_source") or "chosen")]
    return gen + _state_lines(p, lim, st)


def _state_lines(p, lim, st) -> List[str]:
    if st == "dry-run passed":
        d = p["dry_run"]
        return ["controller limits: dry run passed on {} at {} (program {}); {}".format(d["date"], d["where"],
                                                                                           d.get("program", ""), lim)]
    if st == "edited":
        last = next((h for h in reversed(p.get("history", [])) if h.get("kind") in ("edit", "import", "restore")),
                    None)
        out = ["controller limits edited on {}, dry run not recorded".format(last["date"] if last else today())]
        ch = [h for h in p.get("history", []) if h.get("kind") == "edit" and h["date"] == (last or {}).get("date")]
        out.append("  {}{}".format(lim, ("; changed " + ", ".join("{} {} -> {}".format(h["field"], h["old"], h["new"])
                                                                   for h in ch)) if ch else ""))
        return out
    if p.get("suggestion_source"):
        return ["controller limits: suggested default, not verified on this controller ({}; {})".format(
            lim, p["suggestion_source"])]
    return ["controller limits: suggested default, not verified on this controller (" + NO_SUGGESTION + "; " + lim + ")"]


def needs_ack(p: Dict[str, object], dialect: str) -> bool:
    """A production post with an edited profile and no recorded dry run needs an acknowledgement."""
    return uses_limits(dialect) and p["state"] == "edited"


def ack_message(p: Dict[str, object]) -> str:
    last = next((h for h in reversed(p.get("history", [])) if h.get("kind") in ("edit", "import", "restore")), None)
    return ("the controller limits were edited on {} and no dry run is recorded. Run the dry run on the controller "
            "or its simulator and record the outcome (Station, Controller), or post with "
            "allow_unverified_controller=True (recorded in the program header)").format(
                last["date"] if last else "an earlier date")


def export_profile(p: Dict[str, object], path) -> None:
    """Write the profile (state, history, dry run) to a small JSON file."""
    q = dict(p)
    q["package"] = None            # a package belongs to the station that built it
    Path(path).write_text(json.dumps(q, indent=1), encoding="utf-8")


def load_file(path) -> Dict[str, object]:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ControllerError("controller profile {}: {}".format(path, e)) from None
    if d.get("schema") != SCHEMA:
        raise ControllerError("{} is not a controller profile (schema {!r}, expected {})".format(
            path, d.get("schema"), SCHEMA))
    for f in ("robot", "dialect", "state"):
        if f not in d:
            raise ControllerError("controller profile {} lacks '{}'".format(path, f))
    if d["state"] not in STATES:
        raise ControllerError("controller profile {}: unknown state {!r}".format(path, d["state"]))
    for k in ("max_lines", "max_bytes", "module_naming"):
        d[k] = _check_value(k, d.get(k))
    d.setdefault("history", [])
    d.setdefault("dry_run", None)
    d.setdefault("note", "")
    d.setdefault("source", "")
    d.setdefault("suggestion_source", "")
    if d["source"] and d["source"] != d["suggestion_source"]:      # round 9: an imported user source is a citation
        d["source"] = _check_value("source", d["source"])
    if d["dialect"] == "krl":
        g = d.get("generation")
        d["generation"] = normalise_generation(g, str(d["robot"]), "krl") if g else None
        d.setdefault("generation_source", "")
    d["package"] = None
    return d


def import_profile(current: Dict[str, object], path, *, allow_change_limits: bool,
                   date: Optional[str] = None) -> Dict[str, object]:
    """The profile from a file, for a station whose profile is `current` (its robot and dialect). The dialect must
    match. The state becomes edited unless the file records a passed dry run for the same robot model and dialect
    (and for the limits the file holds)."""
    if not allow_change_limits:
        raise ControllerError("importing a controller profile changes the limits: pass allow_change_limits=True")
    d = load_file(path)
    if d["dialect"] != current["dialect"]:
        raise ControllerError("the profile is for {} programs, this station posts {}".format(d["dialect"],
                                                                                           current["dialect"]))
    if d["dialect"] == "krl":
        if current.get("generation") and d.get("generation") != current["generation"]:
            raise ControllerError("the profile is for {}, this station is set to {}: switch the generation first "
                                  "(Session.set_generation) or load a profile for {}".format(
                                      d.get("generation") or "no generation", current["generation"],
                                      current["generation"]))
        if not d.get("generation"):
            raise ControllerError("the profile file states no KUKA controller generation: it cannot be used for a "
                                  "KRL station (KR C2 and KR C4 differ)")
    date = date or today()
    dr = d.get("dry_run")
    ok = d["state"] == "dry-run passed" and dr and dr.get("robot") == current["robot"] and \
        dr.get("dialect") == current["dialect"] and dr.get("signature") == signature(d) and \
        dr.get("generation") == d.get("generation")
    d["robot"] = current["robot"]
    d["family"] = current.get("family", d.get("family", ""))
    d["suggestion_source"] = current.get("suggestion_source", "")
    if d["dialect"] == "krl":
        d["generation_source"] = current.get("generation_source") or "from the imported profile file"
    d["history"] = list(d.get("history", [])) + [{"date": date, "kind": "import", "field": "", "old":
                                                    signature(current), "new": signature(d), "note":
                                                    "imported from {}".format(Path(path).name)}]
    if ok:
        d["state"] = "dry-run passed"
    else:
        if d["state"] == "dry-run passed":
            d["history"].append({"date": date, "kind": "dry-run cleared", "field": "dry_run", "old": dr, "new": None,
                                 "note": "the file's dry run is for another robot model, dialect or limits"})
        d["state"] = "edited"
        d["dry_run"] = None
    return d


# ---------------------------------------------------------------- the profile of a station
def native_dialect(robot: str) -> str:
    from .studio import program
    return program.ROBOTS.get(robot, ("", "", ""))[2]


def of_station(station) -> Dict[str, object]:
    """The station's profile: Station.controller, else the suggestion of its robot. An untouched profile follows the
    station's robot; an edited one stays."""
    robot, dialect = station.robot, native_dialect(station.robot)
    p = station.controller
    if not p or (p.get("state") == "suggested" and not p.get("history") and
                 (p.get("robot") != robot or p.get("dialect") != dialect or
                  (needs_generation(dialect) and (not p.get("generation") or
                                                  str(p.get("generation_source", "")).startswith("stated by"))))):
        f = _fresh(station, robot, dialect)
        if p and p.get("package") and (p["package"] or {}).get("signature") == signature(f):
            f["package"] = copy.deepcopy(p["package"])          # a dry run package built for this untouched profile
        return f
    q = copy.deepcopy(p)
    if generation_table(robot, dialect) is not None:      # a station file from before the generation field
        q.setdefault("generation", None)
        q.setdefault("generation_source", "")
    return q


def _fresh(station, robot: str, dialect: str) -> Dict[str, object]:
    """The untouched profile of a station: the suggestion for the generation the cell I/O file or the robot states,
    else without a generation (the user must choose before a KRL post)."""
    g, where = _cell_generation(station) if needs_generation(dialect) else (None, "")
    if g:
        try:
            return default_profile(robot, dialect, g, "stated by the {}".format(where))
        except ControllerError:
            pass
    return default_profile(robot, dialect)


def resolve(station, dialect: str, user_options: Dict[str, object], production: bool = True,
            allow_unverified: bool = False) -> Tuple[Dict[str, object], List[str]]:
    """(post.write options from the profile, header lines) for a post. Options the caller passed (max_lines,
    max_bytes, part_name) override the profile for this post and the header says so; the profile state is then
    not stated. A production post of an edited profile without a recorded dry run raises ControllerError unless
    allow_unverified. production=False (the dry run itself): no header, no acknowledgement. FANUC TP posts one file:
    a station profile with max_lines, max_bytes or a part naming (module_naming other than the default, part_name)
    set is refused, never ignored (audit 2026-12-06)."""
    if dialect == "fanuc":
        p = of_station(station)
        lim = ["{} {}".format(k, p[k]) for k in ("max_lines", "max_bytes", "part_name") if p.get(k)]
        if p.get("module_naming") and p["module_naming"] != DEFAULT_NAMING:
            lim.append("module_naming {}".format(p["module_naming"]))
        if lim:
            raise ControllerError("the station's controller profile sets {} and lithocam posts a FANUC TP program as "
                                  "one file (paging is refused: no FANUC line limit is published). Clear the limit "
                                  "and the naming (Session.restore_controller(), or set_controller with max_lines=None, "
                                  "max_bytes=None and the default module_naming)".format(", ".join(lim)))
    if not uses_limits(dialect):
        return {}, []
    over = [k for k in ("max_lines", "max_bytes", "part_name") if k in user_options]
    p = of_station(station)
    if generation_missing(p):                    # no silent assumption: KR C2 and KR C4 take different KRL
        raise ControllerError(generation_message(p))
    gen = {"krl_generation": p["generation"]} if dialect == "krl" and p.get("generation") else {}
    if over:
        gl = header_lines(p, dialect)[:1] if gen else []
        return dict(gen), (gl + ["controller limits: overridden for this post ({}), the station's profile is not "
                                 "used".format(", ".join("{} {}".format(k, user_options[k]) for k in over))]
                           if production else [])
    if not production:
        o = options(p, dialect)
        o["limit_note"] = "DRY RUN package; " + str(o["limit_note"])
        return o, []
    if needs_ack(p, dialect) and not allow_unverified:
        raise ControllerError(ack_message(p))
    return options(p, dialect), header_lines(p, dialect)
