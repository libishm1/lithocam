# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The checks the studio applies before it posts a program, as a list of rows.

`post_checks` walks the conditions of the studio's Post (studio.app.Studio._post) in the same order and with the same
functions: program.station_key, Expansion.has_errors, leftovermap.post_gate, program.gate_records,
program.unknown_payload_tools, program.placeholder_cog_tools, controller.generation_missing (the writer's own
refusal, controller.resolve), controller.needs_ack, and the writers with their
read-back (program.write_checked, post.write_files with post.compare_gcode, posts_compat.post_program). It adds no
rule and changes none. Each row has one of three states:

  blocked   Post refuses the program for this reason
  check     Post asks a question first (default No); the text of the question is in `ask`
  ready     Post goes on without a word (a remark it only writes to the log is in `reason`)

No Qt here: the "Ready to post?" panel (studio.ready_ui) shows the rows, and the tests compare them with what Post
itself does.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .. import controller, post, posts_compat
from . import program

READY, CHECK, BLOCKED = "ready", "check", "blocked"

# the questions Post asks (title, text). The text is formatted with the numbers of the plan
ASK_UNREACHABLE = ("Unreachable samples", "{} robot samples are unreachable or colliding. "
                   "Post anyway? The program header records it.")
ASK_NO_COLLISIONS = ("No collision check", "This plan was generated without collision checks "
                     "(the Collisions box was off). Post it anyway? The program header records "
                     "it. Otherwise turn Collisions on and generate again.")
ASK_PAYLOAD = ("Payload unknown", "The mass of tool(s) {} is not known. The {} program needs load data. Post a "
               "PLACEHOLDER to set on the controller before running? Otherwise enter the spindle mass "
               "(Station spindle).")
ASK_COG = ("Centre of gravity is a placeholder", "The centre of gravity of tool(s) {} is a PLACEHOLDER "
           "estimate on the tool axis (the spindle has no body sizes or masses). Check it against your "
           "tool, then post? The program marks it PLACEHOLDER. Otherwise give the spindle a cog or "
           "per-body masses.")
ASK_CONTROLLER = ("Controller limits not verified", "{}. Post anyway?")


@dataclass
class Check:
    key: str                    # generate, fresh, errors, leftover, unreachable, collisions, gate, payload, cog,
    #                             controller, write
    state: str                  # READY, CHECK or BLOCKED
    title: str                  # what is checked, in plain words
    reason: str                 # why it has this state
    ask: Optional[Tuple[str, str]] = None      # (title, text) of the question Post asks for a CHECK row
    jump: Dict[str, object] = field(default_factory=dict)   # where the panel goes on a double click


@dataclass
class Written:
    """A program written by `write_program` (nothing is saved)."""
    text: str
    files: Optional[List[str]]          # the files of a split native program, else None
    same: bool                          # the read-back passed
    readback: str                       # one line for the log
    warnings: List[str] = field(default_factory=list)
    plug: Optional[object] = None       # the posts_compat result of a plug-in post


def default_gcode_machine() -> str:
    """The generic 3-axis machine file the studio's G-code post uses when the station names none."""
    from .app import _examples_dir
    return str(_examples_dir().parent / "gcode_machines" / "generic_3axis.json")


def write_program(station, robot, expansion, recs, dialect: str, gcode_machine: str = "",
                  unreachable_ok: int = 0, **extra) -> Written:
    """Write and read back as Post does, by dialect: G-code (post.write_files, post.compare_gcode), a plug-in post
    (posts_compat.post_program) or lithocam's own writers (program.write_checked). Raises program.PostRefused with
    the reason when the writer or the read-back refuses, or fails in any way (a missing G-code machine file, an
    IndexError): no other exception escapes (audit 2026-12-05 round 4)."""
    try:
        return _write_program(station, robot, expansion, recs, dialect, gcode_machine, unreachable_ok, **extra)
    except program.PostRefused:
        raise
    except Exception as e:          # noqa: BLE001 - every failure of a write or read-back is a refusal
        raise program.PostRefused("not posted ({}): {}: {}".format(dialect, type(e).__name__, e)) from None


def _write_program(station, robot, expansion, recs, dialect: str, gcode_machine: str = "",
                   unreachable_ok: int = 0, **extra) -> Written:
    if dialect == "gcode":
        mfile = gcode_machine or default_gcode_machine()
        warn: List[str] = []
        try:
            texts = post.write_files(recs, "gcode", machine=mfile, work_frame=station.work_frame(),
                                     warnings=warn)
        except ValueError as e:
            raise program.PostRefused("not posted (G-code, {}): {}".format(Path(mfile).name, e)) from None
        text = "\n".join(texts)
        try:
            chk = post.compare_gcode(recs, texts, machine=mfile, work_frame=station.work_frame(), account=True)
        except ValueError as e:                    # a word the reader does not model: refused, as Post does
            raise program.PostRefused("not posted (G-code, {}): read-back FAIL ({})".format(Path(mfile).name, e)) \
                from None
        line ="{} ({} of {} points, tip {:.4f} mm, axis {:.3f} deg)".format(
            "PASS" if chk.ok else "FAIL", chk.matched, chk.n, chk.max_tip_err, chk.max_axis_err) + (
            "; " + chk.unaccounted if chk.unaccounted else "")
        return Written(text, None, bool(chk.ok), line, warn)
    if posts_compat.is_post(dialect):
        info = posts_compat.info(dialect)
        # owner decision 2026-12-06: no plug-in post is verified for machine use; the Studio's Post offers it
        # SIMULATION ONLY, so the program checked here is the SIMULATION ONLY one (name _SIMONLY, its comment)
        recs = posts_compat.simulation_only(recs, dialect)
        try:
            plug = posts_compat.post_program(recs, dialect, **program.post_options(station.robot, info.native))
        except Exception as e:      # any exception from a post (vendored or ours) is a refusal with the reason
            raise program.PostRefused("not posted ({}): {}".format(dialect, e)) from None
        # a paged program is FAIL with or without a parser (posts_compat.post_program): Blocked, never "none"
        line = plug.readback if info.parser or plug.readback.startswith("FAIL") else (
            "none (generated only: check the program on the controller's simulator before use)")
        # round 11: a folder-mode program's unmarked text is never shown (its warning and files are), and the
        # SIMULATION ONLY warning is listed once (the adapter puts it first in plug.warnings)
        text = posts_compat.sim_folder_preview(dialect, plug) if plug.sim_folder else plug.text()
        warns = [posts_compat.sim_warning(dialect)]
        warns += [w for w in plug.warnings if w not in warns]
        return Written(text, None, plug.readback == "PASS",
                       line + (" (SIMULATION ONLY, folder)" if plug.sim_folder else " (SIMULATION ONLY)"),
                       warns + ["blocked: " + b for b in plug.blocked], plug)
    done = program.write_checked(station, robot, recs, dialect, unreachable_ok=unreachable_ok, **extra)
    return Written(done.text, done.files, True, "; ".join(done.readback), list(done.warnings))


def _first_bad_sample(expansion) -> Optional[int]:
    at = 0
    for s in expansion.segments:
        bad = [k for k, ok in enumerate(s.ok) if not ok]
        if bad:
            return at + bad[0]
        at += len(s.q)
    return None


def post_checks(station, prog, expansion, tools, dialect: str, robot=None, leftover=None,
                generating: Optional[str] = None, gcode_machine: str = "", write: bool = True) -> List[Check]:
    """The rows of "Ready to post?" for the plan `expansion` of program `prog` in `dialect`.

    leftover: the leftover map on screen (lithocam.leftovermap.LeftoverMap) or None. generating: the name of the
    program a Generate is running for, else None. write: also write the program and read it back (the last row);
    there is no such row while a row is blocked, as Post stops there. A CHECK row is taken as answered Yes for the rows after it, as in the
    preview the studio shows after Generate. Any exception on the way is a Blocked write row with the reason, never
    raised (audit 2026-12-05 round 4)."""
    rows: List[Check] = []
    try:
        return _post_checks(rows, station, prog, expansion, tools, dialect, robot, leftover, generating, gcode_machine,
                            write)
    except Exception as e:          # noqa: BLE001 - the rows so far, then the failure as a refusal
        rows.append(Check("write", BLOCKED, "The program was refused when written",
                          "{}: {}".format(type(e).__name__, e), jump={"kind": "output"}))
        return rows


def _post_checks(rows: List[Check], station, prog, expansion, tools, dialect: str, robot=None, leftover=None,
                 generating: Optional[str] = None, gcode_machine: str = "", write: bool = True) -> List[Check]:
    from .. import leftovermap
    ex = expansion
    if generating:
        rows.append(Check("generate", BLOCKED, "Generate is still running",
                          "'{}' is still generating. Post when it has finished.".format(generating)))
        return rows
    if ex is None:
        rows.append(Check("generate", BLOCKED, "No result yet",
                          "Nothing is generated yet. Press Generate (F5): the post uses the verified robot "
                          "positions.", jump={"kind": "generate"}))
        return rows
    if getattr(ex, "origin", "") and not ex.key:
        rows.append(Check("generate", BLOCKED, "This result is for replay only",
                          "{} is replayed only (a posted program or a stale result). Generate, then post.".format(
                              ex.origin), jump={"kind": "generate"}))
        return rows
    rows.append(Check("generate", READY, "A result exists", "The program was generated."))
    name = getattr(prog, "name", "the program")
    if prog is None or ex.key != program.station_key(station, prog, bool(ex.collisions)):
        rows.append(Check("fresh", BLOCKED, "Result is out of date",
                          "'{}' changed (or is not the generated program) since the last Generate. Generate it "
                          "again, then post.".format(name), jump={"kind": "generate"}))
        return rows
    rows.append(Check("fresh", READY, "Result is current",
                      "Generated after the last change to the station and '{}'.".format(name)))
    blocked = False
    if ex.has_errors:
        errs = [i for i in ex.issues if i.severity == "error"]
        first = next((i.step for i in errs if i.step is not None), None)
        refused = sum(1 for i in errs if "link refused" in i.message)
        if refused == len(errs):
            title = "{} move{} between cuts {} refused".format(refused, "" if refused == 1 else "s",
                                                             "was" if refused == 1 else "were")
        else:
            title = "{} error{} must be fixed".format(len(errs), "" if len(errs) == 1 else "s")
        rows.append(Check("errors", BLOCKED, title,
                          "{} error(s) must be fixed first: {}".format(
                              len(errs), " | ".join(i.message for i in errs[:3]) +
                              (" | ..." if len(errs) > 3 else "")),
                          jump={"kind": "problems", "step": first}))
        blocked = True
    else:
        rows.append(Check("errors", READY, "No errors", "No error stands in the result."))
    chk = leftovermap.post_gate(leftover)
    if chk["blocks"]:
        rows.append(Check("leftover", BLOCKED, "A cut goes into the part beyond tolerance",
                          chk["message"].replace("not posted: ", "", 1) + ". Fix the toolpath and generate again.",
                          jump={"kind": "leftover"}))
        blocked = True
    else:
        rows.append(Check("leftover", READY, "No cut into the part beyond tolerance" if chk["status"] == "passed"
                          else "No leftover check was run",
                          chk["message"][:1].upper() + chk["message"][1:] + (
                              ". This does not stop Post." if chk["status"] != "passed" else "."),
                          jump={"kind": "leftover"}))
    recs = ex.records
    allow_ur = False
    if True:        # every dialect, G-code included, goes through the post gate (as Post, audit 2026-12-05)
        allow_ur = True
        if ex.unreachable:
            rows.append(Check("unreachable", CHECK, "{} point{} on the path {} out of reach or touch{} something".format(
                                  ex.unreachable, "" if ex.unreachable == 1 else "s",
                                  "is" if ex.unreachable == 1 else "are", "es" if ex.unreachable == 1 else ""),
                              "They are red in the 3D view. Post asks before it goes on; a Yes is written into the "
                              "program header.",
                              ask=(ASK_UNREACHABLE[0], ASK_UNREACHABLE[1].format(ex.unreachable)),
                              jump={"kind": "sample", "sample": _first_bad_sample(ex)}))
        else:
            rows.append(Check("unreachable", READY, "Every point on the path is in reach",
                              "No point is out of reach or touches something."))
        if not ex.collisions:
            rows.append(Check("collisions", CHECK, "Contact with table, robot or part was not checked",
                              "This result was generated without collision checks. Post asks before it goes on; a "
                              "Yes is written into the program header. Otherwise tick Check collisions and generate "
                              "again.", ask=ASK_NO_COLLISIONS, jump={"kind": "collisions"}))
        else:
            rows.append(Check("collisions", READY, "No contact with table, robot or part",
                              "Every move was checked for contact."))
        if not ex.has_errors:
            try:
                recs = program.gate_records(station, ex, True, True, tools)
                rows.append(Check("gate", READY, "Water and cell outputs are set", "The cell has what the tools of this program need."))
            except program.PostRefused as e:
                # the title names the kind of refusal, never a cause it does not know (S4 2026-12-07: every refusal of
                # gate_records read "A cell output is missing", also a controller generation not chosen); the reason
                # is the gate's own text
                title = ("Required cell data is not entered" if getattr(e, "sim_only", False)
                         else "The post gate refuses this program")
                rows.append(Check("gate", BLOCKED, title, str(e).replace("not posted: ", "", 1),
                                  jump={"kind": "station"}))
                blocked = True
    extra: Dict[str, object] = {}
    if dialect != "gcode" and not posts_compat.is_post(dialect):
        loads = dialect in ("krl", "rapid", "fanuc")    # FANUC: post_fanuc refuses both too (post._payload_gate)
        unknown = program.unknown_payload_tools(recs) if loads else []
        if unknown:
            rows.append(Check("payload", CHECK, "Tool weight is a placeholder",
                              "The mass of tool(s) {} is not known. Post asks before it writes a PLACEHOLDER load "
                              "to set on the controller.".format(", ".join(unknown)),
                              ask=(ASK_PAYLOAD[0], ASK_PAYLOAD[1].format(", ".join(unknown), dialect.upper())),
                              jump={"kind": "station"}))
            extra["allow_unknown_payload"] = True
        elif loads:
            rows.append(Check("payload", READY, "Tool weight is known", "Every tool has a mass."))
        cogs = program.placeholder_cog_tools(recs) if loads else []
        if cogs:
            rows.append(Check("cog", CHECK, "Centre of gravity is a placeholder",
                              "The centre of gravity of tool(s) {} is a PLACEHOLDER estimate. Post asks before it "
                              "goes on; check it against your tool.".format(", ".join(cogs)),
                              ask=(ASK_COG[0], ASK_COG[1].format(", ".join(cogs))), jump={"kind": "station"}))
            extra["allow_placeholder_cog"] = True
        elif loads:
            rows.append(Check("cog", READY, "Centre of gravity is set", "No tool has a placeholder centre of gravity."))
        prof = controller.of_station(station)
        if controller.uses_limits(dialect) and controller.generation_missing(prof):
            # the writer refuses (controller.resolve in program.write_checked): Post asks the questions above first,
            # then refuses. With this row the refusal shows without writing the program (post_reason)
            msg = controller.generation_message(prof)
            rows.append(Check("controller", BLOCKED, "The controller generation is not chosen",
                              msg[:1].upper() + msg[1:] + ".", jump={"kind": "station"}))
            blocked = True
        elif controller.needs_ack(prof, dialect):
            text = controller.ack_message(prof).capitalize()
            rows.append(Check("controller", CHECK, "Controller limits are not verified",
                              "The controller limits were edited and no dry run is recorded. Post asks before it "
                              "goes on. Run the dry run and record its outcome on the Station page.",
                              ask=(ASK_CONTROLLER[0], ASK_CONTROLLER[1].format(text)), jump={"kind": "station"}))
            extra["allow_unverified_controller"] = True
        elif controller.uses_limits(dialect):
            rows.append(Check("controller", READY, "Controller limits are verified",
                              "Controller limits: {}.".format(controller.confidence(prof))))
    if not write:
        return rows
    if blocked:
        return rows             # Post stops at the blocked row: the program is not written
    try:
        done = write_program(station, robot, ex, recs, dialect, gcode_machine,
                             unreachable_ok=ex.unreachable if allow_ur else 0, **extra)
    except program.PostRefused as e:
        text = str(e).replace("not posted: ", "", 1)
        rows.append(Check("write", BLOCKED, "The program was refused when written", text,
                          jump={"kind": "station" if "controller" in text.lower() else "output"}))
        return rows
    if done.same:
        rows.append(Check("write", READY, "Program reads back the same as the result",
                          "{} lines ({}); read-back: {}".format(done.text.count("\n"), dialect, done.readback),
                          jump={"kind": "output"}))
    elif str(done.readback).startswith("FAIL"):
        # a program (G-code or a plug-in post) that reads back different from the plan is refused by Post (claim C3:
        # nothing is written); only a generated-only plug-in post (read-back "none") stays a Check
        rows.append(Check("write", BLOCKED, "Program does not read back the same",
                          "Read-back of the {} program: {}. Post refuses it: nothing is written.".format(
                              dialect, done.readback), jump={"kind": "output"}))
    else:
        rows.append(Check("write", CHECK, "Program does not read back the same",
                          "Read-back of the {} program: {}. Post still offers to save the file: check it on the "
                          "controller's simulator before use.".format(dialect, done.readback),
                          jump={"kind": "output"}))
    return rows


def summary(rows: List[Check]) -> Tuple[str, str]:
    """(state of the whole list, one line): blocked when any row is, else check when any row is, else ready."""
    nb = sum(1 for r in rows if r.state == BLOCKED)
    nc = sum(1 for r in rows if r.state == CHECK)
    if nb:
        return BLOCKED, "Not ready to post: {} blocked{}".format(nb, ", {} to check".format(nc) if nc else "")
    if nc:
        return CHECK, "Post will ask {} question{} first".format(nc, "" if nc == 1 else "s")
    return READY, "Ready to post"
