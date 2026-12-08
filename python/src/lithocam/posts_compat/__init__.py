# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Plug-in posts: controller dialects written by post files with the RobotPost interface.

    from lithocam.posts_compat import names, info, post_program
    r = post_program(records, "fanuc_r30ia")       # PostResult: files, main, warnings, readback
    print(r.text())

lithocam.post.write(records, "fanuc_r30ia") gives the main program text, post.write_files every file. The vendored
posts come from ros-industrial-attic/robodk_postprocessors (Apache-2.0, vendor/NOTICE). A post without a read-back
parser is "generated only": check its programs on the controller's simulator before use. docs/POSTPROCESSORS.md,
"Plug-in posts".
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from . import parsers, registry
from .adapter import PostFailed, PostResult, PostSandboxError, run_post
from .registry import (PostInfo, by_maker, for_generation, for_native, generation_of, names, post_for_generation)


# Owner decision 2026-12-06 (0.1.0a3): no plug-in post is verified for machine use, the vendored FANUC posts
# included (a FANUC machine program goes through lithocam's native writer, dialect "fanuc"). The post gate paths
# (api.Session.post, the Studio's Post, studio.postchecks) refuse a machine post through a plug-in and post SIMULATION
# ONLY on request: the program name ends with _SIMONLY and a SIMULATION ONLY comment heads the program. post_program
# stays the inspection with its read-back; write and write_files (and post.write) hand out SIMULATION ONLY text only
# (round 10/11), and never the text of a folder-mode program.
MACHINE_REFUSAL = "not yet verified for machine use; SIMULATION ONLY available"
SIM_SUFFIX = "_SIMONLY"


def machine_refusal(dialect: str) -> str:
    """The refusal of a machine post through plug-in post `dialect`."""
    return "not posted ({}): the plug-in post {} is {} (post it SIMULATION ONLY, or use the robot's native " \
           "dialect)".format(dialect, dialect, MACHINE_REFUSAL)


def sim_warning(dialect: str) -> str:
    return "SIMULATION ONLY: plug-in post {} is not yet verified for machine use; this program is for the " \
           "controller's simulator only".format(dialect)


SIM_FILE = "SIMULATION_ONLY.txt"       # folder mode: the warning file inside <program>_SIMONLY/


def sim_folder_note(dialect: str, lost: str) -> str:
    """The warning of folder mode (owner decision 2026-12-06): the post cannot keep the marks in its files."""
    return ("SIMULATION ONLY (folder): the plug-in post {} {}, so its files carry no SIMULATION ONLY mark of their "
            "own; they are saved only inside a folder <program>_SIMONLY beside {}".format(dialect, lost, SIM_FILE))


SIM_FILE_HEAD = "SIMULATION ONLY. Not verified for machine use. Do not load on a controller.\n"


def sim_file_text(dialect: str, plan_key, version: str, files: Sequence[str] = ()) -> str:
    """The text of SIMULATION_ONLY.txt in a folder-mode program folder; `files` (round 11): every file lithocam put
    in the folder, one "file: <path>" line each, so an older folder is replaced only when it holds exactly these."""
    from ..post import ALPHA_BANNER
    return (SIM_FILE_HEAD + ALPHA_BANNER + "\n" +
            "The program files in this folder carry no SIMULATION ONLY mark of their own.\n"
            "plan key: {}\nlithocam version: {}\npost: {}\n".format(plan_key or "none", version, dialect) +
            "".join("file: {}\n".format(f) for f in files))


def sim_file_listed(text: str) -> Optional[List[str]]:
    """The files an older SIMULATION_ONLY.txt of lithocam lists (sim_file_text), or None when it is not one."""
    if not text.startswith(SIM_FILE_HEAD):
        return None
    return [ln[len("file: "):] for ln in text.splitlines() if ln.startswith("file: ")]


def sim_folder_preview(dialect: str, res) -> str:
    """What the Studio and the post checks show for a folder-mode program instead of its unmarked text (round 11):
    the warning and the files that go into the folder."""
    return ("; SIMULATION ONLY (folder mode): the plug-in post {} {}.\n; Its files carry no SIMULATION ONLY mark of "
            "their own, so their text is not shown here; they are saved only inside a folder <program>_SIMONLY "
            "beside {}:\n".format(dialect, res.sim_folder, SIM_FILE) +
            "".join(";   {}\n".format(p) for p in res.files))


def is_simulation_only(recs: Sequence) -> bool:
    """Whether the records post SIMULATION ONLY: the start record's name ends with _SIMONLY."""
    first = recs[0] if recs else None
    return first is not None and getattr(first, "kind", "") == "start" and \
        str(first.data.get("name", "")).endswith(SIM_SUFFIX)


def simulation_only(recs: Sequence, dialect: str) -> List:
    """The records of a SIMULATION ONLY plug-in post: the program name carries _SIMONLY (once) and a comment with
    sim_warning follows the start record."""
    from ..post import Rec
    recs = list(recs)
    if not recs or getattr(recs[0], "kind", "") != "start":
        recs.insert(0, Rec("start", {"name": "lithocam"}))
    d = dict(recs[0].data)
    if not str(d.get("name", "lithocam")).endswith(SIM_SUFFIX):
        d["name"] = str(d.get("name", "lithocam")) + SIM_SUFFIX
    return [Rec("start", d), Rec("comment", {"text": sim_warning(dialect)})] + recs[1:]


def is_post(dialect: str) -> bool:
    return isinstance(dialect, str) and dialect in registry.discover()


def info(dialect: str) -> PostInfo:
    return registry.get(dialect)


def post_program(recs: Sequence, dialect: str, check: bool = True, **options) -> PostResult:
    """Post and read back (_post_program). Every exception that is not a refusal (ValueError, PostSandboxError),
    from the post or from the read-back parser, is a refusal PostFailed with the reason (audit 2026-12-05)."""
    try:
        return _post_program(recs, dialect, check, **options)
    except (ValueError, PostSandboxError):
        raise
    except (Exception, SystemExit) as e:
        raise PostFailed("not posted ({}): {}: {}".format(dialect, type(e).__name__, e)) from e


def _post_program(recs: Sequence, dialect: str, check: bool = True, **options) -> PostResult:
    """Post the records with a plug-in post. With `check` and a read-back parser, the program is read back and
    compared with the records (joints, poses, external axis); the result is in PostResult.readback ("PASS",
    "FAIL: ...", or "none" for a generated-only post or check=False: not read back). check=False is for inspection
    only (every file in the result, labelled "none"): write and write_files refuse it. A paged program (the post split
    it into pages called from a wrapper) is "FAIL: ..." whatever `check` and the parser: its main file holds the
    first page only (audit 2026-12-05). Not read back (no parser, or check=False), a program is also FAIL when it is
    over the post's own size limit (PostResult.page_limit, its MAX_LINES_X_PROG) or the post pages or changes it
    there, or when the post writes more files for it than for a two-motion program (paging of a post whose limit is
    unknown): owner rule C3, 2026-12-05."""
    i = registry.get(dialect)
    recs = list(recs)
    if "_no_paging" in options:     # round 9: lifting the post's size limit is lithocam's own second run, never an option
        raise ValueError("not posted ({}): _no_paging is internal; a caller cannot lift the post's size limit "
                         "(MAX_LINES_X_PROG)".format(dialect))
    if "_sim_probe" in options:     # folder mode: the probe of the post's marks is lithocam's own run
        raise ValueError("not posted ({}): _sim_probe is internal".format(dialect))
    from .. import post as _p                  # the native writers' checks (rounds 7, 8: WAIT inf(sec), calls)
    nat = i.native if i.native in ("krl", "rapid", "urscript") else dialect
    io = _p._process(list(recs), {"io": options["io"]} if options.get("io") is not None else {}, nat)[0].io
    routines = _p.declared_routines(options, io, nat)
    _p.check_call_names(recs, nat, routines)
    for k, x in enumerate(recs):               # a gripper template: declared routines and lithocam's forms only
        if getattr(x, "kind", "") == "gripper" and options.get("gripper_call") and nat in ("krl", "rapid", "urscript"):
            try:
                _p._template_lines(_p._gripper_call(x, options, i.name, k), nat, routines)
            except _p.RecordNotPosted:
                raise
            except ValueError as e:
                raise _p.RecordNotPosted(i.name, k, "gripper", "has a gripper statement template that is not "
                                         "posted: {}".format(e)) from None
    recs = _p.checked_waits(recs, dialect)
    if options.get("calibration") is not None and i.native == "urscript":   # the read-back compares calibrated joints
        from ..urcal import calibrated_records
        recs = calibrated_records(recs, options.pop("calibration"))
    if is_simulation_only(recs):               # the alpha banner (owner decision 2026-12-07); adapter.sim_lost requires
        recs = _p.with_alpha(recs)             # it in every program file, else the post saves in folder mode
    r = run_post(i, recs, **options)
    r.readback = "none"
    paged = _paged_note(r)
    ok, msg = True, ""
    if check and i.parser:
        ok, msg = parsers.roundtrip(list(recs), r, i.parser, base_frame=options.get("base_frame"),
                                    fk=options.get("fk"), pulses_per_deg=options.get("pulses_per_deg"))
        if not ok:
            msg += paged
        r.readback = "PASS" if ok else "FAIL: " + msg
    if paged and ok:            # not read back (check=False, no parser), or read back: a paged program is incomplete
        ok, msg = False, "the program is not complete in its main file" + paged
        r.readback = "FAIL: " + msg
    if ok and not (check and i.parser) and r.page_limit is not None:
        # not read back: whether the post paged or changed the program at its own size limit is seen by posting it
        # again with the limit lifted. A program the limit changed is refused: its paging is not read back here
        # (owner rule C3, 2026-12-05). A post that states no limit is "unknown": only a wrapper page is seen
        longest = len(r.text().splitlines())          # the main program file (others may be binary, e.g. .urp)
        free = run_post(i, recs, **dict(options, _no_paging=True, warnings=[]))
        if free.files != r.files or longest > r.page_limit:
            # paged or changed at the limit, or a file longer than the post's stated limit (the UR posts keep one
            # file and leave the limit to RoboDK's streaming): not read back, so not posted
            ok, msg = False, ("the program is over the post's own size limit (MAX_LINES_X_PROG = {:g} in {}; its "
                              "main file has {} lines{}); without a read-back it is not posted. Use the robot's own "
                              "dialect or a shorter program".format(
                                  r.page_limit, i.file, longest,
                                  "" if free.files == r.files else ", and the post pages or changes it there"))
            r.readback = "FAIL: " + msg
    if ok and not (check and i.parser):
        # any post, its limit stated or unknown: a post whose set of files grows with the program pages it in its
        # own way. The same records cut to two motions are posted once more; a different number of files is refused
        motion = [k for k, x in enumerate(recs) if getattr(x, "kind", "") in ("movej", "movel", "movec")]
        if len(motion) > 2:
            cut = set(motion[2:])
            short = [x for k, x in enumerate(recs) if k not in cut]
            few = run_post(i, short, **dict(options, warnings=[]))
            if len(few.files) != len(r.files):
                ok, msg = False, ("the post {} writes {} files for this program and {} for a two-motion one: it pages "
                                  "the program in its own way (size limit {}), which is not read back, so it is not "
                                  "posted".format(i.name, len(r.files), len(few.files),
                                                  "unknown" if r.page_limit is None else
                                                  "MAX_LINES_X_PROG = {:g} in {}".format(r.page_limit, i.file)))
                r.readback = "FAIL: " + msg
    if ok:                                     # round 8: a post that cuts or renames a called routine is refused
        import re as _re
        # code only (round 9: a comment holding the name hid a cut call): each line before its comment mark
        mark = {"krl": ";", "rapid": "!", "urscript": "#"}.get(nat, "!")
        body = "\n".join(ln.split(mark, 1)[0].split("//", 1)[0] for t in r.texts() if isinstance(t, str)
                         for ln in t.splitlines())
        for x in recs:
            nm = str(x.data.get("name", "")) if getattr(x, "kind", "") == "call" else ""
            if nm and not _re.search(r"(?<![\w$]){}(?![\w$])".format(_re.escape(nm)), body,
                                     0 if nat == "urscript" else _re.I):
                ok, msg = False, ("the post {} does not write the called routine '{}' as named (cut or renamed, "
                                  "e.g. to its own name length): a changed call is not posted".format(i.name, nm))
                r.readback = "FAIL: " + msg
                break
    if not ok:
        r.warnings.append("read-back check failed: " + msg)
    return r


def _paged_note(r: PostResult) -> str:
    """Why a read-back of a paged program fails: the vendored RoboDK posts split a program longer than their page
    limit (MAX_LINES_X_PROG, e.g. 1400 lines for KUKA_KRC4) into pages <name>, <name>1, ... called in order from a
    wrapper <name>Main. The main file lithocam names and writes at the asked path is the first page; it holds part of
    the plan only, so the post is refused (not a parser tolerance). "" when the program is not paged."""
    from pathlib import PurePosixPath
    stem = PurePosixPath(r.main).stem
    suffix = PurePosixPath(r.main).suffix.lower()
    wrap = [p for p in r.files if PurePosixPath(p).stem.lower() == (stem + "main").lower()
            and PurePosixPath(p).suffix.lower() == suffix]
    if not wrap:
        return ""
    pages = sorted(p for p in r.files if p not in wrap and PurePosixPath(p).suffix.lower() == suffix)
    return ("; the plug-in post split the program into pages {} called in order from {} (the post's own page "
            "limit): the main file {} holds the first page only. A paged plug-in program is not posted: use the "
            "robot's own dialect (lithocam's writer splits at exact stops under the controller profile)".format(
                ", ".join(pages), wrap[0], r.main))


def _checked(recs: Sequence, dialect: str, **options) -> PostResult:
    """post_program, refused (ValueError) when the program does not read back equal to the records: a failed
    read-back (a paged program, a changed target) is never returned as a program. check=False is refused for a post
    with a read-back parser: a program text is handed out only after its read-back (post_program inspects)."""
    try:
        return _checked_post(recs, dialect, **options)
    except (ValueError, PostSandboxError):
        raise
    except (Exception, SystemExit) as e:    # an unknown name, a bad option: a refusal, never raw (round 4)
        raise PostFailed("not posted ({}): {}: {}".format(dialect, type(e).__name__, e)) from e


def _checked_post(recs: Sequence, dialect: str, **options) -> PostResult:
    if not options.get("check", True) and registry.get(dialect).parser:
        raise ValueError("not posted ({}): write and write_files hand out a program only after its read-back; "
                         "check=False is for posts_compat.post_program, whose result is labelled not read back "
                         "(readback 'none')".format(dialect))
    if not is_simulation_only(list(recs)):      # round 11: write and write_files hand out SIMULATION ONLY text only
        raise ValueError(machine_refusal(dialect))
    r = post_program(recs, dialect, **options)
    if r.readback.startswith("FAIL"):
        raise ValueError("not posted ({}): the program does not read back equal to the records: {}".format(
            dialect, r.readback))
    if r.sim_folder:    # folder mode: text without its folder and warning file would carry no mark
        raise ValueError("not posted ({}, SIMULATION ONLY): the post {}; its program is handed out only as a folder "
                         "<program>_SIMONLY with {}: use Session.post(..., path=..., simulation_only=True)".format(
                             dialect, r.sim_folder, SIM_FILE))
    return r


def write(recs: Sequence, dialect: str, **options) -> str:
    """Main program text. Raises ValueError when the read-back fails."""
    return _checked(recs, dialect, **options).text()


def write_files(recs: Sequence, dialect: str, **options) -> List[str]:
    """Text of every saved file, main program first. Raises ValueError when the read-back fails."""
    return _checked(recs, dialect, **options).texts()


def extension(dialect: str) -> str:
    e = registry.get(dialect).extension
    return "." + e if e else ".txt"


def joint_targets(text: str, dialect: str) -> List[List[float]]:
    """Joint targets (radians) read back from a plug-in post's program; [] when the post has no parser. Poses of
    Cartesian moves are not joints: use parsers.parse for every motion."""
    i = registry.get(dialect)
    if not i.parser:
        return []
    return [m["q"] for m in parsers.parse(text, i.parser) if m.get("q") is not None]


__all__ = ["PostFailed", "PostInfo", "PostResult", "PostSandboxError", "by_maker", "extension", "for_generation", "for_native",
           "generation_of", "post_for_generation", "info", "is_post",
           "joint_targets", "names", "post_program", "write", "write_files"]
