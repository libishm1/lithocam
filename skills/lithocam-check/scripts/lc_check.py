# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lc_check: one-line validation for agents. Prints exactly one line, `PASS ...` or `FIX: ...`, and exits 0 or 1.

    python lc_check.py env                                 # lithocam, the C++ core and Tesseract importable
    python lc_check.py station STATION.lcs.json [PROGRAM] [--dialect D]
                                                           # load, simulate WITH collisions, post gate, read-back
    python lc_check.py ee END_EFFECTOR.json [--robot ROBOT] # end-effector file: schema and geometry rules
    python lc_check.py posted STATION.lcs.json PROGRAM_FILE # replay a posted program on the station's robot
    python lc_check.py fix "MESSAGE"                       # the fix for an error message (no lithocam needed)

Run it after every step. A FIX line names one change; make it and run lc_check again. Stop and ask the owner
after two FIX lines in a row for the same cause.

The check never passes an allow_* flag: a program that needs one is a FIX, not a PASS. A PASS means the plan
was collision-checked against the cell model and the posted targets read back equal; it is NOT proof of
clearance. The owner checks the simulation by eye in the studio before any use, and every program is for
simulation until the cell's hardware gate is passed.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

# (pattern in the lithocam message, the fix). First match wins. Fixes never suggest an allow_* flag.
FIXES = [
    (r"EXAMPLE value, counts as not entered|EXAMPLE values?, not entered for this cell",
     "the station holds EXAMPLE values (examples and simulation only): ask the owner for the cell's own values and "
     "enter them on the Cell setup page (the refusal names each one); until then post SIMULATION ONLY "
     "(Session.post(..., sim_only=True))"),
    (r"no cable allowance is entered",
     "enter the cell's cable allowance: Session.set_cable_allowance({...}) with a limit measured on the cell (jog the "
     "robot slowly and watch the clamp nearest the spindle) or the five dressing measurements L, D0, R, r, h "
     "(docs/STATUE_MILLING.md); a turntable needs its own entry"),
    (r"_lithocam not found",
     "build the C++ core (bindings/README.md) or set LITHOCAM_CORE to the folder holding _lithocam"),
    (r"No module named 'lithocam'|lithocam is not importable",
     "set PYTHONPATH to <lithocam>/python/src"),
    (r"needs tesseract-robotics|No module named 'tesseract",
     "collision checks need tesseract-robotics in this Python; ask the owner to install it (installs need approval)"),
    (r"unknown robot",
     "use a robot key the message lists (api.robots() gives them all)"),
    (r"unknown step",
     "use a step id from: python -m lithocam.studio.api steps"),
    (r"has no parameter",
     "rename the parameter to one the message lists (api.step(KIND) gives every parameter with its unit)"),
    (r"no tool '",
     "pick a tool id from Session.tools(FAMILY), for example Session.tools('raster') for ball and flat mills"),
    (r"load a part first",
     "call Session.load_part(PATH) with an .stl (mm, z up) or a height-field .npz before simulate"),
    (r"part file not found|part file must be",
     "give load_part an existing .stl (mm, z up) or height-field .npz path"),
    (r"outside the limits",
     "use joint values (deg) inside the limits the message prints"),
    (r"out of reach",
     "the target pose is outside the robot's reach: move it toward the robot or give joints instead"),
    (r"collisions is a required choice",
     "run Session.simulate(PROGRAM, collisions=True) before post (do not pass allow_no_collisions)"),
    (r"without collision checks",
     "simulate again with collisions=True, then post (do not pass allow_no_collisions)"),
    (r"unreachable or colliding",
     "move the work frame toward the robot (set_work_frame, metres) or shrink the part or stepover region, "
     "simulate again until 0 unreachable; Result.messages names the step (do not pass allow_unreachable)"),
    (r"controller generation is not stated|controller generation",
     "ask the owner which KUKA controller the cell has, then Session.set_generation('KR C4') or ('KR C2')"),
    (r"is generated only",
     "post in a parsed post of the robot's family (posts_compat.by_maker()) or the native dialect; a generated-only "
     "post needs the owner's decision and a check on the controller maker's simulator"),
    (r"mass is not known|unknown payload|allow_unknown_payload",
     "ask the owner for the real tool and spindle mass and enter it (tool library mass_kg / holder_mass_kg, "
     "spindle mass_kg); do not pass allow_unknown_payload"),
    (r"PLACEHOLDER|placeholder_cog|centre of gravity",
     "ask the owner for the centre of gravity or the body masses (Spindle cog_mm / body_masses_kg); do not pass "
     "allow_placeholder_cog"),
    (r"dry run not recorded|allow_unverified_controller|edited .*dry run",
     "run Session.dry_run(PATH); the owner loads it on the controller simulator and records the outcome with "
     "Session.record_dry_run(...); do not pass allow_unverified_controller"),
    (r"no line limit|allow_unsplit",
     "ask the owner for the controller's line limit; the owner sets it in the controller profile (a recorded "
     "change, lithocam-posts) and records a dry run on the controller simulator"),
    (r"run wet only|water output",
     "add a water output to the cell I/O file (Station.cell_io, docs/CELL_IO.md) or choose a dry tool; the coolant "
     "is plain water"),
    (r"spindle.reverse|spindle reverse|reverse output",
     "define spindle.reverse in the cell I/O file (docs/CELL_IO.md) or remove the tap step"),
    (r"heavier than|piece_mass_limit",
     "slice the freed piece as the message says, or ask the owner for the lifting limit of the cell"),
    (r"is for another controller|runs '",
     "post in the robot's own dialect (leave dialect empty) or 'cl'"),
    (r"unknown dialect",
     "use a dialect from api.dialects() or api.dialects(plugins=True)"),
    (r"do not read back|differ from the planned|not where the planned joints",
     "read-back failed: this is a lithocam defect, not a setting; stop and report the station file to the owner"),
    (r"replayed only|stale",
     "simulate the program again (collisions=True), then post"),
    (r"GEN_FAILED|raised",
     "a step generator failed: read Result.issues for the step index and message, fix that step's parameters"),
    (r"STEP_NOT_READY|cannot run",
     "a step is not ready (tool, target, part or stock missing): Result.issues names the step and what is missing"),
]


def fix_for(message: str) -> str:
    """The fix line for a lithocam error message (first matching rule; else the message itself)."""
    text = str(message)
    for pat, fix in FIXES:
        if re.search(pat, text):
            return fix
    return "read the message and change the named input: " + text.splitlines()[0][:300]


def _say(ok: bool, text: str) -> int:
    print(("PASS " if ok else "FIX: ") + " ".join(str(text).split()))
    return 0 if ok else 1


def _bootstrap():
    try:
        import lithocam  # noqa: F401
        return
    except ImportError:
        pass
    for p in Path(__file__).resolve().parents:
        if (p / "python" / "src" / "lithocam").is_dir():
            sys.path.insert(0, str(p / "python" / "src"))
            return


def check_env() -> int:
    _bootstrap()
    try:
        from lithocam.studio import api  # noqa: F401  (loads the C++ core)
    except Exception as e:  # noqa: BLE001
        return _say(False, fix_for(str(e)))
    try:
        import tesseract_robotics  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return _say(False, fix_for("needs tesseract-robotics: " + str(e)))
    return _say(True, "env: lithocam, the C++ core and tesseract-robotics import")


def check_station(path: str, program: str = "", dialect: str = "") -> int:
    _bootstrap()
    try:
        from lithocam.studio import api
    except Exception as e:  # noqa: BLE001
        return _say(False, fix_for(str(e)))
    if not Path(path).is_file():
        return _say(False, "station file not found: {} (Session.save(PATH) writes one)".format(path))
    try:
        s = api.Session.open(path)
    except Exception as e:  # noqa: BLE001
        return _say(False, "the station file does not load ({}); compare it with api.station_schema()".format(
            str(e).splitlines()[0][:200]))
    names = s.programs()
    if not names:
        return _say(False, "the station has no program: Session.program('Program1').add(...)")
    name = program or names[0]
    if name not in names:
        return _say(False, "no program '{}'; programs: {}".format(name, ", ".join(names)))
    planned = [st.kind for st in s._prog(name).steps if api.step(st.kind)["status"] == "planned"]
    if planned:
        return _say(False, "step(s) {} are planned, not built (posted as comments only): replace them with done "
                           "steps (api.steps() shows the status)".format(", ".join(planned)))
    try:
        r = s.simulate(name, collisions=True)
    except api.ApiError as e:
        return _say(False, fix_for(str(e)))
    errs = [i for i in r.issues if getattr(i, "severity", "") == "error"]
    if errs:
        i = errs[0]
        return _say(False, "step {}: {} -> {}".format(i.step, i.message.splitlines()[0][:200],
                                                     fix_for(i.code + " " + i.message)))
    if r.unreachable:
        return _say(False, "{} of {} samples unreachable or colliding: {}".format(
            r.unreachable, r.samples, fix_for("unreachable or colliding")))
    sim = ""
    try:
        s.post(name, dialect)
    except api.ApiError as e:
        # EXAMPLE values only (owner decision 2026-12-06: never for a machine post): the SIMULATION ONLY post must pass
        if not re.search(FIXES[0][0], str(e)):
            return _say(False, fix_for(str(e)))
        sim = str(e).splitlines()[0]
        try:
            s.post(name, dialect, sim_only=True)
        except api.ApiError as e2:
            return _say(False, fix_for(str(e2)))
    rb = list(getattr(s, "last_post", None).readback) if getattr(s, "last_post", None) is not None else []
    if rb and not all("PASS" in x for x in rb):
        return _say(False, fix_for("do not read back: " + "; ".join(rb)))
    warns = [i for i in r.issues if getattr(i, "severity", "") == "warning"]
    wtxt = "; {} warning(s) to report, first: {}".format(len(warns), warns[0].message.splitlines()[0][:120]) \
        if warns else "; no warnings"
    gate = "post gate passed" if not sim else \
        "SIMULATION ONLY post gate passed; machine post refused, EXAMPLE values: {}".format(fix_for(sim))
    return _say(True, "station {} program {}: {} samples, 0 unreachable, collisions checked ({}), {}, "
                      "read-back {}{}. Not proof of clearance: the owner checks the simulation by eye".format(
                          Path(path).name, name, r.samples, r.collision.split(";")[0][:60] or "Tesseract", gate,
                          "PASS" if rb else "n/a (plug-in post)", wtxt))


def check_ee(path: str, robot: str = "") -> int:
    _bootstrap()
    try:
        from lithocam import endeffector
        ee = endeffector.load(path)
    except Exception as e:  # noqa: BLE001
        return _say(False, "end-effector file: " + " | ".join(str(e).splitlines()[:3])[:400])
    rep = endeffector.validate(ee, robot or None)
    if not rep.ok:
        return _say(False, "end-effector file: " + rep.errors[0])
    warn = " ({} warning(s): {})".format(len(rep.warnings), rep.warnings[0][:160]) if rep.warnings else ""
    return _say(True, "end effector {} ({}): schema and geometry rules hold{}".format(ee.id, ee.kind, warn))


def check_posted(station: str, prog_file: str) -> int:
    _bootstrap()
    try:
        from lithocam.studio import api
        s = api.Session.open(station)
        r = s.replay(prog_file)
    except Exception as e:  # noqa: BLE001
        return _say(False, fix_for(str(e)))
    if r.unreachable:
        return _say(False, "the posted program replays with {} unreachable samples: post it again from a fresh "
                           "simulation (collisions=True)".format(r.unreachable))
    return _say(True, "posted program {} replays on {}: {} samples. Replay is for viewing; it is never posted".format(
        Path(prog_file).name, s.station.robot, r.samples))


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)

    def opt(flag):
        if flag in a:
            i = a.index(flag)
            v = a[i + 1] if i + 1 < len(a) else ""
            del a[i:i + 2]
            return v
        return ""
    dialect, robot = opt("--dialect"), opt("--robot")
    if not a:
        print(__doc__.strip().splitlines()[0])
        return 2
    cmd, rest = a[0], a[1:]
    if cmd == "env":
        return check_env()
    if cmd == "station" and rest:
        return check_station(rest[0], rest[1] if len(rest) > 1 else "", dialect)
    if cmd == "ee" and rest:
        return check_ee(rest[0], robot)
    if cmd == "posted" and len(rest) == 2:
        return check_posted(rest[0], rest[1])
    if cmd == "fix" and rest:
        return _say(False, fix_for(" ".join(rest)))
    print("usage: lc_check.py env | station STATION [PROGRAM] [--dialect D] | ee FILE [--robot R] | "
          "posted STATION FILE | fix MESSAGE")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
