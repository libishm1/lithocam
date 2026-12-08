# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Problem list: everything in the last Generate result that needs attention, in one list, in plain words.

`collect` reads what the result already holds and adds no check of its own:

  refused move         the result's errors "...: link refused (not posted): ..." (program._Links.refuse): the step,
                       the two cut moves the move in air joins, and the reason the planner gave
  points out of reach  runs of path points with ok False in the segments (red in the toolpath), with the step, the
                       count, whether the run is in a cut or in air, and the message of that step that names a cause
  feed over a limit    the feed-limit badges of the stock run (process.StepFeed): feed, limit, binding check
  cut into the part    typed issues CHORD_GOUGE and CUT_GOUGE (value and limit) and the leftover map's LEFTOVER_GOUGE
  stone left           the leftover map's bands above the stage tolerance, and "left uncut" / "uncut wedge" messages
  placeholder values   tool weights and centres of gravity the post would write as PLACEHOLDER, controller limits
                       edited without a dry run, a controller generation not chosen, PLACEHOLDER table values
  other errors and warnings of the result (Expansion.issues), so nothing that blocks posting is missing

Severity: STOPS (Post refuses; shown as Blocked), ASKS (Post asks first, or a value is a placeholder; shown as
Check), ADVICE (posting goes on; shown as Check). Rows are grouped by step and sorted by severity.

Each row says what happened (`title`), where (`where`), the facts with their numbers (`fact`) and what can be done
(`fixes_of`: the fixes that apply to the row, each naming its place; open_fix opens it).

Extension point: `repair_suggestions(problem)` returns the fixes for a row. It returns nothing today; a later
feature fills it, and the row then shows them in a line "Fixes that pass every check: ...".

Contract: `attach(window)` adds the Problems tab and registers `refresh(window)`. `collect(...)` is the model
without Qt.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import cost_util as U

TITLE = "Problems"
STOPS, ASKS, ADVICE = 0, 1, 2
STATE = {STOPS: "blocked", ASKS: "check", ADVICE: "check"}     # the mark and word of a row (studio.cost_look)
MAX_RUNS_PER_STEP = 6           # runs of points out of reach listed one by one per step; the rest go into one row



@dataclass
class Problem:
    kind: str                           # refused_link, unreachable, feed_over, gouge, uncut, placeholder, error, warning
    severity: int                       # STOPS, ASKS or ADVICE
    step: Optional[int]                 # 0-based program step, None: the whole program
    title: str                          # what happened, in plain words
    fact: str = ""                      # the facts with their numbers
    where: str = ""                     # the place inside the step ("between cut move 11 and cut move 21")
    numbers: Dict[str, object] = field(default_factory=dict)
    sample: Optional[int] = None        # global index of the path point the jump goes to
    span: Optional[Tuple[int, int]] = None      # first and last path point of the place
    point_mm: Optional[Tuple[float, float, float]] = None    # a place on the part (part frame, mm)
    detail: str = ""                    # the original message of the result

    accepted: bool = False              # a Check row the user has looked at and chosen to keep

    @property
    def state(self) -> str:
        return "accepted" if self.accepted and self.severity != STOPS else STATE[self.severity]

    @property
    def key(self) -> str:
        """What identifies the row within one result (for the accepted mark)."""
        return "|".join(str(v) for v in (self.kind, self.step, self.title, self.where, self.span, self.fact))

    @property
    def text(self) -> str:
        """Title, place and facts in one line."""
        t = self.title + (" (" + self.where + ")" if self.where else "") + "."
        return t + (" " + self.fact if self.fact else "")

    @property
    def actions(self) -> List[str]:
        """The texts of the fixes of this row (fixes_of, without a window: the step's fields are not known)."""
        return [f.text for f in fixes_of(self)]


# ---------------------------------------------------------------- how to fix a row
@dataclass
class Fix:
    """One action of a row's "How to fix" list: what to do, then the exact place in the studio. `place` says what
    open_fix opens: ("step", key) a field of the row's step in Properties; ("station", {"label"|"name"|"button":
    ...}) a control of the Station page; ("collisions",), ("leftover",), ("process",) a control of the Machining
    toolbar; ("log",) the Log tab; ("tools_load",) the Load button of the Tools tab; ("spindle",) the spindle of
    the Robot panel; ("sim",) the simulation bar at the row's place; ("ops", group) a group of the Operations tab.
    None: an instruction with no place to open (Generate again)."""
    text: str
    place: Optional[tuple] = None


_FRAME = ("station", {"label": "Work frame x"})
_GENERATE = "Generate again (F5)."


def _step_keys(problem: Problem, window) -> List[str]:
    """The parameter keys of the row's step, as Properties shows them; [] without a window or a step."""
    if window is None or problem.step is None:
        return []
    prog = problem.numbers.get("prog") or U.program_of(window)
    if prog is None or not 0 <= problem.step < len(prog.steps):
        return []
    spec = prog.steps[problem.step].spec
    keys = [p[0] for p in spec.params]
    return keys + (["tool"] if spec.tool_family and "tool" not in keys else [])


def fixes_of(problem: Problem, window=None) -> List[Fix]:
    """The fixes that apply to this row, in the order to try them. Only what the studio offers today or what the
    user can set; none of them goes around a check of Post."""
    p, keys = problem, _step_keys(problem, window)
    n = p.step + 1 if p.step is not None else None
    here = "Properties of step {}".format(n)
    out: List[Fix] = []
    if p.kind == "refused_link":
        if "clearance" in keys:
            out.append(Fix("Raise the clearance height. {}, Clearance height.".format(here), ("step", "clearance")))
        out.append(Fix("Move the work frame so the robot has room. Station page, Work frame x, y and z.", _FRAME))
        out.append(Fix("Look at the refused move. Simulation bar, at the place.", ("sim",)))
        out.append(Fix(_GENERATE))
    elif p.kind == "unreachable":
        out.append(Fix("Look at the robot's pose at the first point. Simulation bar, at the place.", ("sim",)))
        out.append(Fix("Move the work frame so the part is in reach. Station page, Work frame x, y and z.", _FRAME))
        out.append(Fix("Check the tool length. Station page, Tool length override.",
                       ("station", {"label": "Tool length override"})))
        box = getattr(window, "collisions", None)
        if box is not None and box.isEnabled() and not box.isChecked():
            out.append(Fix("See whether the points touch something. Machining toolbar, tick Check collisions.",
                           ("collisions",)))
        out.append(Fix(_GENERATE))
    elif p.kind == "feed_over":
        if "feed" in keys:
            out.append(Fix("Lower the feed. {}, Feed.".format(here), ("step", "feed")))
        if "stepover" in keys:
            out.append(Fix("Lower the stepover. {}, Stepover.".format(here), ("step", "stepover")))
        out.append(Fix("See every limit and its numbers. Machining toolbar, Process check.", ("process",)))
    elif p.kind == "gouge":
        if "chord_tol" in keys:
            out.append(Fix("Lower the chord tolerance. {}, Chord tolerance.".format(here), ("step", "chord_tol")))
        if "gouge_lift" in keys:
            out.append(Fix("Switch on the gouge lift. {}, Gouge lift.".format(here), ("step", "gouge_lift")))
        if "tolerance" in keys:
            out.append(Fix("Lower the path tolerance. {}, Path tolerance.".format(here), ("step", "tolerance")))
        if p.step is None or not keys:
            out.append(Fix("See where the cut enters the part. Machining toolbar, Leftover map.", ("leftover",)))
        out.append(Fix(_GENERATE))
    elif p.kind == "uncut":
        out.append(Fix("See where stone is left. Machining toolbar, Leftover map.", ("leftover",)))
        if "stepover" in keys:
            out.append(Fix("Lower the stepover. {}, Stepover.".format(here), ("step", "stepover")))
        out.append(Fix("Add a rest step with a smaller tool. Operations tab, 3-axis, Rest machining.",
                       ("ops", "3-axis")))
    elif p.kind == "placeholder":
        if p.numbers.get("code") == "cable_not_entered":
            out.append(Fix("Enter the wrist limit measured on the cell. Station page, Cable allowance.",
                           ("station", {"name": "cable_wrist_deg"})))
        elif p.title.startswith("The controller generation"):
            out.append(Fix("Choose the KUKA controller generation. Station page, Advanced: controller limits, "
                           "Controller generation.", ("station", {"name": "ctl_generation"})))
        elif p.title.startswith("Controller limits"):
            out.append(Fix("Run a dry run on the controller, then record its outcome. Station page, Advanced: "
                           "controller limits, Dry run.", ("station", {"button": "Dry run"})))
        elif p.title.startswith(("Tool weight", "Centre of gravity")):
            out.append(Fix("Enter the cutter and holder masses in the tool library file, then load it. Tools tab, "
                           "Load.", ("tools_load",)))
            out.append(Fix("Check which spindle is mounted. Robot panel, Spindle.", ("spindle",)))
        else:
            out.append(Fix("Read the message of the result. Log tab.", ("log",)))
    elif p.kind == "missing":
        out += _missing_fixes(p, window, here)
    elif p.kind == "cell_setup":
        it = str(p.numbers.get("item") or "")
        out.append(Fix("Enter it on the Cell setup page{}.".format(", " + p.title.split(" is not")[0] if it else ""),
                       ("cell", {"item": it})))
    elif p.kind == "error":
        if n is not None:
            out.append(Fix("Correct the step's settings. {}.".format(here), ("step", "")))
        if "tool" in keys:
            out.append(Fix("Check the step's tool. {}, Tool.".format(here), ("step", "tool")))
        out.append(Fix(_GENERATE))
    else:
        out.append(Fix("Read the full message. Log tab.", ("log",)))
    return out


def open_fix(window, problem: Problem, fix: Fix):
    """Open the place of a fix and put the keyboard focus on its control. Returns that control, or None when the
    place is not on screen (the row then says so; nothing else changes)."""
    from PySide6.QtWidgets import QDockWidget, QToolBar
    w, place = window, fix.place
    if not place:
        return None
    kind = place[0]

    def raise_dock(name):
        d = w.findChild(QDockWidget, name)
        if d is not None:
            d.show()
            d.raise_()

    def toolbar_button(action):
        for tb in w.findChildren(QToolBar):
            b = tb.widgetForAction(action)
            if b is not None:
                return b
        return None
    target = None
    if kind in ("add_tool", "add_part", "add_setup"):
        target = add_missing(w, problem, fix)
    elif kind == "step":
        if U.select_step(w, problem.step, problem.numbers.get("prog")):
            raise_dock("Properties")
            w.props.show_step(w.current_step())
            target = w.props.focus_field(key=place[1]) if place[1] else w.props.focus_field(label="Name")
    elif kind == "cell" or (kind == "station" and callable(getattr(w, "show_cell_item", None)) and
                            str(place[1].get("name", "")) in _cell_place_names()):
        # a field of the Cell setup page (the enclosure, the cone, the axes, the link limits, the unwind pose)
        target = w.show_cell_item(str(place[1].get("item") or place[1].get("name") or ""))
    elif kind == "station":
        U.select_station(w)
        raise_dock("Properties")
        cab = getattr(w.props, "cable", None)
        nm = str(place[1].get("name", ""))
        if cab is not None and nm.startswith("cable_") and callable(getattr(cab, "reveal", None)):
            cab.reveal(nm, getattr(fix, "why", "") or "")      # opens Advanced when the field is there
        target = w.props.focus_field(**place[1])
    elif kind == "collisions":
        target = w.collisions
    elif kind == "leftover":
        target = w.leftover_box
    elif kind == "process":
        target = toolbar_button(w.act_process)
    elif kind == "log":
        w.show_tab(w.log)
        target = w.log
    elif kind == "tools_load":
        w.show_tab(w.tools_panel)
        target = w.tools_panel.btn_load
    elif kind == "spindle":
        raise_dock("Robot panel")
        target = w.robot_panel.spindle
    elif kind == "sim":
        U.jump(w, step=problem.step, sample=problem.sample, span=problem.span, point_mm=problem.point_mm)
        target = w.sim
    elif kind == "ops":
        ops = getattr(w, "operations_panel", None)
        if ops is not None:
            w.show_tab(ops)
            ops.set_category(place[1])
            target = ops.search
    if target is not None and not target.hasFocus():
        from PySide6.QtCore import Qt
        target.setFocus(Qt.OtherFocusReason)
    return target


# ---------------------------------------------------------------- a Generate that made nothing to simulate
# Robot and setup instructions that never move the robot by themselves: a program of only these has nothing to show
NO_MOTION = ("set_tool", "set_frame", "speed", "pause", "io", "gripper", "call", "comment", "setup")
_NEED_TITLE = {"tool": "The step has no tool", "part": "No part is loaded", "stock": "No stock is set",
               "print": "The step needs a print step before it", "field": "The step needs a setting",
               "motion": "No step of the program moves the robot"}


def _fitting_tool(window, prog, step: int) -> str:
    """A tool of the library for the step: the one in use when it fits, else the first that fits (as a new step of
    the palette gets it, Studio._new_step). "" when the library has none."""
    from . import op_cards_ui as O
    tools = list(getattr(window, "tool_lib", []) or [])
    s = prog.steps[step]
    if s.spec.tool_family in ("", "any"):
        fits = [t.id for t in tools]
    else:
        fits = [t.id for t in O.fitting_tools(s.spec, window.station, tools)]
    now = next((x.params.get("tool") for p in window.station.programs for x in p.steps if x.params.get("tool")), None)
    return now if now in fits else (fits[0] if fits else "")


def _missing_fixes(p: Problem, window, here: str) -> List[Fix]:
    need, n = p.numbers.get("need"), (p.step + 1 if p.step is not None else None)
    prog = p.numbers.get("prog")
    out: List[Fix] = []
    if need == "tool":
        tid = _fitting_tool(window, prog, p.step) if window is not None and prog is not None else ""
        if tid:
            out.append(Fix("Use tool {} on step {}.".format(tid, n), ("add_tool", tid)))
            out.append(Fix("Choose another tool. {}, Tool.".format(here), ("step", "tool")))
        else:
            out.append(Fix("Load a tool library with a tool for this step. Tools tab, Load.", ("tools_load",)))
    elif need == "part":
        out.append(Fix("Load a part. Station toolbar, Part.", ("add_part",)))
    elif need == "stock":
        out.append(Fix("Add a setup step at the start: it sets the stock box around the part.", ("add_setup",)))
    elif need == "print":
        out.append(Fix("Add a print step before it. Operations tab, Printing.", ("ops", "Printing")))
    elif need == "motion":
        out.append(Fix("Add a step that moves the robot. Operations tab.", ("ops", p.numbers.get("group") or "Robot")))
    elif need == "field":
        key = p.numbers.get("key") or ""
        out.append(Fix("Give {}. {}{}.".format(p.numbers.get("words") or "the setting the message names", here,
                                               ", " + p.numbers["label"] if p.numbers.get("label") else ""),
                       ("step", key)))
    out.append(Fix(_GENERATE))
    return out


def add_missing(window, problem: Problem, fix: Fix):
    """The button of a "missing" row: add what is missing. add_tool puts the named tool on the step (focus on its
    Tool field); add_part opens the part dialog (Part on the toolbar); add_setup puts a setup step first in the
    program (it sets the stock box around the part, as a setup step added from the palette does). Returns the control
    that has the focus, or None."""
    w, kind = window, fix.place[0]
    prog = problem.numbers.get("prog") or U.program_of(w)
    if kind == "add_tool" and prog is not None and problem.step is not None:
        step = prog.steps[problem.step]
        step.params["tool"] = fix.place[1]
        w._rebuild_tree(select=step)
        w.say("Step {}: tool {}. Generate again (F5).".format(problem.step + 1, fix.place[1]))
        if hasattr(w, "props") and callable(getattr(w.props, "focus_field", None)):
            return w.props.focus_field(key="tool")
        return None
    if kind == "add_part":
        w._load_part()
        return w.tree if w.part is not None else None
    if kind == "add_setup" and prog is not None:
        step = w._new_step("setup")
        w._do_setup(step)
        prog.steps.insert(0, step)
        w._rebuild_tree(select=step)
        w.say("Added a setup step at the start of '{}'. Generate again (F5).".format(prog.name))
        return w.tree
    return None


def _field_of(spec, message: str) -> Tuple[str, str, str]:
    """(key, label, words) of the step setting an error message names: the card's NEEDS_ON_STEP entry, else the
    first parameter whose key or label the message holds."""
    from .op_cards_ui import NEEDS_ON_STEP
    labels = {k: lab for k, lab, *_ in spec.params}
    if spec.id in NEEDS_ON_STEP:
        k, words = NEEDS_ON_STEP[spec.id]
        return k, labels.get(k, k), words
    low = message.lower()
    for k, lab, *_ in spec.params:
        if re.search(r"\b{}\b".format(re.escape(k)), low) or lab.lower() in low:
            return k, lab, "the " + lab.lower()
    return "", "", ""


def nothing_to_simulate(station, prog, expansion, tools=None, part_loaded: bool = True) -> List[Problem]:
    """The rows of a Generate that made no motion (UI journeys D5, 2026-12-05: it said only "nothing to simulate").
    One row per thing that is missing, read from the errors the steps gave: a tool, a part, a stock, a print step
    before, a setting of the step; or no step that moves at all. kind "missing", Blocked. numbers: need, prog (the
    program that was generated), key, label, words (a setting)."""
    ex = expansion
    if prog is None:
        return []
    tools = tools or {}
    out: List[Problem] = []
    errs: Dict[int, List[str]] = {}
    for e in list(getattr(ex, "errors", []) or []):
        m = re.match(r"^\s*step (\d+):\s*(.*)$", str(e), re.S)
        if m:
            errs.setdefault(int(m.group(1)) - 1, []).append(m.group(2))

    def row(need, step, fact, detail="", **num):
        out.append(Problem("missing", STOPS, step, _NEED_TITLE[need], _sentence(fact) if fact else "", "",
                           dict(num, need=need, prog=prog), detail=detail))
    for i in sorted(errs):
        if not 0 <= i < len(prog.steps):
            continue
        s = prog.steps[i]
        for msg in errs[i]:
            if "needs a part, a stock and a tool" in msg:
                if not part_loaded:
                    row("part", i, msg, msg)
                if station is not None and station.stock is None:
                    row("stock", i, msg, msg)
                if s.params.get("tool") not in tools:
                    row("tool", i, "The step needs a tool and has none.", msg)
            elif "is not in the library" in msg and not s.params.get("tool"):
                row("tool", i, "The step needs a tool and has none.", msg)
            elif "print step before" in msg:
                row("print", i, msg, msg)
            else:
                key, label, words = _field_of(s.spec, msg)
                row("field", i, msg, msg, key=key, label=label, words=words or "the setting the message names")
    if not out:
        kinds = [s.kind for s in prog.steps]
        still = [s for s in prog.steps if s.kind not in NO_MOTION]
        if not still:
            row("motion", None, "Its steps ({}) set or say something; none moves the robot.".format(
                ", ".join(kinds) if kinds else "none"), group="3-axis" if part_loaded else "Robot")
        else:
            said = [m for m in (getattr(ex, "messages", []) or []) if re.match(r"^\s*step \d+:", str(m))]
            row("motion", None, "The steps made no motion. " + (" ".join(said[:2]) if said else
                                                                 "Their settings found nothing to cut."),
                group="3-axis" if part_loaded else "Robot")
    return out


def _cell_place_names() -> set:
    from .cell_setup_ui import PLACE_ITEM
    return set(PLACE_ITEM)


def repair_suggestions(problem: Problem) -> List[object]:
    """EXTENSION POINT. Fixes for one row of the problem list that pass every check.

    A later feature (automatic repair) fills this: it should return a list of objects with a `text` attribute (a
    few plain words, e.g. "Back out 20 mm first") and, when the fix can be applied, a callable `apply(window)`.
    The row then shows "Fixes that pass every check: ..." with one link per fix. Today nothing is proposed and the
    line is not shown."""
    return []


# ---------------------------------------------------------------- the model
_LINK = "link refused (not posted): "
_TRY = {1: "direct move", 2: "lift, cross, lower", 3: "path search", 4: "move at clearance height",
        5: "back out first", 6: "reuse of an earlier move"}


def _runs(bad: np.ndarray) -> List[Tuple[int, int]]:
    """(first, last) index of every run of True."""
    b = np.asarray(bad, bool)
    if not b.any():
        return []
    d = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return list(zip(np.nonzero(d == 1)[0].tolist(), (np.nonzero(d == -1)[0] - 1).tolist()))


def _plain_reason(reason: str) -> Tuple[str, str]:
    """(the check that refused the move, every way that was tried) from a planner reason
    "tier 1: ... | tier 3: ..."."""
    parts = [p.strip() for p in str(reason).split(" | ") if p.strip()]
    tried = []
    for p in parts:
        m = re.match(r"tier (\d+): (.*)", p, re.S)
        if m:
            tried.append("{} ({})".format(_TRY.get(int(m.group(1)), "way " + m.group(1)), m.group(2).strip()))
        else:
            tried.append(p)
    last = parts[-1] if parts else "no reason recorded"
    m = re.match(r"tier (\d+): (.*)", last, re.S)
    return (m.group(2).strip() if m else last), "; ".join(tried)


def _first_bad_in(ex, step) -> Optional[int]:
    at = 0
    for s in ex.segments:
        if step is None or s.step == step:
            bad = np.nonzero(~np.asarray(s.ok, bool))[0]
            if len(bad):
                return at + int(bad[0])
        at += len(s.q)
    return None


def _refused_links(ex) -> Tuple[List[Problem], set]:
    from . import program
    out, used = [], set()
    for e in ex.errors:
        if _LINK not in e:
            continue
        used.add(e)
        what, reason = e.split(_LINK, 1)
        what = what.rstrip(": ")
        step = program._step_of(what)
        check, tried = _plain_reason(reason)
        m = re.search(r"link (\d+) -> (\d+)", what)
        into = re.search(r"into '(.+?)'", what)
        idx = re.search(r"table index ([-\d.]+) -> ([-\d.]+) deg", what)
        start = re.search(r"link from (\d+)", what)
        nums: Dict[str, object] = {"check": check, "tried": tried}
        title = "A move between two cuts was refused"
        if m:
            # the move runs from move s (the retract after a cut) to move g (the approach before the next cut)
            where = "between cut move {} and cut move {}".format(U.fmt_int(int(m.group(1)) - 1),
                                                                 U.fmt_int(int(m.group(2)) + 1))
            nums.update(from_move=int(m.group(1)) - 1, to_move=int(m.group(2)) + 1)
        elif start:
            where = "after cut move {}".format(U.fmt_int(int(start.group(1)) - 1))
            nums.update(from_move=int(start.group(1)) - 1)
        elif into:
            title = "The move into a step was refused"
            where = "from the end of the step before into '{}'".format(into.group(1))
        else:
            where = ""
        if idx:
            where += (", " if where else "") + "while the table turns from {} to {} deg".format(idx.group(1),
                                                                                                idx.group(2))
        fact = "The planner found no safe path. The check that refused it: {}.".format(check)
        if tried and tried != check:
            fact += " Tried: {}.".format(tried)
        rng = U.step_samples(ex, step) if step is not None else None
        bad = _first_bad_in(ex, step)
        out.append(Problem("refused_link", STOPS, step, title, fact, where, nums,
                           sample=bad if bad is not None else (rng[0] if rng else None), detail=e))
    return out, used


def _unreachable(ex) -> List[Problem]:
    from . import program
    causes: Dict[int, List[str]] = {}
    for m in ex.messages:
        if any(k in m for k in ("unreachable", "collid", "out of reach", "cutter in the part")) and \
                not m.startswith("ERROR") and "Simulation ready" not in m:
            i = program._step_of(m)
            if i is not None:
                causes.setdefault(i, []).append(re.sub(r"^\s*step \d+:\s*", "", m.strip()))
    by_step: Dict[int, List[Tuple[int, int, bool, bool]]] = {}
    at = 0
    for s in ex.segments:
        ok = np.asarray(s.ok, bool)
        feed = np.asarray(s.feed, bool)
        link = str(s.label).startswith("transition to ")
        for a, b in _runs(~ok):
            by_step.setdefault(int(s.step), []).append((at + a, at + b, bool(feed[a:b + 1].any()), link))
        at += len(s.q)
    out = []
    for step, runs in sorted(by_step.items()):
        cause = " ".join(causes.get(step, [])[:2])
        total = sum(b - a + 1 for a, b, _c, _l in runs)
        shown = sorted(runs, key=lambda r: r[0] - r[1])[:MAX_RUNS_PER_STEP] if len(runs) > MAX_RUNS_PER_STEP else runs
        for a, b, cut, link in sorted(shown):
            n = b - a + 1
            title = "{} point{} out of reach or touching".format(U.fmt_int(n), "" if n == 1 else "s")
            where = "{}, {}".format("point " + U.fmt_int(a + 1) if n == 1 else
                                    "points {} to {}".format(U.fmt_int(a + 1), U.fmt_int(b + 1)),
                                    "while cutting" if cut else ("in the move between two steps" if link
                                                                 else "in a move in air"))
            fact = ("Recorded cause: {}.".format(cause.rstrip(".")) if cause else
                    "The result records no cause for these points.") + " Post asks before it goes on."
            out.append(Problem("unreachable", ASKS, step, title, fact, where,
                               {"count": n, "first_point": a + 1, "last_point": b + 1, "cutting": cut,
                                "cause": cause or None}, sample=a, span=(a, b), detail=cause))
        if len(runs) > len(shown):
            rest = len(runs) - len(shown)
            out.append(Problem("unreachable", ASKS, step,
                               "{} more places with points out of reach".format(
                                   U.fmt_int(rest)),
                               "{} points in {} places in this step in all. The longest are listed above.".format(
                                   U.fmt_int(total), U.fmt_int(len(runs))), "",
                               {"count": total, "runs": len(runs)}, sample=min(r[0] for r in runs), detail=cause))
    return out


def _feeds(prog, step_feeds) -> List[Problem]:
    out = []
    if not step_feeds or prog is None:
        return out
    for i, st in enumerate(prog.steps):
        sf = step_feeds.get(id(st), step_feeds.get(i))
        if sf is None or sf.limit.feed is None or not sf.programmed or sf.programmed <= sf.limit.feed:
            continue
        over = 100.0 * (sf.programmed / sf.limit.feed - 1.0)
        name = str(sf.limit.binding).replace("_", " ")
        out.append(Problem("feed_over", ADVICE, i,
                           "Feed is {:.0f} % over the {} limit".format(over, name),
                           "Feed {} mm/min, {} limit {} mm/min. This does not stop Post.".format(
                               U.fmt_int(sf.programmed), name, U.fmt_int(sf.limit.feed)), "",
                           {"feed_mm_min": float(sf.programmed), "limit_mm_min": float(sf.limit.feed),
                            "over_percent": over, "binding": sf.limit.binding}, detail=sf.tooltip()))
    return out


def _leftover_point(lm, lowest: bool):
    v = np.asarray(lm.values, float)
    if not np.isfinite(v).any():
        return None
    w = np.where(np.isfinite(v), v, np.inf if lowest else -np.inf)
    k = np.unravel_index(int(np.argmin(w) if lowest else np.argmax(w)), w.shape)
    return tuple(float(x) for x in np.asarray(lm.tris, float)[k[0], k[1]])


def _leftover(lm) -> List[Problem]:
    out = []
    if lm is None:
        return out
    from .. import leftovermap
    gate = leftovermap.post_gate(lm)
    for i in lm.issues:
        if i["code"] == "LEFTOVER_GOUGE":
            out.append(Problem("gouge", STOPS if gate["blocks"] else ASKS, None,
                               "A cut goes into the part beyond tolerance",
                               "Up to {:.3f} mm into the part; the {} tolerance is {:g} mm.{}".format(
                                   float(i["value"]), lm.stage, float(i["limit"]),
                                   "" if gate["blocks"] else " The stock run is too coarse to confirm it, so this "
                                   "does not stop Post."), "deepest place on the part",
                               {"depth_mm": float(i["value"]), "limit_mm": float(i["limit"]), "cell_mm": lm.cell_mm},
                               point_mm=_leftover_point(lm, True), detail=i["message"]))
        else:
            out.append(Problem("warning", ADVICE, None, "The leftover map has a remark", _sentence(i["message"]), "",
                               {"value": i.get("value"), "limit": i.get("limit")}, detail=i["message"]))
    above = [b for b in lm.bands if b.key.startswith("stock_") and b.samples]
    if above:
        s = lm.summary()
        share = 100.0 * sum(b.share for b in above)
        area = sum(b.area_mm2 for b in above)
        out.append(Problem("uncut", ADVICE, None, "Stone is left above the {} tolerance".format(lm.stage),
                           "On {:.1f} % of the part ({} cm2). Up to {}{:g} mm of stone remains; the tolerance is "
                           "{:g} mm.".format(share, U.fmt_int(area / 100.0),
                                             "at least " if s["max_leftover_is_clamped"] else "",
                                             s["max_leftover_mm"] or 0.0, lm.T_mm), "thickest place on the part",
                           {"share_percent": share, "area_mm2": area, "max_leftover_mm": s["max_leftover_mm"],
                            "tolerance_mm": lm.T_mm}, point_mm=_leftover_point(lm, False),
                           detail="\n".join(lm.legend())))
    return out


def _placeholders(station, ex, dialect) -> List[Problem]:
    from .. import controller
    from . import program
    out = []
    loads = dialect in ("krl", "rapid")
    unknown = program.unknown_payload_tools(ex.records) if loads else []
    if unknown:
        out.append(Problem("placeholder", ASKS, None, "Tool weight is a placeholder",
                           "The mass of tool {} is not known. The {} program would carry a PLACEHOLDER load. Post "
                           "asks first.".format(", ".join(unknown), str(dialect).upper()), "", {"tools": unknown}))
    cogs = program.placeholder_cog_tools(ex.records) if loads else []
    if cogs:
        out.append(Problem("placeholder", ASKS, None, "Centre of gravity is a placeholder",
                           "The centre of gravity of tool {} is an estimate on the tool axis, marked PLACEHOLDER. "
                           "Post asks first.".format(", ".join(cogs)), "", {"tools": cogs}))
    if dialect and controller.uses_limits(dialect):
        prof = controller.of_station(station)
        if controller.generation_missing(prof):
            out.append(Problem("placeholder", STOPS, None, "The controller generation is not chosen",
                               "Posting KRL is refused until it is chosen.", "",
                               {}, detail=controller.generation_message(prof)))
        elif controller.needs_ack(prof, dialect):
            out.append(Problem("placeholder", ASKS, None, "Controller limits are not verified",
                               "The limits were edited and no dry run is recorded. Post asks first.", "",
                               {"max_lines": prof.get("max_lines")}, detail=controller.ack_message(prof)))
    return out


_CABLE_TEXT = "No cable allowance is entered"


def _cable(station) -> List[Problem]:
    """The empty cable allowance: a row that opens the field (Station page, Cable allowance)."""
    from . import cell_limits
    if station is None:
        return []
    try:
        cab = cell_limits.cable_settings(getattr(station, "cable_allowance", None),
                                         has_table=bool(getattr(station, "turntable", None)))
    except ValueError:
        return []
    if "cable_not_entered" not in cab["flags"]:
        return []
    return [Problem("placeholder", STOPS, None, "The cable allowance is not entered",
                    "Posting for the machine is refused until the wrist limit is measured on the cell and entered. "
                    "Post can still write a SIMULATION ONLY file.", "",
                    {"code": "cable_not_entered"}, detail=cell_limits.WARNINGS["cable_not_entered"])]


def standing_of(station) -> tuple:
    """What of the cell data can refuse Post (the cable allowance, the controller, the table, the cell setup's
    fields): when it changes the list is collected again."""
    if station is None:
        return ()
    from .cell_setup import CELL_FIELDS
    return (repr(getattr(station, "cable_allowance", None)), repr(getattr(station, "controller", None)),
            bool(getattr(station, "turntable", None)), repr(getattr(station, "cell_setup", None)),
            repr([getattr(station, f, None) for f in CELL_FIELDS]))


def _cell_setup(station, out: List[Problem]) -> List[Problem]:
    """The Cell setup checklist (studio.cell_setup.checklist, the list the post gate reads): a Blocked row for each item
    that refuses a machine post, and one Check row while starter values are in use (STARTER VALUES, verify on the
    cell). An item a row above says already (the cable allowance, the controller generation) is not said twice."""
    from . import cell_setup as CS
    if station is None:
        return []
    try:
        items = CS.checklist(station)
    except Exception as e:   # noqa: BLE001 - a cell entry the list cannot read: said as a row, never dropped
        return [Problem("cell_setup", STOPS, None, "The cell setup cannot be read", _sentence(str(e)), "",
                        {"code": "cell_setup"}, detail=str(e))]
    said = {p.numbers.get("code") for p in out} | {p.title for p in out}
    rows = []
    for i in items:
        if not i.blocks:
            continue
        if (i.key == "cable_allowance" and "cable_not_entered" in said) or \
                (i.key == "controller_generation" and "The controller generation is not chosen" in said):
            continue
        rows.append(Problem("cell_setup", STOPS, None, "{} is not ready for machine posts".format(i.label),
                            _sentence(i.text) + ". Post can still write a SIMULATION ONLY file.", "",
                            {"code": "cell_setup", "item": i.key}, detail=i.how))
    st = [i for i in items if i.state == CS.STARTER]
    if st:
        rows.append(Problem("cell_setup", ASKS, None, CS.STARTER_BANNER,
                            "Starter values are in use for: {}. Posts carry the banner; measure them on the cell.".format(
                                ", ".join(i.label.lower() for i in st)), "",
                            {"code": "cell_starter", "item": st[0].key}, detail="; ".join(i.how for i in st)))
    return rows


def gate_of(window) -> Optional[dict]:
    """What Post would do with the result on screen (window.post_gate), or None when Post is off for a state of the
    window (no result, a stale one, a job running: the Post button says why) or the window has no gate."""
    fn = getattr(window, "post_gate", None)
    m = getattr(window, "machine", None)
    if not callable(fn):
        return None
    try:
        if m is not None:
            from . import states as SM
            if not m.allowed(SM.Action.POST)[0]:
                return None
        return fn()
    except Exception:   # noqa: BLE001 - a window that is being built or replaced: the next refresh reads it
        return None


def _norm(text: str) -> str:
    return " ".join(str(text or "").split()).rstrip(".").lower()


def gate_rows(gate: Optional[dict], problems: List[Problem]) -> List[Problem]:
    """The post gate's refusal as a Blocked row when no Blocked row of `problems` says it already. Its words are
    the gate's, whole (a refusal is never dropped, shortened or reworded here)."""
    if not gate or gate.get("state") != "blocked":
        return []
    why = str(gate.get("why") or "").strip()
    if not why:
        return []
    w = _norm(why)
    for p in problems:
        if p.severity != STOPS:
            continue
        for t in (p.detail, p.fact, p.title):
            t = _norm(t)
            if t and (t in w or w in t):
                return []
    return [Problem("refusal", STOPS, None, "Post refuses the result on screen",
                    why if why.endswith((".", "!", "?")) else why + ".", "",
                    {"code": "post_gate"}, detail=why)]


_ERROR_TITLE = {"GEN_FAILED":"The path of this step could not be made", "STEP_NOT_READY": "This step cannot run",
                "RATE_SKIPPED": "The joint speed check was skipped"}


def collect(station, prog, expansion, tools=None, run=None, step_feeds=None, leftover=None,
            dialect: Optional[str] = None) -> List[Problem]:
    """Every problem of the last result, sorted by severity, then by step. dialect: the post dialect chosen in the
    Post box (the placeholder rows depend on it); None leaves the load and controller rows out."""
    ex = expansion
    if ex is None:
        return []
    from . import program
    out, used = _refused_links(ex)
    out += _unreachable(ex)
    out += _feeds(prog, step_feeds)
    out += _leftover(leftover)
    out += _placeholders(station, ex, dialect)
    out += _cable(station)
    out += _cell_setup(station, out)
    for i in ex.issues:
        if i.message in used or _CABLE_TEXT in i.message:
            continue
        if i.code in ("CHORD_GOUGE", "CUT_GOUGE"):
            known = i.value is not None and i.limit is not None and np.isfinite(float(i.value))
            out.append(Problem("gouge", STOPS, i.step, "A cut goes into the part beyond tolerance",
                               "Up to {:.3f} mm into the part; the tolerance is {:g} mm.".format(
                                   float(i.value), float(i.limit)) if known else _sentence(i.message), "",
                               {"depth_mm": i.value, "limit_mm": i.limit, "code": i.code},
                               sample=_first_bad_in(ex, i.step) if i.step is not None else None, detail=i.message))
        elif i.severity == "error":
            out.append(Problem("error", STOPS, i.step, _ERROR_TITLE.get(i.code, "An error stops Post"),
                               _sentence(i.message), "", {"code": i.code, "value": i.value, "limit": i.limit},
                               detail=i.message))
        elif i.severity == "warning":
            body = i.message[len("WARNING"):].lstrip(": ") if i.message.startswith("WARNING") else i.message
            if "PLACEHOLDER" in i.message:
                out.append(Problem("placeholder", ASKS, i.step, "A value is a placeholder", _sentence(body), "",
                                   {"code": i.code}, detail=i.message))
            else:
                out.append(Problem("warning", ADVICE, i.step, _ERROR_TITLE.get(i.code, "Worth a look"),
                                   _sentence(body), "", {"code": i.code}, detail=i.message))
    for m in ex.messages:
        if ("left uncut" in m or "uncut wedge" in m) and not m.startswith(("ERROR", "WARNING")):
            out.append(Problem("uncut", ADVICE, program._step_of(m), "Stone left where a cut was left out",
                               _sentence(m), "", {}, detail=m))
    out.sort(key=lambda p: (p.severity, -1 if p.step is None else p.step))
    return out


def _sentence(text: str) -> str:
    t = re.sub(r"^\s*step \d+:\s*", "", str(text)).strip()
    t = t[:1].upper() + t[1:]
    return t if t.endswith((".", "!", "?")) else t + "."


def grouped(problems: List[Problem]) -> List[Tuple[Optional[int], List[Problem]]]:
    """[(step, its problems by severity)]: the groups with the worst problem first, then in program order."""
    by: Dict[Optional[int], List[Problem]] = {}
    for p in problems:
        by.setdefault(p.step, []).append(p)
    rank = lambda p: 9 if p.accepted else p.severity          # noqa: E731 - accepted rows last
    for v in by.values():
        v.sort(key=rank)
    return sorted(by.items(), key=lambda kv: (rank(kv[1][0]), -1 if kv[0] is None else kv[0]))


_ROW_HEAD = re.compile(r"^(Error|Warning|Check|Info)\s+(\[([A-Z_0-9]+)\]\s*)?")
_COVERED = ("unreachable", "collid", "left uncut", "uncut wedge", "out of reach")


def from_issue_rows(rows, problems: List[Problem]) -> List[Problem]:
    """The rows of the studio's Issues list that `problems` does not hold yet, as problems. rows: (severity, text,
    0-based step or None) as built by app.issue_rows, the model's issue_rows and the leftover map (Studio
    ._show_issues). With them the problem list shows everything the Issues list shows, and can take its place."""
    have = [p.detail for p in problems if p.detail]
    out = []
    for sev, text, step in rows:
        m = _ROW_HEAD.match(str(text))
        code = m.group(3) if m else None
        body = str(text)[m.end():] if m else str(text)
        if any(body in d or d in body for d in have):
            continue
        if sev == "check" and any(k in body for k in _COVERED):
            continue                                  # points out of reach and stone left have their own rows
        if sev == "error":
            out.append(Problem("error", STOPS, step, _ERROR_TITLE.get(code, "An error stops Generate or Post"),
                               _sentence(body), "", {"code": code}, detail=body))
        else:
            out.append(Problem("warning", ADVICE, step, "Worth a look", _sentence(body), "", {"code": code},
                               detail=body))
        have.append(body)
    return out


def issue_rows_of(window) -> list:
    """The rows the window's Issues list shows now: the model's rows, the leftover map's rows and app.issue_rows
    of the last result."""
    rows = []
    mod = getattr(window, "modeller", None)
    if mod is not None and callable(getattr(mod, "issue_rows", None)):
        try:
            rows += list(mod.issue_rows())
        except Exception:   # noqa: BLE001 - the model side is not ready: its rows come with the next refresh
            pass
    rows += list(getattr(window, "_leftover_rows", []) or [])
    try:
        from .app import issue_rows
        rows += issue_rows(getattr(window, "expansion", None))
    except Exception:   # noqa: BLE001
        pass
    return rows


def counts(problems: List[Problem]) -> Tuple[int, int]:
    """(blocked, to check): accepted rows are in neither count."""
    nb = sum(1 for p in problems if p.severity == STOPS)
    return nb, sum(1 for p in problems if p.severity != STOPS and not p.accepted)


# Accepted rows. A Check row the user has looked at and chosen to keep is marked "Accepted". The marks are kept
# with the result (on the Expansion object), so a new Generate or another loaded result starts without them. A
# Blocked row is never accepted, and the marks change nothing about posting: Post asks what it asks.
_ACCEPTED = "accepted_problems"


def accepted_keys(expansion) -> set:
    st = getattr(expansion, "stats", None)
    return set(st.get(_ACCEPTED, [])) if isinstance(st, dict) else set()


def set_accepted(expansion, problem: Problem, on: bool = True) -> bool:
    """Mark a Check row as accepted (or take the mark off). False for a Blocked row and without a result."""
    st = getattr(expansion, "stats", None)
    if not isinstance(st, dict) or problem.severity == STOPS:
        return False
    keys = set(st.get(_ACCEPTED, []))
    (keys.add if on else keys.discard)(problem.key)
    st[_ACCEPTED] = sorted(keys)
    problem.accepted = bool(on)
    return True


def apply_accepted(expansion, problems: List[Problem]) -> List[Problem]:
    """Set `accepted` on the rows the result holds a mark for; accepted rows go after the open ones."""
    keys = accepted_keys(expansion)
    for p in problems:
        p.accepted = p.severity != STOPS and p.key in keys
    problems.sort(key=lambda p: (p.severity if not p.accepted else 9, -1 if p.step is None else p.step))
    return problems


# ---------------------------------------------------------------- Qt
def _make_panel():
    from PySide6 import QtWidgets
    from . import cost_look as LK

    class ProblemsPanel(QtWidgets.QWidget):
        def __init__(self, window):
            super().__init__()
            self.window = window
            self.problems: List[Problem] = []
            self.cards: List[object] = []          # the row cards, in the order shown
            self.shown: List[Problem] = []         # the problem of each card
            self._seen = None
            self.last_jump: Optional[dict] = None
            self.last_fix = None                  # the control the last Open of a How to fix line focused
            self.current: Optional[Problem] = None    # the row the user last used: it stays selected
            self._open: set = set()               # keys of the rows the user opened (More)
            self._closed: set = set()             # keys of the rows the user closed (Less)
            lay, head = LK.panel_frame(self, TITLE, "Click a row to see the place in the 3D view. More shows "
                                                    "how to fix it.")
            self._lay, self.help = lay, head.itemAt(1).widget()
            self.compact = False                     # a low window: no help line, no foot, no group lines
            self._have_result = False
            self.program = LK.label("")              # which program the rows belong to
            head.insertWidget(1, self.program)
            self.head = LK.label("No result yet", "word")
            head.addWidget(self.head)
            self.scroll, self.col = LK.scroll_column()
            lay.addWidget(self.scroll, 1)
            self.foot = LK.label("Each row: what happened and where; More: how to fix it, with a link to the "
                                 "place.", "quiet", wrap=True)
            lay.addWidget(self.foot)
            self.show_problems([], False)

        def refresh(self, force: bool = False):
            """The list again from the whole current set: every row of the result on screen (the one Post posts:
            its refusals, the cell data rows and the post gate's refusal), plus the rows of a Generate that made
            nothing while its program is still in the station. Never a part of it (audit 2026-12-06, S1: the
            rows of a failed Generate stood alone and the cable Blocked row was gone while Post was on)."""
            w = self.window
            failed = getattr(w, "_gen_failed", None)
            st = getattr(w, "station", None)
            if failed and not any(p is failed.get("prog") for p in (getattr(st, "programs", None) or [])):
                w._gen_failed = failed = None     # its program was deleted (or the station replaced): no rows of it
            ex = getattr(w, "expansion", None)
            box = getattr(w, "post_box", None)
            dialect = box.currentData() if box is not None else None
            feeds = getattr(w, "step_feeds", None) or {}
            old = issue_rows_of(w)                # what the Issues list shows: nothing of it may be missing here
            gate = gate_of(w) if ex is not None else None
            seen = (id(ex), id(getattr(w, "stock_run", None)), id(getattr(w, "leftover", None)), len(feeds), dialect,
                    tuple(t for _s, t, _i in old), id(failed), standing_of(st),
                    None if gate is None else (gate.get("state"), gate.get("why")))
            if seen == self._seen and not force:
                return
            self._seen = seen
            rows = collect(st, U.program_of(w), ex, U.tools_of(w), getattr(w, "stock_run", None),
                           feeds, getattr(w, "leftover", None), dialect)
            rows += from_issue_rows(old, rows)
            rows += gate_rows(gate, rows)
            apply_accepted(ex, rows)
            if failed:
                # the last Generate made nothing to simulate: what is missing, for the program it ran on, first;
                # then every row of the result on screen (an earlier Generate's, the one Post would post)
                self.show_problems(list(failed["rows"]) + rows, True, prog=failed["prog"])
                return
            self.show_problems(rows, ex is not None or bool(rows))

        def set_compact(self, on: bool):
            """A low window (1366 x 768): the help line, the foot line and the group lines go, the margins get
            smaller, so a problem row has the height it needs."""
            on = bool(on)
            if on == self.compact:
                return
            self.compact = on
            self.help.setVisible(not on)
            self.foot.setVisible(not on)
            self._lay.setContentsMargins(8, 2 if on else 6, 8, 2 if on else 6)
            self._lay.setSpacing(2 if on else 6)
            self.show_problems(self.problems, self._have_result, prog=getattr(self, "_failed_prog", None))

        def show_problems(self, problems: List[Problem], have_result: bool = True, prog=None):
            self.problems = list(problems)
            self._have_result = have_result
            self.cards, self.shown = [], []
            LK.clear(self.col)
            failed = prog is not None
            self._failed_prog = prog
            res_prog = U.program_of(self.window)          # the program of the result on screen
            prog = prog or res_prog
            self.program.setText("" if prog is None or not have_result else
                                 "Program '{}': Generate made nothing to simulate.".format(prog.name) if failed else
                                 "Program '{}'.".format(prog.name))
            if not have_result:
                self.head.setText("No result yet")
                self.col.addWidget(LK.label("Press Generate (F5). The problems of the result are listed here.",
                                            "quiet", wrap=True))
                self.col.addStretch(1)
                return
            if not problems:
                self.head.setText("No problems")
                self.col.addWidget(LK.label("The last result has no problems.", "quiet", wrap=True))
                self.col.addStretch(1)
                return
            nb, nc = counts(problems)
            na = sum(1 for p in problems if p.accepted)
            self.head.setText("{:,} blocked, {:,} to check".format(nb, nc) +
                              (", {:,} accepted".format(na) if na else ""))
            first_blocked = next((q for q in problems if q.severity == STOPS), None)
            if failed:
                # the failed Generate's rows under its program; the rows of the result on screen under theirs
                groups = [(prog, s, r) for s, r in grouped([p for p in problems if p.kind == "missing"])] + \
                    [(res_prog, s, r) for s, r in grouped([p for p in problems if p.kind != "missing"])]
            else:
                groups = [(prog, s, r) for s, r in grouped(problems)]
            for gp, step, rows in groups:
                other = failed and gp is not prog and gp is not None
                if not self.compact:
                    self.col.addWidget(LK.label("{}{}  ({:,} problem{})".format(
                        "Program '{}': ".format(gp.name) if other else "", U.step_title(gp, step), len(rows),
                        "" if len(rows) == 1 else "s"), "group"))
                for p in rows:
                    fixes = repair_suggestions(p)
                    how = fixes_of(p, self.window)
                    # a low window opens no row by itself (the first row must show whole); a refused Post
                    # opens its Blocked row (reveal)
                    opened = p.key in self._open or (p is first_blocked and p.key not in self._closed
                                                     and not self.compact)
                    card = LK.ProblemCard(p.state, p.title, self._where(p, gp, other), p.fact,
                                          [(f.text, f.place is not None) for f in how],
                                          "Fixes that pass every check: " + " · ".join(
                                              str(getattr(f, "text", f)) for f in fixes) if fixes else "",
                                          "Show", self._badge(p, gp),
                                          "" if p.severity == STOPS or not self._has_result() else
                                          ("Undo accept" if p.accepted else "Accept"), expanded=opened,
                                          compact=self.compact)
                    card.fix_clicked.connect(lambda i, q=p, h=how: self.open_fix(q, h[i]))
                    card.toggled.connect(lambda on, q=p: self._remember(q, on))
                    if self.current is not None and p.key == self.current.key:
                        card.set_selected(True)
                    if card.link2 is not None:
                        card.link2.setToolTip("Mark this row as looked at and kept. It stays in the list. Post "
                                              "still asks what it asks.")
                        card.link2.clicked.connect(lambda _c=False, q=p: self.accept(q, not q.accepted))
                    if p.detail and p.detail.strip():
                        card.setToolTip("Message of the result:\n" + p.detail)
                    card.activated.connect(lambda q=p: self.jump_to(q))
                    self.col.addWidget(card)
                    self.cards.append(card)
                    self.shown.append(p)
            self.col.addStretch(1)

        @staticmethod
        def _badge(p: Problem, prog):
            """The step's lettered badge (app.step_icon), as in the work tree; none for the whole program."""
            if prog is None or p.step is None or not 0 <= p.step < len(prog.steps):
                return None
            from .app import step_icon
            return step_icon(prog.steps[p.step].spec)

        @staticmethod
        def _where(p: Problem, prog, other: bool = False) -> str:
            """other: a row of another program than the one the list is headed with (the result on screen after a
            Generate that made nothing): the place names its program."""
            if other and prog is not None:
                head = "Program '{}'".format(prog.name) + (", step {}".format(p.step + 1) if p.step is not None else "")
            else:
                head = "Step {}".format(p.step + 1) if p.step is not None else "Whole program"
            return head + (", " + p.where if p.where else "")

        def _has_result(self) -> bool:
            return isinstance(getattr(getattr(self.window, "expansion", None), "stats", None), dict)

        def accept(self, p: Problem, on: bool = True) -> bool:
            """Mark a Check row as accepted, or take the mark off, and show the list again."""
            if not set_accepted(getattr(self.window, "expansion", None), p, on):
                return False
            rows = list(self.problems)
            apply_accepted(self.window.expansion, rows)
            self.show_problems(rows, prog=getattr(self, "_failed_prog", None))
            return True

        def card_of(self, p: Problem):
            return self.cards[next(k for k, q in enumerate(self.shown) if q is p)]

        def _remember(self, p: Problem, on: bool):
            (self._open.add if on else self._open.discard)(p.key)
            (self._closed.discard if on else self._closed.add)(p.key)

        def _select(self, p: Problem):
            """The row the user used stays selected: back in this tab, it is the one with the frame."""
            self.current = p
            for c, q in zip(self.cards, self.shown):
                c.set_selected(q is p)

        def jump_to(self, p: Problem) -> dict:
            """Select the problem's step and frame the 3D view on its place."""
            self._select(p)
            if p.kind == "missing":                # no path to show: the step of the program that was generated
                U.select_step(self.window, p.step, p.numbers.get("prog"))
                self.last_jump = {"step": p.step}
                return self.last_jump
            self.last_jump = U.jump(self.window, step=p.step, sample=p.sample, span=p.span, point_mm=p.point_mm)
            return self.last_jump

        def open_fix(self, p: Problem, fix: "Fix"):
            """Open the place of a How to fix line, with the focus on its control. The row stays selected and
            open, so the user can come back to it (the Problems tab, or Back to the problem in the status bar)."""
            self._select(p)
            self._remember(p, True)
            self.last_fix = open_fix(self.window, p, fix)
            if self.last_fix is None:
                self.window.statusBar().showMessage("That place is not on screen for this station.", 6000)
            else:
                self.window.statusBar().showMessage("{} Back to the problem: Problems tab.".format(fix.text), 8000)
            return self.last_fix

        def reveal(self, p: Optional[Problem] = None) -> Optional[object]:
            """Bring this tab to the front with a row selected, open and in view (default: the row the user used
            last, else the first Blocked row), and give it the keyboard focus. Returns its card."""
            p = p if p is not None else (self.current if self.current is not None and any(
                q.key == self.current.key for q in self.shown) else next(
                (q for q in self.shown if q.severity == STOPS), None))
            LK.show_panel(self.window, self)
            if p is None:
                return None
            k = next((i for i, q in enumerate(self.shown) if q.key == p.key), None)
            if k is None:
                return None
            card = self.cards[k]
            self._select(self.shown[k])
            card.set_expanded(True)
            self._remember(self.shown[k], True)
            self.show_whole(card)
            card.setFocus()
            return card

        def show_whole(self, card) -> int:
            """The whole row in view, at the top of the list: the Output area grows as far as it must and the
            3D view keeps its minimum (window.make_output_room). Returns the height still missing (0: all of
            it shows)."""
            from PySide6.QtWidgets import QApplication
            QApplication.processEvents()
            vp = self.scroll.viewport()
            hfw = card.heightForWidth(vp.width()) if card.hasHeightForWidth() else -1
            need = (hfw if hfw > 0 else card.sizeHint().height()) + 4      # only what the row needs
            missing = need - vp.height()
            room = getattr(self.window, "make_output_room", None)
            if missing > 0 and callable(room):
                room(missing)
                QApplication.processEvents()
            self.scroll.verticalScrollBar().setValue(max(card.y() - 2, 0))
            return max(need - vp.height(), 0)

        def reveal_first_blocked(self):
            """After a refused Post: the first Blocked row, selected and open."""
            first = next((q for q in self.shown if q.severity == STOPS), None)
            return self.reveal(first) if first is not None else None

    return ProblemsPanel


_PANEL = None


def panel_class():
    global _PANEL
    if _PANEL is None:
        _PANEL = _make_panel()
    return _PANEL


def panel(window):
    return getattr(window, "problems_panel", None)


def attach(window):
    """Add the Problems tab to the bottom area of the main window and keep it up to date. Returns the panel."""
    if panel(window) is not None:
        return window.problems_panel
    from . import cost_look as LK
    p = panel_class()(window)
    window.problems_panel = p
    # the list is the Issues tab upgraded: with the window's replace_tab hook it takes that tab's place; until the
    # hook exists it is a tab of its own beside it
    p.supersedes = "Issues tab (window.issues)"
    p.placed = LK.add_panel(window, TITLE, p, supersedes="Issues")
    U.watch(window, lambda: refresh(window))
    # the Issues rows can change without a new result (the model stack clears a ruled-face file, a selection stops
    # resolving). The panel stands in the Issues tab's place, so it follows those rows too
    changed = getattr(window, "issues_changed", None)
    if changed is not None and hasattr(changed, "connect"):
        changed.connect(lambda: refresh(window))
    refresh(window)
    return p


def refresh(window, force: bool = False):
    """Read the window's last result again. Cheap when nothing changed; `force` collects anyway."""
    p = panel(window)
    if p is not None:
        p.refresh(force)
