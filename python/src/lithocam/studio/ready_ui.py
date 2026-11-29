# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Ready to post: the wording, reasons and jumps of rows 7 to 9 of the studio's "Part to program" checklist.

There is one checklist, the window's own. This module supplies what its last three rows say in their open form:

  7  Generated            a result exists; it is current
  8  Reach and collisions no errors; no cut into the part; points in reach; contact checked; cell outputs
  9  Posted               tool weight; centre of gravity; controller limits; the program reads back the same

THE POST GATE IS NOT CHANGED HERE. The rows come from studio.postchecks.post_checks, which walks the conditions of
the studio's Post in the same order with the same functions. A row's state is the state the existing gate gives:

  Ready     Post goes on without a word
  Check     Post will ask for a recorded Yes (default No); `ask` holds the question
  Blocked   Post refuses the program for this reason

Use from the checklist (plain functions, no widget needed):

  rows(window)                 -> [Row]   every posting check, each with its checklist step ("gen", "check", "post")
  step_states(window)          -> {step: (state, title, reason)}   the worst row of each of the three steps
  post_reason(window)          -> ""  or  "Post is off: <reason>"  for the text beside the Post action
  jump(window, row)            -> goes where the row's reason is fixed

`ReadyList` is an optional widget that shows the rows (used by the tests and for a look at the wording). The
module has `attach(window)` like the panel modules, but it adds nothing visible unless asked: it is not a panel of
its own and does not belong in studio.panels.PANELS.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import cost_util as U
from . import postchecks as PC

TITLE = "Ready to post?"
HELP = "Rows 7 to 9 of the checklist: the checks the studio applies when you press Post."
LINK = {"generate": "Generate", "station": "Open", "problems": "Show", "sample": "Show", "collisions": "Show",
        "leftover": "Show", "output": "Show"}
JUMP_WORDS = {"generate": "Generate (F5)", "station": "the Station page", "problems": "the problem and its step",
              "sample": "the first point out of reach", "collisions": "the Check collisions box",
              "leftover": "the Leftover tab", "output": "the Posted program tab"}
# which checklist step each posting check belongs to (the keys of Studio.CHECKLIST)
STEP_OF_CHECK = {"generate": "gen", "fresh": "gen", "errors": "check", "leftover": "check", "unreachable": "check",
                 "collisions": "check", "gate": "check", "payload": "post", "cog": "post", "controller": "post",
                 "write": "post"}
POSTING_STEPS = ("gen", "check", "post")
STEP_TITLE = {"gen": "7  Generated", "check": "8  Reach and collisions checked", "post": "9  Posted"}
_RANK = {PC.READY: 0, PC.CHECK: 1, PC.BLOCKED: 2}


@dataclass
class Row:
    step: str                   # "gen", "check" or "post": the checklist row it belongs to
    key: str                    # the posting check (postchecks.Check.key)
    state: str                  # "ready", "check" or "blocked": what the existing post gate does
    word: str                   # "Ready", "Check" or "Blocked"
    title: str                  # what is checked, in plain words
    reason: str                 # why it has this state
    link: str = ""              # the word of its jump ("Show", "Open", "Generate"), "" when it has none
    ask: Optional[Tuple[str, str]] = None       # (title, text) of the question Post asks for a Check row
    jump: Dict[str, object] = field(default_factory=dict)


def checks_of(window, write: bool = True) -> List[PC.Check]:
    """The posting checks (postchecks.Check) for the window's last result and the dialect of the Post box."""
    box = getattr(window, "post_box", None)
    dialect = box.currentData() if box is not None else None
    busy = getattr(window, "_gen_busy", None)
    return PC.post_checks(window.station, getattr(window, "_expanded_prog", None), getattr(window, "expansion", None),
                          U.tools_of(window), dialect, robot=getattr(window, "robot", None),
                          leftover=getattr(window, "leftover", None), generating=busy[0] if busy else None,
                          gcode_machine=getattr(window, "gcode_machine", "") or "", write=write)


rows_of = checks_of         # the earlier name


def as_rows(checks: List[PC.Check]) -> List[Row]:
    from .cost_look import STATE_WORD
    return [Row(STEP_OF_CHECK.get(c.key, "post"), c.key, c.state, STATE_WORD[c.state], c.title, c.reason,
                LINK.get(str(c.jump.get("kind", "")), "") if c.jump else "", c.ask, dict(c.jump or {}))
            for c in checks]


def rows(window, write: bool = True) -> List[Row]:
    """Rows 7 to 9 of the checklist in their open form, for the window's last result. write=False leaves out the
    last check (writing the program in memory and reading it back), which takes time on a long program."""
    return as_rows(checks_of(window, write))


def step_states(window=None, write: bool = True, given: Optional[List[Row]] = None
                ) -> Dict[str, Tuple[str, str, str]]:
    """{"gen" | "check" | "post": (state, title, reason)}: the worst row of each of the three checklist steps (the
    first of them in Post's order). A step none of whose rows was reached (Post stops at a blocked row before it)
    is absent."""
    out: Dict[str, Tuple[str, str, str]] = {}
    for r in (rows(window, write) if given is None else given):
        cur = out.get(r.step)
        if cur is None or _RANK[r.state] > _RANK[cur[0]]:
            out[r.step] = (r.state, r.title, r.reason)
    return out


def headline(given: List[Row]) -> str:
    """The list in a few words: "Ready", "Check: Post asks 2 questions", "Not yet: 1 blocked"."""
    nb = sum(1 for r in given if r.state == PC.BLOCKED)
    nc = sum(1 for r in given if r.state == PC.CHECK)
    if nb:
        return "Not yet: {} blocked".format(nb)
    if nc:
        return "Check: Post asks {} question{}".format(nc, "" if nc == 1 else "s")
    return "Ready"


pill_text = headline        # the earlier name


def post_reason(window=None, given: Optional[List[Row]] = None) -> str:
    """The text beside the Post action: "" when Post goes on (it may still ask its questions), else
    "Post is off: <the first reason Post would refuse for>"."""
    given = rows(window, write=False) if given is None else given
    first = next((r for r in given if r.state == PC.BLOCKED), None)
    if first is None:
        return ""
    return "Post is off: {}. {}".format(first.title[:1].lower() + first.title[1:], first.reason)


def jump(window, row) -> Optional[str]:
    """Go where a row's reason is fixed (row: a Row or a postchecks.Check). Returns the kind of jump made.
    "generate" starts Generate: call it only from an explicit Generate link."""
    j = row.jump or {}
    w = window
    kind = str(j.get("kind", ""))
    if kind == "generate":
        w._simulate()
    elif kind == "station":
        U.select_station(w)
    elif kind == "problems":
        pp = getattr(w, "problems_panel", None)
        if pp is not None:
            from . import cost_look as LK
            LK.show_panel(w, pp)
        else:
            w.bottom_tabs.setCurrentWidget(w.issues)
        if j.get("step") is not None:
            U.jump(w, step=int(j["step"]))
    elif kind == "sample":
        if j.get("sample") is not None:
            U.jump(w, sample=int(j["sample"]))
    elif kind == "collisions":
        w.collisions.setFocus()
        w.say("Tick 'Check collisions' on the Machining toolbar, then Generate (F5).")
    elif kind == "leftover":
        w.bottom_tabs.setCurrentWidget(w.leftover_legend)
    elif kind == "output":
        w.bottom_tabs.setCurrentWidget(w.output)
    else:
        return None
    return kind


def _make_panel():
    from PySide6 import QtWidgets
    from . import cost_look as LK

    class ReadyList(QtWidgets.QWidget):
        """Rows 7 to 9 as row cards under their checklist headings. Optional: the checklist is the place where the
        user sees them; this widget is for tests and for a look at the wording. It has no Post button: the one Post
        action is the toolbar's."""

        def __init__(self, window):
            super().__init__()
            self.window = window
            self.rows: List[Row] = []
            self.cards: List[object] = []          # the row cards, same order as rows
            self.headings: dict = {}               # "gen", "check", "post" -> the heading label
            self.last_jump: Optional[str] = None
            self._stale = True
            lay, head = LK.panel_frame(self, TITLE, HELP)
            self.program = LK.label("")
            head.insertWidget(1, self.program)
            self.head = LK.label("", "pill")
            head.addWidget(self.head)
            self.scroll, self.col = LK.scroll_column()
            lay.addWidget(self.scroll, 1)
            more = QtWidgets.QHBoxLayout()
            self.more = LK.label("")
            self.more_link = LK.link("Show")
            self.more_link.clicked.connect(self._show_problems)
            more.addWidget(self.more)
            more.addWidget(self.more_link)
            more.addStretch(1)
            lay.addLayout(more)
            foot = QtWidgets.QHBoxLayout()
            self.foot = LK.label("", wrap=True)
            foot.addWidget(self.foot, 1)
            self.btn_again = QtWidgets.QPushButton("Check again")
            self.btn_again.setToolTip("Run the checks again, with the dialect chosen in the Post box.")
            self.btn_again.clicked.connect(lambda: self.refresh(True))
            foot.addWidget(self.btn_again)
            lay.addLayout(foot)

        def refresh(self, force: bool = False):
            if not self.isVisible() and self.rows and not force:
                self._stale = True          # the write and read-back run again when the list is shown
                return
            self._stale = False
            self.show_rows(rows(self.window))

        def showEvent(self, e):
            super().showEvent(e)
            if self._stale:
                self._stale = False
                self.show_rows(rows(self.window))

        def show_rows(self, given):
            w = self.window
            given = [r if isinstance(r, Row) else as_rows([r])[0] for r in given]
            self.rows = list(given)
            prog = U.program_of(w)
            box = getattr(w, "post_box", None)
            self.program.setText("Program '{}'{}.".format(prog.name, ", " + box.currentText() if box is not None
                                                           and box.currentText() else "") if prog is not None else "")
            self.head.setText(headline(given))
            why = post_reason(given=given)
            nq = sum(1 for r in given if r.state == PC.CHECK)
            self.foot.setText(why or ("Nothing is blocked. Post asks {} question{} first.".format(
                nq, "" if nq == 1 else "s") if nq else "Nothing is blocked. Post goes on without a question."))
            LK.clear(self.col)
            self.cards = [None] * len(given)
            self.headings = {}
            ex = getattr(w, "expansion", None)
            for step in POSTING_STEPS:
                mine = [(k, r) for k, r in enumerate(given) if r.step == step]
                text = STEP_TITLE[step]
                if step == "post":
                    posted = ex is not None and bool(ex.key) and getattr(w, "_posted_key", None) == ex.key
                    text += "    " + ("Posted." if posted else "Not posted yet.")
                lb = LK.label(text, "group")
                self.headings[step] = lb
                self.col.addWidget(lb)
                if not mine:
                    self.col.addWidget(LK.label("    Post does not get this far: see the blocked row above.",
                                                wrap=True))
                for k, r in mine:
                    card = LK.RowCard(r.state, r.title, "", r.reason, "", "", r.link)
                    kind = str(r.jump.get("kind", ""))
                    tip = r.reason
                    if r.ask:
                        tip += "\n\nPost will ask: \"{}\"\n{}".format(*r.ask)
                    if kind:
                        tip += "\n\n{} goes to {}.".format(r.link or "The link", JUMP_WORDS.get(kind, "the place"))
                    card.setToolTip(tip)
                    if kind == "generate":              # Generate never starts from a click on the row itself
                        card.link.clicked.disconnect()
                        card.link.clicked.connect(lambda _c=False, i=k: self.jump(i))
                    elif kind:
                        card.activated.connect(lambda i=k: self.jump(i))
                    self.col.addWidget(card)
                    self.cards[k] = card
            self.col.addStretch(1)
            n = self._other_problems()
            self.more.setText("{} more thing{} to look at {} not stop Post and {} not asked about.".format(
                n, "" if n == 1 else "s", "does" if n == 1 else "do", "is" if n == 1 else "are") if n else "")
            self.more.setVisible(bool(n))
            self.more_link.setVisible(bool(n))

        def _other_problems(self) -> int:
            pp = getattr(self.window, "problems_panel", None)
            if pp is None:
                return 0
            from . import problems_ui
            return sum(1 for p in pp.problems if p.severity == problems_ui.ADVICE and not p.accepted)

        def _show_problems(self):
            pp = getattr(self.window, "problems_panel", None)
            if pp is not None:
                LK.show_panel(self.window, pp)

        def jump(self, k: int) -> Optional[str]:
            """Go where row k's reason is fixed. Returns the kind of jump made."""
            if not 0 <= k < len(self.rows):
                return None
            kind = jump(self.window, self.rows[k])
            if kind:
                self.last_jump = kind
            return kind

    return ReadyList


_PANEL = None


def panel_class():
    global _PANEL
    if _PANEL is None:
        _PANEL = _make_panel()
    return _PANEL


def panel(window):
    return getattr(window, "ready_panel", None)


def attach(window, show: bool = False):
    """Make the optional ReadyList for the window and keep it up to date. show=True also adds it as a tab of the
    bottom area (for a look at the wording); by default nothing visible is added, because the rows belong in the
    "Part to program" checklist. Returns the list widget."""
    if panel(window) is not None:
        return window.ready_panel
    p = panel_class()(window)
    window.ready_panel = p
    p.supersedes = "rows 7 to 9 of the 'Part to program' checklist (window.checklist), through ready_ui.rows"
    p.placed = "none"
    if show:
        from . import cost_look as LK
        p.placed = LK.add_panel(window, TITLE, p)
    U.watch(window, lambda: p.refresh(False))
    p.show_rows(rows(window, write=False))
    return p


def refresh(window, force: bool = True):
    """Run the checks again for the window's last result. While the list is hidden the run waits until it is
    shown, unless `force` (the default for a direct call)."""
    p = panel(window)
    if p is not None:
        p.refresh(force)
