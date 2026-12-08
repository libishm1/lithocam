# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""UI polish 3 (handoffs/ui_fixes_audit_claude.md, 2026-12-06): the Problems tab lists every standing refusal at all
times (S1), the cable group says a whole sentence (F5), the mutations that survived the audit (M7, M8, M9, M9b, M12,
M19, M20) and the window's minimum height during and after Simulate at 1366 x 768 (F2). Offscreen."""
import os
import re
import time

import pytest

pytest.importorskip("numpy")
pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from PySide6.QtWidgets import QApplication, QScrollArea, QWidget  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from lithocam.studio import app as A
    A.offscreen_guard()
    return QApplication.instance() or QApplication([])


def pump(qapp, until=None, timeout=240.0, settle=0.0):
    t0 = time.monotonic()
    while (until is not None and not until()) and time.monotonic() - t0 < timeout:
        qapp.processEvents()
        time.sleep(0.005)
    t1 = time.monotonic()
    while time.monotonic() - t1 < settle:
        qapp.processEvents()
        time.sleep(0.01)
    return until() if until is not None else True


@pytest.fixture()
def fast(qapp, monkeypatch):
    """A Studio whose Generate runs without the collision cell; the right docks as on a large screen (the audit's
    conditions: LITHOCAM_SMALL_SCREEN=0)."""
    from lithocam.studio import app as A
    from lithocam.studio import planner
    from lithocam.worker import pool as wpool
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")
    monkeypatch.setenv("LITHOCAM_SMALL_SCREEN", "0")
    wpool.shutdown_pool()
    monkeypatch.setattr(planner, "make_backend", lambda station, cells: None)
    w = A.Studio()
    w.ask_before_discard = False
    w.collisions.setChecked(False)
    w.resize(1600, 1000)
    w.show()
    qapp.processEvents()
    yield w
    w.close()


def generate(w, qapp):
    from lithocam.studio import states as SM
    w.act_generate.trigger()
    assert pump(qapp, lambda: w._gen_flight is None and w.machine.is_in(SM.Generate, SM.Generate.IDLE))
    pump(qapp, settle=0.3)


def new_program_with(w, qapp, *sids):
    from lithocam.studio.app import ROLE
    w._add_program()
    prog = w.station.programs[-1]
    stack = [w.tree.topLevelItem(i) for i in range(w.tree.topLevelItemCount())]
    while stack:
        it = stack.pop()
        if it.data(0, ROLE + 1) == "program" and it.data(0, ROLE + 2) is prog:
            w.tree.setCurrentItem(it)
            break
        stack += [it.child(i) for i in range(it.childCount())]
    for sid in sids:
        w._add_step(sid)
    qapp.processEvents()
    return prog


def plain(html: str) -> str:
    from PySide6.QtGui import QTextDocument
    d = QTextDocument()
    d.setHtml(html)
    return " ".join(d.toPlainText().split())


CABLE_WHY = "no cable allowance is entered for the wrist (the plan used a simulation placeholder)"


# ---------------------------------------------------------------- S1: every standing refusal, at all times
def standing_refusals(w):
    """The Blocked rows the result on screen has now, collected again from scratch: the result's rows, the cell
    data rows and the post gate's refusal."""
    from lithocam.studio import cost_util as U
    from lithocam.studio import problems_ui as P
    rows = P.collect(w.station, U.program_of(w), w.expansion, U.tools_of(w), getattr(w, "stock_run", None),
                     getattr(w, "step_feeds", None) or {}, getattr(w, "leftover", None), w.post_box.currentData())
    rows += P.gate_rows(P.gate_of(w), rows)
    return [p for p in rows if p.severity == P.STOPS]


def test_problems_keep_the_cable_refusal_after_a_generate_that_made_nothing(fast, qapp):
    """Audit S1: dome FRESH with the cable Blocked row; add a program with a comment, Generate (nothing to
    simulate), delete that program. Post stayed on and the Problems tab listed only "No step of the program moves the
    robot": the cable Blocked row was gone. Every standing refusal must be listed at every step."""
    from lithocam.studio import problems_ui as P
    w, pp = fast, fast.problems_panel
    w.station.cable_allowance = None
    generate(w, qapp)
    assert w.expansion is not None and len(w.expansion.joints())

    def cable_rows():
        return [p for p in pp.shown if p.severity == P.STOPS and p.numbers.get("code") == "cable_not_entered"]

    def every_refusal_listed():
        keys = {p.key for p in pp.shown}
        return all(p.key in keys for p in standing_refusals(w))
    assert cable_rows() and every_refusal_listed()
    prog = new_program_with(w, qapp, "comment")
    generate(w, qapp)
    assert any(p.kind == "missing" and p.numbers.get("need") == "motion" for p in pp.shown)
    assert cable_rows(), [(p.kind, p.title) for p in pp.shown]     # its refusal stays listed beside them
    assert every_refusal_listed()
    cab = pp.cards[pp.shown.index(cable_rows()[0])]
    assert cab.isVisibleTo(pp)
    w._delete_program(prog)
    pump(qapp, settle=0.5)
    assert w.act_post.isEnabled() and getattr(w, "_gen_failed", None) is None
    assert cable_rows() and not [p for p in pp.shown if p.kind == "missing"]
    assert every_refusal_listed()


def test_the_post_gate_refusal_is_a_row_when_no_row_says_it(qapp):
    """A refusal of the post gate that no Blocked row says is added word for word; one a row says is not doubled."""
    from lithocam.studio import problems_ui as P
    why = "The KUKA controller generation is not stated (KR C4 or KR C5)."
    rows = P.gate_rows({"state": "blocked", "why": why}, [])
    assert len(rows) == 1 and rows[0].severity == P.STOPS and rows[0].fact == why and rows[0].detail == why
    said = [P.Problem("placeholder", P.STOPS, None, "The controller generation is not chosen", "", "", {},
                      detail="the KUKA controller generation is not stated (KR C4 or KR C5)")]
    assert P.gate_rows({"state": "blocked", "why": why}, said) == []
    assert P.gate_rows({"state": "check", "why": "Post will ask: x."}, []) == []


# ---------------------------------------------------------------- F5 and M8: whole sentences, every clause
def test_the_cable_group_says_a_whole_sentence_after_the_preview_and_after_post(fast, qapp, monkeypatch):
    """F5: the cable group read "Post refused: ... (the plan used a simulation placeholder). Enter in the cell data:"
    after Post and after the Simulate preview. Now a whole sentence; the reason word for word. M8: the status bar
    has the Log's whole first refusal line without the list header."""
    from lithocam.studio import app as A
    from lithocam.studio import cable_ui
    from lithocam.studio import cost_util as U
    w = fast
    w.station.cable_allowance = None
    w.resize(1366, 768)
    generate(w, qapp)
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    U.select_station(w)
    qapp.processEvents()
    w._post(show_only=True)                                     # the preview post of Simulate
    qapp.processEvents()
    text = plain(w.props.cable.status.text())
    assert w.props.cable.status.property("state") == "will_refuse"
    assert text.startswith("Post will refuse: ") and not text.endswith(":"), text
    assert "Enter in the cell data:" not in text and CABLE_WHY + "." in text, text
    assert text.endswith(cable_ui.FIELD_BELOW), text
    monkeypatch.setattr(w, "_confirm", lambda title, txt: True)
    monkeypatch.setattr(w, "_cable_refusal_choice", lambda e: "")
    n = len(w.log.toPlainText())
    w._post()
    qapp.processEvents()
    first = next(ln for ln in w.log.toPlainText()[n:].splitlines() if ln.startswith("Not posted"))
    assert first.endswith("Enter in the cell data:")
    text = plain(w.props.cable.status.text())
    assert w.props.cable.status.property("state") == "refused"
    assert text.startswith("Post refused: ") and not text.endswith(":") and CABLE_WHY + "." in text, text
    head = first[:-len("Enter in the cell data:")].rstrip()
    assert head.endswith(CABLE_WHY + ".")
    assert head in w.statusBar().full_message, (head, w.statusBar().full_message)       # M8


def test_every_cable_reason_stays_in_the_group_status(qapp):
    """The group's sentence keeps every reason of a refusal with all three flags, word for word."""
    from lithocam.studio import cable_ui, cell_limits
    raw = cell_limits.post_refusal({"postable": False, "flags": ["cable_not_entered", "table_turn_not_checked",
                                                                 "torsion_not_entered"]})
    first = raw.replace("not posted: ", "", 1).split("\n")[0]
    out = cable_ui.whole_sentence(first)
    reasons = first[:-len(cable_ui.ENTER_HEAD)].split("; ")
    assert len(reasons) == 3 and all(r in out for r in reasons), out
    assert not out.endswith(":") and out.endswith(cable_ui.FIELD_BELOW)
    assert cable_ui.whole_sentence("a refusal without a list.") == "a refusal without a list."


# ---------------------------------------------------------------- M9, M9b: the dialog drops no reason, no choice
def test_the_cable_dialog_keeps_every_reason_and_every_choice(qapp, monkeypatch):
    from lithocam.studio import app as A
    from lithocam.studio import cable_ui, cell_limits, program
    raw = cell_limits.post_refusal({"postable": False, "flags": ["cable_not_entered", "table_turn_not_checked",
                                                                 "torsion_not_entered"]})
    seen = {}
    monkeypatch.setattr(A.QMessageBox, "exec", lambda box: seen.update(text=box.text()) or 0)
    host = QWidget()
    e = program.PostRefused(raw, place=("station", {"name": "cable_wrist_deg"}))
    assert A.Studio._cable_refusal_choice(host, e) == ""
    text = seen["text"]
    for sentence in cable_ui.PLAIN_WHY.values():                 # M9b: every reason
        assert sentence in text, (sentence, text)
    for choice in cable_ui.PLAIN_ENTER.values():                 # M9: every Enter choice
        assert "  - " + choice in text, (choice, text)
    assert len(cable_ui.PLAIN_ENTER) == len(cell_limits.TO_ENTER) == 3


# ---------------------------------------------------------------- M7, M20: whole words, never a word cut
def ends_at_a_boundary(core: str, full: str) -> bool:
    return full.startswith(core) and (len(core) == len(full) or not full[len(core)].isalnum())


def test_the_reason_beside_post_is_never_cut_inside_a_word(qapp):
    """M7: why_pointer gives the whole line, a whole sentence or clause of it, or a pointer; never a line cut."""
    from types import SimpleNamespace
    from lithocam.studio import app as A
    line = ("✘ Not posted: no cable allowance is entered for the wrist (the plan used a simulation placeholder); "
            "no torsion rating is entered for the dressing's cable. Enter in the cell data:")
    tails = (": see the red field", ": see Problems", ": point here for why", ":", ".")
    for opened in (False, True):
        win = SimpleNamespace(_refusal_opened=opened)
        for n in range(4, len(line) + 2):
            shown = A.Studio.why_pointer(win, line, lambda s: len(s) <= n)
            core = shown
            for t in tails:
                if core.endswith(t) and ends_at_a_boundary(core[:-len(t)], line):
                    core = core[:-len(t)]
                    break
            assert ends_at_a_boundary(core, line), (n, shown)


def test_the_progress_line_is_never_cut_inside_a_word(qapp):
    """M20: fit_words gives the whole text or a prefix that ends at a sentence, clause or word boundary."""
    from PySide6.QtGui import QFontMetrics
    from lithocam.studio import progress_ui as P
    fm = QFontMetrics(QApplication.font())
    text = ("Generate 'Prog2': Failed after 2 s. Nothing to simulate; the Problems tab says what is missing, "
            "with a button that adds it (tool, part, stock).")
    for wpx in range(21, fm.horizontalAdvance(text) + 8, 3):
        t = P.fit_words(fm, text, wpx)
        assert ends_at_a_boundary(t, text), (wpx, t)
        assert t == text or fm.horizontalAdvance(t) <= wpx or " " not in t, (wpx, t)


# ---------------------------------------------------------------- M12, M19, F2: the window at 1366 x 768
def min_height(w):
    return w.minimumSizeHint().expandedTo(w.minimumSize()).height()


def test_the_leftover_legend_is_in_a_scroll_area_and_the_window_stays_within_730_px(fast, qapp):
    """M12: the legend back in its tab without the scroll area survived the D6 test."""
    w = fast
    w.resize(1366, 768)
    pump(qapp, settle=0.5)
    tabs = w.bottom_tabs
    k = next(i for i in range(tabs.count()) if tabs.tabText(i).startswith("Leftover"))
    tab = tabs.widget(k)
    assert isinstance(tab, QScrollArea) and tab.isAncestorOf(w.leftover_legend)
    w.leftover_legend.setText("<br>".join("band {}: {} to {} mm, {} % of the part".format(i, i, i + 1, 10 * i)
                                          for i in range(14)))
    w.show_tab(w.leftover_legend)
    pump(qapp, settle=0.5)
    assert tabs.currentWidget() is tab
    assert min_height(w) <= 730, min_height(w)


def test_the_properties_dock_follows_a_station_page_wider_than_360_px(fast, qapp):
    """M19: FitScroll's minimum width from MIN_WIDTH only survived; a wide Station page then scrolls sideways."""
    from lithocam.studio import app as A
    from lithocam.studio import cost_util as U
    w = fast
    w.resize(1366, 768)
    U.select_station(w)
    pump(qapp, settle=0.3)
    from PySide6.QtWidgets import QDockWidget
    sa = w.findChild(QDockWidget, "Properties").widget()
    assert type(sa) is A.FitScroll and sa.isVisible()
    page = sa.widget()
    need = page.minimumSizeHint().width() + sa.verticalScrollBar().sizeHint().width() + 2 * sa.frameWidth()
    assert need > A.FitScroll.MIN_WIDTH, need                   # the Station page is wider than 360 px
    from PySide6.QtCore import Qt
    w.resizeDocks([w.findChild(QDockWidget, "Properties")], [10], Qt.Horizontal)     # as narrow as it may be
    pump(qapp, settle=0.6)
    assert sa.horizontalScrollBar().maximum() == 0, (sa.viewport().width(), page.minimumWidth())
    assert w.minimumSizeHint().width() <= 1366


def test_the_window_stays_within_730_px_during_and_after_simulate(fast, qapp):
    """F2 (audit 2026-12-06): during Simulate at 1366 x 768 the window's minimum height was 768 px (the progress
    panel's step and stage rows under the 3D view). A low window shows the running operation on one line: its step
    and stage words after the name (whole words, the tooltip has all of them)."""
    from lithocam.studio import states as SM
    w = fast
    w.station.cable_allowance = None
    w.resize(1366, 768)
    pump(qapp, settle=0.8)
    assert min_height(w) <= 730
    assert w._simulate() is True
    top, tips = 0, set()
    pan = w.progress_panel

    def idle():
        return w._gen_flight is None and w.machine.is_in(SM.Generate, SM.Generate.IDLE) and w.expansion is not None
    t0 = time.monotonic()
    while not idle() and time.monotonic() - t0 < 240:
        qapp.processEvents()
        time.sleep(0.005)
        top = max(top, min_height(w))
        if pan.current() is not None and pan.current().active():
            tips.add(pan.lbl_op.toolTip())
    for _ in range(100):                                        # the finish and the preview post settle
        qapp.processEvents()
        time.sleep(0.01)
        top = max(top, min_height(w))
    assert idle() and top <= 730, top
    assert any(t.startswith("Generate") and "Step " in t for t in tips), sorted(tips)[:5]
    # nothing of the refusal was hidden to make the room: the preview says Post will refuse, the row is Blocked
    assert "Post will refuse: no cable allowance is entered for the wrist" in w.log.toPlainText()
    from lithocam.studio import problems_ui as P
    assert any(p.numbers.get("code") == "cable_not_entered" and p.severity == P.STOPS
               for p in w.problems_panel.shown)
    assert w.minimumSizeHint().width() <= 1366
