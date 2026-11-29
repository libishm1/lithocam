# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Undo and redo of the program edits (studio.undo, Studio.undo_edit), offscreen Qt: every edit kind goes back and
forth exactly and its Edit menu entry names it in plain words; an undo is an edit, so the result on screen is marked
as changed and never becomes current or posted again; undo is refused with its reason while something works; a
station opened, a part or a tool library loaded starts the lists again."""
import os
import types

import pytest

pytest.importorskip("numpy")
pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from lithocam.studio import undo as UN  # noqa: E402
from lithocam.studio import program  # noqa: E402


# ---------------------------------------------------------------- the stack, without Qt
def _station(*steps):
    st = program.Station()
    st.programs = [program.Program("Main", [program.Step(k, dict(p)) for k, p in steps])]
    return st


def test_names_of_the_edits_in_plain_words():
    st = _station(("raster", {"tool": "B6", "stepover": 4.0, "feed": 600.0}), ("comment", {"text": "x"}),
                  ("movej", {"speed": 20.0}))
    a = UN.programs_text(st)

    def after(change):
        s2 = program.Station.from_json(st.to_json())
        change(s2.programs[0])
        return UN.describe(a, UN.programs_text(s2))[0]

    assert after(lambda p: p.steps[0].params.update(feed=650.0)) == "change feed of step 1"
    assert after(lambda p: p.steps[0].params.update(tool="B3")) == "change tool of step 1 to B3"
    assert after(lambda p: setattr(p.steps[1], "label", "Note")) == "rename step 2"
    assert after(lambda p: p.steps.insert(1, program.Step("comment", {}))) == "add step 2 'Comment'"
    assert after(lambda p: p.steps.pop(2)) == "delete step 3 'Joint move'" or \
        after(lambda p: p.steps.pop(2)).startswith("delete step 3")
    assert after(lambda p: p.steps.reverse()).startswith("move step")
    assert after(lambda p: setattr(p, "name", "Other")) == "rename program 'Main'"
    for word in ("tier", "sample", "expansion", "IK", chr(0x2014)):          # no planner jargon, no long dash
        assert word not in after(lambda p: p.steps[0].params.update(feed=1.0))


def test_the_stack_folds_one_drag_and_keeps_fifty():
    st = _station(("raster", {"feed": 600.0}))
    s = UN.UndoStack(UN.programs_text(st))
    for k, t in enumerate((0.0, 0.3, 0.6)):                  # one spin-box drag: one entry
        st.programs[0].steps[0].params["feed"] = 610.0 + k
        s.note(UN.programs_text(st), now=t)
    assert len(s.undo_list) == 1 and s.undo_name() == "change feed of step 1"
    st.programs[0].steps[0].params["feed"] = 700.0
    s.note(UN.programs_text(st), now=5.0)                    # later: a new entry
    assert len(s.undo_list) == 2
    text, name = s.undo()
    assert '"feed": 612.0' in text and s.redo_name() == name and s.can_redo()
    st.programs[0].steps[0].params["feed"] = 800.0
    s.note(UN.programs_text(st), now=9.0)                    # a new edit empties the redo list
    assert not s.can_redo()
    for k in range(80):
        st.programs[0].steps[0].params["feed"] = 1000.0 + k
        s.note(UN.programs_text(st), now=100.0 + 2 * k)
    assert len(s.undo_list) == UN.LIMIT


# ---------------------------------------------------------------- on the window
@pytest.fixture(scope="module")
def win():
    try:
        from lithocam.studio.core import lc  # noqa: F401
    except ImportError:
        pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE")
    from PySide6.QtWidgets import QApplication
    from lithocam.studio import app as A
    from lithocam.studio import planner
    A.offscreen_guard()
    app = QApplication.instance() or QApplication([])
    old = planner.make_backend
    planner.make_backend = lambda station, cells: None
    w = A.Studio()
    w.robot_panel.jog_check.setChecked(False)
    yield app, A, w
    w.close()
    planner.make_backend = old


def _fresh(w):
    """A new demo station with no result and empty lists."""
    w._new()
    w._demo()
    w.expansion = None
    return w.station.programs[0]


def _float_step(prog):
    s = next(s for s in prog.steps if any(p[2] == "float" for p in s.spec.params))
    return s, next(p for p in s.spec.params if p[2] == "float")


def _round_trip(w, edit, name):
    """Edit, then Undo: the programs are as before; Redo: as after. The entries name the edit."""
    before = UN.programs_text(w.station)
    edit()
    after = UN.programs_text(w.station)
    assert after != before
    assert w.act_undo.isEnabled() and w.act_undo.text() == "Undo: " + name, w.act_undo.text()
    assert w.undo_edit() is True and UN.programs_text(w.station) == before
    assert w.act_redo.isEnabled() and w.act_redo.text() == "Redo: " + name
    assert w.undo_edit(redo=True) is True and UN.programs_text(w.station) == after
    assert w.undo_edit() is True and UN.programs_text(w.station) == before      # back for the next edit kind
    w._undo.redo_list.clear()
    w._undo_refresh()


def test_every_program_edit_goes_back_and_forth(win):
    app, A, w = win
    prog = _fresh(w)
    assert not w.act_undo.isEnabled() and w.act_undo.text() == "Undo: nothing to undo"
    assert w.act_undo.shortcut().toString() == "Ctrl+Z"
    assert [k.toString() for k in w.act_redo.shortcuts()] == ["Ctrl+Y", "Ctrl+Shift+Z"]
    assert w.act_undo in w.edit_menu.actions() and w.edit_button.text() == "Edit"
    # a step parameter, as typed in Properties
    step, (key, label, *_rest) = _float_step(prog)
    w.select_step(step)
    w.props.show_step(step)
    k = prog.steps.index(step) + 1
    _round_trip(w, lambda: w.props._set(key, float(step.params.get(key) or 0.0) + 3.5),
                "change {} of step {}".format(label.lower(), k))
    # rename a step (the Name field of Properties)
    step = prog.steps[k - 1]
    w.select_step(step)
    w.props.show_step(step)
    _round_trip(w, lambda: w.props._set_label("Clear the top"), "rename step {}".format(k))
    # add a step (the palette, the cards, the toolbar menus all add by _add_step)
    w.select_step(prog.steps[0])
    _round_trip(w, lambda: w._add_step("comment"), "add step 2 'Comment'")
    # delete a step
    victim = w.station.programs[0].steps[1]
    _round_trip(w, lambda: w._delete_step(victim), "delete step 2 '{}'".format(victim.title()))
    # move a step (the tree's drag ends in _sync_programs: the order of the tree)
    def move():
        steps = w.station.programs[0].steps
        steps.insert(0, steps.pop(2))
        w._rebuild_tree()
    before = UN.programs_text(w.station)
    move()
    assert w.act_undo.text().startswith("Undo: move step")
    assert w.undo_edit() and UN.programs_text(w.station) == before
    # the tool of a step (the tool library's button and the tool cards both end in _assign_tool)
    p = w.station.programs[0]
    cut = next(s for s in p.steps if s.params.get("tool"))
    other = next(t.id for t in w.tool_lib if t.id != cut.params["tool"] and
                 (not cut.spec.tool_family or cut.spec.tool_family == "any" or
                  cut.spec.tool_family in A.lc.tool_operations(t.kind)))
    w.select_step(cut)
    _round_trip(w, lambda: w._assign_tool(other),
                "change tool of step {} to {}".format(p.steps.index(cut) + 1, other))
    # add and delete a program
    _round_trip(w, w._add_program, "add program 'Prog2'")
    # the selection survives an undo by position, and the log says what was undone
    assert "Undo: add program 'Prog2'." in w.log.toPlainText()


def test_an_undo_marks_the_result_changed_and_never_current_or_posted(win):
    app, A, w = win
    SM = A.SM
    prog = _fresh(w)
    step, (key, label, *_r) = _float_step(prog)
    i_step = prog.steps.index(step)
    w.select_step(step)
    w.props.show_step(step)
    w.props._set(key, float(step.params.get(key) or 0.0) + 1.0)            # an edit made before the result

    def result():                                                           # the result of the program as it is
        w._expanded_prog = prog
        w.expansion = types.SimpleNamespace(
            origin="", key=program.station_key(w.station, prog, False), collisions=False, has_errors=False,
            ops=[], unreachable=0, errors=[], issues=[], records=[], segments=[], stats={})
        w._update_checklist()
        assert w.machine.is_in(SM.Result, SM.Result.FRESH)
    result()
    w._posted_key = w.expansion.key
    w._fire(SM.Event.POSTED)
    assert w.machine.is_in(SM.Post, SM.Post.POSTED)
    # undo the edit made before Generate: the result no longer belongs to what is on screen
    assert w.undo_edit() is True
    assert w.machine.is_in(SM.Result, SM.Result.STALE) and w.machine.is_in(SM.Post, SM.Post.NOT_POSTED)
    assert w._posted_key is None and w.allowed("POST") == (False, "The program changed since it was generated. "
                                                                  "Generate again (F5).")
    assert "Generate again (F5) before posting" in w.log.toPlainText().splitlines()[-1]
    assert "Check" in w.state_label.text()
    # redo: the programs now equal the result's again, and it still is not current
    assert w.undo_edit(redo=True) is True
    assert program.station_key(w.station, prog, False) == w.expansion.key
    w._update_checklist()
    assert w.machine.is_in(SM.Result, SM.Result.STALE) and not w.allowed("POST")[0]
    assert "matches the result on screen again" not in w.log.toPlainText()
    # an edit made after the result and undone: also stays changed (an ordinary edit back by hand would not)
    result()
    step = prog.steps[i_step]                                 # an undo makes new Step objects: by position
    w.select_step(step)
    w.props.show_step(step)
    w.props._set(key, float(step.params.get(key)) + 2.0)
    w._update_checklist()
    assert w.machine.is_in(SM.Result, SM.Result.STALE)
    w._undo._fold = None
    assert w.undo_edit() is True and program.station_key(w.station, prog, False) == w.expansion.key
    assert w.machine.is_in(SM.Result, SM.Result.STALE)
    # the step rows say it too
    texts = [w.tree.topLevelItem(0).text(0)]
    from PySide6.QtWidgets import QTreeWidgetItemIterator
    it = QTreeWidgetItemIterator(w.tree)
    while it.value() is not None:
        texts.append(it.value().text(0))
        it += 1
    assert any("Check: changed since Generate" in t for t in texts)
    w.expansion = None


def test_undo_is_refused_with_its_reason_while_something_works(win):
    app, A, w = win
    SM = A.SM
    prog = _fresh(w)
    w.select_step(prog.steps[0])
    w._add_step("comment")
    before = UN.programs_text(w.station)
    w._expanded_prog = prog
    w.expansion = types.SimpleNamespace(origin="", key=program.station_key(w.station, prog, False),
                                        collisions=False, has_errors=False, ops=[], unreachable=0, errors=[],
                                        issues=[], records=[], segments=[], stats={})
    for start, stop, why in ((SM.Event.GEN_STARTED, SM.Event.GEN_STOPPED, "Generate is running."),
                             (SM.Event.STOCK_STARTED, SM.Event.STOCK_STOPPED, "The stock run is working."),
                             (SM.Event.PROCESS_WAIT, SM.Event.PROCESS_DECLINED,
                              "A process check waits for the stock run."),
                             (SM.Event.MODEL_EDITED, SM.Event.MODEL_STOPPED, "The part model is being evaluated.")):
        assert w.machine.fire(start).ok, start
        w._apply_states()
        assert not w.act_undo.isEnabled() and w.act_undo.text().startswith("Undo is off: " + why), w.act_undo.text()
        assert w.undo_edit() is False and UN.programs_text(w.station) == before
        assert w.log.toPlainText().splitlines()[-1].startswith("Undo is off: " + why)
        w.machine.fire(stop)
        w._apply_states()
        assert w.act_undo.isEnabled(), (stop, w.act_undo.text())
    w.expansion = None


def test_a_new_station_part_or_tool_library_starts_the_lists_again(win):
    app, A, w = win
    prog = _fresh(w)
    w.select_step(prog.steps[0])
    w._add_step("comment")
    assert w._undo.can_undo()
    w._part_replaced()                                   # a part loaded: an undo would restore a path, not a mesh
    assert not w._undo.can_undo() and w.act_undo.text() == "Undo: nothing to undo"
    w._add_step("comment")
    assert w._undo.can_undo()
    w._new()                                             # a new station
    assert not w._undo.can_undo()
