# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Replay tests of the UI journey defects fixed in UI polish 2 (handoffs/ui_journeys_p1.md, 2026-12-05). Each test
does what the journey did, through the same window methods and menu actions, offscreen."""
import os
import time

import pytest

pytest.importorskip("numpy")
pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from PySide6.QtWidgets import QApplication, QToolButton  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from lithocam.studio import app as A
    A.offscreen_guard()
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(qapp):
    from lithocam.studio import app as A
    w = A.Studio()
    w.ask_before_discard = False
    w.resize(1600, 1000)
    w.show()
    qapp.processEvents()
    yield w
    w.close()


def examples_menu(w):
    b = next(b for b in w.findChildren(QToolButton) if b.text().replace("&", "") == "Examples")
    return [a for a in b.menu().actions() if not a.isSeparator()]


def open_pulled(w, qapp, stem):
    """examples/studio/<stem>.lcs.json opened as a station file: an example kept on disk but pulled from the Examples
    menu of this release (app.PULLED_EXAMPLES)."""
    from lithocam.studio import app as A
    import json
    path = A._examples_dir() / (stem + ".lcs.json")
    title = json.loads(path.read_text(encoding="utf-8"))["title"]
    assert stem in A.PULLED_EXAMPLES and not any(a.text() == title for a in examples_menu(w))
    w.open_station(str(path))
    qapp.processEvents()


def open_example(w, qapp, stem):
    """The Examples menu entry of examples/studio/<stem>.lcs.json, clicked."""
    import json
    from lithocam.studio import app as A
    title = json.loads((A._examples_dir() / (stem + ".lcs.json")).read_text(encoding="utf-8"))["title"]
    act = next(a for a in examples_menu(w) if a.text() == title)
    act.trigger()
    qapp.processEvents()


def builtin_ids():
    from lithocam.studio.core import lc
    return sorted(t.id for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools))


# ---------------------------------------------------------------- D2: Examples > Dome after another example
def test_examples_dome_is_a_new_station_after_a_disc_example(win, qapp):
    """Journey D2: Examples > Dome kept the tool library (and the robot, the cell data) of the station opened before
    it, so after a disc example every milling card said "Off: no tool"."""
    from lithocam.studio import catalog, op_cards_ui
    open_pulled(win, qapp, "disc_saw_kr120")       # pulled from the Examples menu (app.PULLED_EXAMPLES): its file
    assert win.station.robot == "kr120" and sorted(win._tools()) != builtin_ids()
    win.station.cable_allowance = {"wrist": {"measured_deg": 100.0, "date": "2026-12-05"}}
    examples_menu(win)[0].trigger()                       # Dome: raster and 5-axis finishing (built in)
    qapp.processEvents()
    st = win.station
    assert st.robot == "ur10e" and win.robot_panel.combo.currentData() == "ur10e"
    assert st.tool_library == "" and sorted(win._tools()) == builtin_ids()
    assert st.turntable is None and st.cable_allowance is None and st.controller is None
    assert win.part is not None and [s.kind for s in st.programs[0].steps][:4] == ["set_tool", "movej", "comment",
                                                                                   "rough_plane"]
    for s in st.programs[0].steps:
        assert not s.params.get("tool") or s.params["tool"] in win._tools(), s.kind
    for sid in ("raster", "rough_plane", "waterline"):
        state = op_cards_ui.op_state(catalog.BY_ID[sid], st, win.tool_lib, True)
        assert state.ok, (sid, state.blockers)


def test_a_station_without_a_tool_library_gets_the_built_in_tools(win, qapp, tmp_path):
    """A station file with tool_library "" means the built-in tools, not the library of the station shown before."""
    from lithocam.studio import program
    open_pulled(win, qapp, "disc_saw_kr120")       # pulled from the Examples menu (app.PULLED_EXAMPLES): its file
    fn = tmp_path / "plain.lcs.json"
    fn.write_text(program.Station().to_json())
    win.open_station(str(fn))
    qapp.processEvents()
    assert sorted(win._tools()) == builtin_ids()


# ---------------------------------------------------------------- D5: Ready cards that end in "nothing to simulate"
def pump(qapp, until, timeout=240.0):
    t0 = time.monotonic()
    while not until() and time.monotonic() - t0 < timeout:
        qapp.processEvents()
        time.sleep(0.005)
    return until()


@pytest.fixture()
def fast(qapp, monkeypatch):
    """A Studio whose Generate runs without the collision cell (what the journeys' failures are about is not the
    collision check)."""
    from lithocam.studio import app as A
    from lithocam.studio import planner
    from lithocam.worker import pool as wpool
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")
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


def new_program_with(w, qapp, *sids):
    """The journey's steps: Add program, select it, add each operation as the card's double click does."""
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


def generate(w, qapp):
    from lithocam.studio import states as SM
    w.act_generate.trigger()
    assert pump(qapp, lambda: w._gen_flight is None and w.machine.is_in(SM.Generate, SM.Generate.IDLE))
    qapp.processEvents()


def test_ready_cards_say_what_the_step_needs(qapp):
    """Journey D5: chamfer, draw text, set tool, the print steps ... said Ready and Generate made nothing. The card
    now says Check with what must be given; a step that needs nothing more stays Ready."""
    from lithocam.studio import catalog, op_cards_ui as O, program
    from lithocam.studio.core import lc
    st = program.Station()
    st.stock = {"xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1, "zmin": 0, "zmax": 1}
    tools = list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)
    for sid, words in (("chamfer", "chamfer width"), ("draw_text", "tool"), ("set_tool", "the tool"),
                       ("print_planar", "No extruder"), ("print_trim", "print step before"),
                       ("cal_frame", "points to probe"), ("engrave", "paths")):
        card = O.OpCard(catalog.BY_ID[sid], O.op_state(catalog.BY_ID[sid], st, tools, True))
        mark, text = card.status()
        assert mark != "ready" and words in text, (sid, mark, text)
    for sid in ("raster", "movej"):
        assert O.OpCard(catalog.BY_ID[sid], O.op_state(catalog.BY_ID[sid], st, tools, True)).status() == \
            ("ready", "Ready"), sid


def test_nothing_to_simulate_says_what_is_missing_and_offers_to_add_it(fast, qapp, monkeypatch):
    """Journey D5: a new program with one operation ended in "Generate failed: nothing to simulate" and the
    Problems tab kept "No result yet". Now each missing thing is a Blocked row with a button that adds it, the Log
    says it, the progress strip offers Show problems, and the keyboard focus stays."""
    w = fast
    pp = w.problems_panel
    prog = new_program_with(w, qapp, "draw_text")
    w.operations_panel.search.setFocus()
    qapp.processEvents()
    focus = qapp.focusWidget()
    n = len(w.log.toPlainText())
    generate(w, qapp)
    tail = w.log.toPlainText()[n:]
    assert "nothing to simulate in '{}'".format(prog.name) in tail, tail[-800:]
    assert qapp.focusWidget() is focus                                 # no focus move on the background update
    rows = list(pp.shown)
    assert rows and all(p.kind == "missing" and p.state == "blocked" for p in rows)
    assert pp.program.text().startswith("Program '{}'".format(prog.name))
    tool_row = next(p for p in rows if p.numbers["need"] == "tool")
    from lithocam.studio import problems_ui
    fixes = problems_ui.fixes_of(tool_row, w)
    assert fixes[0].place[0] == "add_tool" and fixes[0].text.startswith("Use tool ")
    assert w.progress_panel.btn_show.isVisibleTo(w.progress_panel)
    pp.open_fix(tool_row, fixes[0])                                   # the button: the tool goes on the step
    assert prog.steps[0].params.get("tool") == fixes[0].place[1]
    # now the text is what is missing: a setting row that opens its field
    generate(w, qapp)
    rows = list(pp.shown)
    field = next(p for p in rows if p.numbers["need"] == "field")
    assert field.numbers["key"] == "text" and "draw_text needs text" in field.fact
    fx = problems_ui.fixes_of(field, w)[0]
    assert fx.place == ("step", "text")
    assert pp.open_fix(field, fx) is not None and w.current_step() is prog.steps[0]


def test_no_stock_and_no_motion_rows_add_a_setup_step_and_point_to_the_operations(fast, qapp):
    w = fast
    pp = w.problems_panel
    from lithocam.studio import problems_ui
    w.station.stock = None
    prog = new_program_with(w, qapp, "draw_svg")
    prog.steps[0].params["tool"] = "W7"
    generate(w, qapp)
    stock = next(p for p in pp.shown if p.numbers["need"] == "stock")
    fx = problems_ui.fixes_of(stock, w)[0]
    assert fx.place == ("add_setup",)
    pp.open_fix(stock, fx)
    assert prog.steps[0].kind == "setup" and w.station.stock is not None
    only = new_program_with(w, qapp, "comment", "speed")
    generate(w, qapp)
    rows = list(pp.shown)
    assert len(rows) == 1 and rows[0].numbers["need"] == "motion" and rows[0].step is None
    assert "comment, speed" in rows[0].fact
    assert problems_ui.fixes_of(rows[0], w)[0].place[0] == "ops"
    assert pp.program.text().startswith("Program '{}'".format(only.name))


# ---------------------------------------------------------------- D4: disc_saw_kr120, the controller generation
def gen_field(w):
    from PySide6.QtWidgets import QComboBox
    return next((g for g in w.props.findChildren(QComboBox, "ctl_generation") if g.isVisible()), None)


@pytest.mark.xfail(strict=True, reason="KNOWN GAP (plans/KNOWN_GAPS_0.1.0a3.md, owner 2026-12-07): disc_saw_kr120 is "
                   "pulled from the 0.1.0a3 Examples menu; a4: needs a saw-planner unwind between profile edges or "
                   "measured cable data (the profile cut turns axis 4 + axis 6 to 296 deg, outside the placeholder "
                   "wrist window, so the gate blocks on that before the controller generation)")
@pytest.mark.generation_unset
def test_disc_saw_asks_once_and_shows_the_red_generation_field(fast, qapp, monkeypatch):
    """Journey D4: the shipped disc_saw_kr120 cannot post a KRL file while the KUKA controller generation is not
    chosen. Before Post the gate said only "Post will ask"; Post asked the questions, then refused with no place.
    Now: the field is red on the Station page from the start, the checklist and the gate say Blocked with the
    reason before Post, each question is asked once, and the refusal opens the red field with the focus.
    Nothing chooses a generation (the station still has none)."""
    from lithocam import controller
    from lithocam.studio import app as A
    from lithocam.studio import cost_util as U
    w = fast
    open_example(w, qapp, "disc_saw_kr120")
    w.collisions.setChecked(False)
    U.select_station(w)
    qapp.processEvents()
    gen = gen_field(w)
    assert gen is not None and gen.property("notFilled") is True and gen.currentData() is None
    generate(w, qapp)
    assert w.expansion is not None and len(w.expansion.joints())
    assert w.post_box.currentData() == "krl"
    g = w.post_gate()
    assert g["state"] == "blocked" and "controller generation" in g["why"], g
    row9 = w.checklist_rows()[-1]
    assert row9["state"] is not True and "controller generation" in (row9["reason"] or "").lower(), row9
    asked = []
    monkeypatch.setattr(w, "_confirm", lambda title, text: asked.append(title) or True)
    monkeypatch.setattr(w, "_cable_refusal_choice", lambda e: "sim")
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    n = len(w.log.toPlainText())
    w._post()
    qapp.processEvents()
    tail = w.log.toPlainText()[n:]
    assert "Not posted (krl): the KUKA controller generation is not stated" in tail, tail[-600:]
    assert asked.count("Payload unknown") == 1, asked
    assert all(asked.count(t) == 1 for t in asked), asked
    # one home: the Problems tab in front with its Blocked row; its fix opens the red field with the focus
    from lithocam.studio import problems_ui
    pp = w.problems_panel
    row = next(q for q in pp.shown if q.severity == problems_ui.STOPS)
    assert w.bottom_tabs.currentWidget() is pp and row.title == "The controller generation is not chosen"
    fix = problems_ui.fixes_of(row, w)[0]
    assert fix.place == ("station", {"name": "ctl_generation"})
    pp.open_fix(row, fix)
    gen = gen_field(w)
    assert qapp.focusWidget() is gen and gen.property("notFilled") is True
    assert controller.generation_missing(controller.of_station(w.station))      # nothing was chosen for the user


# ---------------------------------------------------------------- texts that were cut, and the window size
def test_the_reason_beside_post_is_whole_words_and_the_status_bar_a_whole_sentence(fast, qapp, monkeypatch):
    """Journeys D1 and the consistency item: the reason beside Post read "...entere..." and the status bar ended in
    "Enter in the cell data:". Now the toolbar shows whole words (the first sentence or a pointer to the place) and
    the status bar a whole sentence naming where to fix it. The refusal stays: "Not posted" in both, the Log has
    every line."""
    w = fast
    w.station.cable_allowance = None
    w.resize(1366, 768)
    qapp.processEvents()
    generate(w, qapp)
    monkeypatch.setattr(w, "_confirm", lambda title, text: True)
    monkeypatch.setattr(w, "_cable_refusal_choice", lambda e: "")
    n = len(w.log.toPlainText())
    w._post()
    qapp.processEvents()
    assert "Enter in the cell data:" in w.log.toPlainText()[n:]           # the Log keeps the whole refusal
    msg = w.statusBar().full_message
    assert "Not posted: no cable allowance is entered for the wrist" in msg and not msg.rstrip().endswith(":"), msg
    assert "Where to fix it: the red field on the Station page." in msg
    lines = w.why_label.text().splitlines()
    fm = w.why_label.fontMetrics()
    refusal = next(x for x in lines if "Not posted" in x)
    assert refusal.startswith("✘ Not posted") and not refusal.endswith("…"), refusal
    assert all(fm.horizontalAdvance(x) <= w.why_label.maximumWidth() for x in lines)
    assert w.why_label.toolTip().count("Not posted") == 1


def test_a_long_leftover_legend_keeps_the_window_within_730_px_and_shows_whole(win, qapp):
    """Journey D6: with a leftover map shown the window's minimum height became 838 px (the wrapped legend held the
    Output dock), and the legend was cut (208 px of text in 177 px). The legend adds nothing to the window's
    minimum height (the visible journey checks the 730 px at 1366 x 768 on the owner's screen)."""
    w = win
    w.resize(1366, 768)

    def settle():
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.5:
            qapp.processEvents()
            time.sleep(0.01)
    settle()
    before = w.minimumSizeHint().expandedTo(w.minimumSize()).height()
    legend = "<b>Leftover on the part, mm</b> (+ stock remains, - gouge)<br>" + "<br>".join(
        "band {}: {} to {} mm, {} % of the part".format(k, k, k + 1, 10 * k) for k in range(12))
    w.leftover_legend.setText(legend)
    w.show_tab(w.leftover_legend)
    settle()
    assert w.minimumSizeHint().expandedTo(w.minimumSize()).height() <= before, before
    lab = w.leftover_legend
    need = lab.heightForWidth(lab.width())
    assert lab.height() >= need - 1, (lab.height(), need)                 # whole: it scrolls, it is not cut


def test_the_leftover_map_without_a_part_says_there_is_no_part(win, qapp):
    """Journey D8: on the disc examples (a stock, no part) the map said "there is no stock run" right after a
    finished stock run."""
    w = win
    w.part = w.part_tris = None
    w.stock_run = object()
    w.leftover_box.setCurrentIndex(w.leftover_box.findData("finish"))
    qapp.processEvents()
    assert "no part is loaded" in w.leftover_legend.text() and "no stock run" not in w.leftover_legend.text()


def test_the_objects_dock_follows_a_tab_that_grows(win, qapp):
    """Journey D10: the Objects dock showed a horizontal scroll bar for a tab 1 px wider than its view."""
    from PySide6.QtWidgets import QScrollArea
    w = win
    w.resize(1366, 768)
    qapp.processEvents()
    sa = w.findChild(QScrollArea, "objects_scroll")
    ops = w.operations_panel
    w.show_tab(ops)
    qapp.processEvents()
    base_w = max(1366, w.minimumSizeHint().width())
    vp0 = sa.viewport().width()
    old_min, old_cap = ops.minimumWidth(), sa.cap
    try:
        ops.setMinimumWidth(vp0 + 3)                      # the tab shown grows after Generate
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.5:
            qapp.processEvents()
            time.sleep(0.01)
        want = sa.widget().minimumSizeHint().width() + sa.verticalScrollBar().sizeHint().width() + 2 * sa.frameWidth()
        if want <= sa.cap:
            assert sa.horizontalScrollBar().maximum() == 0
            assert w.minimumSizeHint().width() <= base_w
        else:
            # wider runner fonts place the Objects dock at OBJECTS_MAX_MIN_WIDTH: the cap clamps the dock without
            # widening the window, and with cap headroom ObjectsScroll dynamically grows to eliminate the scrollbar
            assert sa.minimumSizeHint().width() == sa.cap
            assert w.minimumSizeHint().width() <= base_w
            sa.cap = want + 20
            sa.updateGeometry()
            t0 = time.monotonic()
            while time.monotonic() - t0 < 0.5:
                qapp.processEvents()
                time.sleep(0.01)
            assert sa.horizontalScrollBar().maximum() == 0
            assert sa.viewport().width() >= vp0 + 3
    finally:
        ops.setMinimumWidth(old_min)
        sa.cap = old_cap
        sa.updateGeometry()


def test_the_finished_operation_line_is_whole_words(qapp):
    """Journey D9: the progress strip of a low window read "Failed after 2 s. Nothing ch..."."""
    from lithocam.studio import progress_ui as P
    pan = P.ProgressPanel()
    pan.resize(300, 80)
    pan.show()
    pan.set_compact(True)
    m = pan.begin("Generate 'Prog2'", 1)
    pan.end(m, "fail", note="Nothing to simulate. The Problems tab says what is missing.")
    qapp.processEvents()
    pan._elide_op()
    t = pan.lbl_op.text()
    assert not t.endswith("…") and t.startswith("Generate 'Prog2'"), t
    assert pan.lbl_op.fontMetrics().horizontalAdvance(t) <= pan.lbl_op.width()
    assert "Nothing to simulate" in pan.lbl_op.toolTip()
    pan.close()


def test_no_output_tab_hides_behind_the_scroll_arrows(qapp):
    """Journey D11: at 1366 x 768 (125 % scaling) the Output tab "Time" was out of view behind the tab scroll
    arrows. A dock too narrow for the long titles shows their short forms, with the long one as the tooltip."""
    from PySide6.QtWidgets import QLabel
    from lithocam.studio import app as A
    tabs = A.OutputTabs()
    for t in ("Problems", "Joint trajectory", "Log", "Posted program", "Process", "Leftover", "Time"):
        tabs.addTab(QLabel(t), t)
    bar = tabs.tabBar()
    full = sum(bar.tabSizeHint(i).width() for i in range(tabs.count()))
    tabs.resize(full - 40, 200)
    tabs.show()
    qapp.processEvents()
    bar = tabs.tabBar()
    assert all(bar.rect().contains(bar.tabRect(i)) for i in range(tabs.count())), \
        [(tabs.tabText(i), bar.tabRect(i)) for i in range(tabs.count())]
    k = [tabs.tabText(i) for i in range(tabs.count())].index("Joints")
    assert tabs.tabToolTip(k) == "Joint trajectory"
    tabs.resize(full + 40, 200)                                       # room again: the long titles come back
    qapp.processEvents()
    assert tabs.tabText(k) == "Joint trajectory" and tabs.tabToolTip(k) == ""
    tabs.close()


def test_the_checklist_marks_are_whole_at_125_percent(qapp):
    """Journey D12: the nine marks of the Part to program strip need 16 px at 125 % scaling and had 14."""
    from PySide6.QtGui import QFont, QTextDocument
    from lithocam.studio import app as A
    old = qapp.font()
    big = QFont(old)
    big.setPointSizeF(old.pointSizeF() * 1.25)
    qapp.setFont(big)
    w = A.Studio()
    try:
        w.show()
        qapp.processEvents()
        for m in w.checklist_strip.marks:
            d = QTextDocument()
            d.setDefaultFont(m.font())
            d.setDocumentMargin(0)
            d.setHtml(m.text())
            assert d.idealWidth() <= m.contentsRect().width() + 0.5, (m.text(), d.idealWidth(), m.width())
    finally:
        w.close()
        qapp.setFont(old)


def test_post_off_names_the_problems_tab():
    """Journey D15: "The Issues tab lists them": the tab is named Problems."""
    from lithocam.studio import states as SM
    assert "Problems tab" in SM.WORDS[SM.Result.BLOCKED][2] and "Issues tab" not in SM.WORDS[SM.Result.BLOCKED][2]


# ---------------------------------------------------------------- D7: save and reopen the built-in dome
def test_save_and_reopen_keeps_the_built_in_dome_part(win, qapp, tmp_path, monkeypatch):
    """Journey D7: the built-in dome saved and opened again had no part (no part_path was written, no warning)."""
    from lithocam.studio import app as A
    fn = tmp_path / "dome.lcs.json"
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: (str(fn), ""))
    n_tris = len(win.part_tris)
    n = len(win.log.toPlainText())
    win._save()
    said = win.log.toPlainText()[n:]
    assert (tmp_path / "dome.part.stl").exists(), said
    assert "dome.part.stl" in said
    examples_menu(win)[0].trigger()                         # a new dome on screen first
    win.open_station(str(fn))
    qapp.processEvents()
    assert win.part is not None and len(win.part_tris) == n_tris
    assert win.station.stock is not None


def test_a_part_that_cannot_be_written_is_said(win, qapp, tmp_path, monkeypatch):
    """When the part cannot be written the station is still saved and a dialog says it has no part, and why."""
    from lithocam.studio import app as A
    from lithocam.printing import geom
    fn = tmp_path / "dome.lcs.json"
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: (str(fn), ""))

    def fail(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(geom, "write_stl", fail)
    seen = []
    monkeypatch.setattr(A.QMessageBox, "warning", lambda parent, title, text, *a: seen.append((title, text)))
    win._save()
    assert fn.exists() and seen and seen[0][0] == "Part not saved"
    assert "disk full" in seen[0][1] and "no part" in seen[0][1]
    assert win.station.part_path == ""
