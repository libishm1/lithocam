# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The left column (studio.left_ui), offscreen: the "Part to program" strip, the Operations grid with its filter,
search and "Fits this part" switch, the hooks for a card module, the work tree that sets the lower tab, and the
notes on the step rows. What a user did before still works: the full checklist, the old accordion, drag tiles."""
import os
import time
import types

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402


@pytest.fixture(scope="module")
def win():
    from lithocam.studio import app as A
    from lithocam.studio import planner
    A.offscreen_guard()          # before the QApplication: Qt3D gets the null renderer offscreen on Windows
    app = QApplication.instance() or QApplication([])
    old = planner.make_backend
    planner.make_backend = lambda station, cells: None         # no collision cell is loaded for these tests
    w = A.Studio()
    yield app, A, w
    w.close()
    planner.make_backend = old


@pytest.fixture(params=["light", "dark"])
def look(win, request):
    """The layout tests run in both looks (studio.theme): the colours change, no size does."""
    from lithocam.studio import theme
    theme.set_mode(request.param)
    yield request.param
    theme.set_mode("light")


@pytest.mark.cable_stub          # TEST SHORTCUT: the window's built-in demo station (studio/app.py) has no cable data (tests/conftest.py)
def test_checklist_strip(win, monkeypatch):
    app, A, w = win
    strip = w.checklist_strip
    assert w.attached_panels["left_ui"]["strip"] is strip
    rows = w.checklist_rows()
    done = sum(1 for r in rows if r["mark"] == "ready")          # done = Ready, as the open list shows it
    s = strip.snapshot()
    assert s["count"] == "{} of 9 done".format(done) and len(s["marks"]) == 9
    assert all(m.split(":")[0] in ("Ready", "Check", "To do") for m in s["marks"])      # a word with every mark
    look = next((r for r in rows if r["mark"] == "check"), None)
    if look is None:                                            # the demo: everything up to Generate is done
        assert "Next" in s["next"] and "7. Generate program (F5)" in s["next"]
        assert s["button"] == "Generate program (F5)"
        # the reason line is left out only when it would repeat the button (task 100: one next action)
        assert (s["reason"] == "" and rows[6]["reason"] == "Generate program (F5).") or "Generate" in s["reason"]
        called = []
        monkeypatch.setattr(w, "_simulate", lambda *a, **k: called.append(1))
        strip.btn_next.click()
        assert called == [1]
    else:                                                       # a step that needs a look is shown with its reason
        assert "Check" in s["next"] and s["reason"] == look["reason"]
    # the full list is the window's list, on demand
    assert w.checklist.count() == 9 and w.checklist.isHidden()
    strip.btn_all.click()
    assert not w.checklist.isHidden() and strip.btn_all.text() == "Hide the steps"
    strip.btn_all.click()
    assert w.checklist.isHidden()
    # a step that needs a look takes the strip, with its reason
    w.set_checklist_hook(lambda rs: rs)
    w._checklist_rows[2].update(state=False, mark="check", word="Check", reason="The stock top is out of reach.")
    strip.refresh()
    s = strip.snapshot()
    assert "Check" in s["next"] and "3. Work frame" in s["next"] and s["reason"] == "The stock top is out of reach."
    w.set_checklist_hook(None)
    # the open list and the strip agree on every row: the same mark, and a word for every row that is not Ready. A
    # result made without a collision check: row 8's condition holds, but Post will ask, so it is Check in both
    from lithocam.studio import program
    prog = w.station.programs[0]
    w._expanded_prog = prog
    w.expansion = types.SimpleNamespace(
        origin="", key=program.station_key(w.station, prog, False), collisions=False, has_errors=False, ops=[],
        unreachable=0, errors=[], issues=[], records=[], segments=[], stats={})
    w._gate_cache = None
    w._update_checklist()
    strip.refresh()
    rows, s = w.checklist_rows(), strip.snapshot()
    lst = w.checklist
    texts = [lst.item(k).text() for k in range(lst.count())]
    assert rows[7]["state"] is True and rows[7]["mark"] == "check" and texts[7].startswith("!  Check:  8")
    for r, t, m in zip(rows, texts, s["marks"]):
        word = {"ready": "", "check": "Check", "blocked": "Blocked"}.get(r["mark"], "To do")
        assert t.startswith("✔  " if not word else "{}  {}:  ".format(
            {"check": "!", "blocked": "✘"}.get(r["mark"], "·"), word)), t
        assert m.startswith(r["word"] + ":")                                  # the strip's mark: the same word
    assert s["count"] == "{} of 9 done".format(sum(1 for t in texts if t.startswith("✔")))
    w.expansion = None
    w._update_checklist()


def test_operations_grid_filter_search_and_hooks(win):
    app, A, w = win
    from lithocam.studio import catalog
    ops = w.operations_panel
    assert w.objects_tabs.widget(0) is ops and w.objects_tabs.tabText(0) == "Operations"
    assert w.replaced_tabs["Operations"] is w.palette and w.palette.count() > 0       # the accordion is alive
    assert list(ops.buttons) == [c for c, _ in catalog.CATEGORIES]                    # the toolbar's badges, in order
    # studio.panels attaches op_cards_ui, which fills this grid with drawn cards; the fallback (the old tiles) is
    # what the grid shows without a card module. The card module's hooks are put back at the end
    hooks = (ops.make_card, ops.fits)
    if "op_cards_ui" in w.attached_panels:
        assert hooks[0] is not None and w.attached_panels["op_cards_ui"] is ops
    ops.set_cards(None)
    ops.set_category("3-axis")
    assert ops.buttons["3-axis"].isChecked() and "raster" in ops.shown and ops.lbl_group.text() == "3-axis"
    assert isinstance(ops.grid_widget, A.PaletteList)                                 # the fallback: the old tiles
    # a toolbar group sets the filter too
    cat, button = next((c, b) for c, b in w._op_buttons if c == "Stone")
    button.menu().aboutToShow.emit()
    assert ops.category == "Stone" and ops.buttons["Stone"].isChecked()
    # hidden cards are counted, with the reason
    roadmap = [s for s in catalog.steps_in("Stone") if not w._ready(s)]
    if roadmap:
        assert "hidden" in ops.lbl_hidden.text() and "no toolpath generator yet" in ops.lbl_hidden.text()
        w.roadmap_box.setChecked(True)
        assert set(s.id for s in roadmap) <= set(ops.shown)
        w.roadmap_box.setChecked(False)
    ops.fits_box.setChecked(True)                                                     # the demo has no ruled faces
    assert "wire_ruled" not in ops.shown
    assert any("ruled faces" in why for _, why in ops.hidden) or "wire_ruled" not in [s.id for s in
                                                                                     catalog.steps_in("Stone")]
    ops.fits_box.setChecked(False)
    # search runs over every group
    ops.search.setText("raster")
    assert "raster" in ops.shown and ops.lbl_group.text().startswith("Search")
    ops.search.setText("")
    # a tile still adds its step (double click), as in the accordion
    ops.set_category("3-axis")
    n = len(w.station.programs[0].steps)
    lst = ops.grid_widget
    item = next(lst.item(k) for k in range(lst.count()) if lst.item(k).data(A.ROLE) == "raster")
    lst.itemDoubleClicked.emit(item)
    assert len(w.station.programs[0].steps) == n + 1
    # a card module supplies the cards and the fit rule
    made = []

    def make_card(spec, ok, reason):
        made.append((spec.id, ok, reason))
        return QLabel(spec.label)
    ops.set_cards(make_card, lambda spec: (spec.id != "raster", "not on this part"))
    assert ("raster", False, "not on this part") in made and not isinstance(ops.grid_widget, A.PaletteList)
    ops.fits_box.setChecked(True)
    assert "raster" not in ops.shown and "not on this part" in ops.lbl_hidden.text()
    ops.fits_box.setChecked(False)
    ops.set_cards(None)
    assert isinstance(ops.grid_widget, A.PaletteList)
    ops.set_cards(*hooks)                                       # the window's own card module again
    if hooks[0] is not None:
        from lithocam.studio import op_cards_ui as O
        assert ops.grid_widget.findChildren(O.OpCard) and not isinstance(ops.grid_widget, A.PaletteList)


def test_tree_sets_the_lower_tab_and_step_rows_carry_notes(win):
    app, A, w = win
    from PySide6.QtWidgets import QTreeWidgetItemIterator
    from lithocam.studio import program
    items = {}
    it = QTreeWidgetItemIterator(w.tree)
    while it.value() is not None:
        items[it.value().text(0).split(" ")[0].rstrip(":")] = it.value()
        it += 1
    w.objects_tabs.setCurrentIndex(0)
    w.tree.itemClicked.emit(items["Tools"], 0)                  # by hand: the tools node shows Tools
    assert w.objects_tabs.currentWidget() is w.tools_panel
    w.tree.itemClicked.emit(items["Part"], 0)
    assert w.objects_tabs.currentWidget() is w.modeller.panel
    prog = w.station.programs[0]
    w.select_step(prog.steps[3])                                # by code: the tab stays
    assert w.objects_tabs.currentWidget() is w.modeller.panel
    w.tree.itemClicked.emit(w.tree.currentItem(), 0)            # by hand: a step shows Operations
    assert w.objects_tabs.currentWidget() is w.operations_panel
    # the notes of a step row come from the result on screen: the time, and Check when it has an issue
    w._expanded_prog = prog
    w.expansion = types.SimpleNamespace(
        origin="", key=program.station_key(w.station, prog, False), collisions=False, has_errors=False,
        ops=[{"step": 3, "seconds": 540.0}], unreachable=0, errors=[],
        issues=[types.SimpleNamespace(step=4, severity="warning", code="X", message="look")])
    w._update_checklist()
    texts = {}
    it = QTreeWidgetItemIterator(w.tree)
    while it.value() is not None:
        s = it.value().data(0, A.ROLE)
        if isinstance(s, program.Step):
            texts[prog.steps.index(s)] = it.value().text(0)
        it += 1
    assert texts[3].endswith("9 min 00 s") and texts[4].endswith("Check") and texts[1] == prog.steps[1].title()
    w.expansion = None                                          # no result: no notes
    w._apply_states()
    assert w.tree.currentItem().text(0) == prog.steps[3].title()


def test_work_tree_grows_by_a_drag_is_remembered_and_double_click_resets(win, look, monkeypatch, tmp_path):
    """The separators of the left column are the handles: dragging the one under the work tree down makes the tree
    taller, the Objects tabs give way (they scroll below their own height). The sizes are kept with the window
    state and come back in a new window; a double click on the handle returns to the default split. At 1366 x 768
    the window still fits and the 3D view keeps 480 x 420 px."""
    app, A, _ = win
    from PySide6.QtCore import QPoint, QSettings, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDockWidget
    monkeypatch.setenv("LITHOCAM_SMALL_SCREEN", "1")
    ini = str(tmp_path / "studio.ini")
    monkeypatch.setattr(A.Studio, "_settings", lambda self: QSettings(ini, QSettings.IniFormat))

    def pump(t):
        t0 = time.monotonic()
        while time.monotonic() - t0 < t:
            app.processEvents()
            time.sleep(0.01)

    def window():
        w = A.Studio()
        w.remember_layout = True
        w.resize(1366, 768)
        w.show()
        pump(1.2)                                   # the dock sizes are applied 400 ms after the window is shown
        return w, [w.findChild(QDockWidget, n) for n in ("Part to program", "Work tree", "Objects")]

    def handle(docks):
        a, b = docks[1].geometry(), docks[2].geometry()
        return QPoint(a.center().x(), (a.bottom() + b.top()) // 2)

    w, docks = window()
    try:
        assert w.width() <= 1366 and w.height() <= 768 and w.minimumSizeHint().height() <= 768
        assert w.view_container.width() >= 480 and w.view_container.height() >= 420
        # the operation cards were made before the window was shown (no width yet): once the dock has its width
        # they are made again, in the compact form of a docked grid too narrow for two full cards
        from lithocam.studio import op_cards_ui as O
        ops = w.operations_panel
        cards = ops.grid_widget.findChildren(O.OpCard) if ops.make_card is not None else []
        if cards and 0 < ops.area.viewport().width() < 2 * O.CARD_W + 24:
            assert all(c.compact for c in cards)
        strip0, tree0, obj0 = (d.height() for d in docks)
        rh = w.tree.sizeHintForRow(0)
        assert w.tree.minimumHeight() >= 5 * rh                     # the tree never shrinks below five rows
        p = handle(docks)
        assert w.left_separator_at(p) == 1
        # from inside the tree onto the handle: the window's own hover events (QMainWindow sets the resize cursor
        # on a HoverMove over a separator). Sent directly, so the result does not depend on where the offscreen
        # pointer was left by earlier tests or on which window it last entered
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtGui import QHoverEvent
        above = QPoint(p.x(), p.y() - 40)
        for old, new in ((above, above), (above, p)):
            QApplication.sendEvent(w, QHoverEvent(QEvent.HoverMove, QPointF(new), QPointF(w.mapToGlobal(new)),
                                                  QPointF(old)))
            app.processEvents()
        assert w.cursor().shape() == Qt.SplitVCursor                # the resize cursor on the handle
        QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, p)
        for dy in range(0, 401, 20):
            QTest.mouseMove(w, QPoint(p.x(), p.y() + dy))
            app.processEvents()
        QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, QPoint(p.x(), p.y() + 400))
        pump(0.2)
        strip1, tree1, obj1 = (d.height() for d in docks)
        assert tree1 >= tree0 + 150 and obj1 < obj0 and strip1 == strip0
        assert obj1 >= A.Studio.OBJECTS_MIN_HEIGHT                   # the Objects dock gives way, never to zero
        w.close()                                                   # saves the window state
        w, docks = window()
        assert abs(docks[1].height() - tree1) <= 2, (docks[1].height(), tree1)
        QTest.mouseDClick(w, Qt.LeftButton, Qt.NoModifier, handle(docks))
        pump(0.2)
        assert abs(docks[1].height() - tree0) <= 2 and abs(docks[2].height() - obj0) <= 2
        assert w.tabifiedDockWidgets(w.findChild(QDockWidget, "Robot panel"))     # the small layout stays
    finally:
        w.close()


def test_at_1366_x_768_generate_post_and_its_language_stay_in_view_and_objects_are_not_cut(win, look):
    """The toolbar keeps Generate, Post and the Post language in view at 1366 x 768 (the language sat at the end of
    the Machining toolbar, behind the overflow arrow). The Objects dock cannot be dragged narrower than its tabs
    ("Fits this par" was cut off): the tabs keep their minimum width and need no sideways scrolling."""
    app, A, w = win
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDockWidget, QScrollArea, QToolBar
    w.resize(1366, 768)
    w.show()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.0:
        app.processEvents()
        time.sleep(0.01)
    tb = w.findChild(QToolBar, "Station")
    for act in (w.act_generate, w.act_post):
        b = tb.widgetForAction(act)
        assert b is not None and b.isVisible() and b.geometry().right() <= tb.width(), act.text()
    assert w.post_box.isVisible() and w.post_box.parentWidget() is tb
    assert w.post_box.geometry().right() <= tb.width() and w.post_box.count() > 0
    # a long reason beside Post stays in view: cut with "...", the full text in the tooltip and the status bar
    full = ("Not posted (krl): the KUKA controller generation is not stated for robot kr120. " * 4).strip()
    w._why_full = "Generate is off: Generate is running.\n" + full
    w._fit_why_label()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.3:
        app.processEvents()
        time.sleep(0.01)
    lab = w.why_label
    assert lab.isVisible() and lab.geometry().right() <= tb.width() and tb.widgetForAction(w.act_post).isVisible()
    assert lab.toolTip() == w._why_full and lab.text().splitlines()[0] == "Generate is off: Generate is running."
    # the long line: whole words that fit (its first sentence or a pointer), never cut inside a word (UI journeys
    # D1, 2026-12-05: "...Generate fi..."); the tooltip and the status bar have all of it
    line2 = lab.text().splitlines()[1]
    assert line2.startswith("Not posted (krl):") and not line2.endswith("…") and line2 in (
        "Not posted (krl): the KUKA controller generation is not stated for robot kr120.",
        "Not posted (krl): see Problems", "Not posted (krl): point here for why", "Not posted (krl):"), line2
    assert lab.fontMetrics().horizontalAdvance(line2) <= lab.maximumWidth()
    assert w.statusBar().currentMessage().startswith("Generate is off")
    w._apply_states()
    # the Objects dock dragged as narrow as it goes
    d = w.findChild(QDockWidget, "Objects")
    sa = w.findChild(QScrollArea, "objects_scroll")
    w.resizeDocks([d], [120], Qt.Horizontal)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 0.5:
        app.processEvents()
        time.sleep(0.01)
    assert sa.viewport().width() >= w.objects_tabs.minimumSizeHint().width()
    assert sa.horizontalScrollBar().maximum() == 0                       # nothing hidden to the right
    ops = w.operations_panel
    w.objects_tabs.setCurrentWidget(ops)
    app.processEvents()
    fits = ops.fits_box
    right = fits.mapTo(ops, fits.rect().topRight()).x()
    assert right <= ops.width() and fits.width() >= fits.sizeHint().width()   # "Fits this part" whole
    assert w.view_container.width() >= 480                                     # the 3D view keeps its minimum
    w.hide()


def test_every_field_of_a_step_form_is_inside_the_properties_dock(win, look):
    """Long labels (a unit with its explanation) wrap above their field: at 1366 x 768 and at 1600 x 1000 every
    field of every operation's Properties form lies inside the visible width of the dock, with no sideways
    scrolling. (A 492 px label pushed the fields of the cutting steps out of a 409 px dock.)"""
    app, A, w = win
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QDockWidget, QFormLayout, QLabel
    from lithocam.studio import catalog, program

    def pump(t):
        t0 = time.monotonic()
        while time.monotonic() - t0 < t:
            app.processEvents()
            time.sleep(0.01)
    d = w.findChild(QDockWidget, "Properties")
    sa = d.widget()
    f = w.props.form
    old = app.font()
    try:
        for font in (old, QFont("Segoe UI", 9)):                   # the offscreen default and the system font
            app.setFont(font)
            for size in ((1366, 768), (1600, 1000)):
                w.resize(*size)
                w.show()
                d.raise_()
                pump(0.6)
                w.resizeDocks([d], [409], Qt.Horizontal)               # the dock as narrow as on screen
                pump(0.4)
                assert sa.viewport().width() <= 420, sa.viewport().width()
                for spec in catalog.BY_ID.values():
                    w.props.show_step(program.Step(spec.id, catalog.default_params(spec)))
                    app.processEvents()
                    app.processEvents()
                    assert sa.horizontalScrollBar().maximum() == 0, (size, spec.id, w.props.minimumSizeHint().width())
                    for r in range(f.rowCount()):
                        for role in (QFormLayout.FieldRole, QFormLayout.SpanningRole, QFormLayout.LabelRole):
                            it = f.itemAt(r, role)
                            if it is None or it.widget() is None or not it.widget().isVisible():
                                continue
                            x = it.widget()
                            right = x.mapTo(sa.viewport(), QPoint(x.width(), 0)).x()
                            assert right <= sa.viewport().width() + 1, (size, spec.id, r, right)
                            if isinstance(x, QLabel):                  # a label is never cut: its whole text shows
                                need = x.heightForWidth(x.width()) if x.wordWrap() else x.sizeHint().height()
                                assert x.height() >= need - 1, (font.family(), size, spec.id, x.text(), x.height(),
                                                                need)
                                if not x.wordWrap():
                                    assert x.width() >= x.sizeHint().width() - 1, (spec.id, x.text())
    finally:
        app.setFont(old)
    w.props.show_step(None)
    w.hide()


def test_in_the_system_font_the_window_still_fits_1366_x_768(win, look, monkeypatch):
    """The offscreen default font is a narrow fallback; the studio runs in Segoe UI 9 pt on Windows. In that font
    the window fits 1366 x 768 with the 3D view at its minimum, the Post language stays in view, and the
    Operations tab is whole ("Fits this part" not cut)."""
    app, A, _w = win
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QToolBar
    monkeypatch.setenv("LITHOCAM_SMALL_SCREEN", "1")
    old = app.font()
    app.setFont(QFont("Segoe UI", 9))
    w = A.Studio()
    try:
        w.resize(1366, 768)
        w.show()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.2:
            app.processEvents()
            time.sleep(0.01)
        m = w.minimumSizeHint()
        assert m.width() <= 1366 and m.height() <= 768, (m.width(), m.height())
        assert w.width() <= 1366 and w.height() <= 768
        assert w.view_container.width() >= 480 and w.view_container.height() >= 420
        tb = w.findChild(QToolBar, "Station")
        assert w.post_box.isVisible() and w.post_box.geometry().right() <= tb.width()
        # the Objects tabs fit the VISIBLE width of their dock: no sideways scrolling in any tab, "Fits this part"
        # and the tool filters whole in view
        from PySide6.QtWidgets import QScrollArea
        sa = w.findChild(QScrollArea, "objects_scroll")
        view = sa.viewport()
        for i in range(w.objects_tabs.count()):
            page = w.objects_tabs.widget(i)
            w.objects_tabs.setCurrentIndex(i)
            app.processEvents()
            assert sa.horizontalScrollBar().maximum() == 0, w.objects_tabs.tabText(i)
            assert page.minimumSizeHint().width() <= view.width(), (w.objects_tabs.tabText(i),
                                                                    page.minimumSizeHint().width(), view.width())
        ops = w.operations_panel
        w.objects_tabs.setCurrentWidget(ops)
        app.processEvents()
        for x in (ops.fits_box, ops.search):
            assert x.mapTo(view, x.rect().topRight()).x() <= view.width(), x
        w.objects_tabs.setCurrentWidget(w.tool_grid)
        app.processEvents()
        for x in (w.tool_grid.findChildren(QToolBar) + [w.tool_grid.btn_assign, w.tool_grid.search]):
            assert x.mapTo(view, x.rect().topRight()).x() <= view.width(), x
    finally:
        w.close()
        app.setFont(old)


def test_a_window_started_on_a_large_screen_shrinks_to_1366_x_768(win, look, monkeypatch):
    """Started with the layout of a large screen (the right docks one above the other) in the system font, the
    window can be made 1366 x 768: the right docks then share one place as tabs, the 3D view keeps its minimum,
    nothing is out of view."""
    app, A, _w = win
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QDockWidget, QToolBar
    monkeypatch.setenv("LITHOCAM_SMALL_SCREEN", "0")
    old = app.font()
    app.setFont(QFont("Segoe UI", 9))
    w = A.Studio()

    def pump(t):
        t0 = time.monotonic()
        while time.monotonic() - t0 < t:
            app.processEvents()
            time.sleep(0.01)
    try:
        assert not w.small_layout
        w.resize(1600, 1000)
        w.show()
        pump(1.0)
        rob = w.findChild(QDockWidget, "Robot panel")
        assert not w.tabifiedDockWidgets(rob)                     # the large layout: one above the other
        # with rows in the Problems tab, as after a result (its header and rows must not hold the window wide)
        from lithocam.studio import problems_ui
        pp = w.problems_panel
        pp.show_problems([problems_ui.Problem("placeholder", problems_ui.STOPS, None,
                                              "The controller generation is not chosen",
                                              "Posting KRL is refused until it is chosen."),
                          problems_ui.Problem("warning", problems_ui.ADVICE, None, "Worth a look",
                                              "No cell I/O definition loaded (Station.cell_io): spindle, water and "
                                              "tool change post as comments and operator pauses.")])
        tp = w.time_panel                                         # and a Time header as long as a real one
        tp.total.setText("1 h 19 min to 1 h 24 min")
        tp.total_word.setText("total, estimate")
        tp.program.setText("Program 'Relief'.")
        w.show_problems()
        pump(0.5)
        w.resize(1366, 768)
        pump(1.0)
        m = w.minimumSizeHint()
        assert (w.width(), w.height()) == (1366, 768) and m.width() <= 1366 and m.height() <= 768
        assert w.tabifiedDockWidgets(rob)                         # made small: they share one place
        assert w.view_container.width() >= 480 and w.view_container.height() >= 420
        tb = w.findChild(QToolBar, "Station")
        assert w.post_box.isVisible() and w.post_box.geometry().right() <= tb.width()
    finally:
        w.close()
        app.setFont(old)


@pytest.mark.parametrize("small, size", [("1", (1366, 768)), ("0", (1600, 1000))])
def test_after_a_refused_post_the_blocked_row_shows_whole(win, look, monkeypatch, small, size):
    """In the system font, as after a refused Post (the progress strip finished, the Problems tab with a Blocked row
    and a Check row): the open Blocked row, title, what happened and How to fix, is wholly inside the visible list,
    at its top; the 3D view keeps its minimum. No blank line under a row's title. A long status message is cut
    with "..." before the permanent texts and is whole in the tooltip."""
    app, A, _w = win
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QFont, QFontMetrics
    from lithocam.studio import problems_ui
    monkeypatch.setenv("LITHOCAM_SMALL_SCREEN", small)
    old = app.font()
    app.setFont(QFont("Segoe UI", 9))
    w = A.Studio()

    def pump(t):
        t0 = time.monotonic()
        while time.monotonic() - t0 < t:
            app.processEvents()
            time.sleep(0.01)
    try:
        w.resize(*size)
        w.show()
        pump(1.0)
        pg = w.progress_panel
        pg.end(pg.begin("Generate 'Relief'", 7), facts=["7 steps", "1,519 points on the path"])
        pp = w.problems_panel
        pp.show_problems([problems_ui.Problem("placeholder", problems_ui.STOPS, None,
                                              "The controller generation is not chosen",
                                              "Posting KRL is refused until it is chosen."),
                          problems_ui.Problem("warning", problems_ui.ADVICE, None, "Worth a look",
                                              "No cell I/O definition loaded (Station.cell_io): spindle, water and "
                                              "tool change post as comments and operator pauses.")])
        w.resize(*size)
        pump(0.4)
        card = pp.reveal_first_blocked()
        pump(0.6)
        vp = pp.scroll.viewport()
        top = card.mapTo(vp, QPoint(0, 0)).y()
        assert card.expanded and 0 <= top <= 4, top
        assert top + card.height() <= vp.height(), (size, top, card.height(), vp.height())
        assert w.view_container.height() >= 420 and (w.width(), w.height()) == size
        assert all(b is None or b.isVisible() for b in card.fix_links)
        # no blank line between a row's title and its text
        chk = pp.cards[1]
        gap = chk.findChildren(type(chk.head))
        texts = [x for x in gap if x.isVisible() and x is not chk.head and x.text() and x is not chk.word]
        first = min(texts, key=lambda x: x.mapTo(chk, QPoint(0, 0)).y())
        assert first.mapTo(chk, QPoint(0, 0)).y() - (chk.head.mapTo(chk, QPoint(0, 0)).y() + chk.head.height()) <= 4
        # the status bar: a long message never runs into "Result of ..."
        sb = w.statusBar()
        long = "Not posted (krl): the KUKA controller generation is not stated for robot kr120. " * 8
        sb.showMessage(long)
        pump(0.2)
        shown = sb.currentMessage()
        assert shown.endswith("…") and sb.toolTip() == long
        assert QFontMetrics(sb.font()).horizontalAdvance(shown) <= sb.room()
        left_of_permanent = min(x.mapTo(sb, QPoint(0, 0)).x() for x in (w.state_label,) if x.isVisible())
        assert sb.room() <= left_of_permanent
    finally:
        w.close()
        app.setFont(old)


def test_a_wide_hidden_output_tab_never_holds_the_window_wider_than_1366(win, look, monkeypatch):
    """A window started large, with the Station page (its cable group) in Properties and the Time panel laid out
    wide in a hidden Output tab (bars and table side by side, as after a result in a wide window), can be made
    1366 x 768: Properties does not scroll sideways, the Turntable box is reachable (in the toolbar or behind its
    overflow arrow, inside the window), and the Time tab shown there fits (UI skills test F2, 2026-12-05: the
    window stayed 1386 px wide, Properties scrolled 22 px sideways)."""
    app, A, _w = win
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QDockWidget, QToolBar, QToolButton
    from lithocam.studio import cost_util as U
    monkeypatch.setenv("LITHOCAM_SMALL_SCREEN", "0")
    old = app.font()
    app.setFont(QFont("Segoe UI", 9))
    w = A.Studio()

    def pump(t):
        t0 = time.monotonic()
        while time.monotonic() - t0 < t:
            app.processEvents()
            time.sleep(0.01)
    try:
        w.resize(2400, 1000)                                      # a wide screen: the Output area over 900 px
        w.show()
        pump(1.0)
        U.select_station(w)
        base_m = w.minimumSizeHint()                              # baseline minimum before widening the Time tab
        base_w, base_h = max(1366, base_m.width()), max(768, base_m.height())
        tp = w.time_panel
        tp.program.setText("Program 'Relief, back face, second setting on the turntable'.")   # a user's name
        tp.total.setText("1 h 19 min to 1 h 24 min")
        tp.total_word.setText("total, estimate")
        from lithocam.studio import time_ui
        tp.bars.set_rows([time_ui.StepTime(k, "5-axis surfacing (ball, lead angle) of the dome", cut_s=60.0,
                                           air_s=10.0, seconds=70.0) for k in range(7)])     # seven steps, as the dome
        w.bottom_tabs.setCurrentWidget(tp)
        pump(0.6)
        assert not tp.toggle.isVisible() and tp.table.isVisible()    # wide: bars and table side by side
        w.bottom_tabs.setCurrentWidget(w.problems_panel)           # then another tab in front
        pump(0.4)
        assert not tp.isVisible()
        tp_wide = tp.minimumSizeHint().width()
        assert tp_wide > 620, tp_wide                              # it alone would hold 1366 wide
        w.bottom_tabs.updateGeometry()          # the Output tabs laid out again (any later change of a tab does it)
        w.resize(base_w, base_h)
        pump(1.2)
        m = w.minimumSizeHint()
        assert m.width() <= base_w and m.height() <= base_h, (m.width(), m.height(), base_w, base_h)
        assert (w.width(), w.height()) == (base_w, base_h)
        assert w.view_container.width() >= 480 and w.view_container.height() >= 420
        sa = w.findChild(QDockWidget, "Properties").widget()
        assert sa.horizontalScrollBar().maximum() == 0, sa.widget().minimumSizeHint().width()
        assert sa.widget().minimumSizeHint().width() <= sa.viewport().width()
        mt = w.findChild(QToolBar, "Machining")
        tb = w.table_box
        in_bar = tb.isVisible() and tb.mapTo(w, tb.rect().topRight()).x() <= w.width()
        ext = mt.findChild(QToolButton, "qt_toolbar_ext_button")
        behind = ext is not None and ext.isVisible() and ext.mapTo(w, ext.rect().topRight()).x() <= w.width()
        assert in_bar or behind
        # the Time tab shown at 1366 x 768 (a short program name) fits its width: bars or numbers, one at a time
        tp.program.setText("Program 'Relief'.")
        w.bottom_tabs.setCurrentWidget(tp)
        pump(0.8)
        assert (w.width(), w.height()) == (base_w, base_h) and w.minimumSizeHint().width() <= base_w
        assert tp.toggle.isVisible() and not tp.table.isVisible() and tp.minimumSizeHint().width() < tp_wide
    finally:
        w.close()
        app.setFont(old)


SIM_ONLY_REASON = "Post will ask: no cable allowance is entered: enter it, or post SIMULATION ONLY."


@pytest.mark.parametrize("small, size", [("1", (1366, 768)), ("0", (1366, 768)), ("0", (1600, 1000))])
def test_the_strip_reason_wraps_and_shows_whole(win, look, monkeypatch, small, size):
    """The reason line of the "Part to program" strip is safety text (it names the SIMULATION ONLY post): in the
    system font it wraps and shows whole at 1366 x 768 and wider, never cut mid-line (UI skills test F1,
    2026-12-05: at 1366 px the strip kept one line of height, 21 px, for two lines of text, 32 px)."""
    app, A, _w = win
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QFont
    monkeypatch.setenv("LITHOCAM_SMALL_SCREEN", small)
    old = app.font()
    app.setFont(QFont("Segoe UI", 9))
    w = A.Studio()

    def pump(t):
        t0 = time.monotonic()
        while time.monotonic() - t0 < t:
            app.processEvents()
            time.sleep(0.01)

    real_rows = w.checklist_rows

    def post_will_ask():                       # row 9 as after Simulate on a cell without cable data
        rows = real_rows()
        rows[8].update(state=False, mark="check", word="Check", reason=SIM_ONLY_REASON)
        return rows
    try:
        w.resize(*size)
        w.show()
        pump(1.0)
        monkeypatch.setattr(w, "checklist_rows", post_will_ask)
        w.checklist_strip.refresh()
        w.resize(*size)
        pump(0.8)
        strip = w.checklist_strip
        lbl = strip.lbl_reason
        assert lbl.text() == SIM_ONLY_REASON and lbl.isVisible() and lbl.wordWrap()
        need = lbl.heightForWidth(lbl.width())
        assert need >= 2 * lbl.fontMetrics().lineSpacing() - 2, need        # two lines at this width
        assert lbl.height() >= need, (size, lbl.width(), lbl.height(), need)
        dock = strip.dock
        assert lbl.mapTo(dock, QPoint(0, lbl.height())).y() <= dock.height(), (dock.height(), lbl.geometry())
        assert (w.width(), w.height()) == size and w.minimumSizeHint().height() <= 768
    finally:
        w.close()
        app.setFont(old)


def test_theme_changed_handles_deleted_qt_callback_before_dead_weakref():
    """Regression for chunk-14 setup error in test_studio_left: when a deleted Qt callback raises RuntimeError
    inside theme._changed(), pruning dead weakrefs must not crash later iterations of the snapshot with
    ValueError: list.remove(x): x not in list, and a callback removed mid-pass must not still run."""
    import gc
    from lithocam.studio import theme

    class _DeletedQt:
        def refresh(self):
            raise RuntimeError("Internal C++ object already deleted")

    class _Gone:
        def refresh(self):
            pass

    seen = []

    def _remover():
        seen.append("remover")
        theme.remove_callback(_skipped)

    def _skipped():
        seen.append("skipped")

    def _live():
        seen.append("live")

    keep = list(theme._callbacks)
    try:
        theme._callbacks.clear()
        deleted = _DeletedQt()
        gone = _Gone()
        theme.on_change(deleted.refresh)
        theme.on_change(gone.refresh)
        theme.on_change(_remover)
        theme.on_change(_skipped)
        theme.on_change(_live)
        del gone
        gc.collect()
        theme._changed()
        assert seen == ["remover", "live"]
        assert len(theme._callbacks) == 2
    finally:
        theme._callbacks[:] = keep


def test_time_panel_narrow_header_never_widens_1366_window(win, monkeypatch):
    """In narrow mode (< 900 px) the Time panel's header wraps onto two rows so its minimum width stays within the
    3D view's 480 px minimum even with a realistic program name and slightly wider runner fonts, and showing the Time
    tab after a wide layout never widens the window."""
    app, A, _w = win
    from PySide6.QtGui import QFont
    from lithocam.studio import time_ui
    monkeypatch.setenv("LITHOCAM_SMALL_SCREEN", "1")
    old = app.font()
    app.setFont(QFont("Segoe UI", 9))
    w = A.Studio()

    def pump(t):
        t0 = time.monotonic()
        while time.monotonic() - t0 < t:
            app.processEvents()
            time.sleep(0.01)

    try:
        w.resize(2400, 1000)
        w.show()
        pump(0.8)
        tp = w.time_panel
        tp.program.setText("Program 'Relief'.")
        tp.total.setText("1 h 19 min to 1 h 24 min")
        tp.total_word.setText("total, estimate")
        tp.bars.set_rows([time_ui.StepTime(k, "5-axis surfacing", cut_s=60.0, air_s=10.0, seconds=70.0)
                          for k in range(3)])
        w.bottom_tabs.setCurrentWidget(tp)
        pump(0.4)
        assert not tp.toggle.isVisible() and tp.table.isVisible()
        w.bottom_tabs.setCurrentWidget(w.problems_panel)
        pump(0.3)
        base_m = w.minimumSizeHint()
        base_w, base_h = max(1366, base_m.width()), max(768, base_m.height())
        w.resize(base_w, base_h)
        pump(0.6)
        w.bottom_tabs.setCurrentWidget(tp)
        pump(0.6)
        assert tp.toggle.isVisible() and not tp.table.isVisible()
        assert tp.minimumSizeHint().width() <= w.view_container.minimumWidth(), (
            tp.minimumSizeHint().width(), w.view_container.minimumWidth())
        assert (w.width(), w.height()) == (base_w, base_h)
        assert w.minimumSizeHint().width() <= base_w
        # switching back to wide mode keeps total and total_word visible on one header row
        w.resize(2400, 1000)
        pump(0.5)
        assert not tp.toggle.isVisible() and tp.table.isVisible()
        assert tp.total.isVisible() and tp.total_word.isVisible()
    finally:
        w.close()
        app.setFont(old)
