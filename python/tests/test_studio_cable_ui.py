# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The Cable allowance group of the Station page: red when empty, saved on a valid entry, refused on a bad one,
and the Problems row opens it (offscreen)."""
import os

import pytest

pytest.importorskip("numpy")
pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from PySide6.QtWidgets import QApplication  # noqa: E402

from lithocam.studio import cable_ui, problems_ui  # noqa: E402
from lithocam.studio import cost_util as U  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from lithocam.studio import app as A
    A.offscreen_guard()
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(qapp):
    from lithocam.studio import app as A
    w = A.Studio()
    w.station.cable_allowance = None
    w.resize(1600, 1000)
    w.show()
    U.select_station(w)
    qapp.processEvents()
    yield w
    w.close()


def test_empty_is_red_value_saves_and_bad_input_is_refused(win):
    st, hits = win.station, []
    win.station_changed.connect(lambda: hits.append(1))
    pan = win.props.cable
    assert st.cable_allowance is None and pan.status.property("state") == "empty"
    assert cable_ui.EMPTY_TEXT in pan.status.text() and pan.wrist.property("notFilled") is True
    assert "error_border" not in pan.wrist.styleSheet() and "border" in pan.wrist.styleSheet()
    assert pan.wrist.text() == ""                                   # no default number
    for bad in ("0", "-3", "abc", "nan", "inf"):
        pan.wrist.setText(bad)
        pan.wrist_date.setText("2026-12-04")
        assert pan.commit() and st.cable_allowance is None and not hits, bad
    pan.wrist.setText("120")
    pan.wrist_date.setText("04/12/2026")                            # not an ISO date
    assert pan.commit() and st.cable_allowance is None
    pan.wrist_date.setText("")
    assert "date" in pan.commit() and st.cable_allowance is None
    pan.wrist_date.setText("2026-12-04")
    assert pan.commit() == ""
    assert st.cable_allowance == {"wrist": {"measured_deg": 120.0, "date": "2026-12-04"}} and hits
    assert pan.status.property("state") == "filled" and pan.wrist.property("notFilled") is False
    pan.wrist.setText("")
    pan.wrist_date.setText("")
    assert pan.commit() == "" and st.cable_allowance is None and pan.status.property("state") == "empty"


GEOM_IN = {"free_length_m": 1.4, "clamp_distance_m": 0.9, "forearm_radius_m": 0.10, "pack_radius_m": 0.043,
           "bend_height_m": 0.153, "torsion_deg_per_m": 180.0}          # EXAMPLE dressing values (test_cell_limits)


def test_every_section_saves_on_a_station_with_a_table(qapp):
    """The advanced sections of the group on a station with a turntable: limit by axis 5, the dressing geometry with
    its date, the table limit; then no cable on the table with who turns it. commit() saves each section, and a new
    group reads them back."""
    from lithocam.studio import program
    st = program.Station(turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"})
    st.cable_allowance = None
    hits = []
    pan = cable_ui.CablePanel(st, lambda: hits.append(1))
    assert pan.has_table and {k for k, _ in cable_ui.GEOM} == set(GEOM_IN)
    pan.wrist.setText("120")
    pan.wrist_date.setText("2026-12-04")
    pan.rows.setPlainText("0, 120\n90; 200\n")
    for k, v in GEOM_IN.items():
        pan.geom[k].setText("{:g}".format(v))
    pan.geom_date.setText("2026-12-02")
    pan.table_deg.setText("300")
    pan.table_date.setText("2026-12-01")
    assert pan.commit() == "", pan.error
    assert st.cable_allowance == {
        "wrist": {"measured_deg": 120.0, "by_axis5": [[0.0, 120.0], [90.0, 200.0]], "date": "2026-12-04"},
        "geometry": dict(GEOM_IN, date="2026-12-02"),
        "table": {"measured_deg": 300.0, "date": "2026-12-01"}} and hits
    pan.table_date.setText("")                                      # a table limit needs its date
    assert "Table limit" in pan.commit() and st.cable_allowance["table"]["date"] == "2026-12-01"
    pan.turned_by.setCurrentIndex(pan.turned_by.findData("continuous axis"))
    pan.no_cable.setChecked(True)                                   # saves on toggle
    assert st.cable_allowance["table"] == {"no_cable": True, "turned_by": "continuous axis"}
    assert st.cable_allowance["geometry"] == dict(GEOM_IN, date="2026-12-02")
    back = cable_ui.CablePanel(st, lambda: None)
    assert back.no_cable.isChecked() and back.turned_by.currentData() == "continuous axis"
    assert back.rows.toPlainText() == "0, 120\n90, 200" and back.geom_date.text() == "2026-12-02"
    assert all(float(back.geom[k].text()) == v for k, v in GEOM_IN.items())
    # without a table the table fields are not read (and not saved)
    st2 = program.Station()
    st2.cable_allowance = None
    p2 = cable_ui.CablePanel(st2, lambda: None)
    p2.wrist.setText("90")
    p2.wrist_date.setText("2026-12-04")
    p2.table_deg.setText("300")
    p2.table_date.setText("2026-12-01")
    assert not p2.has_table and p2.commit() == "" and "table" not in st2.cable_allowance


def test_a_refused_post_opens_the_exact_field_even_inside_advanced(win, qapp):
    from lithocam.studio import program
    pan = win.props.cable
    pan.toggle.setChecked(False)
    e = program.PostRefused("not posted: no torsion rating is entered for the dressing's cable",
                            place=("station", {"name": "cable_torsion_deg_per_m"}))
    win._open_refusal_place(e)
    qapp.processEvents()
    pan = win.props.cable
    fld = pan.geom["torsion_deg_per_m"]
    assert pan.toggle.isChecked() and pan.adv.isVisible()
    assert win.focusWidget() is fld and fld.property("notFilled") is True
    assert pan.status.property("state") == "refused" and "Post refused" in pan.status.text()
    assert win._refusal_opened is True


CABLE_KEYS = ("cable_allowance", "measured_deg", "by_axis5", "free_length_m", "clamp_distance_m", "forearm_radius_m",
              "pack_radius_m", "bend_height_m", "torsion_deg_per_m", "outside_bend_sign", "no_cable", "turned_by")
SIM_ONLY_LINE = "Post for simulation only? The file is marked SIMULATION ONLY - NOT FOR MACHINING."


def test_the_cable_dialog_speaks_plain_words_and_keeps_the_keys_in_its_details(win, monkeypatch):
    """The refusal dialog of Post leads with plain sentences, names no cell data key, still says every reason and
    the SIMULATION ONLY line word for word; the text with the keys is the dialog's details (UI skills test F4,
    2026-12-05: the dialog showed cable_allowance.wrist: measured_deg ...). Buttons and default as before."""
    from lithocam.studio import app as A
    from lithocam.studio import cell_limits, program
    raw = cell_limits.post_refusal({"postable": False, "flags": ["cable_not_entered", "table_turn_not_checked",
                                                                 "torsion_not_entered"]})
    seen = {}

    def shown(box):
        seen.update(text=box.text(), detail=box.detailedText(), title=box.windowTitle(),
                    buttons=[b.text() for b in box.buttons()], default=box.defaultButton().text())
        return 0
    monkeypatch.setattr(A.QMessageBox, "exec", shown)
    e = program.PostRefused(raw, place=("station", {"name": "cable_wrist_deg"}))
    assert win._cable_refusal_choice(e) == ""                            # nothing clicked: Cancel
    text = seen["text"]
    assert not [k for k in CABLE_KEYS if k in text], text
    assert text.startswith("The wrist cable limit is not entered"), text
    assert "turntable" in text and "torsion rating" in text and "simulation placeholder" in text
    assert "Posting for the machine is refused." in text
    assert text.endswith("\n\n" + SIM_ONLY_LINE)
    body = raw.replace("not posted: ", "", 1)
    assert seen["detail"] == body[:1].upper() + body[1:]                 # the keys, word for word
    assert seen["title"] == "Cable allowance not entered" and seen["default"] == "Enter it now"
    assert {"Enter it now", "Post SIMULATION ONLY", "Cancel"} <= set(seen["buttons"])


def test_plain_refusal_keeps_a_text_it_does_not_know():
    """A refusal text of another form is shown as it is: never shortened."""
    odd = "Something else: cable_allowance.wrist is odd"
    assert cable_ui.plain_refusal(odd) == odd


def test_simulate_says_post_will_refuse_and_leaves_the_selection_and_the_focus(qapp, monkeypatch):
    """Simulate runs the preview post. Before Post is pressed it says "Post will refuse", keeps the field red and
    the Blocked row, and neither selects the Station nor moves the keyboard focus (UI skills test F3, 2026-12-05).
    Post pressed: as before, "Not posted", the field opened, red, with the focus."""
    from lithocam.studio import app as A
    from lithocam.studio import planner
    from lithocam.studio import states as SM
    from lithocam.worker import pool as wpool
    import time
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")
    wpool.shutdown_pool()
    monkeypatch.setattr(planner, "make_backend", lambda station, cells: None)
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    w = A.Studio()
    w.collisions.setChecked(False)
    w.station.cable_allowance = None

    def pump(until, timeout=240.0):
        t0 = time.monotonic()
        while not until() and time.monotonic() - t0 < timeout:
            qapp.processEvents()
            time.sleep(0.005)
        return until()
    try:
        w.resize(1600, 1000)
        w.show()
        qapp.processEvents()
        assert U.select_step(w, 0)
        step_item = w.tree.currentItem()
        search = w.operations_panel.search
        w.show_tab(w.operations_panel)
        search.setFocus()
        qapp.processEvents()
        n = len(w.log.toPlainText())
        assert w._simulate() is True
        assert pump(lambda: w.machine.is_in(SM.Generate, SM.Generate.IDLE) and w.expansion is not None)
        qapp.processEvents()
        tail = w.log.toPlainText()[n:]
        assert "Post will refuse: no cable allowance is entered for the wrist" in tail, tail[-600:]
        assert not [ln for ln in tail.splitlines() if ln.startswith("Not posted")]
        assert w.tree.currentItem() is step_item                         # the Station was not selected
        assert qapp.focusWidget() is search                              # the cursor stayed
        assert problems_ui._cable(w.station)                             # the Blocked row stays
        # the Station page open: the preview marks the field red and says what Post will do, without the focus
        U.select_station(w)
        qapp.processEvents()
        search.setFocus()
        qapp.processEvents()
        w._post(show_only=True)
        qapp.processEvents()
        pan = w.props.cable
        assert pan.wrist.property("notFilled") is True and "error_border" not in pan.wrist.styleSheet()
        assert pan.status.property("state") == "will_refuse"
        assert "Post will refuse: no cable allowance" in pan.status.text() and "Post refused" not in pan.status.text()
        assert qapp.focusWidget() is search
        # Post pressed (Yes to "No collision check", the cable dialog cancelled): the refusal as before
        monkeypatch.setattr(w, "_confirm", lambda title, text: True)
        monkeypatch.setattr(w, "_cable_refusal_choice", lambda e: "")
        n = len(w.log.toPlainText())
        w._post()
        qapp.processEvents()
        assert "Not posted: no cable allowance is entered for the wrist" in w.log.toPlainText()[n:]
        pan = w.props.cable
        assert pan.status.property("state") == "refused" and "Post refused" in pan.status.text()
        assert w.focusWidget() is pan.wrist and pan.wrist.property("notFilled") is True
    finally:
        w.close()


def test_problem_row_jumps_to_the_field(win, qapp):
    st = win.station
    rows = problems_ui._cable(st)
    assert len(rows) == 1 and rows[0].numbers["code"] == "cable_not_entered"
    fix = problems_ui.fixes_of(rows[0], win)[0]
    got = problems_ui.open_fix(win, rows[0], fix)
    assert got is win.props.cable.wrist and win.focusWidget() is got
    win.props.cable.wrist.setText("90")
    win.props.cable.wrist_date.setText("2026-12-04")
    win.props.cable.commit()
    assert problems_ui._cable(st) == []
