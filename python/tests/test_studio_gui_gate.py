# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Studio window, offscreen (QT_QPA_PLATFORM=offscreen): the Generate busy guard and the jog collision check of the
before-push gate. Each test builds one Studio (about 5 s)."""
import os
import threading
import time

import pytest

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401

np = pytest.importorskip("numpy")
pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _pump(app, until, timeout=20.0):
    t0 = time.monotonic()
    while not until() and time.monotonic() - t0 < timeout:
        app.processEvents()
        time.sleep(0.01)
    return until()


def test_second_generate_is_refused_while_one_runs(qapp, monkeypatch):
    from lithocam.studio import app as A
    gate = threading.Event()
    runs = []

    def slow_run(self):                       # a Generate that waits until the test lets it finish
        runs.append(self.gen)
        gate.wait(15)
        self.done.emit(self.gen, None, "stopped by the test")
    monkeypatch.setattr(A.Expander, "run", slow_run)
    w = A.Studio()
    try:
        assert w._simulate() is True
        assert w._gen_busy is not None and not w.busy_label.isHidden()
        assert w.act_generate.text().startswith("Generating")
        assert w._simulate() is False                       # F5 again: refused, no second worker
        assert "Generate refused" in w.log.toPlainText()
        w._post()                                           # Post waits for the Generate too
        assert "is generating" in w.log.toPlainText()
        assert _pump(qapp, lambda: len(runs) == 1)
        gate.set()
        assert _pump(qapp, lambda: w._gen_busy is None)
        assert w.busy_label.isHidden() and w.act_generate.text() == "Generate"
        assert len(runs) == 1
    finally:
        gate.set()
        for th, _ in w._threads:
            th.quit()
            th.wait(5000)
        w.close()


def _studio_with_plan(A, tmp_path, monkeypatch):
    """A Studio holding the dome program's plan (made without collision checks) from the API."""
    from lithocam.studio import api, program
    from test_studio_api import write_dome_stl
    stl = tmp_path / "dome.stl"
    write_dome_stl(stl)
    s = api.Session("ur10e", material="granite")
    example_cable(s)        # EXAMPLE cable data (tests/cable_example.py)
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame([0.55, 0.15, 0.05])
    s.add_target("approach", joints=np.degrees(program.HOME["ur10e"]).tolist())
    p = s.program("Main")
    p.add("set_tool", tool="W7")
    p.add("movej", target="approach", speed=20.0)
    p.add("raster", tool="W7", stepover=8.0, feed=600.0)
    r = s.simulate("Main")
    w = A.Studio()
    w.station = s.station
    w.expansion, w._expanded_prog = r.expansion, s.station.programs[0]
    # Post writes its file here ("Posted" is set only after the file is written)
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "posted.out"), ""))
    return w


def test_studio_post_asks_before_posting_an_unchecked_plan(qapp, monkeypatch, tmp_path):
    from lithocam.studio import app as A
    w = _studio_with_plan(A, tmp_path, monkeypatch)
    try:
        monkeypatch.setattr(w, "_confirm", lambda title, text: False)
        w._post()
        assert "without collision checks" in w.log.toPlainText() and w._posted_key is None
        monkeypatch.setattr(w, "_confirm", lambda title, text: True)
        w._post()
        out = w.output.toPlainText()
        assert "collision check: NOT done; posted with allow_no_collisions" in out
        assert w._posted_key == w.expansion.key
    finally:
        w.close()


# ---------------------------------------------------------------- G11 (N1): collision-checked jogging
class FakeBackend:
    """Contact when joint 1 exceeds 1.0 rad; records each check's thread and table angle."""
    checks_collision = True

    def __init__(self, table_axis=False):
        self.table_axis = table_axis
        self.calls, self.threads, self.e1, self.placed = 0, set(), [], []

    def in_collision(self, q, e1=None):
        self.calls += 1
        self.threads.add(threading.get_ident())
        self.e1.append(e1)
        time.sleep(0.02)                          # a check takes time: the GUI must not wait for it
        return float(q[0]) > 1.0

    def place_part(self, work, yaw):
        self.placed.append(float(yaw))


def _jog_studio(A, monkeypatch, be):
    from lithocam.studio import planner
    monkeypatch.setattr(planner, "make_backend", lambda station, cells: be)
    return A.Studio()


def test_jog_into_contact_turns_the_robot_red_off_the_ui_thread(qapp, monkeypatch):
    from lithocam.studio import app as A
    be = FakeBackend()
    w = _jog_studio(A, monkeypatch, be)
    try:
        rp = w.robot_panel
        q = np.array(rp.q, dtype=float)
        q[0] = 1.5
        rp.set_q(q)
        assert _pump(qapp, lambda: getattr(w.view, "_alert", False))
        assert "Contact" in rp.contact.text()
        assert threading.get_ident() not in be.threads              # checked in the worker thread
        n0 = be.calls
        for k in range(20):                                          # a burst of slider changes ...
            q2 = q.copy()
            q2[0] = 1.5 - 0.06 * (k + 1)                             # ... ending at 0.3 rad: no contact
            rp.set_q(q2)
        assert _pump(qapp, lambda: not w.view._alert and rp.contact.text() == "No contact")
        assert be.calls - n0 < 20                                    # throttled: fewer checks than changes
        rp.jog_check.setChecked(False)
        rp.set_q(q)                                                  # check off: no colour, no check
        _pump(qapp, lambda: False, timeout=0.4)
        assert not w.view._alert
    finally:
        w.close()


def test_jog_check_includes_the_turntable_angle(qapp, monkeypatch):
    from lithocam.studio import app as A
    for table_axis in (True, False):
        be = FakeBackend(table_axis)
        w = _jog_studio(A, monkeypatch, be)
        try:
            w._yaw = 0.7
            q = np.array(w.robot_panel.q, dtype=float)
            q[1] += 0.01
            w.robot_panel.set_q(q)
            assert _pump(qapp, lambda: w.robot_panel.contact.text() == "No contact")
            if table_axis:
                assert be.e1[-1] == pytest.approx(0.7)              # E1 is a joint of the cell
            else:
                assert be.placed[-1] == pytest.approx(0.7)          # the part turned to the table angle
        finally:
            w.close()


def test_jog_check_with_the_real_cell_finds_home_free(qapp):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import app as A, program
    w = A.Studio()
    try:
        w.robot_panel.set_q(np.asarray(program.HOME["ur10e"], dtype=float))
        assert _pump(qapp, lambda: w.robot_panel.contact.text() not in ("",), timeout=90)
        assert w.robot_panel.contact.text() == "No contact" and not w.view._alert
    finally:
        w.close()


def test_jog_check_keeps_the_station_body_clearance_as_the_planner(qapp):
    """A pose free of every body but inside a body clearance of the station reads contact in the jog check, as the
    planner reads it (stock_guard.apply_clearance on its cell). Before 2026-12-05 the jog cell had no clearance (a
    false clear)."""
    pytest.importorskip("tesseract_robotics")
    import copy
    from lithocam import cellscene
    from lithocam.studio import api, app as A, program, stock_guard
    from lithocam.studio.planner import collides, make_backend
    s = api.Session("ur10e")
    s.set_work_frame([0.7, 0.0, 0.0])
    s.set_stock(0, 200, 0, 150, 0, 40)
    q = np.asarray(program.HOME["ur10e"], dtype=float)
    got = []
    jc = A.JogChecker()
    jc.result.connect(lambda seq, hit, text: got.append((seq, hit, text)))
    jc.check((1, "plain", copy.deepcopy(s.station), q, 0.0, False))
    # c986657: static_check enforces each pair's body clearance (base_link is 605 mm from the fixed table, so arm
    # 500 mm clears set-up while spindle 1500 mm puts HOME inside the clearance; arm 1500 mm is a set-up error)
    s.set_body_clearance({"spindle": 1500.0, "arm": 500.0})
    be = make_backend(s.station, program.CELLS)                  # the planner's cell (program._expand's order)
    stock_guard.apply_clearance(be, s.station, 0.0)
    cellscene.prepare(be, s.station)
    be.set_tool_mode("spindle")
    be.place_part(s.station.work_frame(), 0.0)
    planner_hit = bool(collides(be, q, 0.0))
    jc.check((2, "clearance", copy.deepcopy(s.station), q, 0.0, False))
    assert [(seq, hit) for seq, hit, _ in got] == [(1, False), (2, True)] and planner_hit, (got, planner_hit)
    # an arm clearance wider than the base_link-to-table distance fails closed in both planner and jog check
    s.set_body_clearance({"spindle": 1500.0, "arm": 1500.0})
    be2 = make_backend(s.station, program.CELLS)
    cellscene.prepare(be2, s.station)
    with pytest.raises(cellscene.SceneError, match="at or under its clearance 1500 mm"):
        collides(be2, q, 0.0)
    jc.check((3, "setup_error", copy.deepcopy(s.station), q, 0.0, False))
    assert got[-1][0] == 3 and got[-1][1] is None and "set-up has errors" in got[-1][2], got[-1]


def test_a_late_generate_result_is_dropped(qapp, monkeypatch):
    """A reply that does not belong to the Generate in flight changes nothing: the Generate that runs stays
    busy, and its own reply ends it."""
    from lithocam.studio import app as A
    gate = threading.Event()

    def slow_run(self):
        gate.wait(15)
        self.done.emit(self.gen, None, "stopped by the test")
    monkeypatch.setattr(A.Expander, "run", slow_run)
    w = A.Studio()
    try:
        assert w._simulate() is True
        w._generated(w._gen_count - 1, None, "old")         # an older Generate's reply
        assert w._gen_busy is not None and "dropped" in w.log.toPlainText()
        gate.set()
        assert _pump(qapp, lambda: w._gen_busy is None)
        assert "Generate failed" in w.log.toPlainText() and w.expansion is None
    finally:
        gate.set()
        for th, _ in w._threads:
            th.quit()
            th.wait(5000)
        w.close()
