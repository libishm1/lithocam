# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The studio window follows its state machine (studio.states), offscreen: generate, cancel, edit while generating,
generate again, stock run, cancel the stock run, process check and its cancel, close while running; the defects of
the implicit states that were found (docs/STUDIO_STATES.md, the invariants) each have their test here.
Serial planning (LITHOCAM_WORKERS=1): no worker process is started."""
import os
import threading
import time

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from lithocam.studio import states as SM  # noqa: E402

G, R, S, P = SM.Generate, SM.Result, SM.Stock, SM.Process


@pytest.fixture(scope="module")
def qapp():
    from lithocam.studio import app as A
    A.offscreen_guard()          # the window is shown below: Qt3D gets the null renderer offscreen on Windows
    return QApplication.instance() or QApplication([])


def _pump(app, until, timeout=20.0):
    t0 = time.monotonic()
    while not until() and time.monotonic() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    return until()


class Gate:
    """Holds a worker at the start of its run until the test lets it go (or its cancel token is set)."""

    def __init__(self, cls, monkeypatch):
        self.started, self.go = threading.Event(), threading.Event()
        orig, gate = cls.run, self

        def run(worker):
            gate.started.set()
            while not gate.go.wait(0.01) and not worker.cancel.is_set():
                pass
            orig(worker)
        monkeypatch.setattr(cls, "run", run)


def _studio(monkeypatch):
    """A window with the demo station, serial planning, no collision cell (so nothing heavy loads)."""
    from lithocam.studio import app as A
    from lithocam.studio import planner
    from lithocam.worker import pool as wpool
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")
    wpool.shutdown_pool()
    monkeypatch.setattr(planner, "make_backend", lambda station, cells: None)
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    w = A.Studio()
    w.collisions.setChecked(False)
    return A, w


def _generate(qapp, w, timeout=240):
    assert w._simulate() is True
    assert _pump(qapp, lambda: w.machine.is_in(G, G.IDLE), timeout), "Generate did not end"


def _no_internal_error(w):
    assert "Internal state error" not in w.log.toPlainText()
    assert not [t for _, t in w.machine.log if t.startswith("impossible")]


def _cutting_step(w):
    return next(s for s in w.station.programs[0].steps if s.kind == "raster")


def test_generate_cancel_edit_and_generate_again(qapp, monkeypatch):
    A, w = _studio(monkeypatch)
    gate = Gate(A.Expander, monkeypatch)
    m = w.machine
    try:
        assert _pump(qapp, lambda: w._ready_said, 30)
        assert m.is_in(SM.Window, SM.Window.READY) and m.is_in(R, R.NONE)
        assert not w.act_post.isEnabled() and "Post is off: There is no result yet" in w.why_label.text()
        assert "Post is off" in w.act_post.toolTip() and not w.act_cancel.isEnabled()
        assert "Nothing is running" in w.act_cancel.toolTip()
        # ---- generate, cancel: nothing changes
        assert w._simulate() is True and m.is_in(G, G.RUNNING) and w._gen_busy is not None
        assert not w.act_generate.isEnabled() and "Generate is off: Generate is running" in w.why_label.text()
        assert w.act_cancel.isEnabled() and "Generate" in w.act_cancel.toolTip()
        assert w._simulate() is False and "Generate refused" in w.log.toPlainText()        # I1
        w._post()
        assert "is generating" in w.log.toPlainText()
        assert _pump(qapp, gate.started.is_set)
        w.act_cancel.trigger()                                                              # Esc
        assert m.is_in(G, G.CANCELLING) and not w.act_cancel.isEnabled()
        assert "stopping" in w.act_cancel.toolTip()
        assert _pump(qapp, lambda: m.is_in(G, G.IDLE), 30)
        assert w.expansion is None and w._expander is None and m.is_in(R, R.NONE)
        assert "Generate cancelled" in w.log.toPlainText() and w.act_generate.isEnabled()
        s = w.progress_panel.snapshot()
        assert s["state"].endswith("Cancelled") and "Nothing changed. The previous result is still shown." in s["summary"]
        # ---- generate to the end: a fresh result, Post is on
        gate.go.set()
        _generate(qapp, w)
        ex0, prog0 = w.expansion, w._expanded_prog
        assert ex0 is not None and m.is_in(R, R.FRESH) and prog0 is w.station.programs[0]
        assert w.act_post.isEnabled() and "Post is off" not in w.why_label.text()
        assert "Ready" in w.state_label.text() and "Result is current" in w.state_label.text()
        # ---- an edit: the result is no longer current; undoing the edit brings it back (I3)
        step = _cutting_step(w)
        step.params["feed"] = 599.0
        w._step_edited()
        assert m.is_in(R, R.STALE) and not w.act_post.isEnabled()
        assert "Post is off: The program changed since it was generated" in w.why_label.text()
        rows = {r["key"]: r for r in w.checklist_rows()}                # the checklist follows the edit at once
        assert rows["gen"]["state"] is False and "changed since it was generated" in rows["gen"]["reason"]
        assert w.checklist.item(6).text().startswith("\u00b7") and "Check" in w.state_label.text()
        w._post()
        assert w._posted_key is None and "changed" in w.log.toPlainText()
        step.params["feed"] = 600.0
        w._step_edited()
        assert m.is_in(R, R.FRESH) and w.act_post.isEnabled()
        # ---- a cancelled Generate leaves the previous result exactly as it was (I4)
        gate.go.clear()
        gate.started.clear()
        assert w._simulate() is True
        assert _pump(qapp, gate.started.is_set)
        assert w._cancel_any() is True
        assert _pump(qapp, lambda: m.is_in(G, G.IDLE), 30)
        assert w.expansion is ex0 and w._expanded_prog is prog0 and m.is_in(R, R.FRESH) and w.act_post.isEnabled()
        # ---- edit while generating: the plan is made from the snapshot and arrives marked, never postable
        gate.started.clear()
        assert w._simulate() is True
        assert _pump(qapp, gate.started.is_set)
        step.params["feed"] = 450.0
        w._step_edited()
        gate.go.set()
        assert _pump(qapp, lambda: m.is_in(G, G.IDLE), 240)
        ex1 = w.expansion
        assert ex1 is not ex0 and m.is_in(R, R.STALE) and not w.act_post.isEnabled()
        from lithocam.studio import program
        assert ex1.key != program.station_key(w.station, w._expanded_prog, False)
        w._post()
        assert w._posted_key is None
        # ---- generate again: fresh
        _generate(qapp, w)
        assert m.is_in(R, R.FRESH) and w.expansion is not ex1 and w.act_post.isEnabled()
        _no_internal_error(w)
    finally:
        gate.go.set()
        w.close()
    assert w.close_report == {"still_running": []} and m.is_in(SM.Window, SM.Window.CLOSED)


def test_a_plan_made_while_a_step_was_edited_is_not_posted(qapp, monkeypatch):
    """The defect: Generate read the live station and program and hashed them into the plan's key at its END. A
    feed edited while Generate ran gave a plan made with the old feed and the key of the new one, and Post accepted
    it. Here the real planner is held just before it takes the key, the feed is edited, and it goes on."""
    A, w = _studio(monkeypatch)
    from lithocam.studio import program
    reached, go = threading.Event(), threading.Event()
    orig = program._links_below_stock

    def held(*a, **k):                    # the last call of program._expand before the key is taken
        reached.set()
        go.wait(60)
        return orig(*a, **k)
    monkeypatch.setattr(program, "_links_below_stock", held)
    try:
        step = _cutting_step(w)
        assert w._simulate() is True
        assert _pump(qapp, reached.is_set, 240), "the planner did not reach its end"
        step.params["feed"] = 60.0                      # planned with 600, now the station says 60
        w._step_edited()
        go.set()
        assert _pump(qapp, lambda: w.machine.is_in(G, G.IDLE), 60)
        ex = w.expansion
        assert ex is not None and ex.key != program.station_key(w.station, w._expanded_prog, False)
        assert w.machine.is_in(R, R.STALE) and not w.act_post.isEnabled()
        w._post()
        assert w._posted_key is None and "Not posted" in w.log.toPlainText()
        assert "600" not in w.output.toPlainText() or w.output.toPlainText().startswith("; not posted")
        _no_internal_error(w)
    finally:
        go.set()
        w.close()


def test_stock_run_and_process_check_cancel(qapp, monkeypatch):
    A, w = _studio(monkeypatch)
    m = w.machine
    try:
        _generate(qapp, w)
        assert m.is_in(R, R.FRESH)
        # ---- the stock run: Post waits for it (its leftover check feeds the post); Cancel stops it
        w.stock_box.setChecked(True)
        assert m.is_in(S, S.RUNNING) and w._stock_busy
        assert not w.act_post.isEnabled() and "Post is off: The stock run is still working" in w.why_label.text()
        w._post()
        assert w._posted_key is None and "stock run" in w.log.toPlainText()
        assert w.act_cancel.isEnabled() and "Stock run" in w.act_cancel.toolTip()
        t0 = time.perf_counter()
        w.act_cancel.trigger()
        assert m.is_in(S, S.CANCELLING)
        assert _pump(qapp, lambda: m.is_in(S, S.NONE), 30), "Cancel did not stop the stock run"
        dt = time.perf_counter() - t0
        assert w.stock_run is None and "Stock simulation cancelled: nothing changed" in w.log.toPlainText()
        s = w.progress_panel.snapshot()
        assert s["state"].endswith("Cancelled") and s["summary"].startswith("Stopped after")
        assert w.act_post.isEnabled() and dt < 20
        # ---- run it to the end
        w.stock_box.setChecked(False)
        w.stock_box.setChecked(True)
        assert _pump(qapp, lambda: m.is_in(S, S.DONE), 600), "the stock run did not finish"
        run = w.stock_run
        assert run is not None and len(run.steps) > 0 and w.act_post.isEnabled()
        # ---- the process check: cancelled, the state before stays (no report)
        assert w._start_process({}) is True and m.is_in(P, P.RUNNING)
        assert w._start_process({}) is False                                   # one at a time (I1)
        assert w._cancel_any() is True and m.is_in(P, P.CANCELLING)
        assert _pump(qapp, lambda: m.is_in(P, P.NONE), 60), "Cancel did not stop the process check"
        assert w.process_report is None and "Process check cancelled" in w.log.toPlainText()
        # ---- to the end, then a second one cancelled: the previous report stays
        assert w._start_process({}) is True
        assert _pump(qapp, lambda: m.is_in(P, P.DONE), 600), "the process check did not finish"
        rep = w.process_report
        assert rep is not None and w.process_text.toPlainText().startswith("Process check")
        assert w._start_process({}) is True and w._cancel_process() is True
        assert _pump(qapp, lambda: m.is_in(P, P.DONE), 60)
        assert w.process_report is rep
        assert "The previous report is still shown" in w.progress_panel.snapshot()["summary"]
        # ---- an edit marks the stock run and the report; nothing new is made from them (I6, I8)
        step = _cutting_step(w)
        step.params["feed"] = 123.0
        w._step_edited()
        assert m.is_in(S, S.STALE) and m.is_in(P, P.STALE) and m.is_in(R, R.STALE)
        w.leftover_box.setCurrentIndex(w.leftover_box.findData("finish"))
        assert w.leftover is None and "before your edit" in w.leftover_legend.text()
        w.leftover_box.setCurrentIndex(0)
        n = len(w.log.toPlainText())
        w._process_check()
        w._setup_sheet()
        w._save_result()
        tail = w.log.toPlainText()[n:]
        assert tail.count("The program changed since it was generated") == 3 and m.is_in(P, P.STALE)
        step.params["feed"] = 600.0
        w._step_edited()
        assert m.is_in(S, S.DONE) and m.is_in(P, P.DONE) and m.is_in(R, R.FRESH)
        # ---- a replaced part: the result is outdated, its stock run and report go (I3, I6)
        w._part_replaced()
        assert m.is_in(R, R.OUTDATED) and m.is_in(S, S.NONE) and m.is_in(P, P.NONE)
        assert w.stock_run is None and w.process_report is None
        w._post()
        assert "replaced" in w.log.toPlainText() and w._posted_key is None
        assert "Post is off: The part or the tools were replaced" in w.why_label.text()
        _no_internal_error(w)
    finally:
        w.close()
    assert w.close_report == {"still_running": []}


def test_close_while_running_stops_every_worker(qapp, monkeypatch):
    A, w = _studio(monkeypatch)
    try:
        _generate(qapp, w)
        w.stock_box.setChecked(True)                    # a real stock run in flight
        assert w.machine.is_in(S, S.RUNNING)
        gate = Gate(A.Expander, monkeypatch)
        assert w._simulate() is True                    # and a Generate beside it
        assert w.machine.is_in(G, G.RUNNING) and _pump(qapp, gate.started.is_set)
        threads = [th for th, _ in w._threads]
        assert len(threads) >= 2
        t0 = time.perf_counter()
        w.close()
        dt = time.perf_counter() - t0
        assert w.close_report == {"still_running": []}, w.close_report
        assert all(th.isFinished() for th in threads) and w._jog_thread.isFinished()
        assert w.machine.is_in(SM.Window, SM.Window.CLOSED) and dt < w.CLOSE_WAIT_S
        assert w._simulate() is False and "The window is closing" in w.log.toPlainText()
        qapp.processEvents()                            # late replies of the stopped workers change nothing
        assert w.expansion is not None
    finally:
        w.close()

def test_station_replaced_while_generating_and_model_and_late_replies(qapp, monkeypatch):
    A, w = _studio(monkeypatch)
    gate = Gate(A.Expander, monkeypatch)
    m = w.machine
    try:
        # ---- New while Generate runs: the Generate is cancelled, its plan never lands on the new station
        assert w._simulate() is True
        assert _pump(qapp, gate.started.is_set)
        w._new()
        assert m.is_in(G, G.CANCELLING) and "station was replaced" in w.log.toPlainText()
        assert _pump(qapp, lambda: m.is_in(G, G.IDLE), 30)
        assert w.expansion is None and m.is_in(R, R.NONE)
        # ---- a reply that belongs to no running Generate is dropped
        w._generated(99, None, "old")
        assert "dropped" in w.log.toPlainText() and m.is_in(G, G.IDLE)
        # ---- while the part model is being evaluated (or an edit waits for it): no Generate, no Post
        w._demo()
        w._model_event("MODEL_EDITED")
        assert w._simulate() is False and "part model is being evaluated" in w.log.toPlainText()
        assert "Generate is off: The part model is being evaluated" in w.why_label.text()
        w._model_event("MODEL_STARTED")
        w._model_event("MODEL_FINISHED")
        assert w.act_generate.isEnabled()
        # ---- Play with nothing to play does not leave the button down
        w.btn_play.setChecked(True)
        assert not w.btn_play.isChecked()
        _no_internal_error(w)
    finally:
        gate.go.set()
        w.close()


def test_ready_line_and_contract_additions(qapp, monkeypatch):
    A, w = _studio(monkeypatch)
    try:
        assert _pump(qapp, lambda: w._ready_said, 30)
        log = w.log.toPlainText()
        assert "Ready. " in log and "Jog collision check: not installed" in log and "Start-up took" in log
        assert w.progress_panel.snapshot()["summary"].startswith("Ready. ")
        # states
        assert w.allowed("POST") == (False, "There is no result yet. Generate first (F5).")
        assert w.allowed(SM.Action.GENERATE) == (True, "")
        seen = []
        w.states_changed.connect(lambda: seen.append(1))
        # the checklist as data, and a panel's hook
        rows = w.checklist_rows()
        assert [r["key"] for r in rows] == [k for k, _ in w.CHECKLIST] and len(rows) == 9
        assert rows[0]["state"] is True and rows[0]["word"] == "Ready" and rows[6]["state"] is False
        assert rows[8]["reason"] == "There is no result yet. Generate first (F5)." and callable(rows[8]["jump"])
        jumped = []

        def hook(rs):
            rs[6]["text"] = "7  Generated"
            rs[6]["jump"] = lambda: jumped.append("gen")
            return rs + [{"key": "extra", "text": "10  Dry run", "state": None, "mark": "none", "word": "To do",
                          "reason": "not built", "jump": lambda: jumped.append("extra")}]
        w.set_checklist_hook(hook)
        assert w.checklist.count() == 10 and w.checklist.item(6).text().endswith("7  Generated")
        assert w.checklist.item(9).toolTip() == "not built"
        w._checklist_go(w.checklist.item(6))
        w._checklist_go(w.checklist.item(9))
        assert jumped == ["gen", "extra"] and len(w.checklist_rows()) == 9     # the nine stay the window's
        w.set_checklist_hook(None)
        assert w.checklist.count() == 9
        # the Issues rows as data, and a panel in the place of the Issues tab
        assert isinstance(w.issues_rows(), list)
        changed = []
        w.issues_changed.connect(lambda: changed.append(1))
        # studio.panels attaches problems_ui, which takes the Issues tab's place at start-up; without it the test
        # puts a stand-in there by the same hook
        panel = getattr(w, "problems_panel", None)
        if panel is None:
            panel = QLabel("problems")
            assert w.replace_tab("Issues", panel, new_title="Problems") == 0
        assert w.bottom_tabs.widget(0) is panel and w.bottom_tabs.tabText(0) == "Problems"
        assert w.replaced_tabs["Issues"] is w.issues and w.replace_tab("No such tab", QLabel("x")) == -1
        assert w.replace_tab("Issues", QLabel("second"), new_title="Problems 2") == -1     # taken once only
        # the hook on a tab that is still there: the Process tab
        k = next(j for j in range(w.bottom_tabs.count()) if w.bottom_tabs.tabText(j) == "Process")
        stand_in = QLabel("process")
        assert w.replace_tab("Process", stand_in) == k and w.bottom_tabs.widget(k) is stand_in
        assert w.bottom_tabs.tabText(k) == "Process" and w.replaced_tabs["Process"] is w.process_text
        w.show_tab(w.process_text)
        assert w.bottom_tabs.currentWidget() is stand_in
        w._show_issues(None)
        assert changed and w.issues.count() >= 1 and w.bottom_tabs.tabText(0) == "Problems"   # the old list is filled
        w.bottom_tabs.setCurrentIndex(2)
        w.show_problems()
        assert w.bottom_tabs.currentWidget() is panel
        w.bottom_tabs.setCurrentIndex(2)
        w.show_tab(w.issues)
        assert w.bottom_tabs.currentWidget() is panel
        # framing and step selection
        w.frame_view("top")
        w.frame_cut()
        assert w.select_step(3) is True and w.current_step() is w.station.programs[0].steps[3]
        assert w.select_step(99) is False
        for name in ("act_generate", "act_cancel", "act_post", "act_process", "act_sheet"):
            assert hasattr(getattr(w, name), "setEnabled")
        _no_internal_error(w)
    finally:
        w.close()


def test_post_gate_is_shown_not_changed_and_refusals_are_visible(qapp, monkeypatch, tmp_path):
    """The checklist rows 7 to 9 and window.post_gate() say what Post will do; Post then does exactly that: Ready =
    it posts without a question, Check = it asks for a recorded Yes (as many questions as the row lists), Blocked
    = it refuses without asking. A refused post is written beside the button. "Posted" is set only after the file
    is written."""
    from cable_example import example_cable
    A, w = _studio(monkeypatch)
    # 0ad142a / 6e6f417 / 8456b61 / 2b75b27: the demo station carries EXAMPLE link/home/enclosure data and no entered
    # cell setup; replace with TEST fixture cell data as a user enters it so Post asks only about the unchecked plan
    w.station.link_limits = w.station.safe_height_mm = w.station.approach_mm = w.station.unwind = None
    w.station.home = w.station.cell_setup = None
    example_cable(w.station)
    m = w.machine
    asked = []
    answer = [True]
    monkeypatch.setattr(w, "_confirm", lambda title, text: asked.append(title) or answer[0])
    target = [("", "")]
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: target[0])
    try:
        _generate(qapp, w)
        ex = w.expansion
        assert m.is_in(R, R.FRESH)

        def case(expect=None):
            del asked[:]
            w._gate_cache = None
            w._posted_key = None
            w._update_checklist()
            g = w.post_gate()
            rows = {r["key"]: r for r in w.checklist_rows()}
            assert rows["gen"]["state"] is True and rows["post"]["gate"] == g["state"]
            assert rows["post"]["word"] == {"ready": "Ready", "check": "Check", "blocked": "Blocked"}[g["state"]]
            w._posted_key = None
            w._post()
            if g["state"] == "blocked":
                assert asked == [] and w._posted_key is None
            else:
                assert len(asked) == len(g["asks"]), (asked, g)
            if expect:
                assert g["state"] == expect, g
            return g
        # the plan was made without a collision check: Check, Post asks; No refuses, visibly
        answer[0] = False
        g = case("check")
        assert any("collision check" in a for a in g["asks"]) and w._posted_key is None
        assert w.act_post.isEnabled() and "Not posted" in w.why_label.text()                # H1: beside the button
        assert "Not posted" in w.statusBar().currentMessage()
        # Yes, but the save dialog is cancelled: nothing was written, so it is not "Posted" (H3)
        answer[0] = True
        case("check")
        assert w._posted_key is None and "no file was chosen" in w.log.toPlainText()
        assert {r["key"]: r for r in w.checklist_rows()}["post"]["state"] is False
        # Yes and a file: posted, the row is done
        target[0] = (str(tmp_path / "main.script"), "")
        case("check")
        assert w._posted_key == ex.key and (tmp_path / "main.script").stat().st_size > 0
        assert {r["key"]: r for r in w.checklist_rows()}["post"]["state"] is True and m.is_in(SM.Post, SM.Post.POSTED)
        # the result has errors: Blocked, Post refuses and asks nothing
        w._fire(SM.Event.RESULT_HAS_ERRORS)
        g = case("blocked")
        assert "errors" in g["why"] and {r["key"]: r for r in w.checklist_rows()}["check"]["word"] == "Blocked"
        assert "Post is off: The result has errors" in w.why_label.text()
        # an edit: row 7 is no longer done, rows 8 and 9 make no promise
        w.expansion = ex
        step = _cutting_step(w)
        step.params["feed"] = 333.0
        w._step_edited()
        rows = {r["key"]: r for r in w.checklist_rows()}
        assert rows["gen"]["state"] is False and "gate" not in rows["post"] and w.post_gate()["state"] == "blocked"
        _no_internal_error(w)
    finally:
        w.close()


def test_unsaved_changes_chip_cancel_question_and_small_screen(qapp, monkeypatch):
    monkeypatch.setenv("LITHOCAM_SMALL_SCREEN", "1")             # a 1366 x 768 screen (decided at start-up)
    A, w = _studio(monkeypatch)
    from PySide6.QtWidgets import QDockWidget
    m, D = w.machine, SM.Document
    answers, asked = [False], []
    monkeypatch.setattr(w, "_confirm", lambda title, text: asked.append(title) or answers[0])
    gate = Gate(A.Expander, monkeypatch)
    try:
        # ---- a station file state: saved, changed; New, Open, close and delete ask first (interactive runs)
        assert m.is_in(D, D.SAVED) and "(not saved)" not in w.windowTitle()
        st0 = w.station
        step = _cutting_step(w)
        step.params["feed"] = 601.0
        w._step_edited()
        assert m.is_in(D, D.CHANGED) and "(not saved)" in w.windowTitle()
        w._new()                                        # a window made by code does not ask (tests, scripts)
        assert asked == [] and w.station is not st0
        w._demo()
        w._update_checklist()
        assert m.is_in(D, D.CHANGED)
        w.ask_before_discard = True
        st1, n = w.station, len(w.station.programs[0].steps)
        w._new()
        assert asked == ["Unsaved changes"] and w.station is st1                # No: nothing is lost
        w._delete_step(w.station.programs[0].steps[2])
        assert asked[-1] == "Delete step" and len(w.station.programs[0].steps) == n
        w._delete_program(w.station.programs[0])
        assert "last program is not deleted" in w.log.toPlainText()
        assert w.close() is False and not m.is_in(SM.Window, SM.Window.CLOSED)  # No: the window stays
        answers[0] = True
        w._delete_step(w.station.programs[0].steps[2])
        assert len(w.station.programs[0].steps) == n - 1
        w._mark_saved()
        assert m.is_in(D, D.SAVED) and "(not saved)" not in w.windowTitle()
        # ---- the chip in the status bar while something runs; a click shows the panel (a8eeb85: default name Program1)
        assert w.busy_label.isHidden()
        assert w._simulate() is True and not w.busy_label.isHidden() and "Generating 'Program1'" in w.busy_label.text()
        w.progress_panel.setVisible(False)
        w.busy_label.click()
        assert not w.progress_panel.isHidden()
        # ---- Cancel asks once the job has run longer than the set time
        del asked[:]
        assert _pump(qapp, gate.started.is_set)
        monkeypatch.setenv("LITHOCAM_CANCEL_CONFIRM_S", "0.0001")
        time.sleep(0.05)                                 # time.monotonic ticks in 15.6 ms on Windows
        answers[0] = False
        assert w._cancel_any() is False and asked == ["Cancel"] and m.is_in(G, G.RUNNING)   # No: it goes on
        answers[0] = True
        assert w._cancel_any() is True and m.is_in(G, G.CANCELLING)
        assert _pump(qapp, lambda: m.is_in(G, G.IDLE), 30) and w.busy_label.isHidden()
        # ---- 1366 x 768: the 3D view keeps its minimum size, the right docks share one place
        w.resize(1366, 768)
        w.show()
        _pump(qapp, lambda: False, 1.0)
        rob = w.findChild(QDockWidget, "Robot panel")
        assert w.tabifiedDockWidgets(rob), "the right docks did not become tabs on a small screen"
        assert w.view_container.width() >= 480 and w.view_container.height() >= 420
        assert w.width() <= 1366 and w.height() <= 768 and w.minimumSizeHint().height() <= 768
        assert w.small_layout is True
        _no_internal_error(w)
    finally:
        gate.go.set()
        w.ask_before_discard = False
        w.close()


def _box_stl(path, size=(60.0, 60.0, 20.0)):
    """A closed box as a binary STL (12 triangles)."""
    import struct
    x, y, z = size
    v = np.array([[0, 0, 0], [x, 0, 0], [x, y, 0], [0, y, 0], [0, 0, z], [x, 0, z], [x, y, z], [0, y, z]], float)
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7),
             (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(faces)))
        for a, b, c in faces:
            f.write(struct.pack("<3f", 0, 0, 0) + v[a].astype("<f4").tobytes() + v[b].astype("<f4").tobytes() +
                    v[c].astype("<f4").tobytes() + b"\0\0")


def test_a_part_or_tool_library_loaded_again_from_the_same_path_outdates_the_result(qapp, monkeypatch, tmp_path):
    """U6 and U27 (STATES.md): the plan's key holds the paths of the part and the tool library, not their content.
    A file loaded again from the same path (it may have changed on disk) left the old plan current, and Post
    accepted it. Now every load of a part or a tool library outdates the result, and a Generate in flight is
    cancelled."""
    A, w = _studio(monkeypatch)
    from lithocam.studio.core import lc
    m = w.machine
    csv = tmp_path / "tools.csv"
    assert lc.write_tool_library(lc.stone_tool_library(), str(csv))
    stl = tmp_path / "box.stl"
    _box_stl(stl)
    chosen = [("", "")]
    monkeypatch.setattr(A.QFileDialog, "getOpenFileName", lambda *a, **k: chosen[0])
    try:
        for path, load in ((csv, w._load_tools), (stl, w._load_part)):
            chosen[0] = (str(path), "")
            load()                                          # the first load: a new path
            _generate(qapp, w)
            assert m.is_in(R, R.FRESH, R.BLOCKED), (path.name, m.state(R))      # current (with or without errors)
            load()                                          # the same path again
            assert m.is_in(R, R.OUTDATED) and not w.act_post.isEnabled(), path.name
            assert "Post is off: The part or the tools were replaced" in w.why_label.text()
            w._post()
            assert w._posted_key is None
        # a load while Generate runs cancels it: its plan never lands as current
        gate = Gate(A.Expander, monkeypatch)
        _generate_started = w._simulate()
        assert _generate_started is True and _pump(qapp, gate.started.is_set)
        chosen[0] = (str(csv), "")
        w._load_tools()
        assert m.is_in(G, G.CANCELLING) and "tool library changed" in w.log.toPlainText()
        gate.go.set()
        assert _pump(qapp, lambda: m.is_in(G, G.IDLE), 60)
        assert not m.is_in(R, R.FRESH) and not w.act_post.isEnabled()
        _no_internal_error(w)
    finally:
        w.close()
