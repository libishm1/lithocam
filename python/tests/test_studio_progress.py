# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The progress panel (studio.progress_ui, studio.progress_events, studio.panels), offscreen Qt: old and structured
events, counts and stage changes on the widget, the throttles, Cancel, the finish summary, events after the end, the
estimate only from measured data, worker frames, and that reporting changes no result."""
import os
import time
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from lithocam.studio import progress_events as PE  # noqa: E402
from needs_core import needs_core  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication
    from lithocam.studio import progress_ui
    progress_ui.offscreen_guard()
    return QApplication.instance() or QApplication([])


def _panel(clock, store=None):
    from lithocam.studio.progress_ui import ProgressPanel
    return ProgressPanel(store=store or PE.DurationStore(None), clock=clock)


# ---------------------------------------------------------------- events
def test_as_event_takes_every_old_and_new_form():
    assert PE.as_event("3/7 Rough").kind == "text" and PE.as_event("3/7 Rough").text == "3/7 Rough"
    e = PE.as_event((2, 7, "Rough"))
    assert (e.kind, e.step, e.steps, e.title) == ("step", 2, 7, "Rough")
    e = PE.as_event({"stage": "links", "done": 3, "total": 9, "extra": {"refused": 1}})
    assert (e.kind, e.stage, e.done, e.total, e.extra) == ("stage", "links", 3, 9, {"refused": 1})
    assert PE.as_event(PE.as_event(e.to_dict()).to_dict()).to_dict() == e.to_dict()
    assert PE.as_event(None).text == "" and PE.as_event(12).text == "12"


def test_old_callbacks_keep_working_and_get_no_stages():
    seen = []
    old = lambda i, n, t: seen.append((i, n, t))   # noqa: E731
    assert PE.stage_of(old)("links", 1, 2) is None and PE.stage_of(None)("solve") is None
    assert PE.stage_of(seen.append)("x") is None and seen == []
    events, legacy = [], []
    rep = PE.Reporter(events.append, "op1", legacy=lambda *a: legacy.append(a))
    rep(0, 3, "First")                              # the old step call
    rep("part check ...")                           # the old text call
    assert legacy == [(0, 3, "First"), ("part check ...",)]
    assert [e.kind for e in events] == ["step", "text"] and events[0].operation == "op1"
    assert PE.stage_of(rep) == rep.stage


def test_reporter_throttles_counted_reports_only():
    c = Clock()
    events = []
    rep = PE.Reporter(events.append, min_interval=0.1, clock=c)
    rep(0, 2, "A")
    for k in range(10000):                          # 1 s of reports, every 0.1 ms
        c.t += 0.0001
        rep.stage("links", k, 10000)
    rep.stage("links", 10000, 10000)                # the last count always passes
    n = [e for e in events if e.kind == "stage"]
    assert 9 <= len(n) <= 12 and n[-1].done == 10000 and rep.dropped > 9900
    rep.stage("collide")                            # a stage change passes at once
    rep.stage("solve")
    rep(1, 2, "B")
    assert [e.stage for e in events[-3:-1]] == ["collide", "solve"] and events[-1].step == 1
    bad = PE.Reporter(lambda e: 1 / 0)              # a sink that raises never breaks the operation
    bad(0, 1, "x")
    bad.stage("solve")


def test_worker_frames_carry_stages_to_the_reporter():
    frames = []
    fs = PE.FrameStages(lambda step, text, **extra: frames.append(dict(extra, step=step, text=text)), 4,
                        min_interval=0.0)
    fs("solve")
    res = types.SimpleNamespace(tier=3)
    fs("links", 2, 5, spans=[(0, 1, res), (2, 3, res), (4, 5, types.SimpleNamespace(tier=1))], refused=1)
    assert frames[0]["stage"] == "solve" and frames[0]["step"] == 4 and "worker" in frames[0]["text"]
    assert frames[1]["extra"] == {"refused": 1, "tiers": {"3": 2, "1": 1}}
    events = []
    rep = PE.Reporter(events.append, min_interval=0.0)
    rep(4, 9, "Statue pass")
    assert PE.frame_to_stage(rep.stage, frames[1]) is True
    assert events[-1].stage == "links" and events[-1].done == 2 and events[-1].extra["tiers"] == {"3": 2, "1": 1}
    n = len(events)
    assert PE.frame_to_stage(rep.stage, dict(frames[1], step=7)) is True and len(events) == n   # another step: dropped
    assert PE.frame_to_stage(rep.stage, {"step": 4, "text": "worker: plan", "spec": "start"}) is False
    assert PE.frame_to_stage(None, frames[1]) is False


# ---------------------------------------------------------------- model
def test_model_takes_strings_and_structured_events():
    from lithocam.studio.progress_ui import ProgressModel
    c = Clock()
    m = ProgressModel("Generate 'demo'", clock=c)
    assert m.handle("1/4 Home") and m.text == "1/4 Home" and m.stage_text() == "1/4 Home"
    assert m.handle((1, 4, "Rough the block")) and m.step_text() == "Step 2 of 4: Rough the block"
    assert m.stage_text() == "Working on this step" and m.steps_done() == 1
    m.handle(PE.ProgressEvent("stage", stage="toolpath"))
    assert m.stage_text() == "Generating the toolpath" and not m.counted()
    m.handle({"stage": "links", "done": 312, "total": 1445, "extra": {"tiers": {"1": 20, "3": 17}, "refused": 2}})
    assert m.counted() and m.stage_text() == ("Planning moves between cuts: 312 of 1,445 checked; 37 planned "
                                              "again (20 direct, 17 searched), 2 refused")
    m.handle(PE.ProgressEvent("stage", stage="no such stage"))
    assert m.stage_text() == "Working"
    m.handle((2, 4, "Finish"))                       # a new step clears the stage
    assert m.stage == "" and m.done is None and m.steps_done() == 2


def test_estimate_only_from_measured_data(tmp_path):
    from lithocam.studio.progress_ui import ProgressModel
    c = Clock()
    m = ProgressModel("Stock simulation", clock=c)
    m.handle(PE.ProgressEvent("stage", stage="stock"))
    assert m.estimate() is None and m.estimate_text() == "No estimate yet"          # no count: nothing invented
    m.handle(PE.ProgressEvent("stage", stage="stock", done=0, total=1000))
    c.t += 1.0
    m.handle(PE.ProgressEvent("stage", stage="stock", done=100, total=1000))
    assert m.estimate() is None                                                      # under RATE_MIN_S: too early
    c.t += 4.0
    m.handle(PE.ProgressEvent("stage", stage="stock", done=500, total=1000))
    secs, basis = m.estimate()
    assert abs(secs - 5.0) < 1e-6 and "rate of this run" in basis
    assert m.estimate_text() == "About 5 s left, from the rate of this run"

    # stored durations: the next run of the same steps has an estimate from the start
    store = PE.DurationStore(tmp_path / "h" / "durations.json")
    keys = [PE.step_key("generate", "raster", {"stepover": 2.0}, "ur10e|100|0"),
            PE.step_key("generate", "raster", {"stepover": 1.0}, "ur10e|100|0")]
    assert keys[0] != keys[1] and keys[0] == PE.step_key("generate", "raster", {"stepover": 2.0}, "ur10e|100|0")
    m = ProgressModel("Generate 'p'", 2, keys, store, c)
    m.handle((0, 2, "Rough"))
    assert m.estimate() is None                       # first run: no stored time, no rate
    c.t += 30.0
    m.handle((1, 2, "Finish"))
    c.t += 90.0
    m.finish(["2 steps"])
    assert m.summary == "2 min 00 s. 2 steps."
    again = PE.DurationStore(tmp_path / "h" / "durations.json")
    assert again.get(keys[0]) == 30.0 and again.get(keys[1]) == 90.0
    m = ProgressModel("Generate 'p'", 2, keys, again, c)
    m.handle((0, 2, "Rough"))
    c.t += 10.0
    secs, basis = m.estimate()
    assert abs(secs - 110.0) < 1e-6 and "last run" in basis
    assert m.estimate_text() == "About 1 min 50 s left, from the last run of these steps"
    m.handle((1, 2, "Finish"))
    c.t += 200.0                                      # longer than last time: said in words, no negative time
    assert m.estimate_text() == "This step is taking longer than its last run (1 min 30 s)"
    m.cancelled()                                     # a cancelled run stores nothing
    assert PE.DurationStore(tmp_path / "h" / "durations.json").get(keys[1]) == 90.0


def test_history_file_off_and_unreadable(tmp_path, monkeypatch):
    assert PE.history_path() is None                  # conftest: LITHOCAM_PROGRESS_HISTORY=0
    monkeypatch.setenv("LITHOCAM_PROGRESS_HISTORY", str(tmp_path / "x.json"))
    assert PE.history_path() == tmp_path / "x.json"
    (tmp_path / "x.json").write_text("not json")
    s = PE.default_store()
    assert s.get("k") is None
    s.put("k", 1.5)
    assert s.save() and PE.default_store().get("k") == 1.5
    off = PE.DurationStore(None)
    off.put("k", 2.0)
    assert off.save() is False and off.get("k") == 2.0


# ---------------------------------------------------------------- widget
def test_panel_shows_counts_stage_changes_and_names(qapp):
    from PySide6.QtCore import Qt
    c = Clock()
    p = _panel(c)
    assert not p.isVisible() and p.snapshot() == {"visible": False}
    op = p.begin("Generate 'demo'", 4, on_cancel=lambda: None)
    p.show()
    rep = PE.Reporter(p.on_event, op.token, min_interval=0.0)
    rep(1, 4, "Rough the block")
    rep.stage("solve")
    p.refresh()
    s = p.snapshot()
    assert s["operation"] == "Generate 'demo'" and s["state"].endswith(" Running")
    assert s["step"] == "Step 2 of 4: Rough the block" and s["stage"] == "Solving arm positions"
    assert s["stage_bar"] == "busy" and s["estimate"] == "No estimate yet"          # no count: a busy bar
    assert (p.bar_steps.value(), p.bar_steps.maximum()) == (1, 4)
    rep.stage("links", 312, 1445)
    c.t += 65
    p.refresh()
    s = p.snapshot()
    assert s["stage"].startswith("Planning moves between cuts: 312 of 1,445") and s["stage_bar"] == "312/1445"
    assert s["time"] == "Elapsed 1 min 05 s"
    # screen reader and keyboard basics
    assert p.bar_steps.accessibleName() == "Steps done" and p.bar_stage.accessibleName()
    assert p.bar_stage.accessibleDescription() == s["stage"] and p.btn_cancel.accessibleName()
    for lab in (p.lbl_stage, p.lbl_step, p.lbl_summary, p.lbl_op, p.lbl_time, p.lbl_eta):
        assert lab.textInteractionFlags() & Qt.TextSelectableByMouse
    assert p.btn_cancel.focusPolicy() != Qt.NoFocus and p.lbl_state.text().endswith(" Running")   # mark and word
    assert s["stage"] == "Planning moves between cuts: 312 of 1,445 checked"
    p.close()


def test_panel_repaints_from_its_timer_not_per_event(qapp):
    c = Clock()
    p = _panel(c)
    op = p.begin("Stock simulation")
    assert p.timer.isActive() and p.timer.interval() == 100
    n0 = p.refreshes
    for k in range(5000):
        p.on_event(PE.ProgressEvent("stage", op.token, stage="stock", done=k, total=5000))
    assert p.refreshes == n0 and op.events == 5000    # 5000 events, no repaint yet
    p.refresh()
    p.refresh()                                       # nothing changed since: no second repaint
    assert p.refreshes == n0 + 1 and p.snapshot()["stage_bar"] == "4999/5000"
    p.end(op)
    assert not p.timer.isActive()
    p.close()


def test_cancel_summary_and_events_after_the_end(qapp):
    c = Clock()
    p = _panel(c)
    asked = []
    op = p.begin("Generate 'demo'", 3, on_cancel=lambda: asked.append(1))
    p.show()
    p.on_event(PE.ProgressEvent("step", op.token, 0, 3, "Home"))
    p.refresh()
    assert p.btn_cancel.isEnabled() and p.btn_cancel.isVisible() and not p.btn_dismiss.isVisible()
    got = []
    p.cancel_requested.connect(got.append)
    p.btn_cancel.click()
    assert asked == [1] and got == [op.token] and op.state == op.CANCELLING
    assert p.snapshot()["state"].endswith(" Stopping") and not p.btn_cancel.isEnabled()
    p.btn_cancel.click()                              # a second press asks nothing more
    assert asked == [1]
    p.on_event(PE.ProgressEvent("stage", op.token, stage="links", done=1, total=9))    # still stopping: accepted
    c.t += 12
    p.end(op, "cancel", note="Nothing changed. The previous result is still shown.")
    s = p.snapshot()
    assert s["state"].endswith(" Cancelled") and s["summary"] == ("Stopped after 12 s. Nothing changed. The "
                                                                  "previous result is still shown.")
    v = op.version
    for ev in ("late text", (2, 3, "late step"), {"stage": "links", "done": 5, "total": 9}, None):
        p.on_event(PE.as_event(ev, op.token))         # events after the end: ignored, no exception
        assert op.handle(ev) is False
    assert op.version == v and op.ignored >= 4
    p.end(op)                                         # a late finish changes nothing
    assert p.snapshot()["state"].endswith(" Cancelled")
    assert p.isVisible() and p.btn_dismiss.isVisible() and not p.btn_cancel.isVisible()
    assert not p.btn_show.isVisible()                 # nothing to show after a cancel
    p.btn_dismiss.click()
    assert not p.isVisible() and p.current() is None
    p.on_event(PE.ProgressEvent("text", op.token, text="after dismiss"))               # unknown operation: dropped
    p.end(op)
    p.close()


def test_finish_summary_stays_until_dismissed_or_the_next_operation(qapp):
    c = Clock()
    p = _panel(c)
    op = p.begin("Generate 'statue'", 6)
    p.show()
    assert not p.btn_cancel.isEnabled()               # no cancel given: the button is off and says why
    assert "cannot be stopped" in p.btn_cancel.toolTip()
    p.on_event(PE.ProgressEvent("step", op.token, 5, 6, "Finish"))
    c.t += 252
    shown = []
    p.end(op, facts=["6 steps", "", "2 moves refused", "14 points out of reach"], check=3,
          on_show=lambda: shown.append(1))
    s = p.snapshot()
    assert s["summary"] == "4 min 12 s. 6 steps. 2 moves refused, 14 points out of reach."
    assert s["state"] == "! Finished, 3 to check" and p.btn_show.isVisible() and p.btn_show.text() == "Show problems"
    p.btn_show.click()
    assert shown == [1]
    c.t += 600
    p.refresh()
    assert p.isVisible() and p.snapshot()["time"] == "Elapsed 4 min 12 s"            # it stays, the clock stopped
    quiet = p.begin("Jog collision check", keep_summary=False)                        # background work: no summary
    assert p.snapshot()["operation"] == "Jog collision check"
    p.end(quiet)
    assert not p.isVisible()                          # the old summary gave way to the new operation
    a = p.begin("Generate 'a'", 2, on_cancel=lambda: None)
    b = p.begin("Model evaluation", 3)                # two at once: the one started last is shown
    assert p.current() is b
    p.end(b, "fail", note="The Model tab has the reason.")
    assert p.current() is a and p.snapshot()["state"].endswith(" Running")
    p.end(a)
    p.quiet = True                                    # batch modes: never shown
    p.setVisible(False)
    p.begin("Generate 'b'")
    assert not p.isVisible()
    p.close()


def test_splash_shows_a_status_line_and_skips_batch_modes(qapp):
    from lithocam.studio import progress_ui
    assert progress_ui.start_splash(["studio", "--record", "out", "5"]) is None
    assert progress_ui.start_splash(["studio", "--smoke", "x.png"]) is None
    sp = progress_ui.start_splash(["studio"])
    assert sp.isVisible() and sp.lbl_status.text().startswith("Loading the geometry core")
    sp.status("Building the window ...")
    assert sp.lbl_status.text() == "Building the window ..." and sp.bar.maximum() == 0 and sp.accessibleName()
    assert sp.finish() >= 0.0 and not sp.isVisible()


# ---------------------------------------------------------------- the link loop and the expansion
def _fake_links(report=None):
    from lithocam.studio import program

    class L:
        cfg = {"replan": "all"}
        refused = 0
        planned = []

        def under_floor(self, Q):
            return np.zeros(len(Q), bool)

        def plan(self, qa, qb, ea, eb, linear):
            self.planned.append((qa, qb))
            return types.SimpleNamespace(ok=len(self.planned) % 3 != 0, tier=1 + len(self.planned) % 2, reason="no")

        def refuse(self, what, reason, res=None):   # _Links.refuse takes the planner result (1f69113)
            self.refused += 1

    obj = L()
    obj.planned = []
    obj.refused_spans = []          # _Links.refused_spans (6c94b8a): _spans appends each refused span (s, g)
    obj.report = report or PE.stage_of(None)
    obj._spans = types.MethodType(program._Links._spans, obj)
    return obj


def test_link_loop_reports_counts_and_plans_the_same():
    kinds = (["feed"] * 3 + ["rapid"] * 3) * 7 + ["feed"]
    n = len(kinds)
    qs = [np.full(6, float(k)) for k in range(n)]
    oks = [k % 5 != 0 for k in range(n)]
    cut = ("feed", "plunge")
    quiet = _fake_links()
    out0 = quiet._spans([], "step 1", kinds, qs, oks, None, cut, True, None)
    events = []
    rep = PE.Reporter(events.append, min_interval=0.0)
    loud = _fake_links(rep.stage)
    out1 = loud._spans([], "step 1", kinds, qs, oks, None, cut, True, None)
    assert [(s, g, r.ok, r.tier) for s, g, r in out0] == [(s, g, r.ok, r.tier) for s, g, r in out1]
    assert quiet.refused == loud.refused and len(quiet.planned) == len(loud.planned) == 7
    st = [e for e in events if e.stage == "links"]
    assert [e.done for e in st] == list(range(8)) and all(e.total == 7 for e in st)
    assert PE.count_spans([k in cut for k in kinds]) == 7
    assert sum(st[-1].extra["tiers"].values()) == len(out1) and st[-1].extra["refused"] == loud.refused


@needs_core
def test_reporting_changes_no_result_and_the_panel_follows_a_generate(qapp, monkeypatch):
    from lithocam.studio import app as A
    from lithocam.studio import program
    from lithocam.worker import pool as wpool
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")
    wpool.shutdown_pool()
    w = A.Studio()
    try:
        assert w.attached_panels["progress_ui"] is w.progress_panel
        assert w.centre_layout.indexOf(w.progress_panel) == 1
        w.collisions.setChecked(False)
        prog = w.station.programs[0]
        robot = program.load_robot(w.station.robot)
        # the same expansion with an old callback and with a Reporter: the same records and messages
        old = []
        a = program.expand(w.station, robot, prog, w._tools(), w.part, w.robot_panel.q,
                           progress=lambda i, n, t: old.append((i, n, t)))
        events = []
        rep = PE.Reporter(events.append, min_interval=0.0)
        b = program.expand(w.station, robot, prog, w._tools(), w.part, w.robot_panel.q, progress=rep)
        assert a.messages == b.messages and a.errors == b.errors and a.key == b.key
        assert [(r.kind, repr(r.data)) for r in a.records] == [(r.kind, repr(r.data)) for r in b.records]
        assert np.array_equal(a.joints(), b.joints())
        assert [(e.step, e.steps, e.title) for e in events if e.kind == "step"] == old
        stages = {e.stage for e in events if e.kind == "stage"}
        assert {"toolpath", "solve", "collide", "write"} <= stages, stages

        got = []
        w.generated.connect(got.append)
        assert w._simulate()
        op = w._gen_progress
        assert op.active() and op.steps == len(prog.steps) and w.progress_panel.current() is op
        t_end = time.perf_counter() + 120
        while w._expander is not None and time.perf_counter() < t_end:
            qapp.processEvents()
            time.sleep(0.01)
        assert w._expander is None and w.expansion is not None
        s = w.progress_panel.snapshot()
        assert "Finished" in s["state"] and "{} steps".format(len(prog.steps)) in s["summary"]
        assert "points on the path" in s["summary"]
        assert op.events >= len(prog.steps) and got == [w.expansion]
        assert w.statusBar() is not None and w.busy_label.isHidden()               # the old busy label still works
        w.progress_panel.dismiss()
        assert w.progress_panel.current() is None
    finally:
        wpool.shutdown_pool()
        w.close()


# ---------------------------------------------------------------- the panel modules (studio.panels)
@needs_core
def test_listed_panel_is_attached_and_a_broken_one_is_skipped(qapp, monkeypatch):
    import sys
    from lithocam.studio import app as A
    from lithocam.studio import panels
    assert panels.PANELS[0] == "progress_ui"
    good = types.ModuleType("lithocam.studio._test_good_panel")
    good.attach = lambda window: ("attached", window.add_tab(__import__("PySide6.QtWidgets").QtWidgets.QLabel("x"),
                                                             "Test tab"))
    broken = types.ModuleType("lithocam.studio._test_broken_panel")

    def bad_attach(window):
        raise RuntimeError("this panel is broken")
    broken.attach = bad_attach
    monkeypatch.setitem(sys.modules, good.__name__, good)
    monkeypatch.setitem(sys.modules, broken.__name__, broken)
    monkeypatch.setattr(panels, "PANELS", ("_test_broken_panel", "_test_missing_panel", "progress_ui",
                                           "_test_good_panel"))
    w = A.Studio()                                    # the window opens although two panels fail
    try:
        assert set(w.attached_panels) == {"progress_ui", "_test_good_panel"}
        assert w.attached_panels["_test_good_panel"][0] == "attached"
        assert w.bottom_tabs.tabText(w.attached_panels["_test_good_panel"][1]) == "Test tab"
        log = w.log.toPlainText()
        assert "Panel '_test_broken_panel' was skipped: RuntimeError: this panel is broken" in log
        assert "Panel '_test_missing_panel' was skipped: ModuleNotFoundError" in log
        # the contract's names exist
        assert w.current_program() is w.station.programs[0] and w.expansion is None and w.view is not None
        for sig in ("generated", "selection_changed", "station_changed"):
            assert hasattr(getattr(w, sig), "connect")
        seen = []
        w.selection_changed.connect(lambda: seen.append("sel"))
        w.station_changed.connect(lambda: seen.append("station"))
        w._new()
        w.tree.setCurrentItem(None)
        w.tree.setCurrentItem(w.tree.topLevelItem(0))
        assert "station" in seen and "sel" in seen
        d = w.add_dock("Test dock", __import__("PySide6.QtWidgets").QtWidgets.QLabel("y"))
        assert d.windowTitle() == "Test dock"
    finally:
        w.close()
    # without the progress panel the window still opens and Generate still starts (a stand-in takes the calls)
    monkeypatch.setattr(panels, "PANELS", ())
    w = A.Studio()
    try:
        assert isinstance(w.progress_panel, PE.NullPanel) and w.attached_panels == {}
        w._jog_cell("start")
        w._jog_cell("done")
    finally:
        w.close()
