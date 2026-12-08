# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Studio Model and Select tabs, offscreen: the stack list and its worker evaluation (the window stays live, Cancel
stops it, an error leaves the part alone), the selection tool (detect in a worker, pick by ray, filters by kind and
by operation, grow, save, the button in an operation's Properties), the error when a saved selection stops
resolving, and the offscreen start that used to die on Windows. One Studio for the module."""
import math
import os
import subprocess
import sys
import threading
import time

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PySide6")
pytest.importorskip("manifold3d")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from lithocam.studio import model_ui  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from lithocam.studio import app as A
    A.offscreen_guard()
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def studio(qapp):
    from lithocam.studio import app as A
    w = A.Studio()
    w.robot_panel.jog_check.setChecked(False)
    yield w
    w.close()


def _pump(app, until, timeout=30.0):
    t0 = time.monotonic()
    while not until() and time.monotonic() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    return until()


def _settle(app, w):
    """Run the event loop until the model timer, the model worker and the detect worker are idle."""
    m = w.modeller
    assert _pump(app, lambda: not m._timer.isActive() and not m.busy() and not m._det_busy)
    app.processEvents()


def _pixel(w, p_mm):
    """The pixel of a part point (mm) in the 3D view."""
    P = w._scene_work() @ np.append(np.asarray(p_mm, float) / 1000.0, 1.0)
    px, _ = w.view.win.camera_model().project(P[:3])
    return float(px[0]), float(px[1])


def test_model_tab_builds_a_stack_and_evaluates_it_in_a_worker(qapp, studio):
    w, m = studio, studio.modeller
    tabs = [w.objects_tabs.tabText(i) for i in range(w.objects_tabs.count())]
    # studio.panels adds the tool cards as a tab of their own after these (the Tools list stays)
    from lithocam.studio import tool_grid_ui
    extra = [tool_grid_ui.TAB_TITLE] if "tool_grid_ui" in w.attached_panels else []
    assert tabs == ["Operations", "Tools", "Model", "Select", "Cell setup"] + extra   # the Cell setup page (2026-12-06)
    w.objects_tabs.setCurrentWidget(m.panel)
    m.panel.new_stack("box")
    assert w.station.part_model["source"]["kind"] == "box" and m._timer.isActive()
    assert w.props.step.spec.label == "Box"                     # the row's parameters are in Properties
    w.props._set("size", "400,300,200")                         # as typing in the Size field
    _settle(qapp, w)
    assert m.error is None and w.part[0].shape == (12, 3, 3) and w.station.part_path == ""
    assert w.station.stock["xmax"] == 405.0 and "400.0 x 300.0 x 200.0 mm" in m.panel.status.text()
    assert "Units: mm" in m.panel.report.toPlainText()

    m.panel.add_modifier("boolean")
    assert m.panel.list.currentRow() == 1 and w.props.step.spec.id == "boolean"
    _settle(qapp, w)                                            # no second body yet: an error, the part stays
    assert "no second body" in m.error and "part was not changed" in m.panel.status.text()
    assert w.part[0].shape == (12, 3, 3)
    w.props._set("op", "difference")
    w.props.step.params["operand"] = {"source": {"kind": "cylinder", "params": {
        "radius": 60.0, "height": 220.0, "origin": "200,150,-10"}}, "modifiers": []}
    w.props.edited.emit()
    _settle(qapp, w)
    assert m.error is None and len(w.part[0]) == 336
    m.panel.add_modifier("cut_plane")
    w.props._set("offset", 180.0)
    m.panel.add_modifier("transform")
    assert [m.panel.list.item(i).text().split("  ")[0] for i in range(4)] == \
        ["Source: Box", "Boolean", "Cut by plane", "Transform"]
    m.panel.move_current(-1)                                    # reorder: transform before the cut
    assert [x["kind"] for x in w.station.part_model["modifiers"]] == ["boolean", "transform", "cut_plane"]
    m.panel.list.item(3).setCheckState(Qt.Unchecked)            # disable the cut
    _settle(qapp, w)
    assert w.part[0].reshape(-1, 3)[:, 2].max() == pytest.approx(200.0)
    m.panel.list.item(3).setCheckState(Qt.Checked)
    _settle(qapp, w)
    assert w.part[0].reshape(-1, 3)[:, 2].max() == pytest.approx(180.0)
    m.panel.list.setCurrentRow(2)
    m.panel.remove_current()
    _settle(qapp, w)
    assert [x["kind"] for x in w.station.part_model["modifiers"]] == ["boolean", "cut_plane"]
    assert m.result.report()["exact_faces"] and m.error is None


def test_evaluation_does_not_block_the_window_and_can_be_cancelled(qapp, studio, monkeypatch):
    from lithocam import modelstack as MS
    w, m = studio, studio.modeller
    _settle(qapp, w)
    before = w.part[0].copy()
    gate, started = threading.Event(), threading.Event()
    orig = MS.Evaluator._modifier

    def slow(self, mm, *a):
        started.set()
        gate.wait(20)
        return orig(self, mm, *a)
    monkeypatch.setattr(MS.Evaluator, "_modifier", slow)
    m.panel.list.setCurrentRow(2)
    w.objects_tabs.setCurrentWidget(m.panel)
    w._objects_tab()
    w.props._set("offset", 150.0)
    assert _pump(qapp, lambda: m.busy() and started.is_set())
    ticks = []
    for _ in range(20):                                         # the GUI thread keeps running while it evaluates
        qapp.processEvents()
        ticks.append(time.monotonic())
        time.sleep(0.005)
    assert m.busy() and ticks[-1] - ticks[0] < 2.0
    assert not m.panel.bar.isHidden() and m.panel.btn_cancel.isEnabled()
    m.cancel()
    gate.set()
    _settle(qapp, w)
    assert "cancelled" in m.panel.status.text() and np.array_equal(w.part[0], before)   # the part was not changed
    monkeypatch.setattr(MS.Evaluator, "_modifier", orig)
    w.props._set("offset", 180.0)
    _settle(qapp, w)
    assert m.error is None and w.part[0].reshape(-1, 3)[:, 2].max() == pytest.approx(180.0)


def test_select_tab_picks_edges_and_faces_with_filters_and_growth(qapp, studio):
    w, m = studio, studio.modeller
    s = m.select
    _settle(qapp, w)
    w.view.win.resize(900, 700)
    w._view("iso")
    assert m.detect("edges") is True
    _settle(qapp, w)
    assert m.es is not None and m.es.counts() == {"convex": 14} and len(m.es.groups) == 7
    segs, cols, tris, _ = m.overlay()
    assert len(segs) > 14 and len(tris) == 0                    # every chain is drawn
    m.set_pick_mode(True)
    assert w.view.win.on_click == m._clicked

    # a click on the middle of the top front edge picks that chain
    hit = m.click(*_pixel(w, (200.0, 0.0, 180.0)))
    assert hit is not None and hit.kind == "edge_chain" and m.picked == [hit.id]
    c = m.es.get(hit.id)
    assert c.kind == "convex" and c.extra.get("top_edge") and abs(c.length - 400.0) < 1e-6
    assert (m.overlay()[1] == np.array(model_ui.PICK_COLOUR)).all(axis=1).any()        # drawn in the pick colour
    m.grow("loop")                                              # the outline of the top face
    assert len(m.picked) == 4 and s.picks.count() == 4
    m.clear_picks()
    assert m.picked == []

    # filter by kind: with convex unticked nothing is offered
    s.kinds["convex"].setChecked(False)
    assert m.offered()["edge_chain"] == [] and m.click(*_pixel(w, (200.0, 0.0, 180.0))) is None
    s.kinds["convex"].setChecked(True)
    # filter by operation: the chamfer takes top edges only, so a vertical arris cannot be picked
    s.op.setCurrentIndex(s.op.findData("chamfer"))
    assert s.what.currentData() == "edge"
    assert m.click(*_pixel(w, (400.0, 0.0, 90.0))) is None
    assert m.click(*_pixel(w, (200.0, 0.0, 180.0))) is not None
    s.op.setCurrentIndex(0)
    assert m.click(*_pixel(w, (400.0, 0.0, 90.0))).kind == "edge_chain"
    m.clear_picks()

    # faces: a click on the top face away from the hole picks the planar top group; shift adds a second face
    s.what.setCurrentIndex(1)
    hit = m.click(*_pixel(w, (50.0, 50.0, 180.0)))
    g = m.es.group(hit.id)
    assert hit.kind == "face_group" and g.planar and g.normal[2] > 0.999 and m.pick_kind == "face_group"
    assert len(m.overlay()[2]) == len(g.faces)                  # the face is highlighted
    hit2 = m.click(*_pixel(w, (200.0, 0.0, 90.0)), add=True)
    assert hit2.id != hit.id and m.picked == [hit.id, hit2.id]
    s.planar.setChecked(True)
    assert all(m.es.group(i).planar for i in m.offered()["face_group"]) and len(m.offered()["face_group"]) == 6
    s.planar.setChecked(False)
    m.clear_picks()
    s.what.setCurrentIndex(0)
    m.set_pick_mode(False)
    assert w.view.win.on_click is None


def test_selection_from_an_operation_is_saved_shared_and_checked(qapp, studio):
    w, m = studio, studio.modeller
    s = m.select
    _settle(qapp, w)
    prog = w._current_program()
    prog.steps[:] = []
    w._rebuild_tree()
    w._add_step("chamfer")
    w._add_step("disc_cut")
    ch, dc = prog.steps[0], prog.steps[1]
    ch.params.update(tool="W19", width=2.0)
    dc.params.update(tool="S15")
    w.props.selections = []
    w.props.show_step(ch)
    btn = [b for b in w.props.findChildren(QPushButton) if b.text() == "Pick ..."]
    assert len(btn) == 1                                        # the operation's Properties has the button
    btn[0].click()
    assert m.target_step is ch and s.op.currentData() == "chamfer" and w.objects_tabs.currentWidget() is s
    assert m._picking and s.btn_use.isEnabled()
    _settle(qapp, w)
    hit = m.click(*_pixel(w, (200.0, 0.0, 180.0)))
    assert hit is not None
    m.grow("loop")
    assert m.save_selection("") is False and "name" in s.status.text()
    assert m.save_selection("top_rim") is True
    assert ch.params["selection"] == "top_rim" and ch.params["paths"].count(";") >= 3
    assert "top_rim" in w.station.selections and s.saved.count() == 1 and "ok" in s.saved.item(0).text()
    assert w.props.selections == ["top_rim"]

    # the same named selection drives a second operation (the disc saw outline)
    m.target_step = dc
    assert m.assign_to_step("top_rim") is True
    P = np.array([[float(v) for v in q.split(",")] for q in dc.params["outline"].split(";")])
    assert P.min(0).tolist() == [0, 0] and P.max(0).tolist() == [400, 300]

    # the stack changes so the part is another shape: the saved selection is flagged, Generate is refused
    m.set_pick_mode(False)
    w.station.part_model["modifiers"].append({"kind": "cut_plane", "params": {"normal": "1,0,0", "offset": 300.0},
                                               "enabled": True, "label": ""})
    m.panel.set_model(w.station.part_model)
    m.model_edited()
    _settle(qapp, w)
    assert m.status["top_rim"]["ok"] is False and "DOES NOT RESOLVE" in s.saved.item(0).text()
    assert "selection 'top_rim' does not resolve" in w.log.toPlainText()
    before = dict(dc.params)
    assert w._simulate() is False
    assert "Generate refused" in w.log.toPlainText() and w._gen_busy is None
    assert any("SELECTION" in w.issues.item(i).text() for i in range(w.issues.count()))
    assert dc.params == before                                  # nothing was refilled from a guess
    assert m.delete_selection("top_rim") is False and "is used by" in s.status.text()

    # back to the shape the selection was made on: it resolves again and Generate starts
    w.station.part_model["modifiers"].pop()
    m.panel.set_model(w.station.part_model)
    m.model_edited()
    _settle(qapp, w)
    assert m.status["top_rim"]["ok"] is True
    ch.params["paths"] = ""
    assert m.prepare_program(prog, lambda: None) == [] and ch.params["paths"].count(";") >= 3


def test_station_with_a_model_opens_and_evaluates(qapp, studio, tmp_path):
    from lithocam.studio import api
    s = api.Session("ur10e")
    mm = s.model("wedge", size="200,100,80")
    mm.add("transform", translate="10,0,0")
    mm.evaluate()
    s.select("ridge_side", where={"planar": True, "normal": [0, -1, 0]}, kind="face_group")
    f = s.save(tmp_path / "wedge.lcs.json")
    w, m = studio, studio.modeller
    w.open_station(f)
    _settle(qapp, w)
    assert m.error is None and m.panel.list.count() == 2 and len(w.part[0]) == 8
    assert w.part[0].reshape(-1, 3)[:, 0].min() == pytest.approx(10.0)
    assert m.status["ridge_side"]["ok"] is True and m.select.saved.count() == 1
    m.show_selection("ridge_side")
    _settle(qapp, w)
    assert m.pick_kind == "face_group" and len(m.picked) == 1 and len(m.overlay()[2]) > 0
    w._new()
    _settle(qapp, w)
    assert w.station.part_model is None and m.panel.list.count() == 0 and m.select.saved.count() == 0


def test_offscreen_guard_and_the_idle_start(tmp_path):
    from lithocam.studio import app as A
    env = {"QT_QPA_PLATFORM": "offscreen"}
    assert A.offscreen_guard(env, "win32") is True
    assert env["QT3D_RENDERER"] == "rhi" and env["QSG_RHI_BACKEND"] == "null"
    assert A.offscreen_guard({"QT_QPA_PLATFORM": "offscreen"}, "linux") is False
    assert A.offscreen_guard({}, "win32") is False                                   # on screen: nothing changes
    mine = {"QT_QPA_PLATFORM": "offscreen", "QT3D_RENDERER": "opengl"}
    assert A.offscreen_guard(mine, "win32") is False and mine["QT3D_RENDERER"] == "opengl"
    # the real start: the window is shown, the jog check builds its cell in its thread, the process idles and exits 0
    # (before the guard: an access violation in the Qt main loop within seconds on Windows)
    e = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    e.pop("QT3D_RENDERER", None)
    e.pop("QSG_RHI_BACKEND", None)
    r = subprocess.run([sys.executable, "-m", "lithocam.studio", "--idle-exit", "8"], env=e, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "access violation" not in r.stderr
