# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Studio Select and Model tabs, round 2, offscreen: the "Scan contours" detector, the repair row of a selection
that no longer resolves (its nearest candidate highlighted, "Use this" and "Pick again", nothing applied until the
click, a tie needs a choice, Generate refused meanwhile) and the ruled-face file a changing stack clears (shown in
Issues). One Studio for the module."""
import json
import os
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

from PySide6.QtWidgets import QApplication  # noqa: E402

from lithocam.studio import model_ui as UI  # noqa: E402
from lithocam.studio import program  # noqa: E402
from lithocam.studio import theme  # noqa: E402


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
    m = w.modeller
    assert _pump(app, lambda: not m._timer.isActive() and not m.busy() and not m._det_busy)
    app.processEvents()


def _stack(w, app, holes=("200,150,-10",), size="400,300,200", extra=()):
    """A box with through holes as the station's model stack, evaluated."""
    mods = [{"kind": "boolean", "enabled": True, "label": "", "params": {
        "op": "difference", "operand": {"source": {"kind": "cylinder", "params": {
            "radius": 60.0, "height": 220.0, "origin": o}}, "modifiers": []}}} for o in holes]
    from lithocam import modelstack as MS
    model = MS.validate({"source": {"kind": "box", "params": {"size": size}}, "modifiers": mods + list(extra)})
    w.station.part_model = model
    w.modeller.panel.set_model(model)
    w.modeller.model_edited()
    _settle(app, w)
    assert w.modeller.error is None


def _issues(w):
    return [w.issues.item(i).text() for i in range(w.issues.count())]


def test_scan_contours_detector_in_the_select_tab(qapp, studio):
    w, m = studio, studio.modeller
    s = m.select
    w._new()
    _settle(qapp, w)
    _stack(w, qapp)
    w.objects_tabs.setCurrentWidget(s)
    s.method.setCurrentIndex(s.method.findData("contours"))
    assert s.method.currentText() == "Scan contours" and not s.contour_box.isHidden()
    assert all(e.text() == "" for e in s.contour.values())             # nothing is prefilled: no default cell
    assert m.detect("contours") is False and "plane normal" in s.status.text()
    s.contour["normal"].setText("0,0,1")
    s.contour["origin"].setText("0,0,0")
    s.contour["spacing"].setText("50")
    assert s.contour_request() == {"normal": "0,0,1", "origin": "0,0,0", "spacing": "50", "coverage": None,
                                   "scan": "part"}
    assert m.detect("contours") is True
    _settle(qapp, w)
    assert m.es is not None and m.es.source == "scan mesh" and len(m.es.chains) == 6
    assert all(c.kind == "section" and c.closed for c in m.es.chains)
    assert "6 scan contours on 3 plane(s)" in s.status.text() and "sliced exactly" in s.status.text()
    segs, cols, _, _ = m.overlay()
    assert len(segs) > 6 and (np.abs(cols - np.array(theme.rgb(UI.KIND_TOKEN["section"]))).max(1) < 1e-9).any()
    # a section is picked, saved for the disc saw and resolves; it is detected again when the part changes
    s.op.setCurrentIndex(s.op.findData("disc_cut"))
    outer = max((c for c in m.es.chains if c.extra["offset_mm"] == 100.0), key=lambda c: c.length)
    assert outer.id in m.offered()["edge_chain"]
    m.toggle(outer.id)
    assert m.save_selection("mid_outline") is True
    assert w.station.selections["mid_outline"]["params"]["contour"]["spacing"] == 50.0
    assert m.status["mid_outline"]["ok"] is True
    s.op.setCurrentIndex(0)
    # a cloud file needs a cell and a coverage radius: the error names them, nothing is assumed
    s.contour["scan"].setText("no_such_scan.xyz")
    assert m.detect("contours") is True
    _settle(qapp, w)
    assert "scan file not found" in s.status.text()
    s.contour["scan"].setText("")
    s.contour["cell"].setText("finish")                                  # a tolerance stage gives the cell
    assert s.contour_request()["stage"] == "finish"
    m.delete_selection("mid_outline")
    m.clear_picks()


def test_unresolved_selection_offers_its_nearest_candidate_and_applies_it_only_on_click(qapp, studio):
    w, m = studio, studio.modeller
    s = m.select
    w._new()
    _settle(qapp, w)
    _stack(w, qapp)
    prog = w._current_program()
    prog.steps[:] = []
    w._rebuild_tree()
    w._add_step("chamfer")
    ch = prog.steps[0]
    ch.params.update(tool="W19", width=2.0)
    assert m.detect("edges") is True
    _settle(qapp, w)
    rim = next(c for c in m.es.chains if c.closed and c.extra.get("top_edge") and c.length < 500)
    s.op.setCurrentIndex(s.op.findData("chamfer"))
    m.toggle(rim.id)
    m.target_step = ch
    assert m.save_selection("rim") is True and ch.params["selection"] == "rim"
    s.op.setCurrentIndex(0)
    assert s.repair_box.isHidden() and m.repair_name == ""
    paths_before = ch.params["paths"]

    # the hole moves 3 mm: the rim is lost; its nearest candidate is offered and highlighted, not applied
    _stack(w, qapp, holes=("203,150,-10",))
    assert m.status["rim"]["ok"] is False and m.repair_name == "rim" and not s.repair_box.isHidden()
    assert len(s.repair_rows) == 1 and s.repair_rows[0][0] == rim.id
    cand = m.repair_candidates()[rim.id]
    assert cand and cand != rim.id and "moved 3 mm" in s.repair_rows[0][1].currentText()
    assert s.btn_repair_use.isEnabled() and s.btn_repair_pick.isEnabled()
    assert "Nothing is applied until you click" in s.repair_info.text()
    segs, cols, _, _ = m.overlay()
    n_cand = int((np.abs(cols - np.array(UI.CAND_COLOUR)).max(1) < 1e-9).sum())
    assert n_cand == len(m.es.get(cand).points)                           # the candidate is drawn in its colour
    assert (np.abs(cols - np.array(UI.LOST_COLOUR)).max(1) < 1e-9).sum() == 2    # where the lost rim was
    assert w.station.selections["rim"]["ids"] == [rim.id] and "repairs" not in w.station.selections["rim"]
    assert ch.params["paths"] == paths_before
    # Generate stays refused until it resolves; the Issues list names the step
    assert w._simulate() is False and "Generate refused" in w.log.toPlainText()
    assert w.station.selections["rim"]["ids"] == [rim.id]                 # still nothing applied
    w._model_issues_changed()
    assert any("[SELECTION]" in t and "step 1" in t and t.startswith("Error") for t in _issues(w))

    # "Use this": the user's click repairs it; the record keeps the old ids, the new ids and the distance
    s.btn_repair_use.click()
    rec = w.station.selections["rim"]
    assert rec["ids"] == [cand] and rec["repairs"][0]["old_ids"] == [rim.id]
    assert rec["repairs"][0]["replaced"][0]["moved_mm"] == pytest.approx(3.0, abs=1e-6)
    assert m.status["rim"]["ok"] is True and s.repair_box.isHidden() and m.repair_name == ""
    assert "Repaired 'rim'" in s.status.text() and "Repaired 'rim'" in w.log.toPlainText()
    assert not any("[SELECTION]" in t for t in _issues(w))
    assert m.prepare_program(prog, lambda: None) == []
    pts = np.array([[float(v) for v in q.split(",")] for q in ch.params["paths"].split(";")])
    assert np.abs(np.hypot(pts[:, 0] - 203.0, pts[:, 1] - 150.0) - 60.0).max() < 0.01


def test_two_equally_near_candidates_need_the_users_choice_and_pick_again(qapp, studio):
    w, m = studio, studio.modeller
    s = m.select
    rec0 = json.loads(json.dumps(w.station.selections["rim"]))
    old = rec0["ids"][0]
    # the hole becomes two, 100 mm either side: two candidates equally near
    _stack(w, qapp, holes=("103,150,-10", "303,150,-10"))
    assert m.status["rim"]["ok"] is False and m.status["rim"]["ambiguous"] == [old]
    lost, cb = s.repair_rows[0]
    assert lost == old and cb.currentData() is None and cb.itemText(0).startswith("(choose")
    assert not s.btn_repair_use.isEnabled()                               # no choice yet: nothing can be applied
    assert m.use_candidates() is False and "Choose a candidate" in s.status.text()
    assert w.station.selections["rim"] == rec0
    _, cols, _, _ = m.overlay()
    assert not (np.abs(cols - np.array(UI.CAND_COLOUR)).max(1) < 1e-9).any()     # none highlighted before a choice
    cb.setCurrentIndex(2)                                                 # the user chooses one of the two
    chosen = cb.currentData()
    assert chosen and s.btn_repair_use.isEnabled()
    _, cols, _, _ = m.overlay()
    assert (np.abs(cols - np.array(UI.CAND_COLOUR)).max(1) < 1e-9).any()
    assert w.station.selections["rim"] == rec0                            # choosing in the list applies nothing
    s.btn_repair_use.click()
    rec = w.station.selections["rim"]
    assert rec["ids"] == [chosen] and len(rec["repairs"]) == 2 and rec["repairs"][1]["ambiguous"] == [old]
    assert m.status["rim"]["ok"] is True

    # "Pick again": the selection is opened for a fresh pick under its name; nothing changes until Save
    _stack(w, qapp, holes=("200,150,-10",))
    assert m.repair_name == "rim" and not s.repair_box.isHidden()
    rec1 = json.loads(json.dumps(w.station.selections["rim"]))
    s.btn_repair_pick.click()
    assert m._picking and s.name.text() == "rim" and s.op.currentData() == "chamfer" and s.repair_box.isHidden()
    assert w.station.selections["rim"] == rec1
    new = next(c for c in m.es.chains if c.closed and c.extra.get("top_edge") and c.length < 500)
    m.picked, m.pick_kind = [], "edge_chain"
    m.toggle(new.id)
    assert m.save_selection("rim") is True and w.station.selections["rim"]["ids"] == [new.id]
    assert m.status["rim"]["ok"] is True
    m.set_pick_mode(False)
    s.op.setCurrentIndex(0)


def test_a_changing_stack_clears_the_ruled_path_and_issues_show_it(qapp, studio, tmp_path):
    w, m = studio, studio.modeller
    rj = tmp_path / "part_ruled.json"
    rj.write_text(json.dumps({"faces": [], "rules": {}, "scale": 1.0}), encoding="utf-8")
    w._new()
    _settle(qapp, w)
    w.station.ruled_path = str(rj)
    ident = {"kind": "transform", "params": {"translate": "0,0,0"}, "enabled": True, "label": ""}
    _stack(w, qapp, holes=(), extra=[ident])
    assert w.station.ruled_path == str(rj) and w.station.ruled_cleared is None     # no triangle changed: kept
    assert not any("RULED_STALE" in t for t in _issues(w))
    prog = w._current_program()
    prog.steps[:] = [program.Step("wire_ruled", {"faces": "all"})]
    w._rebuild_tree()
    cut = {"kind": "cut_plane", "params": {"normal": "0,0,1", "offset": 150.0}, "enabled": True, "label": ""}
    _stack(w, qapp, holes=(), extra=[cut])
    assert w.station.ruled_path == "" and w.station.ruled_cleared["path"] == str(rj)
    rows = [t for t in _issues(w) if "RULED_STALE" in t]
    assert len(rows) == 1 and rows[0].startswith("Error") and "step 1" in rows[0]
    assert "ruled faces must be recomputed for the modelled part" in rows[0]
    assert "ruled faces must be recomputed for the modelled part" in w.log.toPlainText()
    # the Issues tab is shown: the Problems panel when it stands in that tab's place (studio.problems_ui), with the row
    pp = getattr(w, "problems_panel", None)
    assert w.bottom_tabs.currentWidget() is (w.issues if pp is None else pp)
    if pp is not None:
        assert any("ruled faces must be recomputed for the modelled part" in (q.detail or "") and q.step == 0
                   for q in pp.problems)
    prog.steps[:] = []
    w._rebuild_tree()
    w._model_issues_changed()
    assert any(t.startswith("Warning") and "RULED_STALE" in t for t in _issues(w))   # no ruled step: a warning
    w._new()
    _settle(qapp, w)
