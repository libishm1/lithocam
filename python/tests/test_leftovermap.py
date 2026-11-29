# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Leftover colour map (lithocam.leftovermap): the signed stock left on the part from a stock grid, the fixed bands
of the tolerance profile, the gouge error, the legend that states the stock cell and the sample spacing; through
the headless API (Session.stock_run, Session.leftover_map) and, offscreen, in the studio."""
import math
import os
import time

import numpy as np
import pytest

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401

from lithocam import leftovermap as LM
from lithocam.sdfstock import SdfStock
from lithocam.studio.tolerance import ToleranceProfile
from needs_core import needs_core  # noqa: E402


def box_tris(sx, sy, sz):
    V = np.array([[x, y, z] for z in (0, sz) for y in (0, sy) for x in (0, sx)], float)
    Q = [(0, 2, 3, 1), (0, 1, 5, 4), (1, 3, 7, 5), (3, 2, 6, 7), (2, 0, 4, 6), (4, 5, 7, 6)]
    F = np.array([t for a, b, c, d in Q for t in ((a, b, c), (a, c, d))], np.int64)
    return V[F]


def cut_block(cell=0.5):
    """Part: a 100 x 60 x 40 box. Stock: the same box 3 mm taller (3 mm left on the top, nothing on the sides),
    then a 6 mm ball run along x at z = 42: a groove 1 mm into the top of the part."""
    st = SdfStock.from_box([0, 0, 0], [100, 60, 43], cell, pad=4, band=8.0)
    st.cut_ball([-10, 30, 42], [110, 30, 42], 3.0)
    return st


def test_bands_come_from_the_tolerance_profile_only():
    T, bands = LM.stage_bands(None, "finish")
    sug = ToleranceProfile.suggested()
    assert T == sug.derive("finish")["T_mm"]
    assert [b.key for b in bands] == ["gouge", "within", "stock_semi", "stock_rough", "stock_above", "no_data"]
    edges = [bands[1].hi, bands[2].hi, bands[3].hi]
    assert edges == [sug.derive(s)["T_mm"] for s in ("finish", "semi", "rough")]       # every edge is a profile T
    assert bands[0].hi == -T and bands[0].rgb == LM.GOUGE_RGB and bands[0].rgb not in [b.rgb for b in bands[1:]]
    T, bands = LM.stage_bands(None, "rough")
    assert [b.key for b in bands] == ["gouge", "within", "stock_above", "no_data"]     # no coarser stage: no steps
    T, bands = LM.stage_bands(ToleranceProfile.uniform(0.5), "finish")
    assert T == 0.5 and [b.key for b in bands] == ["gouge", "within", "stock_above", "no_data"]
    with pytest.raises(LM.LeftoverError, match="there is no default"):
        LM.stage_bands(None, None)
    with pytest.raises(LM.LeftoverError, match="there is no default"):
        LM.leftover_map(cut_block(2.0), box_tris(100, 60, 40), "")


def test_signed_leftover_gouge_and_area_shares_on_a_known_block():
    st = cut_block(0.5)
    lm = LM.leftover_map(st, box_tris(100, 60, 40), "finish", sample_mm=2.0)
    s = lm.summary()
    assert s["units"] == "mm" and s["stock_cell_mm"] == 0.5 and s["T_mm"] == 0.3 and s["stage"] == "finish"
    assert s["sample_spacing_max_mm"] <= 2.0 and "split to sample_mm = 2 mm" in s["sample_from"]
    assert s["clamp_mm"] == 4.0 and not s["max_leftover_is_clamped"] and s["resolves_tolerance"] is False
    assert s["max_leftover_mm"] == pytest.approx(3.0, abs=0.1)            # the 3 mm left on the top
    assert s["max_gouge_mm"] == pytest.approx(1.0, abs=0.1)               # the groove, 1 mm into the part
    P, v = lm.tris.reshape(-1, 3), lm.values.reshape(-1)
    top = P[:, 2] == 40.0
    far = top & (np.abs(P[:, 1] - 30) > 8) & (P[:, 0] > 5) & (P[:, 0] < 95) & (P[:, 1] > 5) & (P[:, 1] < 55)
    assert np.abs(v[far] - 3.0).max() < 0.05                              # flat top away from the groove
    line = top & (np.abs(P[:, 1] - 30) < 1e-9) & (P[:, 0] > 5) & (P[:, 0] < 95)
    assert line.any() and np.abs(v[line] + 1.0).max() < 0.1               # the groove centre line: -1 mm
    side = (P[:, 0] == 0.0) & (P[:, 2] > 2) & (P[:, 2] < 38) & (P[:, 1] > 2) & (P[:, 1] < 58)
    assert np.abs(v[side]).max() < 0.05                                   # the sides were cut to size
    b = {x["key"]: x for x in s["bands"]}
    assert sum(x["area_share"] for x in s["bands"]) == pytest.approx(1.0, abs=1e-6)
    # the groove where it is deeper than T: a chord of the 3 mm ball at depth 0.3, about 4.6 mm wide over 100 mm
    chord = 2 * math.sqrt(9 - (3 - 0.7) ** 2)
    assert b["gouge"]["area_mm2"] == pytest.approx(chord * 100, rel=0.6) and b["gouge"]["samples"] > 0
    assert b["stock_above"]["area_share"] > 0.15 and b["within"]["area_share"] > 0.4 and b["no_data"]["samples"] == 0
    # the gouge is an error, with the numbers it was read at; the coarse cell is said, not hidden
    err = [i for i in s["issues"] if i["severity"] == "error"]
    assert len(err) == 1 and err[0]["code"] == "LEFTOVER_GOUGE" and err[0]["limit"] == 0.3
    assert "0.5 mm stock cell" in err[0]["message"] and err[0]["value"] == pytest.approx(1.0, abs=0.1)
    assert any(i["code"] == "LEFTOVER_CELL_COARSE" for i in s["issues"])
    leg = s["legend"]
    assert "stock cell 0.5 mm" in leg[1] and "samples every" in leg[1] and "clamped" in leg[1]
    assert leg[2].startswith("NOT A CHECK AT THIS STAGE") and any("gouge beyond" in t for t in leg)
    # colours: magenta exactly where the value is below -T, per corner
    C = lm.corner_colors().reshape(-1, 3)
    mag = (np.abs(C - np.array(LM.GOUGE_RGB)).max(1) < 1e-12)
    assert np.array_equal(mag, v < -0.3) and mag.any()
    # at the rough stage the same block has no gouge error (1 mm is inside +/- 2 mm) and the cell resolves it
    r = LM.leftover_map(st, box_tris(100, 60, 40), "rough", sample_mm=2.0).summary()
    assert [i for i in r["issues"] if i["severity"] == "error"] == [] and r["resolves_tolerance"] is True


def test_sampling_clamp_and_no_data_are_stated():
    tris = box_tris(100, 60, 40)
    st = SdfStock.from_box([0, 0, 0], [100, 60, 50], 2.0, pad=2)          # 10 mm left on top; clamp 3 cells = 6 mm
    lm = LM.leftover_map(st, tris, "rough")                               # the part's own 8 vertices
    s = lm.summary()
    assert s["samples"] == 36 and s["sample_from"] == "the part's own vertices"
    assert s["sample_spacing_max_mm"] == pytest.approx(math.hypot(100, 60))   # stated: far too coarse to read
    assert s["max_leftover_mm"] == pytest.approx(0.0, abs=1e-6)             # its corners all lie on the cut sides
    c = LM.leftover_map(st, tris, "rough", sample_mm=10.0).summary()
    assert c["max_leftover_is_clamped"] and c["max_leftover_mm"] == pytest.approx(6.0)    # 10 mm reads "at least 6"
    cb = {x["key"]: x for x in c["bands"]}
    assert cb["stock_clamped"]["area_share"] > 0.15 and "at least 6 mm" in cb["stock_clamped"]["label"]
    assert cb["stock_above"]["area_share"] < 0.05           # a clamped reading is never shown as a measured band
    fine = SdfStock.from_box([0, 0, 0], [100, 60, 43], 0.5, pad=4)        # clamp 1.5 mm, 3 mm left on top
    f = {x["key"]: x for x in LM.leftover_map(fine, tris, "rough", sample_mm=5.0).summary()["bands"]}
    assert f["stock_clamped"]["area_share"] > 0.15          # 3 mm > T 2 mm must not read as "within" at 1.5 clamped
    assert f["within"]["area_share"] < 0.8 and f["stock_above"]["samples"] == 0
    with pytest.raises(LM.LeftoverError, match="more than 100 triangles"):
        LM.leftover_map(st, tris, "rough", sample_mm=1.0, max_tris=100)
    R = LM.refine(tris, 10.0, 100000)
    assert np.linalg.norm(R - np.roll(R, -1, axis=1), axis=2).max() <= 10.0
    a = lambda T: 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum()   # noqa: E731
    assert a(R) == pytest.approx(a(tris))
    small = SdfStock.from_box([0, 0, 0], [50, 60, 40], 2.0, pad=2)        # the grid covers half the part only
    s2 = LM.leftover_map(small, tris, "rough", sample_mm=5.0).summary()
    assert s2["bands"][-1]["key"] == "no_data" and s2["bands"][-1]["samples"] > 0
    assert any(i["code"] == "LEFTOVER_NO_DATA" for i in s2["issues"])


# ---------------------------------------------------------------- headless API
@needs_core
def test_session_stock_run_and_leftover_map():
    pytest.importorskip("manifold3d")
    from lithocam.studio import api
    s = api.Session("ur10e")
    s.set_work_frame([0.45, -0.12, 0.0])
    m = s.model("box", size="240,160,60")
    m.evaluate()
    p = s.program("Main")
    p.add("raster", tool="S1", stepover=20.0, feed=600.0)
    with pytest.raises(api.ApiError, match="no stock run for program 'Main'"):
        s.leftover_map("Main", stage="rough")
    with pytest.raises(api.ApiError, match="needs cell_mm"):
        s.stock_run("Main")
    info = s.stock_run("Main", cell_mm=4.0)
    assert info["cell_mm"] == 4.0 and info["removed_mm3"] > 0
    with pytest.raises(api.ApiError, match="there is no default"):
        s.leftover_map("Main")
    out = s.leftover_map("Main", stage="rough", sample_mm=8.0)
    assert out["stock_cell_mm"] == 4.0 and out["units"] == "mm" and out["values"].shape == (len(out["triangles"]), 3)
    assert out["sample_spacing_max_mm"] <= 8.0 and out["resolves_tolerance"] is False     # 4 mm cell, T 2 mm
    assert sum(b["area_share"] for b in out["bands"]) == pytest.approx(1.0, abs=1e-6)
    assert out["max_leftover_mm"] is not None and out["max_gouge_mm"] is not None
    assert "stock cell 4 mm" in out["legend"][1]
    p.add("raster", tool="S1", stepover=30.0, feed=600.0)                 # the program changed: the run is stale
    with pytest.raises(api.ApiError, match="stale"):
        s.leftover_map("Main", stage="rough")


# ---------------------------------------------------------------- the post gate
def test_post_gate_verdicts():
    tris = box_tris(100, 60, 40)
    assert LM.post_gate(None) == {"status": "none", "blocks": False, "message": "no leftover check was run"}
    fine = LM.post_gate(LM.leftover_map(cut_block(0.25), tris, "finish", sample_mm=2.0))     # cell 0.25 <= T 0.3
    assert fine["status"] == "blocked" and fine["blocks"] and fine["cell_mm"] == 0.25
    assert fine["depth_mm"] == pytest.approx(1.0, abs=0.1) and fine["limit_mm"] == 0.3
    for word in ("not posted", "1.0", "mm2", "0.25 mm stock cell", "limit 0.3 mm"):
        assert word in fine["message"], word
    coarse = LM.post_gate(LM.leftover_map(cut_block(0.5), tris, "finish", sample_mm=2.0))    # cell 0.5 > T 0.3
    assert coarse["status"] == "not_a_check" and not coarse["blocks"]
    assert "no leftover check was run" in coarse["message"] and "coarser than the tolerance" in coarse["message"]
    assert "cannot confirm" in coarse["message"]
    ok = LM.post_gate(LM.leftover_map(cut_block(0.5), tris, "rough", sample_mm=2.0))         # 1 mm inside +/- 2 mm
    assert ok["status"] == "passed" and not ok["blocks"] and "stock cell 0.5 mm" in ok["message"]


@needs_core
def test_session_post_is_refused_by_a_leftover_gouge_and_says_when_nothing_was_checked():
    pytest.importorskip("manifold3d")
    from lithocam.studio import api
    s = api.Session("ur10e")
    example_cable(s)        # EXAMPLE cable data (tests/cable_example.py)
    s.set_work_frame([0.45, -0.12, 0.0])
    s.model("box", size="240,160,60").evaluate()
    home = [math.degrees(v) for v in api.program.HOME["ur10e"]]
    p = s.program("Main")
    p.add("set_tool", tool="S1")
    p.add("movej", joints=home)
    p.add("raster", tool="S1", stepover=20.0, feed=600.0)
    p.add("movej", joints=home)
    kw = dict(collisions=False, allow_no_collisions=True)
    # 1. no stock run: this gate does not block; the result states that nothing was checked
    assert s.post("Main", **kw).strip()
    assert s.last_leftover_check == {"status": "none", "blocks": False, "message": "no leftover check was run"}
    assert s.leftover_check("Main")["status"] == "none"
    # 2. a stock run but no map: still no check
    s.stock_run("Main", cell_mm=2.0)
    assert s.post("Main", **kw).strip() and s.last_leftover_check["status"] == "none"
    # 3. a map that resolves the tolerance (2 mm cell, rough T 2 mm) without a gouge beyond it: passes, said
    out = s.leftover_map("Main", stage="rough", sample_mm=4.0)
    assert out["resolves_tolerance"] and out["post_gate"]["status"] == "passed", out["issues"]
    assert s.post("Main", **kw).strip() and "leftover check passed" in s.last_leftover_check["message"]
    # 4. the stock of that run gets a groove 5 mm into the part: the map shows a gouge beyond 2 mm, post is refused
    s._stock["run"].stock.cut_ball([-20.0, 80.0, 60.0], [260.0, 80.0, 60.0], 5.0)
    out = s.leftover_map("Main", stage="rough", sample_mm=4.0)
    assert out["post_gate"]["status"] == "blocked" and 3.0 < out["max_gouge_mm"] <= 5.5   # a 5 mm groove read on a 2 mm cell (4.0)
    with pytest.raises(api.ApiError) as e:
        s.post("Main", **kw)
    msg = str(e.value)
    assert "not posted: gouge beyond the rough tolerance" in msg and "into the part (limit 2 mm)" in msg
    assert "mm2" in msg and "read on a 2 mm stock cell" in msg and "tolerance is not widened" in msg
    assert s.last_leftover_check["blocks"] and s.leftover_check("Main")["status"] == "blocked"
    with pytest.raises(api.ApiError, match="gouge beyond the rough tolerance"):       # no flag overrides it
        s.post("Main", allow_unreachable=True, allow_unsplit=True, **kw)
    # 5. the same gouge read at the finish stage: the 2 mm cell is coarser than T 0.3 mm, so it is not a check and
    #    does not block; the result says so
    out = s.leftover_map("Main", stage="finish", sample_mm=4.0)
    assert not out["resolves_tolerance"] and out["post_gate"]["status"] == "not_a_check"
    assert s.post("Main", **kw).strip()
    chk = s.last_leftover_check
    assert chk["status"] == "not_a_check" and "no leftover check was run" in chk["message"]
    assert "coarser than the tolerance" in chk["message"] and "cannot confirm" in chk["message"]
    # 6. the program changes: the blocked map of the old plan is stale and does not count, either way
    s.leftover_map("Main", stage="rough", sample_mm=4.0)
    assert s.leftover_check("Main")["status"] == "blocked"
    p.add("movej", joints=home)
    assert s.post("Main", **kw).strip()
    chk = s.last_leftover_check
    assert chk["status"] == "none" and "no leftover check was run" in chk["message"] and "stale" in chk["message"]


# ---------------------------------------------------------------- studio, offscreen
def test_studio_leftover_map_overlay_legend_and_issue():
    pytest.importorskip("PySide6")
    pytest.importorskip("manifold3d")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from lithocam.studio.core import lc  # noqa: F401
    except ImportError:
        pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE")
    from PySide6.QtWidgets import QApplication
    from lithocam.studio import app as A
    from lithocam.studio import cam
    from lithocam.studio.process import StockRun
    A.offscreen_guard()
    app = QApplication.instance() or QApplication([])
    w = A.Studio()
    try:
        w.robot_panel.jog_check.setChecked(False)
        assert [w.leftover_box.itemData(i) for i in range(w.leftover_box.count())] == \
            ["", "rough", "semi", "finish", "detail"] and w.leftover_box.currentData() == ""     # none preselected
        tris = box_tris(100, 60, 40)
        w.part_tris, w.part = tris, (tris, cam.trimesh(tris))
        # no stock run: a clear message, no map
        w.leftover_box.setCurrentIndex(w.leftover_box.findData("finish"))
        assert w.leftover is None and w.leftover_overlay() is None
        assert "no stock run" in w.leftover_legend.text() and "no stock run exists" in w.log.toPlainText()
        # a stock run comes in (the cut block of the tests above; the studio gets it from its stock worker)
        st = cut_block(1.0)
        V, F = st.mesh()
        w.stock_run = StockRun([(-1, np.asarray(V, float), np.asarray(F))], [st.volume()], [], np.zeros(0), 0.0, st,
                               st.volume(), st.cell, 0.0)
        assert w._leftover_changed() is True
        lm = w.leftover
        assert lm is not None and lm.stage == "finish" and lm.sample_max_mm <= 1.0     # sampled at the stock cell
        T, C = w.leftover_overlay()
        assert T.shape == C.shape and len(w.view._ents["leftover"]) == 1
        assert (np.abs(C.reshape(-1, 3) - np.array(LM.GOUGE_RGB)).max(1) < 1e-12).any()   # the groove is magenta
        leg = w.leftover_legend.text()
        assert "stock cell 1 mm" in leg and "samples every" in leg and "gouge beyond the finish tolerance" in leg
        assert "NOT A CHECK AT THIS STAGE" in leg and "rgb(255,0,255)" in leg
        rows = [w.issues.item(i).text() for i in range(w.issues.count())]
        assert any(t.startswith("Error") and "[LEFTOVER_GOUGE]" in t for t in rows)
        assert any(t.startswith("Warning") and "[LEFTOVER_CELL_COARSE]" in t for t in rows)
        # the Issues tab is shown: the Problems panel when it stands in that tab's place (studio.problems_ui)
        pp = getattr(w, "problems_panel", None)
        assert w.bottom_tabs.currentWidget() is (w.issues if pp is None else pp)
        if pp is not None:
            assert any(q.kind == "gouge" or q.numbers.get("code") == "LEFTOVER_GOUGE" for q in pp.problems)
        # another stage: other bands; rough has no gouge error on this block
        w.leftover_box.setCurrentIndex(w.leftover_box.findData("rough"))
        assert w.leftover.stage == "rough"
        assert not any("[LEFTOVER_GOUGE]" in w.issues.item(i).text() for i in range(w.issues.count()))
        # off: the map and its rows go
        w.leftover_box.setCurrentIndex(0)
        assert w.leftover is None and w.view._ents["leftover"] == []
        assert not any("LEFTOVER" in w.issues.item(i).text() for i in range(w.issues.count()))
        # Post is refused while the map on screen shows a gouge beyond the tolerance (cell 0.25 resolves T 0.3)
        import types
        from lithocam.studio import program
        fine = cut_block(0.25)
        Vf, Ff = fine.mesh()
        w.stock_run = StockRun([(-1, np.asarray(Vf, float), np.asarray(Ff))], [fine.volume()], [], np.zeros(0), 0.0,
                               fine, fine.volume(), fine.cell, 0.0)
        w.leftover_box.setCurrentIndex(w.leftover_box.findData("finish"))
        assert w.leftover is not None and w.leftover.resolves_tolerance
        prog = w._current_program()
        w._expanded_prog = prog
        w.expansion = types.SimpleNamespace(origin="", key=program.station_key(w.station, prog, False),
                                            collisions=False, has_errors=False, issues=[], records=[], unreachable=0)
        w.output.setPlainText("")
        w._post(show_only=True)
        assert w.leftover_check["status"] == "blocked"
        assert "Not posted: gouge beyond the finish tolerance" in w.log.toPlainText()
        assert "0.25 mm stock cell" in w.output.toPlainText() and w.output.toPlainText().startswith("; not posted")
        assert w.bottom_tabs.currentWidget() is (w.issues if pp is None else pp)
        w.expansion = None
        w.leftover_box.setCurrentIndex(0)
        # a cleared stock run takes the map with it
        w.leftover_box.setCurrentIndex(w.leftover_box.findData("semi"))
        assert w.leftover is not None
        w._clear_stock()
        assert w.leftover is None and "stock run was cleared" in w.leftover_legend.text()
    finally:
        w.leftover_box.setCurrentIndex(0)
        t0 = time.monotonic()
        while w.modeller.busy() and time.monotonic() - t0 < 10:
            app.processEvents()
        w.close()
