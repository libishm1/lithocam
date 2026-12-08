# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Studio steps draw_svg, draw_image, draw_text, dots_conformal and chisel (studio/draw_ops.py): expansion, the
process records (no spindle or water for a pen), posting with read-back, and the chisel's stock removal."""
import math

import numpy as np
import pytest

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401

try:
    from lithocam.studio import api, catalog, cam, draw_ops, process
    from lithocam.studio.core import lc
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

HOME = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]


def _stl(path, tris):
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["v"] = tris
    with open(path, "wb") as f:
        f.write(b"test".ljust(80, b" "))
        f.write(np.uint32(len(tris)).tobytes())
        f.write(rec.tobytes())


def _session(tmp_path, bump=8.0, effector="ur10e_pen_example"):
    y, x = np.mgrid[0:21, 0:31]
    H = bump * np.exp(-((x - 15) ** 2 + (y - 10) ** 2) / 40.0)
    p = tmp_path / "part.stl"
    _stl(p, cam.heightfield_tris(H, 300.0, 200.0, 40.0))
    s = api.Session(robot="ur10e")
    s.load_part(p, stock_margin=0.0)
    s.set_work_frame([0.45, -0.10, 0.0])
    tm = s._tool_map()
    tm["PEN1"] = draw_ops.pen_tool(lc)
    tm["CHP"] = draw_ops.chisel_tool(lc, "CHP", "point")
    tm["CHF"] = draw_ops.chisel_tool(lc, "CHF", "flat")
    s.station.spindle = effector
    return example_cable(s)


def test_catalogue_entries():
    for k in draw_ops.GENERATORS:
        assert k in catalog.BY_ID and k in cam.GENERATORS and k in catalog.NO_CUTTER_MODEL
    assert {s.id for s in catalog.steps_in("Drawing")} == {"draw_svg", "draw_image", "draw_text", "dots_conformal"}
    assert catalog.BY_ID["chisel"].category == "Stone"


def test_pen_text_and_svg_post_without_spindle(tmp_path):
    s = _session(tmp_path)
    # the pen holder's sizes entered as a user would (cell setup: EXAMPLE spindle sizes block a machine post, owner
    # decision 2026-12-06); the same numbers as the preset, labelled a TEST fixture
    from cable_example import FIXTURE_NOTE
    from lithocam.studio import spindles
    s.station.spindle = dict(spindles.to_dict(spindles.preset("ur10e_pen_example")), source=FIXTURE_NOTE)
    svgf = tmp_path / "d.svg"
    svgf.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="60mm" height="60mm" viewBox="0 0 60 60">'
                    '<circle cx="30" cy="30" r="25"/><path d="M5,30 L55,30"/></svg>', encoding="utf-8")
    p = s.program("Draw")
    p.add("set_tool", tool="PEN1")
    p.add("movej", joints=HOME)
    p.add("draw_text", tool="PEN1", text="LC", height_mm=30.0, x="150", y="100", feed=3000.0)
    p.add("draw_svg", tool="PEN1", file=str(svgf), width=60.0, x="80", y="100", feed=3000.0)
    r = s.simulate("Draw")
    assert r.ok, r.messages
    rep = draw_ops.REPORTS
    assert rep["draw_text"]["strokes"] >= 3 and rep["draw_text"]["off_chart_samples"] == 0
    assert rep["draw_svg"]["strokes"] == 2
    kinds = [x.kind for x in r.expansion.records]
    assert "spindle" not in kinds and "water" not in kinds
    assert any(x.kind == "comment" and str(x.data.get("text", "")).startswith("pen:") for x in r.expansion.records)
    txt = s.post("Draw", collisions=False, allow_no_collisions=True)                          # read-back of the joint targets is inside post()
    assert "movel" in txt or "movej" in txt


def test_dots_evenly_spaced_step(tmp_path):
    s = _session(tmp_path, bump=40.0)
    p = s.program("Dots")
    p.add("set_tool", tool="PEN1")
    p.add("movej", joints=HOME)
    p.add("dots_conformal", tool="PEN1", spacing=20.0, region="50,30,250,170", feed=2000.0)
    r = s.simulate("Dots")
    rep = draw_ops.REPORTS["dots_conformal"]
    assert rep["placed"] == rep["requested"] > 30
    assert abs(rep["nn_mean_mm"] - 20.0) < 0.2 * 20.0
    assert r.unreachable == 0


def test_chisel_removes_stock_stroke_by_stroke(tmp_path):
    s = _session(tmp_path, bump=0.0, effector="ur10e_chisel_example")
    p = s.program("Chisel")
    p.add("set_tool", tool="CHF")
    p.add("movej", joints=HOME)
    p.add("chisel", tool="CHF", region="100,60,200,140", stroke_length=20.0, spacing=25.0, gap=10.0, depth=1.5,
          feed=600.0)
    r = s.simulate("Chisel")
    assert r.ok, r.messages
    rep = draw_ops.REPORTS["chisel"]
    assert rep["strokes"] >= 4 and rep["chisel"] == "flat" and not rep["warning"]
    run = process.simulate_stock(s.station, s.robot, r.expansion, s._tool_map(), cell_mm=1.0, snapshots=1)
    assert all(c.kind == "chisel" for c in run.steps)
    # each stroke removes about width x depth x (length - ramp / 2) (lithocam.chisel)
    ramp = 1.5 / math.tan(math.radians(30.0))
    per = 20.0 * 1.5 * (20.0 - ramp / 2)
    assert abs(run.total_removed - rep["strokes"] * per) < 0.25 * rep["strokes"] * per
    assert any("air valve" in str(x.data.get("text", "")) for x in r.expansion.records if x.kind == "comment")
