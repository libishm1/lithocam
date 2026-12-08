# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Tool grid and operation cards (studio/tool_grid_ui.py, studio/op_cards_ui.py), offscreen: every shipped tool
draws a card and the drawn sizes equal the data; the filters; the reasons on greyed tools and operations against
the conditions the studio enforces; the drag data against the palette's; attach on the real main window."""
import math
import os
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from PySide6.QtCore import QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "examples" / "data"
STATIONS = REPO / "examples" / "studio"
TOOL_FILES = ("saw_tools.csv", "statue_tools.csv", "temple_relief_tools.csv")
K = lc.ToolKind


@pytest.fixture(scope="module")
def qapp():
    from lithocam.studio import app as A
    A.offscreen_guard()
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def studio(qapp):
    from lithocam.studio import app as A
    w = A.Studio()
    w.batch = True                                   # a failed open logs instead of opening a dialog
    w.robot_panel.jog_check.setChecked(False)
    yield w
    w.close()


def _lib(name):
    return list(lc.read_tool_library(str(DATA / name)).tools)


def _all_tools():
    out = []
    for f in TOOL_FILES:
        out += [(f, t) for t in _lib(f)]
    out += [("stone library", t) for t in lc.stone_tool_library().tools]
    out += [("wood library", t) for t in lc.wood_tool_library().tools]
    return out


def _tool(name, tid):
    return next(t for t in _lib(name) if t.id == tid)


def _station(**kw):
    from lithocam.studio import program
    st = program.Station()
    for k, v in kw.items():
        setattr(st, k, v)
    return st


def _step(kind, **params):
    from lithocam.studio import catalog, program
    return program.Step(kind, dict(catalog.default_params(catalog.BY_ID[kind]), **params))


def _codes(badges):
    return {b.code for b in badges}


def _op_card(cards, op_id):
    """The operation card of `op_id` on the main window. With the one Operations grid (studio.left_ui, attached by
    studio.panels) the cards live in that grid: its group is shown first, without search or the "Fits this part"
    filter. Without it they live in the Operation cards tab (op_cards_ui.OpCards)."""
    from lithocam.studio import catalog, op_cards_ui as O
    if isinstance(cards, O.OpCards):
        return cards.cards[op_id]
    cards.search.setText("")
    cards.fits_box.setChecked(False)
    cards.set_category(next(c for c, _ in catalog.CATEGORIES if any(s.id == op_id for s in catalog.steps_in(c))))
    return next(c for c in cards.grid_widget.findChildren(O.OpCard) if c.spec.id == op_id)


# ---------------------------------------------------------------- the picture
def test_every_shipped_tool_draws_and_matches_its_data(qapp):
    from lithocam.studio import tool_grid_ui as G
    tools = _all_tools()
    assert len(tools) > 80
    for where, t in tools:
        shape = G.tool_shape(t)
        img, lay = G.render_tool(t)
        assert not img.isNull(), (where, t.id)
        card = G.ToolCard(t, [])
        assert not card.grab().isNull(), (where, t.id)
        D = float(t.diameter)
        if D <= 0:
            assert shape.view == "none" and not lay.parts, (where, t.id)
            continue
        sc = lay.scale
        assert sc > 0, (where, t.id)
        mm = {k: v / sc for k, v in lay.spans.items()}
        tol = 1e-6 * max(D, 1.0)
        if shape.view in ("disc", "wire"):
            assert abs(mm["diameter_drawn"] - D) < tol, (where, t.id)
        else:
            widest = 2 * max(r for r, _ in shape.outline)
            assert abs(mm["diameter_drawn"] - widest) < tol, (where, t.id)
            assert widest <= D + tol, (where, t.id)
            if t.kind in (K.FlatEndMill, K.BullNoseMill, K.FaceMill, K.CoreDrill) or \
                    (t.kind == K.BallEndMill and shape.cut_length >= D / 2):
                assert abs(widest - D) < tol, (where, t.id)       # these reach their full diameter
        fl, so = float(t.flute_length), float(t.stickout)
        if shape.view == "side" and fl > 0:
            assert abs(mm["cut_length"] - (min(fl, so) if so > 0 else fl)) < 1e-6 * max(fl, 1), (where, t.id)
        if shape.view == "side" and so > 0:
            assert abs(mm["stickout"] - so) < 1e-6 * so, (where, t.id)
            assert abs(shape.height - max(so, shape.cut_length) -
                       (float(t.holder_length) if shape.holder else 0.0)) < 1e-9, (where, t.id)
        if "shank_diameter" in mm:
            assert abs(mm["shank_diameter"] - float(t.shank_diameter)) < tol, (where, t.id)
        if "kerf" in mm:
            assert abs(mm["kerf"] - (float(t.kerf) or float(t.segment_height))) < 1e-6, (where, t.id)
        if "bore_diameter" in mm:
            assert abs(mm["bore_diameter"] - float(t.bore_diameter)) < tol, (where, t.id)
        if "holder_diameter" in mm:
            assert abs(mm["holder_diameter"] - float(t.holder_diameter)) < tol, (where, t.id)
            assert abs(mm["holder_length"] - float(t.holder_length)) < tol, (where, t.id)
        # the scale bar is a round length at the drawing's scale, and the drawing stays inside the picture
        assert abs(lay.bar.width() / sc - lay.bar_mm) < 1e-9
        assert lay.bar_mm in [m * 10.0 ** e for e in range(-1, 5) for m in (1, 2, 5)]
        box = QRectF(0, 0, img.width(), img.height())
        for name, path, *_ in lay.parts:
            if name != "collet":
                r = path.boundingRect()
                inside = min(r.left(), r.top()) >= 0 and r.right() <= box.width() and r.bottom() <= box.height()
                assert inside, (where, t.id, name)


def test_the_painted_pixels_have_the_tool_diameter(qapp):
    """Measure, in the rendered picture, the distance between the two outline strokes of a D12 end mill across
    its flutes."""
    from lithocam.studio import tool_grid_ui as G
    from PySide6.QtGui import QPalette
    t = _tool("temple_relief_tools.csv", "R12")           # D 12, flute 30, shank 12, stickout 45
    img, lay = G.render_tool(t, 320, 248)
    y = int(round(lay.tip_y - 15.0 * lay.scale))          # the middle of the flutes
    want = qapp.palette().color(QPalette.Text)
    dark = [x for x in range(img.width())
            if sum(abs(a - b) for a, b in zip(img.pixelColor(x, y).getRgb()[:3], want.getRgb()[:3])) < 150]
    assert dark and abs((dark[-1] - dark[0]) - 12.0 * lay.scale) <= 3.0
    assert abs((dark[-1] + dark[0]) / 2.0 - lay.axis_x) <= 1.5       # centred on the axis
    assert abs(lay.spans["stickout"] / lay.scale - 45.0) < 1e-6
    assert abs(lay.spans["cut_length"] / lay.scale - 30.0) < 1e-6


def test_profiles_follow_the_tool_kind(qapp):
    from lithocam.studio import tool_grid_ui as G
    ball = G.tool_shape(_tool("statue_tools.csv", "B16"))
    for r, z in ball.outline[:14]:                         # the tip is a half circle of the tool radius
        assert abs(math.hypot(r, z - 8.0) - 8.0) < 1e-9
    assert ball.outline[-1] == (8.0, 40.0)
    bull = G.tool_shape(_tool("statue_tools.csv", "BN16"))  # corner radius 3
    assert bull.outline[1] == (5.0, 0.0) and abs(bull.outline[-2][0] - 8.0) < 1e-9 and abs(bull.outline[-2][1] - 3.0) < 1e-9
    tb = G.tool_shape(_tool("statue_tools.csv", "TB2"))     # tip radius 1, 5 deg side, D 6, flute 30
    r0, z0 = tb.outline[13]
    r1, z1 = tb.outline[14]
    assert abs(math.hypot(r0, z0 - 1.0) - 1.0) < 1e-9
    assert abs((r1 - r0) / (z1 - z0) - math.tan(math.radians(5.0))) < 1e-9
    assert tb.outline[-1] == (3.0, 30.0)
    v = G.tool_shape(_tool("statue_tools.csv", "V30"))      # 30 deg included, tip flat 0.2, D 6
    assert v.outline[1] == (0.1, 0.0)
    assert abs((v.outline[2][0] - 0.1) / v.outline[2][1] - math.tan(math.radians(15.0))) < 1e-9
    saw = G.tool_shape(_tool("saw_tools.csv", "SAW350"))
    assert saw.view == "disc" and saw.diameter == 350 and abs(saw.kerf - 3.2) < 1e-9 and saw.bore == 50
    assert G.tool_shape(_tool("statue_tools.csv", "WIRE7")).view == "wire"
    s1 = G.tool_shape(_tool("temple_relief_tools.csv", "S1"))     # no stickout, no shank in the data
    assert s1.shank is None and s1.reach == 0 and any("reach" in n.lower() for n in s1.notes)
    lines = G.tool_lines(_tool("temple_relief_tools.csv", "B8"))
    assert "D 8 mm" in lines["size"] and "Reach 40 mm" in lines["size"] and "Flute 20 mm" in lines["more"]
    assert "Reach not stated" in G.tool_lines(_tool("temple_relief_tools.csv", "S1"))["size"]


# ---------------------------------------------------------------- filters, sort, selection
def test_grid_filters_search_and_sort(qapp):
    from lithocam.studio import tool_grid_ui as G
    tools = _lib("statue_tools.csv") + _lib("saw_tools.csv")
    grid = G.ToolGrid()
    grid.set_tools(tools, G.Context(_station(), {t.id: t for t in tools}))
    ids = lambda: [t.id for t in grid.visible()]  # noqa: E731
    assert len(ids()) == len(tools) and len(grid.cards) == len(tools)
    grid.op.setCurrentIndex(grid.op.findData("disc_cut"))
    assert ids() == ["SAW350", "SAW125"]
    grid.op.setCurrentIndex(0)
    grid.search.setText("tapered long")
    assert set(ids()) == {"TB2L", "TB1L"}
    grid.search.setText("")
    grid.dmin.setValue(5.0)
    grid.dmax.setValue(7.0)
    assert set(ids()) == {t.id for t in tools if 5.0 <= t.diameter <= 7.0} and "B6" in ids() and "R20" not in ids()
    grid.dmin.setValue(0.0)
    grid.dmax.setValue(0.0)
    grid.material.setCurrentIndex(grid.material.findData("cut:diamond"))
    assert len(ids()) == len(tools)
    grid.material.setCurrentIndex(grid.material.findData("domain:wood"))
    assert all(lc.tool_kind_domain(t.kind) in ("wood", "both") for t in grid.visible())
    grid.material.setCurrentIndex(0)
    grid.sort.setCurrentIndex(grid.sort.findData("d_up"))
    d = [t.diameter for t in grid.visible()]
    assert d == sorted(d)
    grid.sort.setCurrentIndex(grid.sort.findData("d_down"))
    d = [t.diameter for t in grid.visible()]
    assert d == sorted(d, reverse=True)
    # a selected step: the unfit tools are greyed, and can be hidden or sorted last
    grid.set_tools(tools, G.Context(_station(), {t.id: t for t in tools}, _step("pencil")))
    grid.sort.setCurrentIndex(grid.sort.findData("usable"))
    flags = [grid.cards[t.id].usable() for t in grid.visible()]
    assert flags == sorted(flags, reverse=True) and True in flags and False in flags
    # "Fits this step": the blocked tools are hidden and counted; off, they stay visible with their reason
    grid.fits.setChecked(True)
    assert ids() and all(t.kind == K.BallEndMill for t in grid.visible())
    assert len(grid.hidden_blocked()) == len(tools) - len(ids()) > 0
    assert "{} hidden: they do not fit this step.".format(len(tools) - len(ids())) in grid.count_label.text()
    grid.fits.setChecked(False)
    assert len(ids()) == len(tools) and "hidden" not in grid.count_label.text() and not grid.hidden_blocked()
    assert not grid.cards["R20"].usable() and grid.cards["R20"].isVisibleTo(grid)
    grid.select("B6")
    assert grid.current().id == "B6" and grid.cards["B6"].selected and not grid.cards["B12"].selected


# ---------------------------------------------------------------- reasons on tools
def test_wrong_type_is_what_the_library_refuses(qapp, studio):
    """Case 1: a tool whose kind does not serve the step's family. The badge is there exactly when the studio's own
    'use for selected step' leaves the step alone."""
    from lithocam.studio import tool_grid_ui as G
    studio.open_station(str(STATIONS / "temple_relief_ur10e.lcs.json"))
    studio.tool_lib = list(studio.tool_lib) + _lib("saw_tools.csv")
    studio._tools_changed()
    prog = studio.station.programs[0]
    step = next(s for s in prog.steps if s.kind == "steep_shallow")
    studio._rebuild_tree(select=step)
    assert studio.current_step() is step
    ctx = G.Context.of_window(studio)
    for t in studio.tool_lib:
        before = step.params.get("tool")
        step.params["tool"] = "none-yet"
        studio._assign_tool(t.id)
        took = step.params["tool"] == t.id
        step.params["tool"] = before
        assert ("WRONG_TYPE" in _codes(G.tool_issues(t, ctx))) == (not took), t.id
    saw = next(t for t in studio.tool_lib if t.id == "SAW350")
    b = [x for x in G.tool_issues(saw, ctx) if x.code == "WRONG_TYPE"][0]
    assert b.level == "block" and b.text.startswith("Not for this step")


def test_kind_rules_are_what_the_generators_raise(qapp):
    """Case 2: pencil, the adaptive raster and 5-axis surfacing take a ball end mill; flat lands a flat or bull
    end mill; a chamfer a tool with a tip angle. The generators raise the same."""
    from lithocam.studio import cam, ops, tool_grid_ui as G
    tools = _lib("statue_tools.csv")
    by = {t.id: t for t in tools}
    st = _station()
    flat, ball, vee = by["R20"], by["B12"], by["V30"]
    for kind in ("pencil", "adaptive_raster", "surfacing5"):
        gen = cam.GENERATORS[kind]
        ctx = G.Context(st, by, _step(kind))
        assert "WRONG_KIND" in _codes(G.tool_issues(flat, ctx)) and not G.usable(G.tool_issues(flat, ctx))
        assert G.usable(G.tool_issues(ball, ctx))
        with pytest.raises(ValueError, match="ball-end mill"):
            gen(None, None, flat, {"zmax": 0.0}, **({"scallop": 0.2} if kind == "adaptive_raster" else {}))
    ctx = G.Context(st, by, _step("flat_land"))
    assert "WRONG_KIND" in _codes(G.tool_issues(ball, ctx)) and G.usable(G.tool_issues(flat, ctx))
    with pytest.raises(ValueError, match="flat or bull end mill"):
        cam.GENERATORS["flat_land"](None, None, ball, {"zmax": 0.0})
    ctx = G.Context(st, by, _step("chamfer", width=1.0))
    assert G.usable(G.tool_issues(vee, ctx))
    with pytest.raises(ValueError, match="tip angle"):
        ops._cone(flat, "chamfer")
    # a disc step: the saw needs a diameter and a kerf (program._disc_step)
    saw = _tool("saw_tools.csv", "SAW350")
    assert G.usable(G.tool_issues(saw, G.Context(st, {saw.id: saw}, _step("disc_cut"))))
    bare = lc.Tool()
    bare.id, bare.kind, bare.diameter = "X", K.DiscSaw, 300.0
    assert "NO_KERF" in _codes(G.tool_issues(bare, G.Context(st, {"X": bare}, _step("disc_cut"))))


def test_no_cutting_data_is_the_studios_no_feed(qapp, studio):
    """Case 3: the badge 'no cutting data for the station material' is there exactly when the studio marks a step
    with that tool and no feed of its own as 'no feed'."""
    from lithocam.studio import tool_grid_ui as G
    studio.open_station(str(STATIONS / "temple_relief_ur10e.lcs.json"))
    studio.tool_lib = list(studio.tool_lib) + list(lc.stone_tool_library().tools)
    studio._tools_changed()
    step = next(s for s in studio.station.programs[0].steps if s.kind == "rough_plane")
    keep = dict(step.params)
    step.params["feed"] = 0.0
    studio._rebuild_tree(select=step)
    ctx = G.Context.of_window(studio)
    seen = set()
    for t in studio.tool_lib:
        badges = G.tool_issues(t, ctx)
        if not G.usable(badges):
            continue
        step.params["tool"] = t.id
        missing = bool(studio._feed_missing(step))
        seen.add(missing)
        assert ("NO_CUTTING_DATA" in _codes(badges)) == missing, t.id
    assert True in seen
    step.params.update(keep)
    step.params["feed"] = 600.0                      # the step has its own feed: nothing is missing
    ctx = G.Context.of_window(studio)
    assert all("NO_CUTTING_DATA" not in _codes(G.tool_issues(t, ctx)) for t in studio.tool_lib)
    step.params.clear()
    step.params.update(keep)


def test_reach_against_the_depth_of_the_region(qapp):
    """Case 4: geometry. A stated reach shorter than the depth from the stock top to the lowest point of the part
    inside the step's boundary gets a badge; a tool without a stated reach gets none (nothing is assumed)."""
    from lithocam.studio import tool_grid_ui as G
    tools = _lib("temple_relief_tools.csv")
    by = {t.id: t for t in tools}
    # a block 100 x 100 x 60 with a pit down to z = 10 in the corner x, y < 20; elsewhere the top is at z = 50
    tris = np.array([[[0, 0, 10], [20, 0, 10], [0, 20, 10]], [[30, 30, 50], [100, 30, 50], [30, 100, 50]],
                     [[100, 100, 50], [100, 30, 50], [30, 100, 50]]], dtype=float)
    st = _station(stock={"xmin": 0, "xmax": 100, "ymin": 0, "ymax": 100, "zmin": 0, "zmax": 60})
    st.programs[0].steps = [_step("raster")]
    ctx = G.Context(st, by, st.programs[0].steps[0], tris)
    assert G.region_depth(ctx) == (50.0, "part depth")
    reach = {t.id: G.tool_reach(t, st) for t in tools}
    assert reach == {"S1": 0.0, "R12": 45.0, "B8": 40.0, "B6": 35.0, "B3": 25.0}
    for t in tools:
        assert ("REACH" in _codes(G.tool_issues(t, ctx))) == (0 < reach[t.id] < 50.0), t.id
    b = [x for x in G.tool_issues(by["B3"], ctx) if x.code == "REACH"][0]
    assert b.level == "warn" and b.text == "Too short: this region is 50 mm deep."
    # inside a boundary that leaves the pit out the depth is 10 mm: every tool reaches
    inside = _step("raster", boundary="30,30,100,100")
    st.programs[0].steps = [inside]
    ctx = G.Context(st, by, inside, tris)
    assert G.region_depth(ctx) == (10.0, "depth inside the boundary")
    assert all("REACH" not in _codes(G.tool_issues(t, ctx)) for t in tools)
    # an extension holder of the station adds to the reach
    st.tool_extensions = {"B3": 30.0}
    assert G.tool_reach(by["B3"], st) == 55.0
    # a hole step: its depth
    hole = _step("drill", depth=80.0)
    st.programs[0].steps = [hole]
    assert G.region_depth(G.Context(st, by, hole, tris)) == (80.0, "hole depth")
    # a tilted setup, a 5-axis step and no stock: no depth, so no badge
    st.programs[0].steps = [_step("setup", tilt=20.0), inside]
    assert G.region_depth(G.Context(st, by, inside, tris)) is None
    five = _step("surfacing5")
    st.programs[0].steps = [five]
    assert G.region_depth(G.Context(st, by, five, tris)) is None
    st.stock = None
    assert G.region_depth(G.Context(st, by, hole, tris)) is None


def test_collet_and_wet_only_follow_the_station(qapp):
    """Cases 5 and 6: the collet message of mount() and the water gate of the post."""
    from lithocam import post
    from lithocam.studio import program, tool_grid_ui as G
    st = program.Station.load(str(STATIONS / "statue_ur10e.lcs.json"))
    tools = list(lc.read_tool_library(st.tool_library).tools)
    by = {t.id: t for t in tools}
    sp = st.spindle_model()
    wet = program.tool_wet_only(st, by)
    assert wet and all(wet.values())
    for t in tools:
        badges = G.tool_issues(t, G.Context(st, by, None, None, wet))
        shank = float(t.shank_diameter) or float(t.diameter)
        over = bool(sp.max_collet_mm) and shank > sp.max_collet_mm and t.kind not in program.lc_kinds_without_shank()
        assert ("COLLET" in _codes(badges)) == over, t.id
        assert "WET_ONLY" not in _codes(badges)            # the station names a cell I/O
    st.cell_io = ""
    for t in tools:
        badges = G.tool_issues(t, G.Context(st, by, None, None, wet))
        refused, used = program.water_gate(st, [post.Rec("tool", {"id": t.id})], by)
        assert ("WET_ONLY" in _codes(badges)) == (refused is not None), t.id
    st.material = "oak"                                    # not stone: the gate does not apply
    assert all("WET_ONLY" not in _codes(G.tool_issues(t, G.Context(st, by, None, None, wet))) for t in tools)


# ---------------------------------------------------------------- reasons on operations
def test_ruled_faces_reason_is_the_wire_steps_error(qapp):
    """Case 7: 'needs ruled faces and the part has none' is the error the wire step and the disc step give."""
    from lithocam.studio import catalog, op_cards_ui as O, program
    tools = _lib("statue_tools.csv") + _lib("saw_tools.csv")
    st = _station(stock={"xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1, "zmin": 0, "zmax": 1})
    for kind in ("wire_ruled", "disc_ruled"):
        s = O.op_state(catalog.BY_ID[kind], st, tools, True)
        assert not s.ok and s.blockers == ["This part has no ruled faces."]
    errors, msgs = [], []
    program._wire_step(0, _step("wire_ruled"), {}, st, None, {}, None, "q", None, [], msgs, [0.0], errors)
    assert errors and "ruled-face" in errors[0]
    q = program._disc_ruled_step(0, _step("disc_ruled"), {}, st, None, tools[-1], None, "q", None, [], msgs, errors,
                                 [0.0], None)
    assert q == "q" and any("ruled-face" in m for m in msgs)
    st.ruled_cleared = {"reason": "the model changed"}
    assert "must be made again" in O.op_state(catalog.BY_ID["wire_ruled"], st, tools, True).blockers[0]
    st.ruled_cleared = None
    st.ruled_path = str(REPO / "python" / "tests" / "data" / "ruled_json" / "twisted_column.json")
    assert O.op_state(catalog.BY_ID["wire_ruled"], st, tools, True).ok
    assert O.op_state(catalog.BY_ID["disc_ruled"], st, tools, True).ok


def test_external_axis_reason_is_check_table(qapp):
    """Case 8: 'needs an external axis and the robot has none' is the error of program.check_table."""
    from lithocam.studio import catalog, op_cards_ui as O, program
    tools = _lib("statue_tools.csv")
    box = {"xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1, "zmin": 0, "zmax": 1}
    for robot in program.ROBOTS:
        for driven in ("operator", "e1", "io"):
            st = _station(robot=robot, stock=box, turntable={"diameter": 0.8, "height": 0.04, "driven": driven},
                          ruled_path="faces.json")
            _mode, errors, _w = program.check_table(st)
            refused = any("no external axis" in e for e in errors)
            assert refused == (driven == "e1" and O.no_external_axis(st)), (robot, driven)
            for kind in ("setup", "wire_ruled", "statue_finish5", "statue_rough"):
                s = O.op_state(catalog.BY_ID[kind], st, tools, True)
                assert any("no such axis" in b for b in s.blockers) == refused, (robot, driven, kind)
            # a step that does not use the table is not greyed for it
            assert not any("no such axis" in b for b in O.op_state(catalog.BY_ID["raster"], st, tools, True).blockers)
            note = any("cannot turn with this robot" in n for n in O.op_state(catalog.BY_ID["statue_finish5"], st, tools, True).notes)
            assert note == O.no_external_axis(st)
    assert O.no_external_axis(_station(robot="ur10e")) and not O.no_external_axis(_station(robot="kr120"))


def test_part_stock_and_tool_reasons_are_step_not_ready(qapp, studio, monkeypatch):
    """Case 9: a generator step without a part, a stock or a fitting tool is greyed; Generate reports the same step
    as not ready."""
    from lithocam.studio import catalog, op_cards_ui as O, program
    monkeypatch.setenv("LITHOCAM_WORKERS", "1")
    tools = _lib("temple_relief_tools.csv")
    box = {"xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1, "zmin": 0, "zmax": 1}
    spec = catalog.BY_ID["raster"]
    assert O.op_state(spec, _station(stock=box), tools, False).blockers == ["No part is loaded."]
    assert O.op_state(spec, _station(), tools, True).blockers == ["No stock is set. Load a part or add a setup step."]
    assert O.op_state(spec, _station(stock=box), tools, True).ok
    st = _station(stock=box)
    st.programs[0].steps = [_step("raster", tool="B8")]
    ex = program.expand(st, studio.robot, st.programs[0], {t.id: t for t in tools}, part=None)
    # 7a6d766: a station with no link-move limits also records the LINK_LIMITS_MISSING warning
    assert [i.code for i in ex.typed_issues if i.severity == "error"] == ["STEP_NOT_READY"]
    assert [i.code for i in ex.typed_issues] == ["STEP_NOT_READY", "LINK_LIMITS_MISSING"]
    assert "needs a part" in ex.errors[0]
    # no fitting tool: pencil with no ball end mill in the library, a disc step with no saw
    flats = [t for t in tools if t.kind == K.FlatEndMill]
    s = O.op_state(catalog.BY_ID["pencil"], _station(stock=box), flats, True)
    assert s.blockers == ["The tool library has no ball tool."]
    assert O.op_state(catalog.BY_ID["pencil"], _station(stock=box), tools, True).ok
    s = O.op_state(catalog.BY_ID["disc_cut"], _station(stock=box), tools, True)
    assert s.blockers == ["The tool library has no disc saw with a diameter and a cut width."]
    assert O.op_state(catalog.BY_ID["disc_cut"], _station(stock=box), tools + _lib("saw_tools.csv"), True).ok
    s = O.op_state(catalog.BY_ID["disc_cut"], _station(), tools + _lib("saw_tools.csv"), True)
    assert any("stock" in b for b in s.blockers)
    # a robot instruction needs nothing
    assert O.op_state(catalog.BY_ID["movej"], _station(), [], False).ok
    assert "No part is loaded." in O.op_state(catalog.BY_ID["print_planar"], _station(), [], False).blockers


def test_roadmap_reason_is_the_palettes_ready_rule(qapp, studio):
    from lithocam.studio import app as A, catalog, op_cards_ui as O
    assert O.GENERATING == A.Studio.GENERATING
    tools = list(lc.stone_tool_library().tools)
    for spec in catalog.STEPS:
        assert O.is_ready(spec) == studio._ready(spec), spec.id
        s = O.op_state(spec, _station(), tools, False)
        assert any("Not built yet" in b for b in s.blockers) == (not studio._ready(spec)), spec.id


# ---------------------------------------------------------------- the operation cards
def test_every_operation_has_a_card(qapp):
    from lithocam.studio import catalog, op_cards_ui as O
    drawn = 0
    for spec in catalog.STEPS:
        card = O.OpCard(spec, O.OpState())
        assert not card.grab().isNull() and not O.render_schematic(spec.id).isNull(), spec.id
        for text in (card.needs, card.leaves):
            assert text and chr(0x2014) not in text and "{" not in text, (spec.id, text)
        sch = O.schematic(spec.id)
        if sch is None:
            continue
        drawn += 1
        assert sch.path and sch.length() > 0, spec.id
        for ln in sch.stone + sch.faint + sch.marks + sch.path:
            assert ln[:, 0].min() >= 0 and ln[:, 0].max() <= 100 and ln[:, 1].min() >= 0 and ln[:, 1].max() <= 60, spec.id
        a, b = sch.point_at(0.0), sch.point_at(0.999)       # the dot starts and ends on the path
        assert np.allclose(a, sch.path[0][0]) and np.linalg.norm(np.array(b) - sch.path[-1][-1]) < 2.0, spec.id
        card.advance(0.25)
        assert abs(card.t - 0.55) < 1e-9
    ready = [s for s in catalog.STEPS if O.is_ready(s)]
    cutting = [s for s in ready if s.category not in ("Robot", "Setup") and not s.id.endswith("_plan") and
               s.id != "nest_slab"]
    assert all(O.schematic(s.id) is not None for s in cutting), [s.id for s in cutting if O.schematic(s.id) is None]
    assert drawn >= len(cutting)
    assert "5 mm" in O.op_leaves(catalog.BY_ID["rough_plane"])     # the default step-down, read from the catalogue


def test_card_panel_filters(qapp):
    """The filter model of the Operations view: one grid, the category badges, a search text, "Fits this part". An
    operation that is off stays visible with its reason; "Fits this part" hides those and says how many. An
    operation with no toolpath yet has no card."""
    from lithocam.studio import catalog, op_cards_ui as O
    panel = O.OpCards()
    panel.set_context(_station(), _lib("temple_relief_tools.csv"), False)
    ids = lambda: [s.id for s in panel.visible()]  # noqa: E731
    built = [s.id for cat, _ in catalog.CATEGORIES for s in catalog.steps_in(cat) if O.is_ready(s)]
    assert ids() == built and set(panel.cards) == set(built)                 # only what is built has a card
    assert len(built) < len(catalog.STEPS) and "slot" not in panel.cards
    assert list(panel.family_buttons) == [c for c, _ in catalog.CATEGORIES] and len(panel.family_buttons) == 10
    raster = panel.cards["raster"]
    assert "raster" in ids() and not raster.state.ok and raster.status() == ("blocked", "Off: no part is loaded.")
    panel.set_family("Holes")
    assert ids() and all(catalog.BY_ID[i].category == "Holes" for i in ids())
    assert panel.family_buttons["Holes"].isChecked() and not panel.family_buttons["Stone"].isChecked()
    panel.family_buttons["Stone"].click()                                    # one category at a time
    assert panel.family() == "Stone" and not panel.family_buttons["Holes"].isChecked()
    panel.family_buttons["Stone"].click()                                    # again: all
    assert panel.family() == "" and ids() == built
    panel.search.setText("ruled faces")
    assert set(ids()) == {"wire_ruled", "disc_ruled"}
    panel.search.setText("")
    off = [i for i in built if not panel.cards[i].state.ok]
    panel.fits.setChecked(True)
    assert "raster" not in ids() and "movej" in ids() and len(ids()) == len(built) - len(off)
    assert {s.id for s in panel.hidden_off()} == set(off)
    assert "{} cards hidden: ".format(len(off)) in panel.count_label.text()
    panel.fits.setChecked(False)
    assert ids() == built and "hidden" not in panel.count_label.text()
    box = {"xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1, "zmin": 0, "zmax": 1}
    panel.set_context(_station(stock=box, ruled_path="faces.json"), _lib("temple_relief_tools.csv") +
                      _lib("statue_tools.csv") + _lib("saw_tools.csv"), True)
    panel.set_family("Stone")
    panel.fits.setChecked(True)
    hid = panel.hidden_off()
    if len(hid) == 1:
        assert "1 card hidden: {}, ".format(hid[0].label) in panel.count_label.text()
    panel.set_family("")
    panel.fits.setChecked(False)
    assert not panel.banner.isVisibleTo(panel)
    panel.set_context(_station(turntable={"diameter": 0.8, "height": 0.04, "driven": "e1"}), [], False)
    assert panel.banner.isVisibleTo(panel) and "no such axis" in panel.banner.text()


def test_narrow_dock_forms(qapp):
    """A narrow panel (a docked one, about 390 px) shows the tools as list rows and the operations as small tiles,
    with the drawn picture in the detail area; a wide panel shows the cards. The state word and the reason stay on
    every row."""
    from lithocam.studio import op_cards_ui as O, tool_grid_ui as G
    tools = _lib("statue_tools.csv") + _lib("saw_tools.csv")
    st = _station()
    st.programs[0].steps = [_step("pencil", tool="B6", feed=300.0)]
    grid = G.ToolGrid()
    grid.set_tools(tools, G.Context(st, {t.id: t for t in tools}, st.programs[0].steps[0]))
    grid.resize(390, 700)
    grid.show()
    qapp.processEvents()
    assert grid.compact() and not grid.picture.isVisibleTo(grid)           # no tool chosen: no empty box
    assert "Select a tool" in grid.detail.text()
    assert not grid.btn_assign.isEnabled() and grid.assign_reason.text() == "Off: select a tool first."
    rows = [grid.cards[t.id] for t in grid.visible()]
    assert all(c.compact and c.width() <= 390 and c.height() < 80 for c in rows)
    assert len({c.x() for c in rows}) == 1                                  # one row per tool
    r20, b6, b4 = grid.cards["R20"], grid.cards["B6"], grid.cards["B4"]
    assert (r20.state_word(), b6.state_word(), b4.state_word()) == ("Blocked", "In use", "Fits")
    assert r20.height() > b4.height()                                       # the reason has its own line
    assert not r20.grab().isNull()
    grid.select("TB2")
    assert grid.picture.card is grid.cards["TB2"] and "TB2" in grid.detail.text()
    assert grid.picture.isVisibleTo(grid) and grid.btn_assign.isEnabled() and not grid.assign_reason.text()
    grid._hovered("V30")                                                    # the tool under the mouse
    assert grid.picture.card is grid.cards["V30"] and not grid.picture.grab().isNull()
    grid._hovered("")
    assert grid.picture.card is grid.cards["TB2"]
    grid.resize(1100, 700)
    qapp.processEvents()
    assert not grid.compact() and not grid.picture.isVisibleTo(grid)
    assert all(not c.compact and c.width() == G.CARD_W for c in rows)
    assert len({c.y() for c in rows}) < len(rows)                           # several cards per row
    grid.hide()
    panel = O.OpCards()
    panel.set_context(_station(), tools, False)
    panel.resize(390, 700)
    panel.show()
    qapp.processEvents()
    tiles = [panel.cards[s.id] for s in panel.visible()]
    assert panel.compact() and all(c.compact and c.height() < 90 for c in tiles)
    assert len({c.x() for c in tiles}) == 2                                 # two tiles per row
    assert max(c.x() + c.width() for c in tiles) <= panel.area.viewport().width()
    panel._hovered(panel.cards["raster"])
    assert panel.picture.card is panel.cards["raster"] and "Off: no part is loaded." in panel.detail.text()
    assert not panel.picture.grab().isNull() and not panel.cards["raster"].grab().isNull()
    panel._hovered(None)
    panel.resize(1100, 700)
    qapp.processEvents()
    assert not panel.compact() and all(c.width() == O.CARD_W for c in tiles)
    panel.hide()


def test_drag_data_equals_the_palettes(qapp):
    from lithocam.studio import app as A, cards_common, catalog, op_cards_ui as O
    assert cards_common.MIME == A.MIME
    for spec in catalog.STEPS:
        lst = A.PaletteList([spec])
        ref = lst.mimeData([lst.item(0)])
        md = O.OpCard(spec, O.OpState()).mime_data()
        assert md.formats() == ref.formats() == [A.MIME], spec.id
        assert bytes(md.data(A.MIME)) == bytes(ref.data(A.MIME)) == spec.id.encode(), spec.id
    assert A.MIME in A.WorkTree().mimeTypes()


# ---------------------------------------------------------------- on the main window
def test_attach_on_the_main_window(qapp, studio):
    from lithocam.studio import op_cards_ui as O, panels, tool_grid_ui as G
    studio.open_station(str(STATIONS / "temple_relief_ur10e.lcs.json"))
    got = panels.attach_all(studio, ["tool_grid_ui", "op_cards_ui"])
    grid, cards = got["tool_grid_ui"], got["op_cards_ui"]
    assert isinstance(grid, G.ToolGrid)
    ops = getattr(studio, "operations_panel", None)
    if ops is not None:          # the one Operations grid (studio.left_ui): the cards go into it, no tab of their own
        assert cards is ops and ops.make_card is not None and ops.fits is not None
    else:
        assert isinstance(cards, O.OpCards)
    assert G.attach(studio) is grid and O.attach(studio) is cards          # once only
    # attached when the window was made, before this station was opened: the grid reads the window again when it
    # is shown (cards_common.Watcher); the window of this test is never shown
    grid.refresh()
    tabs = studio.objects_tabs
    titles = [tabs.tabText(i) for i in range(tabs.count())]
    assert titles.count(G.TAB_TITLE) == 1 and titles.count(O.TAB_TITLE) == (0 if ops is not None else 1)
    assert titles[:2] == ["Operations", "Tools"]                            # the palette and the library stay
    assert studio.palette.count() > 0 and studio.tools_panel.table.rowCount() == len(studio.tool_lib)
    assert [t.id for t in grid.tools] == [t.id for t in studio.tool_lib] == ["S1", "R12", "B8", "B6", "B3"]
    # selecting a card selects the tool in the library table too
    grid.select("B6")
    assert studio.tools_panel.current().id == "B6" and grid.current().id == "B6"
    # a step selected in the work tree: the badges follow it
    prog = studio.station.programs[0]
    step = next(s for s in prog.steps if s.kind == "pencil")
    studio._rebuild_tree(select=step)
    grid.refresh()
    assert grid.ctx.step is step
    assert not grid.cards["R12"].usable() and "ball tool" in grid.cards["R12"].badge_text()
    assert grid.cards["B6"].usable()
    # a double click uses the tool for the step, by the library's own route
    step.params["tool"] = "B3"
    grid.cards["B6"].activated.emit("B6")
    assert step.params["tool"] == "B6"
    studio._rebuild_tree(select=step)
    grid.cards["S1"].activated.emit("S1")                                   # a flat tool: pencil takes it by family,
    assert step.params["tool"] == "S1"                                      # as the library does; the card is greyed
    step.params["tool"] = "B6"
    # the operation cards read the station: the relief has no ruled faces
    cards.refresh()
    assert _op_card(cards, "raster").state.ok
    assert _op_card(cards, "wire_ruled").status() == ("blocked", "Off: this part has no ruled faces.")
    # a double click adds the step after the selected one, as the palette does
    studio._rebuild_tree(select=step)
    n = len(prog.steps)
    _op_card(cards, "comment").activated.emit("comment")
    assert len(prog.steps) == n + 1 and prog.steps[prog.steps.index(step) + 1].kind == "comment"
    prog.steps.pop(prog.steps.index(step) + 1)
    studio._rebuild_tree()
    # the panels paint inside the window
    tabs.setCurrentWidget(grid)
    qapp.processEvents()
    assert not grid.grab().isNull()
    tabs.setCurrentWidget(cards)
    qapp.processEvents()
    assert not cards.grab().isNull()
    tabs.setCurrentIndex(0)


def test_cards_go_into_the_one_operations_grid_when_the_window_has_it(qapp, studio):
    """A window whose Operations tab is one grid with the hook operations_panel.set_cards(make_card, fits) gets the
    cards in that grid and no second tab: one structure for the Operations tab."""
    from PySide6.QtWidgets import QScrollArea
    from lithocam.studio import catalog, op_cards_ui as O
    studio.open_station(str(STATIONS / "temple_relief_ur10e.lcs.json"))

    class Grid:                                   # the contract of the hook: set_cards(make_card, fits)
        def __init__(self):
            self.area = QScrollArea()
            self.area.resize(400, 300)
            self.area.show()
            qapp.processEvents()
            self.make_card = self.fits = None

        def set_cards(self, make_card, fits=None):
            self.make_card, self.fits = make_card, fits

    saved = getattr(studio, "op_cards", None)
    studio.op_cards, studio.operations_panel = None, Grid()
    try:
        n_tabs = studio.objects_tabs.count()
        got = O.attach(studio)
        assert got is studio.operations_panel and studio.objects_tabs.count() == n_tabs
        make_card, fits = got.make_card, got.fits
        wire, raster = catalog.BY_ID["wire_ruled"], catalog.BY_ID["raster"]
        assert fits(wire) == (False, "this part has no ruled faces") and fits(raster) == (True, "")
        card = make_card(wire, *fits(wire))
        assert isinstance(card, O.OpCard) and card.status() == ("blocked", "Off: this part has no ruled faces.")
        assert card.compact                                   # a docked grid too narrow for two full cards
        got.area.resize(1000, 300)
        qapp.processEvents()
        assert not make_card(raster, True, "").compact
        got.area.hide()
        prog = studio.station.programs[0]
        step = next(s for s in prog.steps if s.kind == "pencil")
        studio._rebuild_tree(select=step)
        n = len(prog.steps)
        note = make_card(catalog.BY_ID["comment"])
        note.activated.emit("comment")                                     # a double click adds the step
        at = prog.steps.index(step) + 1
        assert len(prog.steps) == n + 1 and prog.steps[at].kind == "comment"
        prog.steps.pop(at)
        studio._rebuild_tree()
    finally:
        del studio.operations_panel
        studio.op_cards = saved


# ---------------------------------------------------------------- states in words, keyboard, drop on a step
def test_every_state_has_a_mark_and_words(qapp):
    """A card states its state in words on the card: Blocked or Off with the reason, Check with the reason, In use,
    Fits this step, Ready. The colours of text keep a contrast of 4.5 to 1 on their grounds."""
    from PySide6.QtGui import QImage, QPainter
    from lithocam.studio import catalog, cards_common as C, op_cards_ui as O, tool_grid_ui as G
    tools = _lib("temple_relief_tools.csv")
    by = {t.id: t for t in tools}
    st = _station()
    st.programs[0].steps = [_step("set_tool", tool="B8"), _step("pencil", tool="B6", feed=300.0)]
    assert G.tools_in_use(st) == {"B8": "step 1", "B6": "step 2"}
    grid = G.ToolGrid()
    grid.set_tools(tools, G.Context(st, by, st.programs[0].steps[1]))
    assert grid.cards["R12"].state() == ("blocked", "Blocked. Not for this step: it needs a ball tool.")
    assert grid.cards["B8"].state() == ("use", "In use: step 1")
    assert grid.cards["B3"].state() == ("ready", "Fits this step")
    st.programs[0].steps[1].params["feed"] = 0.0
    grid.set_tools(tools, G.Context(st, by, st.programs[0].steps[1]))
    kind, words = grid.cards["B3"].state()
    assert kind == "check" and words.startswith("Check. No feed data for granite")
    grid.set_tools(tools, G.Context(_station(material="granite"), by, None))
    assert all(c.state()[0] in ("check", "ready") for c in grid.cards.values())
    for c in grid.cards.values():
        assert c.state()[1] in c.accessibleName() and c.focusPolicy() & Qt.TabFocus
    card = O.OpCard(catalog.BY_ID["wire_ruled"], O.op_state(catalog.BY_ID["wire_ruled"], st, tools, True))
    assert card.status() == ("blocked", "Off: this part has no ruled faces.")
    assert "Off: this part has no ruled faces." in card.accessibleName() and card.focusPolicy() & Qt.TabFocus
    assert O.OpCard(catalog.BY_ID["movej"], O.OpState()).status() == ("ready", "Ready")
    assert O.OpCard(catalog.BY_ID["raster"], O.OpState(notes=["Look."])).status() == ("check", "Check. Look.")
    img = QImage(64, 16, QImage.Format_ARGB32)
    for kind in ("ready", "use", "check", "blocked"):               # every mark paints something
        img.fill(QColor("white"))
        p = QPainter(img)
        C.paint_mark(p, kind, 2, 2, qapp.palette())
        p.end()
        assert any(img.pixelColor(x, y) != QColor("white") for x in range(2, 14) for y in range(2, 14)), kind

    def lum(h):
        v = [int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
        v = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    for fg in (C.READY, C.CHECK, C.ERROR):
        for bg in ("#ffffff",):
            assert (lum(bg) + 0.05) / (lum(fg) + 0.05) >= 4.5, (fg, bg)


def test_keyboard_and_drop_on_a_step(qapp, studio):
    """Enter on a card does what a double click does. A tool card dropped on a step sets the tool by the tool
    library's own route; a tool that does not fit is refused as there."""
    from PySide6.QtTest import QTest
    from lithocam.studio import cards_common as C, op_cards_ui as O, tool_grid_ui as G
    studio.open_station(str(STATIONS / "temple_relief_ur10e.lcs.json"))
    studio.tool_lib = list(studio.tool_lib) + _lib("saw_tools.csv")
    studio._tools_changed()
    grid, cards = G.attach(studio), O.attach(studio)
    grid.refresh()
    prog = studio.station.programs[0]
    step = next(s for s in prog.steps if s.kind == "steep_shallow")
    studio._rebuild_tree(select=step)
    item = studio.tree.currentItem()
    assert item.data(0, Qt.UserRole) is step
    md = grid.cards["B3"].mime_data()
    assert md.formats() == [C.TOOL_MIME] and bytes(md.data(C.TOOL_MIME)) == b"B3"
    step.params["tool"] = "B8"
    assert G.drop_tool_on_item(studio, item, "B3") and step.params["tool"] == "B3"
    item = studio.tree.currentItem()
    assert not G.drop_tool_on_item(studio, item, "SAW350") and step.params["tool"] == "B3"     # a saw: refused
    assert not G.drop_tool_on_item(studio, studio.tree.topLevelItem(0), "B6")                  # not a step
    assert isinstance(grid.drop, G.ToolDrop)
    # the keyboard: Space selects a tool card, Enter uses it; Enter on an operation card adds the step
    studio._rebuild_tree(select=step)
    QTest.keyClick(grid.cards["B6"], Qt.Key_Space)
    assert grid.current().id == "B6" and step.params["tool"] == "B3"
    QTest.keyClick(grid.cards["B6"], Qt.Key_Return)
    assert step.params["tool"] == "B6"
    studio._rebuild_tree(select=step)
    n = len(prog.steps)
    QTest.keyClick(_op_card(cards, "comment"), Qt.Key_Return)
    assert len(prog.steps) == n + 1
    prog.steps.pop(prog.steps.index(step) + 1)
    step.params["tool"] = "B6"
    studio._rebuild_tree()


def test_cards_keep_the_studios_badges_and_category_colours(qapp):
    """An operation card carries the studio's lettered badge and draws its path in its category colour; a tool card
    carries a badge with the letters of its kind."""
    from lithocam.studio import app as A, catalog, cards_common as C, op_cards_ui as O, tool_grid_ui as G

    def has(img, colour, x0=0, y0=0, x1=None, y1=None):
        want = QColor(colour).getRgb()[:3]
        return any(sum(abs(a - b) for a, b in zip(img.pixelColor(x, y).getRgb()[:3], want)) < 24
                   for x in range(x0, x1 or img.width()) for y in range(y0, y1 or img.height()))
    for sid in ("wire_ruled", "raster", "statue_finish5", "drill", "polish", "movej"):
        spec = catalog.BY_ID[sid]
        colour = catalog.CATEGORY_COLOUR[spec.category]
        assert has(O.render_schematic(sid), colour), sid                 # the path, or the badge of a move
        card = O.OpCard(spec, O.OpState())
        img = card.grab().toImage()
        assert has(img, colour, 10, 10, 10 + C.BADGE, 10 + C.BADGE), sid   # the badge at the top left
    ref = A.glyph_icon("Ra", catalog.CATEGORY_COLOUR["3-axis"], C.BADGE, "done").pixmap(C.BADGE, C.BADGE).toImage()
    assert C.badge("Ra", catalog.CATEGORY_COLOUR["3-axis"]).toImage() == ref     # the studio's own drawing
    letters = {t.id: G.kind_letters(t) for t in _lib("statue_tools.csv") + _lib("saw_tools.csv")}
    assert letters["B16"] == "Ba" and letters["R20"] == "Fl" and letters["BN16"] == "Bu" and letters["TB2"] == "TB"
    assert letters["V30"] == "V" and letters["WIRE7"] == "W" and letters["SAW350"] == "D"
    card = G.ToolCard(_tool("statue_tools.csv", "B16"), [])
    assert has(card.grab().toImage(), C.TOOL_BADGE, 10, 10, 10 + C.BADGE, 10 + C.BADGE)


def test_no_text_of_a_card_runs_under_its_badge(qapp):
    """The badge has its own column: no line of text of an operation card or a tool card meets the badge, and every
    line is inside the card, in the narrow tile or row form and in the wide card form, in the offscreen default
    font and in the system font of the studio's platform (Segoe UI)."""
    from PySide6.QtGui import QFont
    from lithocam.studio import catalog, op_cards_ui as O, tool_grid_ui as G
    old = qapp.font()
    blocked = O.OpState(blockers=["The tool library has no disc saw with a diameter and a cut width."])
    tools = [t for _w, t in _all_tools()][::7]
    try:
        for font in (old, QFont("Segoe UI", 9)):
            qapp.setFont(font)
            for spec in catalog.BY_ID.values():
                for state in (O.OpState(), blocked):
                    card = O.OpCard(spec, state)
                    for form in (150, 190, 260, None):            # tile widths of a docked grid, then the card
                        card.set_compact(form is not None, form or 0)
                        badge, rects = card.text_rects()
                        for r in rects:
                            assert not r.intersects(badge), (spec.id, form, r, badge)
                            assert r.right() <= card.width() and r.bottom() <= card.height(), (spec.id, form, r)
                        if form is not None:                # the tile: the whole Needs line (or reason) shows
                            title, kind, words, body, nt, nb = card._tile_text(rects[0].width())
                            assert nt <= 3 and "…" not in body, (spec.id, form, body)
                            want = ("Needs: " + card.needs) if kind == "ready" else words
                            assert " ".join(body.split()) == " ".join(want.split()), (spec.id, form)
                            assert "…" not in title, (spec.id, form, title)     # the name whole
            for t in tools:
                card = G.ToolCard(t, [])
                for form in (220, 390, None):
                    card.set_compact(form is not None, form or 0)
                    badge, rects = card.text_rects()
                    for r in rects:
                        assert not r.intersects(badge), (t.id, form, r, badge)
                        assert r.right() <= card.width() and r.bottom() <= card.height(), (t.id, form, r)
    finally:
        qapp.setFont(old)
