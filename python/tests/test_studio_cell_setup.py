# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The Cell setup page (studio.cell_setup_ui), offscreen: each section writes its station field, the checklist rows
open their fields, the starter values go on only when accepted and bring the STARTER VALUES banner, red rows stay red,
the cell file opens and saves, the 3D view draws the cell, Problems lists the checklist, and the beginner path ends
with a machine post that carries the starter banner."""
import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QGroupBox, QWidget  # noqa: E402

from lithocam.studio import cell_setup as CS  # noqa: E402
from lithocam.studio import program  # noqa: E402

from test_cell_setup import fake_ex  # noqa: E402

POSE = [0.0, -90.0, 90.0, -90.0, -90.0, 0.0]


@pytest.fixture(scope="module")
def qapp():
    from lithocam.studio import app as A
    A.offscreen_guard()
    return QApplication.instance() or QApplication([])


def page_for(st, teach=None):
    from lithocam.studio.cell_setup_ui import CellSetupPage
    p = CellSetupPage()
    p.teach_source = teach or (lambda: {"joints_deg": list(POSE), "tcp": _tcp([0.9, -0.6, 0.3]), "code": 2})
    p.set_station(st)
    p.resize(409, 700)
    return p


def _tcp(xyz):
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])        # tool straight down
    T[:3, 3] = xyz
    return T


def rows(p):
    return [p.list.item(i) for i in range(p.list.count())]


def w(p, name):
    x = p.findChild(QWidget, name)
    assert x is not None, name
    return x


def test_every_section_is_there(qapp):
    p = page_for(program.Station())
    titles = [g.title() for g in p.findChildren(QGroupBox)]
    assert titles == [t for _, t in CS.SECTIONS]
    assert len(rows(p)) == len(CS.checklist(p.st))
    assert p.summary.text().startswith("1 of 10 ready for machine posts; missing: ")


def test_rows_keep_their_colour_and_open_their_field(qapp):
    st = program.Station()
    CS.ensure_record(st)
    p = page_for(st)
    by = {r.data(Qt.UserRole): r for r in rows(p)}
    from lithocam.studio import theme
    assert by["enclosure"].foreground().color().name() == theme.c("state_error")      # red: blocks
    assert "missing, blocks machine posts" in by["enclosure"].text()
    assert by["robot"].foreground().color().name() == theme.c("state_ready")
    from lithocam.studio.cell_setup_ui import FIELD_OF, PLACE_ITEM
    for key, name in FIELD_OF.items():
        assert p.focus_item(key).objectName() == name
    for place, key in PLACE_ITEM.items():                 # the Station place names of the post gate's refusals
        assert p.focus_item(place).objectName() == FIELD_OF[key]


def test_example_values_are_said_and_red(qapp):
    """Every station is gated (owner 2026-12-06): no note says otherwise; EXAMPLE cell data is said in words, red, and
    blocks machine posts (owner decision 2026-12-06: an EXAMPLE value counts as not entered for a machine post)."""
    from lithocam.studio import link_limits, theme
    st = program.Station()
    p = page_for(st)
    # a new station holds two EXAMPLE values in force (ratecheck's joint acceleration, the robot's example-size
    # spindle; owner 2026-12-06): said, and machine posts refused until they are entered
    assert p.gate_note.isVisibleTo(p) and "joint acceleration limits" in p.gate_note.text() and \
        "spindle and end effector" in p.gate_note.text()
    assert {r.data(Qt.UserRole): r for r in rows(p)}["enclosure"].text().startswith("✗")    # red: blocks
    link_limits.set_example_link_data(st)
    p.refresh()
    assert p.gate_note.isVisibleTo(p) and p.gate_note.text().startswith(CS.EXAMPLE_BANNER)
    assert "Machine posts are refused" in p.gate_note.text()
    by = {r.data(Qt.UserRole): r for r in rows(p)}
    for k in ("unwind_pose", "spindle_rundown", "link_limits", "enclosure"):
        row = by[k]
        assert row.text().startswith("✗") and "(EXAMPLE value, blocks machine posts)" in row.text(), k
        assert row.foreground().color().name().lower() == theme.c("state_error").lower(), k


def test_positioner_pose_is_entered_on_the_page(qapp):
    """The positioner's EXAMPLE pose is shown in the boxes and stays EXAMPLE (red) until Set positioner pose stores
    the boxes' values as entered."""
    from PySide6.QtWidgets import QDoubleSpinBox, QPushButton
    st = program.Station(robot="kr120", positioner={"model": "KP2-HV2600 HW"})
    p = page_for(st)
    assert {r.data(Qt.UserRole): r for r in rows(p)}["positioner_pose"].text().startswith("✗")
    x = p.findChild(QDoubleSpinBox, "cs_positioner_pose_x")
    assert x.isEnabled() and x.value() == 1500.0                   # the model's EXAMPLE pose, shown
    x.setValue(1600.0)
    assert st.positioner.get("pose") is None                       # typing alone stores nothing
    p.findChild(QPushButton, "cs_positioner_pose_set").click()
    assert st.positioner["pose"]["xyz_mm"] == [1600.0, 0.0, 0.0] and st.positioner["pose"]["yaw_deg"] == 180.0
    it = {i.key: i for i in CS.checklist(st)}["positioner_pose"]
    assert it.state == CS.READY and not it.blocks
    p2 = page_for(program.Station())
    assert not p2.findChild(QPushButton, "cs_positioner_pose_set").isEnabled()


@pytest.mark.generation_unset
def test_robot_section_generation(qapp):
    st = program.Station(robot="kr120")
    p = page_for(st)
    assert {r.data(Qt.UserRole): r for r in rows(p)}["controller_generation"].text().startswith("✗")
    p.gen.setCurrentIndex(p.gen.findData("KR C4"))
    assert st.controller["generation"] == "KR C4"
    assert {i.key: i for i in CS.checklist(st)}["controller_generation"].state == CS.READY
    assert "urdf kr120.urdf" in w(p, "cs_robot").text()


def test_cables_section(qapp):
    st = program.Station(turntable={"diameter": 0.8})
    p = page_for(st)
    p.cable.setValue(140.0)
    p.cable_table.setValue(170.0)
    w(p, "cs_cable_record").click()
    assert st.cable_allowance["axis46_sum"] == {"measured_deg": 140.0, "date": CS.today()}
    assert st.cable_allowance["table"]["measured_deg"] == 170.0
    assert {i.key: i for i in CS.checklist(st)}["cable_allowance"].state == CS.READY


def test_clearances_section(qapp):
    st = program.Station()
    p = page_for(st)
    for c, v in (("shank", 2.0), ("holder", 4.0), ("spindle", 6.0)):
        p.clear[c].setValue(v)
    assert {i.key: i for i in CS.checklist(st)}["body_clearance"].state == CS.MISSING      # arm not set
    p.clear["arm"].setValue(20.0)
    assert st.body_clearance == {"shank": 2.0, "holder": 4.0, "spindle": 6.0, "arm": 20.0}
    assert {i.key: i for i in CS.checklist(st)}["body_clearance"].state == CS.READY
    p.clear["arm"].setValue(-1.0)                         # "not set": nothing stored, never 0 by itself
    assert "arm" not in st.body_clearance


def test_axes_section(qapp):
    st = program.Station(turntable={"diameter": 0.8, "driven": "e1"})
    p = page_for(st)
    assert "E1 turntable" in w(p, "cs_axes_state").text()
    p.axis_box["e2"].setCurrentIndex(p.axis_box["e2"].findData("extruder"))
    assert st.axes == {"e2": "extruder"}
    p.axis_box["e1"].setCurrentIndex(p.axis_box["e1"].findData("positioner_tilt"))   # differs from the table: red
    assert {i.key: i for i in CS.checklist(st)}["axes"].state == CS.MISSING


def test_links_unwind_and_rundown(qapp):
    st = program.Station()
    p = page_for(st)
    p.link_speed.setValue(15.0)
    p.link_travel.setValue(45.0)
    assert st.link_limits["joint_speed_pct"] == 15.0 and st.link_limits["max_travel_deg"] == 45.0
    w(p, "cs_unwind_teach").click()
    assert st.unwind["pose_deg"] == POSE and "taught" in st.unwind["note"]
    p.rundown.setValue(9.0)
    by = {i.key: i for i in CS.checklist(st)}
    assert by["unwind_pose"].state == CS.READY and by["spindle_rundown"].state == CS.READY
    assert by["link_limits"].state == CS.READY


def test_example_unwind_is_taught_again(qapp):
    from lithocam.studio import link_limits
    st = program.Station()
    link_limits.set_example_link_data(st)
    p = page_for(st)
    p.rundown.setValue(7.0)                               # an EXAMPLE pose does not become the cell's by an edit
    assert "pose_deg" not in st.unwind
    assert {i.key: i for i in CS.checklist(st)}["unwind_pose"].state == CS.MISSING


def test_homes_section(qapp):
    st = program.Station()
    p = page_for(st)
    w(p, "cs_home_teach").click()
    w(p, "cs_homes_teach").click()
    assert st.home["joints_deg"] == POSE and st.homes["2"]["joints_deg"] == POSE
    assert {i.key: i for i in CS.checklist(st)}["home"].state == CS.READY


def test_enclosure_templates_corners_and_statement(qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    said = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: said.append(a[2]))
    st = program.Station()
    p = page_for(st)
    w(p, "cs_tpl_fence").click()                          # no clearance: nothing is added, the user is told
    assert st.enclosure is None and "clearance" in said[-1]
    p.encl_clear.setValue(40.0)
    w(p, "cs_fence_c1_teach").click()                     # corner 1 from the tool tip (dragged in 3D)
    assert (p.fx[0].value(), p.fx[1].value()) == (900.0, -600.0)
    p.fx[2].setValue(-900.0)
    p.fx[3].setValue(1500.0)
    p.fence_h.setValue(2200.0)
    w(p, "cs_tpl_fence").click()
    p.roof_z.setValue(2600.0)
    w(p, "cs_tpl_roof").click()
    b = st.enclosure["bodies"]
    # a corner from the studio's tool tip is not measured on the cell: the fence is "simulated", refused for the machine
    # (audit 2026-12-06 round 2); the roof typed in keeps the chosen source
    assert [x["type"] for x in b] == ["fence", "roof"] and b[0]["source"] == "simulated"
    assert b[1]["source"] == "measured"
    assert b[0]["clearance_mm"] == 40.0 and b[1]["point_mm"][2] == 2600.0
    it = {i.key: i for i in CS.checklist(st)}["enclosure"]
    assert it.blocks and "simulated, not measured" in it.text
    assert p.encl_list.count() == 2
    p.encl_list.setCurrentRow(1)
    w(p, "cs_encl_remove").click()
    assert [x["type"] for x in st.enclosure["bodies"]] == ["fence"]
    st2 = program.Station()
    p2 = page_for(st2)
    p2.no_encl.setText("area scanners, no fence")
    w(p2, "cs_enclosure_none_set").click()
    assert {i.key: i for i in CS.checklist(st2)}["enclosure"].state == CS.READY


def test_controller_cone_is_typed_from_the_controller(qapp):
    st = program.Station()
    p = page_for(st)
    assert "copied from the controller; the controller enforces" in w(p, "cs_cone_note").text()
    w(p, "cs_cone_axis_teach").click()
    assert [round(float(v), 4) for v in p.cone_axis.text().split(",")] == [0.0, 0.0, -1.0]
    p.cone_half.setValue(45.0)
    p.cone_margin.setValue(3.0)
    p.cone_maker.setText("UR Tool Direction")
    w(p, "cs_ctl_cone_set").click()
    c = st.tool_direction["controller"]
    assert c["source"] == "controller screen" and c["half_angle_deg"] == 45.0 and c["margin_deg"] == 3.0
    it = {i.key: i for i in CS.checklist(st)}["cone"]
    assert it.state == CS.READY and "the controller enforces" in it.text


def test_spindle_section(qapp):
    st = program.Station()
    p = page_for(st)
    p.spindle.setCurrentIndex(p.spindle.findData("ur10e_saw_head"))
    assert st.spindle == "ur10e_saw_head"


def test_starters_only_when_accepted_with_banner(qapp):
    st = program.Station()
    p = page_for(st)
    p.ask_starters = lambda dlg: False
    assert p.use_starters() == [] and st.link_limits is None and not p.banner.isVisibleTo(p)
    texts = []

    def accept(dlg):
        texts.extend(dlg.findChild(QWidget, "cs_starter_list").item(i).text()
                     for i in range(dlg.findChild(QWidget, "cs_starter_list").count()))
        return True
    p.ask_starters = accept
    done = p.use_starters()
    assert set(done) == {"link_limits", "cable_allowance", "body_clearance", "cone"}
    assert all("Why it is safe:" in t and "Source:" in t and "Replaces:" in t for t in texts)
    assert p.banner.isVisibleTo(p) and p.banner.text() == CS.STARTER_BANNER
    by = {r.data(Qt.UserRole): r for r in rows(p)}
    assert "(starter value)" in by["link_limits"].text() and by["link_limits"].text().startswith("!")
    assert by["unwind_pose"].text().startswith("✗")      # a red row stays red beside the banner


def test_cell_file_from_the_page(qapp, tmp_path):
    st = program.Station()
    p = page_for(st)
    p.ask_starters = lambda dlg: True
    p.use_starters()
    w(p, "cs_unwind_teach").click()
    out = p.save_cell(str(tmp_path / "shop"))
    assert out.name == "shop.lcc.json"
    st_k = program.Station(robot="kr120")                    # another robot: refused, nothing applied
    pk = page_for(st_k)
    import PySide6.QtWidgets as QW
    said = []
    orig = QW.QMessageBox.warning
    QW.QMessageBox.warning = lambda *a, **k: said.append(a[2])
    try:
        assert pk.open_cell(str(out)) is None and st_k.unwind is None and "choose that robot" in said[-1]
    finally:
        QW.QMessageBox.warning = orig
    st2 = program.Station(robot="ur10e")
    p2 = page_for(st2)
    shown = []
    p2.ask_starters = lambda dlg: shown.append(dlg.keys) or False     # the file's starters are shown; declined
    assert p2.open_cell(str(out)) is None and st2.link_limits is None and shown and "link_limits" in shown[0]
    p2.ask_starters = lambda dlg: True
    p2.open_cell(str(out))
    assert st2.unwind == st.unwind and st2.link_limits == st.link_limits
    assert p2.banner.isVisibleTo(p2)


def test_teaching_takes_a_jogged_pose_clear_of_the_cell_only(qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    said = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: said.append(a[2]))
    for src, why in (({"origin": "startup pose"}, "startup pose"),
                     ({"origin": "simulation frame (replayed from disk)"}, "simulation frame"),
                     ({"origin": "jogged", "colliding": True}, "touches the cell")):
        st = program.Station()
        p = page_for(st, teach=lambda src=src: dict({"joints_deg": list(POSE), "tcp": _tcp([0.9, 0.0, 0.3]),
                                                    "code": 2}, **src))
        w(p, "cs_unwind_teach").click()
        w(p, "cs_home_teach").click()
        assert st.unwind is None and st.home is None and why in said[-1], src
    st = program.Station()
    p = page_for(st, teach=lambda: {"joints_deg": list(POSE), "tcp": _tcp([0.9, 0.0, 0.3]), "code": 2,
                                    "origin": "jogged", "colliding": False})
    w(p, "cs_unwind_teach").click()
    assert st.unwind["pose_deg"] == POSE and "studio" in st.unwind["note"]


def test_record_cable_replaces_the_starter_and_marks_it_measured(qapp):
    st = program.Station()
    p = page_for(st)
    p.ask_starters = lambda dlg: True
    p.use_starters()
    assert "starter" in st.cable_allowance
    p.cable.setValue(140.0)
    w(p, "cs_cable_record").click()
    assert "starter" not in st.cable_allowance and CS.marked_measured(st, "cable_allowance")
    assert {i.key: i for i in CS.checklist(st)}["cable_allowance"].state == CS.READY


def test_view_draws_the_cell(qapp):
    from lithocam.studio import view3d as V
    st = program.Station()
    st.enclosure = {"bodies": [CS.roof_plane("roof", 2500, 50, "measured"),
                               {"name": "duct", "type": "duct", "shape": "capsule", "a_mm": [0, 800, 1500],
                                "b_mm": [0, 800, 2000], "radius_mm": 100, "clearance_mm": 30, "source": "measured"}],
                    "zones": [{"name": "door", "kind": "keep_out", "shape": "box", "size_mm": [400, 400, 400],
                               "origin": {"xyz": [1200, 0, 500]}, "source": "measured"}],
                    "tool_model": {"spheres": [{"frame": "tcp", "xyz_mm": [0, 0, 0], "radius_mm": 30}],
                                   "source": "measured"}}
    v = V.CellView()
    v.set_cell(CS.display(st))
    # 2 bodies (each its see-through faces and its edge lines, 2026-12-07), 1 zone, the cones
    assert len(v._ents["cell"]) == 6 and v._cone_tf is not None
    v.update_robot({}, _tcp([0.5, 0.2, 0.4]))
    assert abs(v._cone_tf.matrix().row(0).w() - 0.5) < 1e-6
    v.set_cell(None)
    assert v._ents["cell"] == [] and v._cone_tf is None


def test_the_view_draws_a_fence_box_and_a_roof_as_panels_with_edges(qapp):
    """Coordinator finding 2026-12-07 (visible Studio): a fence box (-1500..1800, -1500..1500 mm, 2200 mm high) and a
    roof at 2200 mm did not show in the 3D view. Every body is now its see-through faces and its edges (opaque lines in
    the theme's text colour), all enabled under the view's root; the edges lie on the panels' corners."""
    from PySide6.Qt3DExtras import Qt3DExtras
    from lithocam.studio import theme, view3d as V
    st = program.Station(robot="ur10e")
    st.enclosure = {"bodies": [CS.fence_box("fence", (-1500, 1800), (-1500, 1500), 2200, 50, "measured"),
                               CS.roof_plane("roof", 2200, 50, "measured")]}
    shown = CS.display(st)
    n = len(shown["bodies"])
    assert n >= 2
    v = V.CellView()
    v.set_cell(shown)
    ents = v._ents["cell"]
    assert len(ents) == 2 * n + (1 if shown["cones"] else 0)               # the cones' holder too (the rule's cone)
    assert all(e.isEnabled() and e.parent() is v.root for e in ents)
    mats = [[c for c in e.components() if isinstance(c, (Qt3DExtras.QPhongAlphaMaterial,
                                                          Qt3DExtras.QPerVertexColorMaterial))] for e in ents]
    assert sum(1 for m in mats if m and isinstance(m[0], Qt3DExtras.QPhongAlphaMaterial)) == n          # faces
    assert sum(1 for m in mats if m and isinstance(m[0], Qt3DExtras.QPerVertexColorMaterial)) == n      # edges
    assert all(m[0].alpha() >= 0.3 for m in mats if m and isinstance(m[0], Qt3DExtras.QPhongAlphaMaterial))
    # the edges of the first fence panel lie at its box corners in the world (metres)
    label, kind, box, T, capsule = shown["bodies"][0]
    E = v._body_edges(box, capsule, T)
    assert E.shape == (12, 2, 3) and np.allclose(E, CS.box_edges(box, T))
    assert theme.rgb("text") is not None
    v.set_cell(None)
    assert v._ents["cell"] == []


def test_problems_list_the_checklist(qapp):
    from lithocam.studio import problems_ui as PU
    st = program.Station()
    CS.ensure_record(st)
    CS.accept_starters(st)
    ex = program.Expansion([], [], [], key="k", collisions=True)
    probs = PU.collect(st, st.programs[0], ex)
    cell = [x for x in probs if x.kind == "cell_setup"]
    blocked = {x.numbers["item"] for x in cell if x.severity == PU.STOPS}
    assert blocked == {i.key for i in CS.checklist(st) if i.blocks}
    assert any(x.title == CS.STARTER_BANNER and x.severity == PU.ASKS for x in cell)
    fx = PU.fixes_of(next(x for x in cell if x.severity == PU.STOPS))
    assert fx[0].place[0] == "cell"


def test_beginner_path_end_to_end(qapp):
    """Open an example (simulation only), pick the robot, accept the starters, teach the unwind pose, state the
    enclosure, choose the generation: the checklist is green and amber and the machine post carries STARTER VALUES."""
    st = program.Station(robot="ur10e")
    p = page_for(st)
    p.link_speed.setValue(15.0)                          # an edit sets the cell up; set back to not set
    p.link_speed.setValue(-1.0)
    assert st.cell_setup is not None and st.link_limits is None
    ex = fake_ex()
    ex.key = program.station_key(st, st.programs[0], False)
    with pytest.raises(program.PostRefused):
        program.gate_records(st, ex, allow_no_collisions=True)             # 1: not ready, refused for the machine
    sim = program.gate_records(st, ex, allow_no_collisions=True, cable_sim_only=True)
    assert sim[0].data["name"].endswith("_SIMONLY")                         # simulation posts are SIMULATION ONLY
    p.ask_starters = lambda dlg: True
    p.use_starters()                                                        # 3: starters accepted
    w(p, "cs_unwind_teach").click()                                         # 4: teach the unwind pose
    p.rundown.setValue(8.0)
    p.no_encl.setText("area scanners, no fence")
    w(p, "cs_enclosure_none_set").click()
    p.accel.setValue(2.5)                                                   # the joint acceleration (data sheet)
    from lithocam.studio import spindles
    # the spindle: a preset whose sizes are estimated (cm_pds) counts as EXAMPLE (00d2da1), so the user picks it and
    # confirms its sizes with a source, as the page's sizes entry stores them
    p.spindle.setCurrentIndex(p.spindle.findData("cm_pds"))
    assert st.spindle == "cm_pds" and {i.key: i for i in CS.checklist(st)}["spindle"].blocks
    st.spindle = dict(spindles.to_dict(spindles.PRESETS["cm_pds"]), source="sizes measured on the spindle 2026-12-07")
    assert st.joint_accel == 2.5
    items = CS.checklist(st)
    assert not [i for i in items if i.blocks]
    assert {i.colour for i in items} <= {"state_ready", "state_check"}     # green and amber, no red
    ex.key = program.station_key(st, st.programs[0], False)
    recs = program.gate_records(st, ex, allow_no_collisions=True)          # 5: the first machine post
    texts = [r.data.get("text", "") for r in recs if r.kind == "comment"]
    assert texts[0].startswith(CS.STARTER_BANNER) and not recs[0].data["name"].endswith("_SIMONLY")
    p.link_speed.setValue(20.0)                                             # 6: measured: the item turns green
    p.link_travel.setValue(60.0)
    assert {i.key: i for i in CS.checklist(st)}["link_limits"].state == CS.STARTER      # an edit is not a measurement
    assert p.mark_measured("link_limits", "measured on the cell with the pendant, 2026-12-06")
    assert {i.key: i for i in CS.checklist(st)}["link_limits"].state == CS.READY


def test_studio_keeps_the_page_on_the_checklist_and_post_gate_blocks(qapp, monkeypatch):
    """One source of truth in the window (audit 2026-12-06 round 2): after a table mode change and a controller
    generation chosen elsewhere the page's rows are the checklist's; Post's preview says blocked for a cell item, as
    postchecks does."""
    from lithocam.studio import app as A
    from test_cell_setup import ready_station
    for name in ("question", "warning", "information"):              # no modal box may wait offscreen
        monkeypatch.setattr(A.QMessageBox, name, lambda *a, **k: A.QMessageBox.Yes)
    w_ = A.Studio()
    try:
        def same():
            got = [(r.data(Qt.UserRole), r.text()) for r in rows(w_.cell_page)]
            return [k for k, _ in got] == [i.key for i in CS.checklist(w_.station)] and all(
                i.text in t for (k, t), i in zip(got, CS.checklist(w_.station)))
        w_.station.robot = "kr120"
        w_.station.controller = None
        w_.station.turntable = {"diameter": 0.8, "driven": "operator"}
        w_.cell_page.set_station(w_.station, w_)
        w_.station.turntable["driven"] = "e1"
        w_._table_mode_changed("e1")
        assert same()
        if w_.station.controller is None or not (w_.station.controller or {}).get("generation"):
            w_._controller_generation("KR C2")
            assert same()
        st = ready_station()
        st.cell_setup.pop("no_enclosure")
        w_.station = st
        ex = fake_ex(st)
        monkeypatch.setattr(w_, "_expansion", ex, raising=False)
        monkeypatch.setattr(w_.machine, "allowed", lambda *a: (True, ""))
        w_._gate_cache = None
        g = w_.post_gate()
        assert g["state"] == "blocked" and "enclosure" in g["why"], g
    finally:
        w_.close()


def test_the_open_cell_switch_states_the_no_enclosure_statement_with_its_reason(qapp, monkeypatch):
    """Owner 2026-12-07: an "Open cell (no enclosure)" switch at the top of the enclosure section with a required
    reason. On with a reason: the statement is written, the enclosure item is ready, the fence and roof inputs are
    greyed with the open-cell note. On without a reason: refused (the switch goes back off, nothing stored). Off: the
    statement is cleared. An EXAMPLE statement in an example station still blocks machine posts."""
    from lithocam.studio import cell_setup_ui as UI
    asked = []
    monkeypatch.setattr(UI.QMessageBox, "information", lambda *a, **k: asked.append(a[-1]))
    st = program.Station(robot="ur10e")
    p = page_for(st)
    sw = w(p, "cs_enclosure_none_set")
    assert sw.text() == "Open cell (no enclosure)" and not sw.isChecked()
    sw.click()                                                       # no reason: refused
    assert not sw.isChecked() and asked and not (st.cell_setup or {}).get("no_enclosure")
    assert p.fence_h.isEnabled() and p.open_note.isHidden()
    p.no_encl.setText("floor-mounted UR20, no fence, risk assessment ref RA-12")
    sw.click()
    assert sw.isChecked() and st.cell_setup["no_enclosure"] == "floor-mounted UR20, no fence, risk assessment ref RA-12"
    item = {i.key: i for i in CS.checklist(st)}["enclosure"]
    assert item.state == CS.READY and not item.blocks
    assert not p.fence_h.isEnabled() and not p.roof_z.isEnabled() and not w(p, "cs_tpl_fence").isEnabled()
    assert not p.open_note.isHidden() and p.open_note.text() == UI.OPEN_CELL_NOTE
    sw.click()                                                       # off: the statement is cleared
    assert not sw.isChecked() and "no_enclosure" not in st.cell_setup and p.fence_h.isEnabled()
    assert {i.key: i for i in CS.checklist(st)}["enclosure"].state != CS.READY
    # an example station: the EXAMPLE statement shows the switch on and still blocks machine posts
    ex_st = program.Station(robot="ur10e")
    CS.state_no_enclosure(ex_st, CS.EXAMPLE_NO_ENCLOSURE)
    p2 = page_for(ex_st)
    assert w(p2, "cs_enclosure_none_set").isChecked() and p2.no_encl.text() == CS.EXAMPLE_NO_ENCLOSURE
    item = {i.key: i for i in CS.checklist(ex_st)}["enclosure"]
    assert item.state == CS.EXAMPLE and item.blocks
