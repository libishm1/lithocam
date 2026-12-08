# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The Cell setup page (owner plan 2026-12-05): one page per cell, in the existing studio style (a tab beside
Operations and Tools; forms in group boxes, the theme's colours). The model is studio.cell_setup (no Qt here but
widgets).

Top: the readiness checklist (cell_setup.checklist, the one list Post and Problems read): a line "7 of 10 ready for
machine posts; missing: ...", the amber STARTER VALUES banner while a starter is in use, and one row per item (green
ready, amber starter or optional, red blocking); a row opens its field. Buttons: Use starter values (simulation only) (each with its
reason, accepted explicitly), Open cell, Save cell (.lcc.json).
Sections: robot and controller generation, cables, clearances, axes and roles, link limits with the unwind pose and the
spindle run-down, home per configuration, enclosure and cone, spindle and end effector. Enter-or-teach fields have
Set from current pose (the robot shown, as jogged or dragged with the TCP handle in 3D) and templates (fence box, roof
plane) whose corners can be set from the tool tip.

Nothing on the page hides, softens or recolours a refusal, a warning, a red state or SIMULATION ONLY: it adds rows and
fields, every state keeps its colour, and a change only reaches the station through the fields' own values.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Optional

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QScrollArea, QVBoxLayout, QWidget)

from . import cell_setup as CS
from . import theme

TITLE = "Cell setup"
OPEN_CELL_NOTE = ("Open cell: lithocam checks floor, table, fixtures and stone; people safety comes from the robot's "
                  "safety settings and your risk assessment.")

# the field a checklist item opens; and the Station place names (PostRefused.place) that belong to this page
FIELD_OF = {"robot": "cs_robot", "controller_generation": "cs_controller_generation",
            "cable_allowance": "cs_cable_allowance", "body_clearance": "cs_clear_shank", "axes": "cs_axis_e1",
            "link_limits": "cs_link_limits_speed", "unwind_pose": "cs_unwind_teach",
            "spindle_rundown": "cs_spindle_rundown", "home": "cs_home_teach", "enclosure": "cs_tpl_fence",
            "cone": "cs_ctl_cone_axis", "spindle": "cs_spindle", "e1_data": "cs_e1_low",
            "positioner_pose": "cs_positioner_pose_x", "joint_accel": "cs_joint_accel"}
PLACE_ITEM = {"enclosure": "enclosure", "tool_direction": "cone", "axes": "axes", "link_joint_speed": "link_limits",
              "link_max_travel_deg": "link_limits", "unwind_pose_deg": "unwind_pose",
              "spindle_rundown_s": "spindle_rundown", "home": "home", "homes": "home",
              "body_clearance": "body_clearance"}
E1_KEYS = (("cs_e1_low", "E1 travel, low", -3600.0, 3600.0, " deg"), ("cs_e1_high", "E1 travel, high", -3600.0, 3600.0,
                                                                     " deg"),
           ("cs_e1_speed", "E1 speed", 0.1, 3600.0, " deg/s"), ("cs_e1_step", "E1 largest step per ruling", 0.1,
                                                                 360.0, " deg"))
NOT_SET = -1.0          # a spin box at this value shows "not set": nothing is stored


def _spin(name: str, lo: float, hi: float, dec: int, suffix: str = "", not_set: bool = True) -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setObjectName(name)
    w.setRange(NOT_SET if not_set else lo, hi)
    w.setDecimals(dec)
    if not_set:
        w.setSpecialValueText("not set")
        w.setValue(NOT_SET)
    if suffix:
        w.setSuffix(suffix)
    return w


def _label(text: str = "", name: str = "", quiet: bool = False) -> QLabel:
    lb = QLabel(text)
    lb.setWordWrap(True)
    lb.setTextFormat(Qt.RichText)
    if name:
        lb.setObjectName(name)
    if quiet:
        theme.css(lb, "color:{quiet}")
    return lb


class StarterDialog(QDialog):
    """Use starter values (simulation only): each value with its reason, what it replaces and its source; the user accepts them
    (all shown, nothing applied before Accept)."""

    def __init__(self, station, parent=None, keys=None, title="Use starter values (simulation only)"):
        super().__init__(parent)
        self.setWindowTitle(title)
        v = QVBoxLayout(self)
        items = {i.key: i for i in CS.checklist(station)}
        # keys given: the starters a cell file carries (open_cell asks before they reach the station)
        self.keys = list(keys) if keys is not None else [
            k for k in CS.STARTERS if k in items and (items[k].state in (CS.MISSING, CS.EXAMPLE) or
                                                      (k == "cone" and items[k].state == CS.NOT_USED))]
        head = _label("Each starter value makes the robot slower or more restricted when it is wrong, never less safe. "
                      "Machine posts with them are allowed; the program header, the setup sheet and a first-run "
                      "checklist say <b>{}</b>, and they stay amber until you measure them.".format(CS.STARTER_BANNER))
        v.addWidget(head)
        lst = QListWidget()
        lst.setObjectName("cs_starter_list")
        lst.setWordWrap(True)
        for k in self.keys:
            s = CS.STARTERS[k]
            text = items[k].text if keys is not None and k in items else CS.starter_text(k, station)
            lst.addItem("{}: {}.\nWhy it is safe: {}.\nReplaces: {}.\nSource: {}.".format(
                s["label"], text, s["reason"], s["replaces"], s["source"]))
        if not self.keys:
            lst.addItem("Nothing to fill: every item that has a starter holds a value of the cell.")
        v.addWidget(lst, 1)
        bb = QDialogButtonBox()
        self.btn_accept = bb.addButton("Accept these starter values", QDialogButtonBox.AcceptRole)
        self.btn_accept.setObjectName("cs_starter_accept")
        self.btn_accept.setEnabled(bool(self.keys))
        bb.addButton(QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.resize(520, 420)


class CellSetupPage(QWidget):
    changed = Signal()        # a cell value changed: the window marks the station edited and draws the cell again

    def __init__(self, parent=None):
        super().__init__(parent)
        self.st = None
        self.app = None
        # () -> {"joints_deg": [..], "tcp": 4x4 (m) or None, "code": arm configuration or None} of the robot shown
        self.teach_source: Optional[Callable[[], Optional[dict]]] = None
        self.ask_starters: Optional[Callable[[object], bool]] = None     # tests: answer the starter dialog
        self._busy = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSizeConstraint(QVBoxLayout.SetNoConstraint)      # the page takes the dock's width (sizeHint)
        self.title = _label("<b>{}</b>".format(TITLE))
        outer.addWidget(self.title)
        self.summary = _label("", "cs_summary")
        outer.addWidget(self.summary)
        self.banner = _label(CS.STARTER_BANNER, "cs_starter_banner")
        theme.css(self.banner, "background:{banner_bg};color:{banner_text};padding:3px;font-weight:bold")
        outer.addWidget(self.banner)
        self.gate_note = _label("", "cs_gate_note")          # the EXAMPLE values in use, in the warning colour
        theme.css(self.gate_note, "color:{note_warn};font-weight:bold")
        outer.addWidget(self.gate_note)
        self.list = QListWidget()
        self.list.setObjectName("cs_checklist")
        self.list.setWordWrap(True)
        self.list.setMaximumHeight(170)
        self.list.itemActivated.connect(lambda it: self.focus_item(it.data(Qt.UserRole)))
        self.list.itemClicked.connect(lambda it: self.focus_item(it.data(Qt.UserRole)))
        outer.addWidget(self.list)
        row = QHBoxLayout()
        self.btn_starters = QPushButton("Use starter values (simulation only) ...")
        self.btn_starters.setObjectName("cs_btn_starters")
        self.btn_starters.setToolTip("Shows each starter value with its reason; you accept them")
        self.btn_open = QPushButton("Open cell ...")
        self.btn_open.setObjectName("cs_btn_open")
        self.btn_save = QPushButton("Save cell ...")
        self.btn_save.setObjectName("cs_btn_save")
        outer.addWidget(self.btn_starters)            # its own row: the page fits a 409 px dock at 1366 x 768
        self.btn_measured = QPushButton("Mark the selected starter measured ...")
        self.btn_measured.setObjectName("cs_btn_mark_measured")
        self.btn_measured.setToolTip("After measuring it on the cell: the item turns green, with your source")
        self.btn_measured.clicked.connect(lambda *_: self._mark_selected_measured())
        outer.addWidget(self.btn_measured)
        for b in (self.btn_open, self.btn_save):
            row.addWidget(b)
        outer.addLayout(row)
        self.btn_starters.clicked.connect(lambda *_: self.use_starters())
        self.btn_open.clicked.connect(lambda *_: self.open_cell())
        self.btn_save.clicked.connect(lambda *_: self.save_cell())
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.scroll.setWidget(self.body)
        outer.addWidget(self.scroll, 1)
        self.groups: Dict[str, QGroupBox] = {}
        self._build()
        theme.on_change(self.refresh)          # the rows carry the look's colours: written again

    # ------------------------------------------------------------ the sections
    def _group(self, key: str) -> QFormLayout:
        title = dict(CS.SECTIONS)[key]
        g = QGroupBox(title)
        g.setObjectName("cs_sec_" + key)
        f = QFormLayout(g)
        f.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.groups[key] = g
        self.body_layout.addWidget(g)
        return f

    def _how(self, f: QFormLayout, key: str):
        lb = _label("", "cs_how_" + key, quiet=True)
        f.addRow(lb)
        return lb

    def _build(self):
        # robot and controller
        f = self._group("robot")
        self.robot_lbl = _label("", "cs_robot")
        self.robot_lbl.setFocusPolicy(Qt.StrongFocus)
        f.addRow(self.robot_lbl)
        # the joint accelerations of the rate check (owner 2026-12-06: the EXAMPLE value never satisfies a machine post)
        self._how(f, "joint_accel")
        self.accel_lbl = _label("", "cs_joint_accel_state")
        f.addRow(self.accel_lbl)
        self.accel = _spin("cs_joint_accel", 0.01, 100.0, 2, " rad/s2")
        self.accel.valueChanged.connect(lambda *_: self._set_accel())
        f.addRow("Joint acceleration (every axis)", self.accel)
        self.gen = QComboBox()
        self.gen.setObjectName("cs_controller_generation")
        self.gen.currentIndexChanged.connect(lambda *_: self._set_generation())
        f.addRow("Controller generation", self.gen)
        self.gen_lbl = _label("", "cs_gen_state", quiet=True)
        f.addRow(self.gen_lbl)
        # the routines the cell's controller holds, which call steps may name (paged posts round 8: no default names)
        self.routines = QLineEdit()
        self.routines.setObjectName("cs_cell_routines")
        self.routines.setPlaceholderText("e.g. GRIP(num, bool); OPEN_CLAMP()")
        self.routines.setToolTip("The routines on the controller that call steps may name, with their argument types "
                                 "(num, bool, string). Stored in the cell file")
        self.routines.editingFinished.connect(lambda *_: self._set_routines())
        f.addRow("Cell routines", self.routines)
        self.routines_lbl = _label("", "cs_cell_routines_state", quiet=True)
        f.addRow(self.routines_lbl)
        # the UR tool acceleration of movel / movep (URScript a=, m/s2) with its source (program.ur_accel: no default)
        self.ur_lin = _spin("cs_ur_linear_accel", 0.01, 100.0, 2, " m/s2")
        self.ur_lin_src = QLineEdit()
        self.ur_lin_src.setObjectName("cs_ur_linear_accel_source")
        self.ur_lin_src.setPlaceholderText("source: data sheet, or how it was measured")
        f.addRow("UR tool acceleration (movel a=)", self.ur_lin)
        f.addRow("Its source", self.ur_lin_src)
        b_ = QPushButton("Set the tool acceleration")
        b_.setObjectName("cs_ur_linear_accel_set")
        b_.clicked.connect(lambda *_: self._set_ur_linear())
        f.addRow(b_)
        # the FANUC frame numbers the program's positions are taught in (post_fanuc: no number is assumed)
        from ..post_fanuc import FRAME_MAX
        self.fanuc = {}
        for key, lab, lo in (("fanuc_uframe", "FANUC user frame (UFRAME)", 0),
                             ("fanuc_utool", "FANUC tool frame (UTOOL)", 1)):
            w_ = _spin("cs_" + key, float(lo), float(FRAME_MAX), 0, not_set=False)
            w_.setRange(lo - 1.0, float(FRAME_MAX))
            w_.setSpecialValueText("not set")
            w_.setValue(lo - 1.0)
            w_.setToolTip("The frame number as set on the FANUC controller; FANUC posts refuse until it is entered")
            w_.valueChanged.connect(lambda *_, k=key: self._set_fanuc(k))
            self.fanuc[key] = w_
            f.addRow(lab, w_)
        # cables
        f = self._group("cables")
        self._how(f, "cable_allowance")
        self.cable_state = _label("", "cs_cable_state")
        f.addRow(self.cable_state)
        self.cable = _spin("cs_cable_allowance", 0.1, 720.0, 1, " deg")
        self.cable.setToolTip("|axis 4 + axis 6| limit measured on the cell, each way from neutral")
        f.addRow("Wrist limit measured (|axis 4 + axis 6|)", self.cable)
        self.cable_table = _spin("cs_cable_table", 0.1, 720.0, 1, " deg")
        f.addRow("Turntable limit measured", self.cable_table)
        self.cable_date = QLineEdit(CS.today())
        self.cable_date.setObjectName("cs_cable_date")
        f.addRow("Date measured", self.cable_date)
        b = QPushButton("Record the measured limits")
        b.setObjectName("cs_cable_record")
        b.clicked.connect(lambda *_: self._record_cable())
        f.addRow(b)
        # clearances
        f = self._group("clearances")
        self._how(f, "body_clearance")
        from .cell_limits import BODY_CLASSES
        self.clear = {}
        for c in BODY_CLASSES + ("positioner",):
            w = _spin("cs_clear_" + c, 0.0, 1000.0, 1, " mm")
            w.valueChanged.connect(lambda v, c=c: self._set_clearance(c, v))
            self.clear[c] = w
            f.addRow("{} gap".format(c.capitalize()), w)
        # axes
        f = self._group("axes")
        self._how(f, "axes")
        self.axes_lbl = _label("", "cs_axes_state")
        f.addRow(self.axes_lbl)
        from .. import post
        self.axis_box = {}
        for ax, roles in post.AXIS_ROLES.items():
            cb = QComboBox()
            cb.setObjectName("cs_axis_" + ax)
            cb.addItem("not stated", None)
            for r in roles:
                cb.addItem(r.replace("_", " "), r)
            cb.currentIndexChanged.connect(lambda *_, ax=ax: self._set_axis(ax))
            self.axis_box[ax] = cb
            f.addRow("{} role".format(ax.upper()), cb)
        self.e1_lbl = _label("", "cs_e1_state")
        f.addRow(self.e1_lbl)
        self.e1 = {}
        for name, lab, lo, hi, suf in E1_KEYS:
            # the low end of the travel may be negative: "not set" is the box's own minimum, below any travel value
            w_ = _spin(name, lo, hi, 1, suf, not_set=False)
            w_.setRange(lo - 1.0, hi)
            w_.setSpecialValueText("not set")
            w_.setValue(lo - 1.0)
            w_.valueChanged.connect(lambda *_: self._set_e1())
            self.e1[name] = w_
            f.addRow(lab, w_)
        # where the positioner stands: shown as stored (the model's EXAMPLE pose when none), kept only when the user
        # presses Set (owner 2026-12-06: an EXAMPLE pose never satisfies a machine post; typing alone stores nothing)
        self._how(f, "positioner_pose")
        self.ppose_lbl = _label("", "cs_positioner_pose_state")
        f.addRow(self.ppose_lbl)
        self.ppose = {}
        for k, lab in (("x", "Positioner base x"), ("y", "Positioner base y"), ("z", "Positioner base z"),
                       ("yaw", "Positioner yaw")):
            w_ = _spin("cs_positioner_pose_" + k, -20000.0 if k != "yaw" else -360.0,
                       20000.0 if k != "yaw" else 360.0, 1, " deg" if k == "yaw" else " mm", not_set=False)
            self.ppose[k] = w_
            f.addRow(lab, w_)
        b = QPushButton("Set positioner pose")
        b.setObjectName("cs_positioner_pose_set")
        b.clicked.connect(self._set_positioner_pose)
        self.ppose_set = b
        f.addRow(b)
        # links, unwind, run-down
        f = self._group("links")
        self._how(f, "link_limits")
        self.link_speed = _spin("cs_link_limits_speed", 0.1, 100.0, 1, " %")
        self.link_speed.valueChanged.connect(lambda *_: self._set_links())
        f.addRow("Link joint speed (% of top speed)", self.link_speed)
        self.link_travel = _spin("cs_link_limits_travel", 0.1, 360.0, 1, " deg")
        self.link_travel.valueChanged.connect(lambda *_: self._set_links())
        f.addRow("Largest turn per axis per link", self.link_travel)
        self.unwind_lbl = _label("", "cs_unwind_state")
        f.addRow("Unwind pose", self.unwind_lbl)
        b = QPushButton("Set from current pose")
        b.setObjectName("cs_unwind_teach")
        b.setToolTip("Jog the robot (or drag the TCP handle in 3D) to a compact pose, tool straight down, clear of the "
                     "cell; then press")
        b.clicked.connect(lambda *_: self._teach_unwind())
        f.addRow(b)
        self.rundown = _spin("cs_spindle_rundown", 0.0, 600.0, 1, " s")
        self.rundown.valueChanged.connect(lambda *_: self._set_rundown())
        f.addRow("Spindle run-down time", self.rundown)
        # homes
        f = self._group("homes")
        self._how(f, "home")
        self.home_lbl = _label("", "cs_home_state")
        f.addRow(self.home_lbl)
        b = QPushButton("Set home from current pose")
        b.setObjectName("cs_home_teach")
        b.clicked.connect(lambda *_: self._teach_home(False))
        f.addRow(b)
        b = QPushButton("Set the home of this arm configuration")
        b.setObjectName("cs_homes_teach")
        b.clicked.connect(lambda *_: self._teach_home(True))
        f.addRow(b)
        # enclosure and cone
        f = self._group("enclosure")
        self._how(f, "enclosure")
        # owner 2026-12-07: the open cell is a clear option at the top: a switch with a required reason. It writes the
        # cell setup record's no-enclosure statement (CS.state_no_enclosure); off clears it. An EXAMPLE statement
        # still never satisfies a machine post (the checklist reads it)
        self.open_cell_sw = QCheckBox("Open cell (no enclosure)")
        self.open_cell_sw.setObjectName("cs_enclosure_none_set")
        self.open_cell_sw.toggled.connect(self._open_cell_toggled)
        f.addRow(self.open_cell_sw)
        self.no_encl = QLineEdit()
        self.no_encl.setObjectName("cs_enclosure_none")
        self.no_encl.setPlaceholderText("reason (required), e.g. floor-mounted UR20, no fence, risk assessment ref ...")
        self.no_encl.editingFinished.connect(self._open_cell_reason)
        f.addRow("Reason", self.no_encl)
        self.open_note = _label(OPEN_CELL_NOTE, "cs_open_cell_note", quiet=True)
        self.open_note.setVisible(False)
        f.addRow(self.open_note)
        self.encl_list = QListWidget()
        self.encl_list.setObjectName("cs_enclosure")
        self.encl_list.setMaximumHeight(90)
        f.addRow(self.encl_list)
        self.src = QComboBox()
        self.src.setObjectName("cs_encl_source")
        from .enclosure import SOURCES
        for s in SOURCES:
            if s != "EXAMPLE":
                self.src.addItem(s, s)
        f.addRow("Source of the numbers", self.src)
        self.encl_clear = _spin("cs_encl_clearance", 0.0, 2000.0, 1, " mm")
        f.addRow("Clearance from every moving body", self.encl_clear)
        self.fx = [_spin("cs_fence_" + n, -20000.0, 20000.0, 0, " mm", not_set=False) for n in ("x0", "y0", "x1", "y1")]
        for w, lab in zip(self.fx, ("Fence corner 1 x", "Fence corner 1 y", "Fence corner 2 x", "Fence corner 2 y")):
            f.addRow(lab, w)
        b = QPushButton("Set corner 1 from tool tip")
        b.setObjectName("cs_fence_c1_teach")
        b.setToolTip("Drag the tool tip in 3D (the TCP handle) or jog it to the corner, then press")
        b.clicked.connect(lambda *_: self._corner_from_tip(0))
        b2 = QPushButton("Set corner 2 from tool tip")
        b2.setObjectName("cs_fence_c2_teach")
        b2.clicked.connect(lambda *_: self._corner_from_tip(1))
        h = QHBoxLayout()
        h.addWidget(b)
        h.addWidget(b2)
        f.addRow(h)
        self.fence_h = _spin("cs_fence_height", 1.0, 20000.0, 0, " mm")
        f.addRow("Fence height", self.fence_h)
        b = QPushButton("Add fence box")
        b.setObjectName("cs_tpl_fence")
        b.clicked.connect(lambda *_: self._add_fence())
        f.addRow(b)
        self.roof_z = _spin("cs_roof_height", 1.0, 20000.0, 0, " mm")
        f.addRow("Roof height over the robot base", self.roof_z)
        b = QPushButton("Add roof plane")
        b.setObjectName("cs_tpl_roof")
        b.clicked.connect(lambda *_: self._add_roof())
        f.addRow(b)
        b = QPushButton("Remove the selected body")
        b.setObjectName("cs_encl_remove")
        b.clicked.connect(lambda *_: self._remove_body())
        f.addRow(b)
        # the controller's cone, typed in from the controller screen
        self.cone_lbl = _label("", "cs_cone_state")
        f.addRow(self.cone_lbl)
        f.addRow(_label("Controller cone: <b>copied from the controller; the controller enforces</b>. Type it in from "
                        "the controller screen.", "cs_cone_note", quiet=True))
        self.cone_axis = QLineEdit()
        self.cone_axis.setObjectName("cs_ctl_cone_axis")
        self.cone_axis.setPlaceholderText("axis x, y, z (robot base frame)")
        f.addRow("Cone axis", self.cone_axis)
        b = QPushButton("Axis from current tool direction")
        b.setObjectName("cs_cone_axis_teach")
        b.clicked.connect(lambda *_: self._cone_axis_from_pose())
        f.addRow(b)
        self.cone_half = _spin("cs_ctl_cone_half", 0.1, 180.0, 1, " deg")
        f.addRow("Half-angle on the controller", self.cone_half)
        self.cone_margin = _spin("cs_ctl_cone_margin", 0.0, 90.0, 1, " deg")
        f.addRow("Margin (tolerance and overshoot)", self.cone_margin)
        self.cone_maker = QLineEdit()
        self.cone_maker.setObjectName("cs_ctl_cone_maker")
        self.cone_maker.setPlaceholderText("maker and function, e.g. UR Tool Direction")
        f.addRow("Controller function", self.cone_maker)
        b = QPushButton("Enter the controller cone")
        b.setObjectName("cs_ctl_cone_set")
        b.clicked.connect(lambda *_: self._set_controller_cone())
        f.addRow(b)
        # spindle and end effector
        f = self._group("spindle")
        self._how(f, "spindle")
        self.spindle = QComboBox()
        self.spindle.setObjectName("cs_spindle")
        from . import spindles
        self.spindle.addItem("the robot's default preset (example sizes)", None)
        for k, sp in spindles.PRESETS.items():
            self.spindle.addItem("{}  ({})".format(sp.name, sp.source), k)
        self.spindle.currentIndexChanged.connect(lambda *_: self._set_spindle())
        f.addRow("Spindle", self.spindle)
        self.ee_lbl = _label("", "cs_end_effector", quiet=True)
        f.addRow(self.ee_lbl)
        self.body_layout.addStretch(1)

    # ------------------------------------------------------------ station in, values shown
    def set_station(self, st, app=None):
        self.st, self.app = st, app
        self.refresh()

    def items(self):
        return CS.checklist(self.st) if self.st is not None else []

    def refresh(self):
        """Show the station's cell again: the checklist, the banner and every field."""
        if self.st is None:
            return
        self._busy = True
        try:
            st, items = self.st, self.items()
            by = {i.key: i for i in items}
            rec = getattr(st, "cell_setup", None) or {}
            self.title.setText("<b>{}</b>{}".format(TITLE, ": " + str(rec["name"]) if rec.get("name") else ""))
            self.summary.setText(CS.summary(items))
            self.banner.setVisible(any(i.state == CS.STARTER for i in items))
            exm = [i.label.lower() for i in items if i.state == CS.EXAMPLE]
            # EXAMPLE values (examples and tests): said in words, red, never as the cell's; a machine post is refused
            # on each of them (owner decision 2026-12-06), a SIMULATION ONLY post carries EXAMPLE VALUES
            self.gate_note.setText("{}: {}. Machine posts are refused until they are entered; SIMULATION ONLY posts "
                                   "only.".format(CS.EXAMPLE_BANNER, ", ".join(exm)) if exm else "")
            self.gate_note.setVisible(bool(exm))
            self.list.clear()
            for i in items:
                mark = {"state_ready": "✓", "state_check": "!", "state_error": "✗"}[i.colour]
                word = {CS.READY: "ready", CS.STARTER: "starter value", CS.NOT_USED: "not used",
                        CS.EXAMPLE: "EXAMPLE value, blocks machine posts"}.get(
                    i.state, "missing, blocks machine posts" if i.required else "not entered")
                it = QListWidgetItem("{} {} ({}): {}".format(mark, i.label, word, i.text))
                it.setData(Qt.UserRole, i.key)
                it.setForeground(_qcolor(i.colour))
                it.setToolTip(i.how + ("\nSource: " + i.source if i.source else ""))
                self.list.addItem(it)
            for key, lb in ((k, self.findChild(QLabel, "cs_how_" + k)) for k in by):
                if lb is not None:
                    lb.setText(by[key].how)
            self._show_fields(by)
        finally:
            self._busy = False

    def _show_fields(self, by):
        from .. import controller
        st = self.st
        self.robot_lbl.setText("<b>{}</b>: {} <span style='color:{}'>{}</span>".format(
            st.robot, by["robot"].text, theme.c("quiet"), by["robot"].source))
        self._state(self.accel_lbl, by["joint_accel"])
        ja = getattr(st, "joint_accel", None)
        self.accel.blockSignals(True)
        self.accel.setValue(float(ja) if isinstance(ja, (int, float)) and not isinstance(ja, bool) else NOT_SET)
        self.accel.blockSignals(False)
        self.gen.blockSignals(True)
        self.gen.clear()
        native = controller.native_dialect(st.robot)
        gens = controller.generations(st.robot, native)
        self.gen.addItem("not chosen" if gens else "not used by this controller", None)
        for g in gens:
            self.gen.addItem(g, g)
        p = controller.of_station(st)
        self.gen.setCurrentIndex(max(0, self.gen.findData(p.get("generation"))))
        self.gen.setEnabled(bool(gens))
        self.gen.blockSignals(False)
        self._state(self.gen_lbl, by["controller_generation"])
        if not self.routines.hasFocus():
            self.routines.setText(CS.routines_text((getattr(st, "cell_post", None) or {}).get("routines")))
        for k, w_ in self.fanuc.items():           # any robot may be posted as FANUC TP (the Post dialog's choice)
            v = (getattr(st, "cell_post", None) or {}).get(k)
            w_.blockSignals(True)
            w_.setValue(float(v) if isinstance(v, int) and not isinstance(v, bool) else w_.minimum())
            w_.blockSignals(False)
        self._state(self.cable_state, by["cable_allowance"])
        self.cable_table.setEnabled(bool(st.turntable))
        bc = st.body_clearance if isinstance(st.body_clearance, dict) else {}
        for c, w in self.clear.items():
            w.blockSignals(True)
            v = bc.get(c)
            w.setValue(float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else NOT_SET)
            w.blockSignals(False)
        self.clear["positioner"].setEnabled(bool(st.positioner))
        self._state(self.axes_lbl, by["axes"])
        for ax, cb in self.axis_box.items():
            cb.blockSignals(True)
            cb.setCurrentIndex(max(0, cb.findData((st.axes or {}).get(ax))))
            cb.blockSignals(False)
        self._state(self.e1_lbl, by["e1_data"])
        tt = st.turntable if isinstance(st.turntable, dict) else {}
        lim = tt.get("e1_limits_deg") if isinstance(tt.get("e1_limits_deg"), (list, tuple)) else [None, None]
        vals = {"cs_e1_low": lim[0], "cs_e1_high": lim[1], "cs_e1_speed": tt.get("e1_speed_deg_s"),
                "cs_e1_step": tt.get("e1_max_step_deg")}
        on = by["e1_data"].state != CS.NOT_USED
        for name, w_ in self.e1.items():
            w_.blockSignals(True)
            v = vals[name]
            w_.setValue(float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else w_.minimum())
            w_.setEnabled(on)
            w_.blockSignals(False)
        self._state(self.ppose_lbl, by["positioner_pose"])
        pos = st.positioner if isinstance(st.positioner, dict) else {}
        from .. import positioner as _pz
        pp = pos.get("pose") if isinstance(pos.get("pose"), dict) and pos.get("pose") else _pz.EXAMPLE_POSE
        try:
            pv = {"x": pp["xyz_mm"][0], "y": pp["xyz_mm"][1], "z": pp["xyz_mm"][2], "yaw": pp.get("yaw_deg", 0.0)}
        except (KeyError, IndexError, TypeError):
            pv = {}
        for k, w_ in self.ppose.items():
            w_.blockSignals(True)
            v = pv.get(k)
            w_.setValue(float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0)
            w_.setEnabled(bool(pos))
            w_.blockSignals(False)
        self.ppose_set.setEnabled(bool(pos))
        ll = st.link_limits or {}
        for w, k in ((self.link_speed, "joint_speed_pct"), (self.link_travel, "max_travel_deg")):
            w.blockSignals(True)
            v = ll.get(k)
            w.setValue(float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else NOT_SET)
            w.blockSignals(False)
        self._state(self.unwind_lbl, by["unwind_pose"])
        r = (st.unwind or {}).get("spindle_rundown_s")
        self.rundown.blockSignals(True)
        self.rundown.setValue(float(r) if isinstance(r, (int, float)) and not isinstance(r, bool) else NOT_SET)
        self.rundown.blockSignals(False)
        self._state(self.home_lbl, by["home"])
        why_ = str((getattr(st, "cell_setup", None) or {}).get("no_enclosure") or "").strip()
        self.open_cell_sw.blockSignals(True)
        self.open_cell_sw.setChecked(bool(why_))
        self.open_cell_sw.blockSignals(False)
        if why_ or not self.open_cell_sw.isChecked():
            self.no_encl.setText(why_ or self.no_encl.text())
        self._show_open_cell(bool(why_))
        self.encl_list.clear()
        e = st.enclosure if isinstance(st.enclosure, dict) else {}
        for b in e.get("bodies") or []:
            self.encl_list.addItem("{} {} ({}, {} mm, {})".format(b.get("type"), b.get("name"), b.get("shape"),
                                                                  b.get("clearance_mm"), b.get("source")))
        for z in e.get("zones") or []:
            self.encl_list.addItem("zone {} {} ({})".format(z.get("kind"), z.get("name"), z.get("source")))
        self._state(self.cone_lbl, by["cone"])
        self.spindle.blockSignals(True)
        self.spindle.setCurrentIndex(max(0, self.spindle.findData(st.spindle if isinstance(st.spindle, str) else None)))
        self.spindle.blockSignals(False)
        self.ee_lbl.setText(by["spindle"].text)

    def _state(self, lb: QLabel, item):
        lb.setText("<span style='color:{}'>{}</span>".format(theme.c(item.colour), item.text))

    # ------------------------------------------------------------ jump to a field
    # the page never widens the dock it stands in (the other tabs and the window layout set that width): its sections
    # scroll, and the form rows wrap their labels at whatever width the dock has
    HINT_W = 240

    def sizeHint(self):
        s = super().sizeHint()
        return QSize(min(s.width(), self.HINT_W), s.height())

    def minimumSizeHint(self):
        # nor sets the dock's least height: the list and the sections scroll in whatever height is left
        s = super().minimumSizeHint()
        return QSize(min(s.width(), self.HINT_W), min(s.height(), self.HINT_H))

    HINT_H = 120

    def focus_item(self, key: str):
        """Open the field of a checklist item (or of a Station place name) and give it the keyboard focus."""
        key = PLACE_ITEM.get(key, key)
        name = FIELD_OF.get(key)
        w = self.findChild(QWidget, name) if name else None
        if w is None:
            return None
        w.setFocus(Qt.OtherFocusReason)
        self.scroll.ensureWidgetVisible(w)
        return w

    # ------------------------------------------------------------ edits
    def _edited(self):
        CS.ensure_record(self.st)
        self.refresh()
        self.changed.emit()

    def _teach(self) -> Optional[dict]:
        src = self.teach_source() if self.teach_source is not None else None
        if not src or src.get("joints_deg") is None:
            QMessageBox.information(self, TITLE, "No robot pose to take: open the robot and jog it first.")
            return None
        return src

    def _teach_pose(self) -> Optional[dict]:
        """A pose to teach from (unwind, home): only one the user jogged (robot panel or TCP handle) and the jog check
        found clear (audit 2026-12-06 round 2: a startup pose or a replayed, colliding simulation frame was saved as
        taught). Refused with the reason otherwise."""
        src = self._teach()
        if src is None:
            return None
        origin = str(src.get("origin", "jogged"))
        if origin != "jogged":
            QMessageBox.information(self, TITLE, "Not taken: the pose shown is the {}, not a pose you jogged. Jog the "
                                    "robot (or drag the TCP handle) to the pose, then press again.".format(origin))
            return None
        if src.get("colliding"):
            QMessageBox.information(self, TITLE, "Not taken: the pose shown touches the cell (the jog check is red).")
            return None
        return src

    def _set_generation(self):
        if self._busy or self.st is None:
            return
        g = self.gen.currentData()
        if g is None:
            return
        if self.app is not None and hasattr(self.app, "_controller_generation"):
            self.app._controller_generation(g)
        else:
            from .. import controller
            self.st.controller = controller.set_generation(controller.of_station(self.st), g)
        self._edited()

    def _record_cable(self):
        if self.st is None:
            return
        d = self.cable_date.text().strip()
        cab = dict(self.st.cable_allowance or {})
        if self.cable.value() > NOT_SET:
            cab["axis46_sum"] = {"measured_deg": float(self.cable.value()), "date": d}
        if self.st.turntable and self.cable_table.value() > NOT_SET:
            cab["table"] = {"measured_deg": float(self.cable_table.value()), "date": d}
        if self.cable.value() > NOT_SET:
            cab.pop("starter", None)         # the measured wrist limit replaces the starter (no stale entry)
            CS.mark_measured(self.st, "cable_allowance", "measured on the cell ({})".format(d or "no date"))
        self.st.cable_allowance = cab
        self._edited()

    def _set_clearance(self, c, v):
        if self._busy or self.st is None:
            return
        bc = dict(self.st.body_clearance or {}) if isinstance(self.st.body_clearance, dict) else {}
        if v <= NOT_SET:
            bc.pop(c, None)
        else:
            bc[c] = float(v)
        self.st.body_clearance = bc or None
        self._edited()

    def _set_axis(self, ax):
        if self._busy or self.st is None:
            return
        axes = dict(self.st.axes or {})
        r = self.axis_box[ax].currentData()
        if r is None:
            axes.pop(ax, None)
        else:
            axes[ax] = r
        self.st.axes = axes or None
        self._edited()

    def _set_positioner_pose(self):
        """The positioner pose as entered in the boxes (Station.positioner["pose"]), marked entered with the date."""
        if self._busy or self.st is None or not isinstance(self.st.positioner, dict):
            return
        v = {k: float(w_.value()) for k, w_ in self.ppose.items()}
        self.st.positioner = dict(self.st.positioner, pose={
            "xyz_mm": [v["x"], v["y"], v["z"]], "yaw_deg": v["yaw"], "note": "entered on the Cell setup page " + CS.today()})
        self._edited()

    def _set_e1(self):
        """The turntable's E1 values (Station.turntable): a box at "not set" stores nothing (no placeholder)."""
        if self._busy or self.st is None or not isinstance(self.st.turntable, dict):
            return
        tt = self.st.turntable
        v = {n: (None if w_.value() <= w_.minimum() else float(w_.value())) for n, w_ in self.e1.items()}
        if v["cs_e1_low"] is not None and v["cs_e1_high"] is not None:
            tt["e1_limits_deg"] = [v["cs_e1_low"], v["cs_e1_high"]]
        else:
            tt.pop("e1_limits_deg", None)
        for n, k in (("cs_e1_speed", "e1_speed_deg_s"), ("cs_e1_step", "e1_max_step_deg")):
            if v[n] is None:
                tt.pop(k, None)
            else:
                tt[k] = v[n]
        self._edited()

    def _set_routines(self):
        """Station.cell_post routines from the field; a list the controller's dialect refuses is said, nothing kept."""
        if self._busy or self.st is None:
            return
        try:
            CS.set_cell_routines(self.st, self.routines.text())
        except ValueError as e:
            self.routines_lbl.setText("Not kept: {}".format(e))
            return
        self.routines_lbl.setText("")
        self._edited()

    def _set_ur_linear(self):
        """Station.cell_post ur_linear_accel from the box and its source ("not set" removes it)."""
        if self.st is None:
            return
        v = None if self.ur_lin.value() <= NOT_SET else float(self.ur_lin.value())
        try:
            CS.set_ur_linear_accel(self.st, v, self.ur_lin_src.text())
        except ValueError as e:
            self.routines_lbl.setText("Not kept: {}".format(e))
            return
        self.routines_lbl.setText("")
        self._edited()

    def _set_fanuc(self, key):
        """Station.cell_post FANUC frame number; "not set" removes it (a FANUC post then refuses)."""
        if self._busy or self.st is None:
            return
        w_ = self.fanuc[key]
        v = None if w_.value() <= w_.minimum() else int(round(w_.value()))
        try:
            CS.set_fanuc_frame(self.st, key, v)
        except ValueError as e:
            self.routines_lbl.setText("Not kept: {}".format(e))
            return
        self._edited()

    def _set_accel(self):
        """Station.joint_accel (rad/s2, one value for every axis); "not set" stores nothing (the EXAMPLE value then
        stands, which refuses a machine post)."""
        if self._busy or self.st is None:
            return
        self.st.joint_accel = None if self.accel.value() <= NOT_SET else float(self.accel.value())
        self._edited()

    def _set_links(self):
        if self._busy or self.st is None:
            return
        ll = dict(self.st.link_limits or {})
        for w, k in ((self.link_speed, "joint_speed_pct"), (self.link_travel, "max_travel_deg")):
            if w.value() <= NOT_SET:
                ll.pop(k, None)
            else:
                ll[k] = float(w.value())
        if str(ll.get("note", "")).startswith(("EXAMPLE", CS.STARTER_BANNER)):
            ll["note"] = "entered for the cell on " + CS.today()
        self.st.link_limits = ll or None
        self._edited()

    def _set_rundown(self):
        if self._busy or self.st is None:
            return
        uw = dict(self.st.unwind or {})
        if self.rundown.value() <= NOT_SET:
            uw.pop("spindle_rundown_s", None)
        else:
            uw["spindle_rundown_s"] = float(self.rundown.value())
        if str(uw.get("note", "")).startswith("EXAMPLE"):
            uw["note"] = "entered for the cell on " + CS.today()
            if "pose_deg" in uw:              # an EXAMPLE pose is not the cell's: it is taught again
                uw.pop("pose_deg")
        self.st.unwind = uw or None
        self._edited()

    def _teach_unwind(self):
        src = self._teach_pose()
        if src is None:
            return
        uw = dict(self.st.unwind or {})
        if str(uw.get("note", "")).startswith("EXAMPLE"):
            uw.pop("spindle_rundown_s", None)
        uw["pose_deg"] = [round(float(v), 6) for v in src["joints_deg"]]
        uw["note"] = "taught from the studio's jogged pose on " + CS.today()
        self.st.unwind = uw
        self._edited()

    def _teach_home(self, per_config: bool):
        src = self._teach_pose()
        if src is None:
            return
        h = {"joints_deg": [round(float(v), 6) for v in src["joints_deg"]],
             "note": "taught from the studio's jogged pose on " + CS.today()}
        if per_config:
            if src.get("code") is None:
                QMessageBox.information(self, TITLE, "The arm configuration of this pose is not known.")
                return
            self.st.homes = dict(self.st.homes or {}, **{str(int(src["code"])): h})
        else:
            self.st.home = h
        self._edited()

    def _enclosure(self) -> dict:
        e = dict(self.st.enclosure or {}) if isinstance(self.st.enclosure, dict) else {}
        e["bodies"] = list(e.get("bodies") or [])
        return e

    def _body_inputs(self) -> Optional[tuple]:
        if self.encl_clear.value() <= NOT_SET:
            QMessageBox.information(self, TITLE, "Enter the clearance every moving body keeps from it (no default).")
            self.encl_clear.setFocus(Qt.OtherFocusReason)
            return None
        return float(self.encl_clear.value()), self.src.currentData()

    def _add_fence(self):
        got = self._body_inputs()
        if got is None:
            return
        if self.fence_h.value() <= NOT_SET:
            QMessageBox.information(self, TITLE, "Enter the fence height (no default).")
            self.fence_h.setFocus(Qt.OtherFocusReason)
            return
        x0, y0, x1, y1 = (w.value() for w in self.fx)
        if abs(x1 - x0) < 1 or abs(y1 - y0) < 1:
            QMessageBox.information(self, TITLE, "Set the two fence corners (enter them, or set them from the tool tip).")
            return
        e = self._enclosure()
        n = sum(1 for b in e["bodies"] if b.get("type") == "fence") + 1
        src_ = "simulated" if getattr(self, "_corner_simulated", False) else got[1]
        e["bodies"].append(CS.fence_box("fence {}".format(n), (x0, x1), (y0, y1), self.fence_h.value(), got[0],
                                        src_))
        self._corner_simulated = False
        self.st.enclosure = e
        self._edited()

    def _add_roof(self):
        got = self._body_inputs()
        if got is None:
            return
        if self.roof_z.value() <= NOT_SET:
            QMessageBox.information(self, TITLE, "Enter the roof height (no default).")
            self.roof_z.setFocus(Qt.OtherFocusReason)
            return
        e = self._enclosure()
        n = sum(1 for b in e["bodies"] if b.get("type") == "roof") + 1
        e["bodies"].append(CS.roof_plane("roof {}".format(n), self.roof_z.value(), got[0], got[1]))
        self.st.enclosure = e
        self._edited()

    def _remove_body(self):
        r = self.encl_list.currentRow()
        e = self._enclosure()
        if 0 <= r < len(e["bodies"]):
            e["bodies"].pop(r)
            self.st.enclosure = e if (e["bodies"] or e.get("zones") or e.get("note")) else None
            self._edited()

    def _fence_roof_widgets(self):
        """The fence and roof inputs (greyed while the open cell is stated)."""
        return [self.src, self.encl_clear] + list(self.fx) + [self.fence_h, self.roof_z] + [
            w for w in (self.findChild(QPushButton, n) for n in ("cs_fence_c1_teach", "cs_fence_c2_teach",
                                                                 "cs_tpl_fence", "cs_tpl_roof")) if w is not None]

    def _show_open_cell(self, on: bool):
        self.open_note.setVisible(on)
        for w in self._fence_roof_widgets():
            w.setEnabled(not on)

    def _open_cell_toggled(self, on: bool):
        """The switch: on writes the no-enclosure statement with its reason (refused without one: the switch goes back
        off); off clears the statement."""
        if self._busy or self.st is None:
            return
        if on:
            why = self.no_encl.text().strip()
            if not why:
                QMessageBox.information(self, TITLE, "Write the reason the cell is open (no enclosure body), e.g. "
                                                     "floor-mounted UR20, no fence, risk assessment ref ...")
                self.open_cell_sw.blockSignals(True)
                self.open_cell_sw.setChecked(False)
                self.open_cell_sw.blockSignals(False)
                self.no_encl.setFocus(Qt.OtherFocusReason)
                return
            CS.state_no_enclosure(self.st, why)      # the cell setup record (never an enclosure entry)
        else:
            CS.clear_no_enclosure(self.st)
        self._show_open_cell(on)
        self._edited()

    def _open_cell_reason(self):
        """A reason edited while the switch is on: the statement takes it (an emptied reason leaves it as it was)."""
        if self._busy or self.st is None or not self.open_cell_sw.isChecked():
            return
        why = self.no_encl.text().strip()
        rec = getattr(self.st, "cell_setup", None) or {}
        if why and why != str(rec.get("no_enclosure") or ""):
            CS.state_no_enclosure(self.st, why)
            self._edited()

    def _state_no_enclosure(self):
        """The switch turned on from code (the reason in the box)."""
        self.open_cell_sw.setChecked(True)

    def _corner_from_tip(self, k: int):
        src = self._teach()
        if src is None or src.get("tcp") is None:
            return
        import numpy as np
        p = np.asarray(src["tcp"], float)[:3, 3] * 1000.0
        self.fx[2 * k].setValue(float(p[0]))
        self.fx[2 * k + 1].setValue(float(p[1]))
        # a corner from the studio's robot is not measured on the cell (whatever pose it came from): the fence is saved
        # with the source "simulated" (a machine post is refused until its source is the cell's)
        self._corner_simulated = True

    def _cone_axis_from_pose(self):
        src = self._teach()
        if src is None or src.get("tcp") is None:
            return
        from .enclosure import axis_from_pose
        a = axis_from_pose(src["tcp"])
        self.cone_axis.setText(", ".join("{:.4f}".format(float(x)) for x in a))

    def _set_controller_cone(self):
        try:
            ax = [float(x) for x in self.cone_axis.text().replace(";", ",").split(",")]
        except ValueError:
            ax = []
        if len(ax) != 3 or math.sqrt(sum(x * x for x in ax)) < 1e-9:
            QMessageBox.information(self, TITLE, "Type the cone axis as x, y, z from the controller screen.")
            self.cone_axis.setFocus(Qt.OtherFocusReason)
            return
        if self.cone_half.value() <= NOT_SET or self.cone_margin.value() <= NOT_SET:
            QMessageBox.information(self, TITLE, "Type the half-angle and the margin (no default).")
            return
        maker, _, fn = self.cone_maker.text().strip().partition(" ")
        td = dict(self.st.tool_direction or {})
        td["controller"] = {"maker": maker or "controller", "function": fn or "tool cone", "axis": ax,
                            "half_angle_deg": float(self.cone_half.value()),
                            "margin_deg": float(self.cone_margin.value()), "source": "controller screen"}
        self.st.tool_direction = td
        self._edited()

    def _set_spindle(self):
        if self._busy or self.st is None:
            return
        k = self.spindle.currentData()
        if self.app is not None and hasattr(self.app, "_set_spindle") and k is not None:
            self.app._set_spindle(k)
        else:
            self.st.spindle = k
        self._edited()

    # ------------------------------------------------------------ starters and the cell file
    def use_starters(self) -> list:
        """Show the starter values with their reasons; put them on only when the user accepts."""
        if self.st is None:
            return []
        dlg = StarterDialog(self.st, self)
        ok = self.ask_starters(dlg) if self.ask_starters is not None else dlg.exec() == QDialog.Accepted
        if not ok or not dlg.keys:
            return []
        done = CS.accept_starters(self.st, dlg.keys)
        self._edited()
        return done

    def _mark_selected_measured(self):
        it = self.list.currentItem()
        key = it.data(Qt.UserRole) if it is not None else None
        if key not in CS.STARTERS:
            QMessageBox.information(self, TITLE, "Select a starter row of the list first.")
            return
        from PySide6.QtWidgets import QInputDialog
        src, ok = QInputDialog.getText(self, TITLE, "How was it measured on the cell (the source)?")
        if ok:
            self.mark_measured(key, src)

    def mark_measured(self, key: str, source: str) -> bool:
        """The value of a starter item is now the cell's own (measured, with its source): the item turns green."""
        try:
            CS.mark_measured(self.st, key, source)
        except ValueError as e:
            QMessageBox.information(self, TITLE, str(e))
            return False
        self._edited()
        return True

    def save_cell(self, path: str = ""):
        if self.st is None:
            return None
        if not path:
            path, _f = QFileDialog.getSaveFileName(self, "Save cell", "", "lithocam cell (*.lcc.json)")
            if not path:
                return None
        out = CS.save_cell(self.st, path)
        self._edited()
        return out

    def open_cell(self, path: str = ""):
        if self.st is None:
            return None
        if not path:
            path, _f = QFileDialog.getOpenFileName(self, "Open cell", "", "lithocam cell (*.lcc.json)")
            if not path:
                return None
        try:
            cell = CS.load_cell(path)
        except CS.CellFileError as e:
            QMessageBox.warning(self, TITLE, str(e))
            return None
        if cell["fields"].get("robot") and cell["fields"]["robot"] != self.st.robot:
            QMessageBox.warning(self, TITLE, "The cell is for the {} and the station's robot is the {}: choose that "
                                "robot first, then open the cell.".format(cell["fields"]["robot"], self.st.robot))
            return None
        st_keys = CS.cell_starters(cell)
        if st_keys:                    # never applied silently (audit 2026-12-06 round 2): the user accepts them
            from . import program
            probe = program.Station(robot=self.st.robot)
            CS.apply_cell(probe, cell, path)
            dlg = StarterDialog(probe, self, keys=st_keys, title="The cell file holds starter values")
            ok = self.ask_starters(dlg) if self.ask_starters is not None else dlg.exec() == QDialog.Accepted
            if not ok:
                return None
        try:
            CS.apply_cell(self.st, cell, path)
        except CS.CellFileError as e:
            QMessageBox.warning(self, TITLE, str(e))
            return None
        self.refresh()
        self.changed.emit()
        return cell


def _qcolor(name: str):
    from PySide6.QtGui import QColor
    return QColor(theme.c(name))
